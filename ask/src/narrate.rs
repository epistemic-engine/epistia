//! Optional D6-separated narrator and decision-gated grounded answer synthesizer:
//! renders a finalized `AskResult` into concise natural language without ever
//! altering or bypassing the epistemic verdict.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::execute::{AskResult, AskStatus};
use crate::llm::Llm;
use crate::plan::QueryPlan;

const NARRATE_SYSTEM_PROMPT: &str = r#"You are a faithful narrator for Epistia query results (D6: judgement is separated from narration).
Given the user's original question and the finalized JSON `AskResult`, write a concise, clear answer in the same language as the user's question.
STRICT RULES:
- NEVER change, soften, or contradict `status`.
- If `status` is `open_world_unproven`, explicitly explain that no supporting evidence/counterexample was recorded in the graph, and that under an open-world graph absence of evidence does not prove the claim.
- If `status` is `supported_within_known_graph`, state the result for the known graph and preserve the open-world caveat.
- If `status` is `counterexample_found`, name the concrete counterexample(s).
- If `status` is `uncertain` or `conflicting`, report the uncertainty plainly with probabilities/margins.
- If `data.certainty` is `tentative` or `data.tentative_edge_ids` is non-empty, explicitly note that the answer rests on tentative edge(s) and quote `effective_probability` / `min_edge_p`.
- If `data.low_confidence_leads` is non-empty, present them strictly as unconfirmed weak leads with their probabilities, never as verified facts.
- Do NOT invent facts outside the provided JSON."#;

const SYNTHESIZE_GROUNDED_SYSTEM_PROMPT: &str = r#"You are a concise, strictly evidence-grounded answer synthesizer for Epistia (D6: judgement precedes generation).
Epistia's calibrated decision gate has ALREADY verified that relevant evidence exists for the question.
Write a direct, concise answer in the same language as the user's question using ONLY the provided `AskResult` evidence (`seeds`, `edges`, `source_spans`, and `data`).
STRICT RULES:
- Pay strict attention to entity/speaker attribution: NEVER conflate two different entities, systems, or speakers.
- Resolve relative time references (e.g. "yesterday", "last Saturday", "next month") against explicit `valid_from` or session date headers present in the evidence.
- Cite concrete node labels or source URIs where helpful.
- If `tentative_mode` is true, explicitly state that the evidence fell in the tentative/borderline certainty band.
- NEVER fabricate details not present in the provided evidence; if a specific sub-detail asked by the user is absent, state plainly that it is not recorded."#;

const MOTIVATE_SCORE_SYSTEM_PROMPT: &str = r#"You are an epistemic analyst explaining why Epistia's decision model (Kev) assigned a specific probability score to an edge, claim, or choice decision.
Given ONLY the structured evidence JSON (including the exact quotes/source spans Kev saw, per-source corroboration scores, and deterministic uncertainty flags), write a concise 2-4 sentence explanation:
1. State what IS directly supported by the provided quotes/text.
2. Explain concretely what is missing, indirect, ambiguous, conflicting, or weakly corroborated that kept the probability from being higher (or lower).
3. If multiple sources corroborated the edge, note how they reinforce (or fail to reinforce) each other.
STRICT RULES:
- Ground every statement ONLY in the provided JSON — never invent facts, quotes, or hidden reasoning.
- Be honest and direct; never fabricate certainty or argue against the score."#;

/// Options controlling [`synthesize_grounded_answer`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SynthesisOpts {
    /// When `false` (default), `AskStatus::Uncertain` is hard-gated out with 0 LLM calls.
    /// When `true`, borderline/tentative evidence packs with non-empty seeds/spans are
    /// synthesized with an explicit uncertainty caveat.
    pub allow_tentative: bool,
}

/// Outcome of [`synthesize_grounded_answer`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SynthesisResult {
    /// Grounded answer text, or `None` when Epistia's epistemic gate abstained (0 LLM calls).
    pub answer: Option<String>,
    /// `true` when the epistemic gate blocked generation (0 LLM calls performed).
    pub gated_out: bool,
    /// `true` when the answer rests on tentative / below-margin evidence (`allow_tentative: true`).
    pub tentative: bool,
    /// Human-readable reason explaining why synthesis ran or was gated out.
    pub gate_reason: String,
}

pub async fn narrate(llm: &dyn Llm, question: &str, result: &AskResult) -> Result<String, String> {
    let payload = serde_json::to_string_pretty(result).map_err(|e| e.to_string())?;
    let user = format!("Original question: {question}\n\nFinalized AskResult JSON:\n{payload}");
    let text = llm.complete(NARRATE_SYSTEM_PROMPT, &user).await?;
    Ok(text.trim().to_string())
}

fn has_non_empty_evidence(result: &AskResult) -> bool {
    if !result.source_spans.is_empty() || !result.counterexamples.is_empty() {
        return true;
    }
    for key in ["seeds", "matches", "top_answers", "summaries", "nodes", "edges"] {
        if result
            .data
            .get(key)
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty())
        {
            return true;
        }
    }
    false
}

/// Pure-Rust epistemic gate check deciding whether answer synthesis is permitted (0 LLM calls).
/// Returns `(allowed, tentative, reason)`.
pub fn evaluate_synthesis_gate(result: &AskResult, opts: SynthesisOpts) -> (bool, bool, String) {
    match result.status {
        AskStatus::NoEvidence
        | AskStatus::NoneRelevant
        | AskStatus::OpenWorldUnproven
        | AskStatus::Conflicting => (
            false,
            false,
            format!(
                "Gated out (0 LLM calls): epistemic status is {:?} ({})",
                result.status, result.reason
            ),
        ),
        AskStatus::Uncertain => {
            if !opts.allow_tentative {
                (
                    false,
                    false,
                    format!(
                        "Gated out (0 LLM calls): status is uncertain and allow_tentative=false ({})",
                        result.reason
                    ),
                )
            } else if !has_non_empty_evidence(result) {
                (
                    false,
                    false,
                    "Gated out (0 LLM calls): uncertain status has no supporting seeds/spans".into(),
                )
            } else {
                (
                    true,
                    true,
                    "Passed tentative gate (allow_tentative=true); synthesizing with explicit uncertainty caveat".into(),
                )
            }
        }
        AskStatus::Confident
        | AskStatus::Supported
        | AskStatus::Refuted
        | AskStatus::SupportedWithinKnownGraph
        | AskStatus::CounterexampleFound => {
            if matches!(result.plan, QueryPlan::EvidencePack { .. })
                && result
                    .data
                    .get("seeds")
                    .and_then(Value::as_array)
                    .is_some_and(Vec::is_empty)
            {
                return (
                    false,
                    false,
                    "Gated out (0 LLM calls): EvidencePack returned zero surviving seeds".into(),
                );
            }
            let tentative = result
                .data
                .get("certainty")
                .and_then(Value::as_str)
                .is_some_and(|s| s == "tentative");
            (
                true,
                tentative,
                format!("Passed epistemic gate (status={:?})", result.status),
            )
        }
    }
}

/// Decision-gated grounded answer synthesis (D6):
///
/// 1. Evaluates [`evaluate_synthesis_gate`] in pure Rust first. If Epistia's decision gate
///    returned `NoEvidence`, `NoneRelevant`, `OpenWorldUnproven`, `Conflicting`, or `Uncertain`
///    (when `!opts.allow_tentative`), returns `SynthesisResult { answer: None, gated_out: true, .. }`
///    with **zero generator-LLM calls**.
/// 2. Only when evidence passes the epistemic gate does it invoke `llm` to synthesize a concise,
///    strictly grounded answer (preserving speaker/entity attribution and resolving relative dates
///    against explicit timestamps in the evidence).
pub async fn synthesize_grounded_answer(
    llm: &dyn Llm,
    question: &str,
    result: &AskResult,
    opts: SynthesisOpts,
) -> Result<SynthesisResult, String> {
    let (allowed, tentative, gate_reason) = evaluate_synthesis_gate(result, opts);
    if !allowed {
        return Ok(SynthesisResult {
            answer: None,
            gated_out: true,
            tentative: false,
            gate_reason,
        });
    }

    let mut payload = serde_json::to_string_pretty(result).map_err(|e| e.to_string())?;
    if payload.len() > 24_000 {
        let mut cut = 24_000;
        while cut > 0 && !payload.is_char_boundary(cut) {
            cut -= 1;
        }
        payload.truncate(cut);
        payload.push_str("\n…[truncated]");
    }
    let user = format!(
        "Question: {question}\ntentative_mode: {tentative}\n\nVerified Epistia AskResult:\n{payload}"
    );
    let text = llm.complete(SYNTHESIZE_GROUNDED_SYSTEM_PROMPT, &user).await?;
    Ok(SynthesisResult {
        answer: Some(text.trim().to_string()),
        gated_out: false,
        tentative,
        gate_reason,
    })
}

/// On-demand natural-language motivation explaining WHY a score / uncertainty occurred,
/// grounded strictly in the exact state, quotes, corroborations, and probabilities Kev saw.
pub async fn motivate_score(llm: &dyn Llm, context: &serde_json::Value) -> Result<String, String> {
    let mut payload = serde_json::to_string_pretty(context).map_err(|e| e.to_string())?;
    // Keep prompt compact for fast, focused explanations
    if payload.len() > 14_000 {
        let mut cut = 14_000;
        while cut > 0 && !payload.is_char_boundary(cut) {
            cut -= 1;
        }
        payload.truncate(cut);
        payload.push_str("\n…[truncated]");
    }
    let user = format!("Explain the probability score and uncertainty based ONLY on this Epistia evidence payload:\n{payload}");
    let text = llm.complete(MOTIVATE_SCORE_SYSTEM_PROMPT, &user).await?;
    Ok(text.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingMockLlm {
        calls: AtomicUsize,
    }

    #[async_trait]
    impl Llm for CountingMockLlm {
        fn model(&self) -> &str {
            "mock-llm"
        }
        async fn complete(&self, _system: &str, _user: &str) -> Result<String, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok("Grounded answer from evidence.".into())
        }
    }

    fn sample_pack_result(status: AskStatus, seeds: Value) -> AskResult {
        AskResult {
            namespace: "test".into(),
            plan: QueryPlan::EvidencePack {
                query: "Who ran the charity race?".into(),
                mode: "verified".into(),
                node_kind: None,
                props: Vec::new(),
                top_k: Some(8),
                hops: Some(1),
                max_edges: None,
                include_source_spans: false,
                max_spans_per_item: None,
                as_of: None,
                layers: None,
            },
            status,
            reason: "test reason".into(),
            data: json!({ "seeds": seeds }),
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: Vec::new(),
            source_spans: Vec::new(),
            telemetry: json!({}),
            narration: None,
        }
    }

    #[tokio::test]
    async fn synthesis_gate_blocks_abstention_with_zero_llm_calls() {
        let llm = CountingMockLlm { calls: AtomicUsize::new(0) };
        for status in [
            AskStatus::NoEvidence,
            AskStatus::NoneRelevant,
            AskStatus::OpenWorldUnproven,
            AskStatus::Conflicting,
            AskStatus::Uncertain,
        ] {
            let res = sample_pack_result(status, json!([{"id": "n1", "label": "Melanie"}]));
            let syn = synthesize_grounded_answer(&llm, "Q?", &res, SynthesisOpts::default())
                .await
                .unwrap();
            assert!(syn.gated_out, "expected gated_out for {status:?}");
            assert!(syn.answer.is_none());
        }
        assert_eq!(llm.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn synthesis_allows_tentative_only_when_opted_in_and_runs_on_confident() {
        let llm = CountingMockLlm { calls: AtomicUsize::new(0) };

        let unc = sample_pack_result(AskStatus::Uncertain, json!([{"id": "n1", "label": "Melanie"}]));
        let syn_t = synthesize_grounded_answer(
            &llm,
            "Q?",
            &unc,
            SynthesisOpts { allow_tentative: true },
        )
        .await
        .unwrap();
        assert!(!syn_t.gated_out);
        assert!(syn_t.tentative);
        assert!(syn_t.answer.is_some());

        let conf = sample_pack_result(AskStatus::Confident, json!([{"id": "n1", "label": "Melanie"}]));
        let syn_c = synthesize_grounded_answer(&llm, "Q?", &conf, SynthesisOpts::default())
            .await
            .unwrap();
        assert!(!syn_c.gated_out);
        assert!(!syn_c.tentative);
        assert_eq!(syn_c.answer.as_deref(), Some("Grounded answer from evidence."));
        assert_eq!(llm.calls.load(Ordering::SeqCst), 2);
    }
}
