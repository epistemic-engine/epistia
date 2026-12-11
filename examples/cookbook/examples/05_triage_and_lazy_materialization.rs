//! Example 05 — Optional 3-Tier Epistemic Triage & Surgical Per-Node Materialization
//!
//! Run from the repository root:
//! ```bash
//! cargo run --example 05_triage_and_lazy_materialization
//! ```
//!
//! What this demonstrates (100% offline with mock Judge + LLM; eager mode remains the default):
//! 1. **Zero-LLM base intake:** load 3 source sections into `layer = "base"` in milliseconds.
//! 2. **3-tier epistemic triage (`triage_nodes_with_progress`, `TriageMode::Lazy`):**
//!    - `Bool(true) + Accepted`   -> `eager` (materialize now)
//!    - `Gate::BelowMargin`       -> `deferred` (searchable in `base`, 0 LLM cost until needed)
//!    - `Bool(false) + Accepted`  -> `out_of_scope` (parked cleanly in `node.props`)
//! 3. **Surgical per-node materialization (`materialize_nodes_with_progress`):**
//!    - Materialize `[Section 1]` into `knowledge` with automatic `derived_from` provenance.
//!    - Discover `deferred` `[Section 2]` later via lazy-aware `EvidencePack`
//!      (`surface_unmaterialized: true`).
//!    - Deepen ONLY `[Section 2]` on demand — leaving `[Section 1]`'s extracted knowledge
//!      100% untouched (never superseded!) and skipping unchanged re-runs at 0 LLM cost.
//! 4. **0-LLM manual override (`promote_nodes`):** protected across future automatic triage runs.

use std::collections::BTreeMap;

use async_trait::async_trait;
use epistia::judge::Usage;
use epistia::{
    Answer, AnswerValue, EdgeStatus, Epistia, Gate, Judge, JudgeCaps, Judgement, Node, QType,
    Questions, ReasonOpts,
};
use epistia_ask::{execute_plan_with_opts, ExecuteOpts, QueryPlan};
use epistia_ingest::{
    materialize_nodes_with_progress, promote_nodes, triage_nodes_with_progress, Llm,
    MaterializeOpts, TriageMode, TriageOpts, TriageTier,
};
use serde_json::{json, Value};

struct DemoTriageJudge;

#[async_trait]
impl Judge for DemoTriageJudge {
    fn model(&self) -> &str {
        "demo-triage-judge"
    }

    async fn caps(&self) -> epistia::Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 32,
            min_choice: 2,
            max_score: 10,
            min_score: 1,
            max_state_bytes: 32_000,
            max_batch: 16,
            max_questions: 16,
        })
    }

    async fn ask(
        &self,
        state: &Value,
        questions: &Questions,
        _opts: &ReasonOpts,
    ) -> epistia::Result<Judgement> {
        let candidates = state.get("candidates").and_then(Value::as_array);
        let q_json = questions.to_json();
        let mut answers = BTreeMap::new();
        if let Some(map) = q_json.as_object() {
            for (qid, qdef) in map {
                let label = candidates
                    .and_then(|arr| {
                        arr.iter()
                            .find(|c| c.get("key").and_then(Value::as_str) == Some(qid.as_str()))
                            .and_then(|c| c.get("label").and_then(Value::as_str))
                    })
                    .unwrap_or(qdef["instructions"].as_str().unwrap_or(""));

                let ans = if label.contains("Rate Limits") {
                    // Clearly in scope -> Eager
                    Answer {
                        qtype: QType::Noul,
                        value: AnswerValue::Bool(true),
                        probability: 0.94,
                        margin: 0.44,
                        gate: Gate::Accepted,
                        confidence: 0.94,
                        probabilities: BTreeMap::from([("true".into(), 0.94), ("false".into(), 0.06)]),
                        legend: None,
                    }
                } else if label.contains("Webhook Retries") {
                    // Borderline -> BelowMargin -> Deferred (lazy!)
                    Answer {
                        qtype: QType::Noul,
                        value: AnswerValue::Bool(true),
                        probability: 0.56,
                        margin: 0.06,
                        gate: Gate::BelowMargin,
                        confidence: 0.56,
                        probabilities: BTreeMap::from([("true".into(), 0.56), ("false".into(), 0.44)]),
                        legend: None,
                    }
                } else if label.contains("Office Catering") {
                    // Clearly out of scope -> OutOfScope
                    Answer {
                        qtype: QType::Noul,
                        value: AnswerValue::Bool(false),
                        probability: 0.95,
                        margin: 0.45,
                        gate: Gate::Accepted,
                        confidence: 0.95,
                        probabilities: BTreeMap::from([("true".into(), 0.05), ("false".into(), 0.95)]),
                        legend: None,
                    }
                } else {
                    // Entailment confirmation during materialization
                    Answer {
                        qtype: QType::Noul,
                        value: AnswerValue::Bool(true),
                        probability: 0.93,
                        margin: 0.43,
                        gate: Gate::Accepted,
                        confidence: 0.93,
                        probabilities: BTreeMap::from([("true".into(), 0.93), ("false".into(), 0.07)]),
                        legend: None,
                    }
                };
                answers.insert(qid.clone(), ans);
            }
        }
        Ok(Judgement {
            model: self.model().into(),
            answers,
            usage: Usage { input_tokens: 90, output_tokens: 0 },
            state_sha256: epistia::judge::state_sha256(state),
            raw_request: "{}".into(),
            raw_response: "{}".into(),
            decision_id: None,
            duration_ms: 2,
            retried: false,
        })
    }
}

struct DemoExtractorLlm;

#[async_trait]
impl Llm for DemoExtractorLlm {
    fn model(&self) -> &str {
        "demo-extractor-llm"
    }

    async fn complete(&self, _system: &str, user: &str) -> Result<String, String> {
        if user.contains("Section 2: Webhook Retries\n") || user.contains("# Section 2: Webhook Retries") {
            Ok(json!({
                "nodes": [
                    { "kind": "topic", "label": "Webhook Dispatcher", "body": "Delivers outbound webhook events." },
                    { "kind": "claim", "label": "Exponential backoff (5 retries)", "body": "Retries failed webhooks up to 5 times." }
                ],
                "edges": [{
                    "src": "Webhook Dispatcher",
                    "rel_label": "uses_retry_policy",
                    "rel_body": "Component applies a retry schedule.",
                    "dst": "Exponential backoff (5 retries)",
                    "quote": "Webhook Dispatcher retries failed deliveries up to 5 times with exponential backoff."
                }]
            })
            .to_string())
        } else {
            Ok(json!({
                "nodes": [
                    { "kind": "topic", "label": "Public API", "body": "REST API endpoint." },
                    { "kind": "claim", "label": "1000 req/min limit", "body": "Public API enforces 1000 requests per minute per key." }
                ],
                "edges": [{
                    "src": "Public API",
                    "rel_label": "enforces_limit",
                    "rel_body": "Service enforces a rate limit policy.",
                    "dst": "1000 req/min limit",
                    "quote": "Public API enforces 1000 requests per minute per API key."
                }]
            })
            .to_string())
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("handbook")
        .judge(DemoTriageJudge)
        .build()
        .await?;

    // 1. Land all 3 sections losslessly in `base` (0 LLM calls)
    let sec_limits = c
        .add_node(Node::new(
            "section",
            "Section 1: API Rate Limits",
            "Public API enforces 1000 requests per minute per API key.",
        ))
        .await?;
    let sec_webhooks = c
        .add_node(Node::new(
            "section",
            "Section 2: Webhook Retries",
            "Webhook Dispatcher retries failed deliveries up to 5 times with exponential backoff.",
        ))
        .await?;
    let sec_catering = c
        .add_node(Node::new(
            "section",
            "Section 3: Office Catering",
            "Lunch is served in the canteen between 12:00 and 13:30.",
        ))
        .await?;

    // 2. Run 3-tier epistemic triage against current engineering scope
    let triage_opts = TriageOpts {
        scope_context: "API gateway reliability, rate limiting, and client error handling.".into(),
        mode: TriageMode::Lazy,
        ..Default::default()
    };
    let tri = triage_nodes_with_progress(
        &c,
        &[sec_limits.clone(), sec_webhooks.clone(), sec_catering.clone()],
        &triage_opts,
        |_| {},
    )
    .await?;
    println!(
        "[1] 3-tier triage -> eager={}, deferred={}, out_of_scope={}",
        tri.eager_ids.len(),
        tri.deferred_ids.len(),
        tri.out_of_scope_ids.len()
    );
    assert_eq!(tri.eager_ids, vec![sec_limits.clone()]);
    assert_eq!(tri.deferred_ids, vec![sec_webhooks.clone()]);
    assert_eq!(tri.out_of_scope_ids, vec![sec_catering.clone()]);

    // 3. Materialize ONLY the eager node into `knowledge`
    let llm = DemoExtractorLlm;
    let mat_opts = MaterializeOpts {
        target_layer: "knowledge".into(),
        entail: true,
        ..Default::default()
    };
    let rep1 = materialize_nodes_with_progress(&c, &llm, &tri.eager_ids, &mat_opts, |_| {}).await?;
    println!(
        "[2] Materialized eager section: nodes_materialized={}, extracted_nodes={}, edges_confirmed={}",
        rep1.nodes_materialized, rep1.extracted_nodes_created, rep1.edges_confirmed
    );

    // 4. Later, a user asks about webhooks -> EvidencePack surfaces the deferred base section!
    let pack = execute_plan_with_opts(
        &c,
        &QueryPlan::EvidencePack {
            query: "Webhook Dispatcher retry backoff".into(),
            mode: "fast".into(),
            node_kind: None,
            props: vec![],
            top_k: Some(5),
            hops: Some(1),
            max_edges: Some(20),
            include_source_spans: false,
            max_spans_per_item: None,
            as_of: None,
            layers: Some(vec!["base".into(), "knowledge".into()]),
        },
        &ExecuteOpts {
            surface_unmaterialized: true,
            ..Default::default()
        },
    )
    .await?;
    let deferred = pack.data["unmaterialized_candidates"]
        .as_array()
        .expect("unmaterialized_candidates");
    assert_eq!(deferred.len(), 1);
    let candidate_id = deferred[0]["node_id"].as_str().unwrap().to_string();
    println!(
        "[3] Lazy-aware EvidencePack surfaced deferred source: {} (tier={})",
        deferred[0]["label"].as_str().unwrap_or(""),
        deferred[0]["triage_tier"].as_str().unwrap_or("")
    );

    // 5. Surgically materialize ONLY that deferred section on demand — Section 1 stays intact!
    let rep2 =
        materialize_nodes_with_progress(&c, &llm, std::slice::from_ref(&candidate_id), &mat_opts, |_| {})
            .await?;
    assert_eq!(rep2.nodes_materialized, 1);

    let confirmed = c
        .store()
        .resolved_edges("handbook", &[EdgeStatus::Confirmed], None)
        .await?;
    assert!(confirmed.iter().any(|e| e.rel_label == "enforces_limit"));
    assert!(confirmed.iter().any(|e| e.rel_label == "uses_retry_policy"));
    println!(
        "[4] Surgical on-demand materialization succeeded: both Section 1 and Section 2 edges live side-by-side ({} total confirmed edges).",
        confirmed.len()
    );

    // 6. Repeat materialization on unchanged node -> 0 LLM calls (SHA-256 skip!)
    let rep_skip =
        materialize_nodes_with_progress(&c, &llm, &[candidate_id], &mat_opts, |_| {}).await?;
    assert_eq!(rep_skip.nodes_skipped_unchanged, 1);
    assert_eq!(rep_skip.nodes_materialized, 0);
    println!("[5] SHA-256 skip verified: repeat run skipped unchanged node at 0 LLM cost.");

    // 7. Manual promotion helper (0 LLM, 0 embedder)
    let promoted = promote_nodes(&c, &[sec_catering], TriageTier::Deferred, "manual", Some("Keep for HR FAQ")).await?;
    assert_eq!(promoted, 1);
    println!("[6] Manual 0-LLM promote_nodes updated {promoted} node.");

    println!("OK — Example 05 completed.");
    Ok(())
}
