//! Pure Rust `QueryPlan` executor and deterministic epistemic aggregator.
//!
//! ZERO generative LLM calls happen here. Every epistemic verdict (`supported`,
//! `refuted`, `open_world_unproven`, `supported_within_known_graph`,
//! `counterexample_found`, `uncertain`, `conflicting`, `confident`,
//! `none_relevant`, `no_evidence`) is computed deterministically from pure
//! `epistia` core SQL checks and calibrated Kev probabilities.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use epistia::{
    AnswerValue, Epistia, ExpandOpts, Gate, JudgeCallStats, Node, PprOpts, Questions, ReasonOpts,
    RecallOpts,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::extensions::{
    exec_batch_atomic_claims, exec_check_invariants, exec_cross_layer_contradictions,
    exec_evidence_pack, exec_traverse, matches_prop_conditions,
};
use crate::plan::{validate_plan, PropCondition, QueryPlan, SymbolicKind};
use crate::spans::{resolve_source_spans_for_result, SourceCitation};

const CLAIM_SPAN_MARGIN_CHARS: usize = 250;
const MAX_CLAIM_SPAN_CHARS: usize = 1600;
const DEFAULT_SUBJECT_LIMIT: usize = 50;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AskStatus {
    /// Atomic claim or explicitly ruled-out negation is supported by graph evidence.
    Supported,
    /// Atomic claim is refuted, or a negated claim has a supported positive counterexample.
    Refuted,
    /// Absence of evidence in an open-world graph — never collapsed into `supported`.
    OpenWorldUnproven,
    /// Universal/uniqueness claim holds across all known matching nodes in the namespace (open-world caveat).
    SupportedWithinKnownGraph,
    /// At least one concrete counterexample refuted a universal/uniqueness/existential-negation claim.
    CounterexampleFound,
    /// Choice question or symbolic lookup produced a confident answer.
    Confident,
    /// Choice question selected `none` above margin, or symbolic lookup found zero matches.
    NoneRelevant,
    /// Evidence fell below the decision margin.
    Uncertain,
    /// Open contradiction prevents a clean verdict.
    Conflicting,
    /// No relevant nodes were found in the namespace.
    NoEvidence,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubjectVerdict {
    pub node_id: String,
    pub label: String,
    pub claim: String,
    pub status: String,
    pub p_true: f32,
    pub margin: f32,
    pub gate: String,
    pub decision_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AskResult {
    pub namespace: String,
    pub plan: QueryPlan,
    pub status: AskStatus,
    /// Deterministic, machine-generated explanation of WHY this status holds (0 LLM).
    pub reason: String,
    /// Structured evidence payload (winner, top_answers, symbolic groups, counts, or claim metrics).
    pub data: Value,
    /// Concrete counterexamples when `status == CounterexampleFound` (or negated `Refuted`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub counterexamples: Vec<Value>,
    /// Per-subject outcomes for universal/counterexample batch checks.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub subject_checks: Vec<SubjectVerdict>,
    /// Logged Kev decision IDs for replay / `epistia_explain_uncertainty` (D8).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub decision_ids: Vec<String>,
    /// Verbatim source citations hydrated from `edge_evidence` and `mention` + `source`
    /// when `include_source_spans` is enabled (0 LLM, 0 Judge).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_spans: Vec<SourceCitation>,
    /// Per-call judge timing and byte/token telemetry.
    pub telemetry: Value,
    /// Optional natural-language narration populated ONLY when caller requests D6 `narrate`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub narration: Option<String>,
}

/// Execution options for [`execute_plan_with_opts`].
#[derive(Debug, Clone, Default)]
pub struct ExecuteOpts {
    /// Override decision margin (default: `epistia.default_margin()`).
    pub margin: Option<f32>,
    /// Optional transaction/system timestamp (`known_at`, Schema v10) reconstructing what the system knew at `known_at`.
    pub known_at: Option<String>,
    /// Attach verbatim `source_spans` hydrated from `edge_evidence` and `mention` + `source`.
    pub include_source_spans: bool,
    /// Maximum source citations attached per referenced node/edge (default `3`, max `20`).
    pub max_spans_per_item: Option<usize>,
    /// Include compact node `props` / materialization metadata on returned items (default `false`).
    pub include_node_props: bool,
    /// Surface strong recalled `base`-layer hits that are still `deferred`/`pending` as
    /// `data.unmaterialized_candidates` in `EvidencePack` results (default `false`).
    pub surface_unmaterialized: bool,
}

/// Execute a validated `QueryPlan` deterministically against `epistia` core.
pub async fn execute_plan(
    c: &Epistia,
    plan: &QueryPlan,
    margin_override: Option<f32>,
) -> Result<AskResult, String> {
    execute_plan_with_opts(
        c,
        plan,
        &ExecuteOpts {
            margin: margin_override,
            ..Default::default()
        },
    )
    .await
}

/// Execute a validated `QueryPlan` with explicit [`ExecuteOpts`] (including optional
/// verbatim `source_spans` hydration).
pub async fn execute_plan_with_opts(
    c: &Epistia,
    plan: &QueryPlan,
    opts: &ExecuteOpts,
) -> Result<AskResult, String> {
    validate_plan(plan)?;
    let margin = opts
        .margin
        .unwrap_or_else(|| c.default_margin())
        .clamp(0.0, 0.5);
    let t0 = Instant::now();

    let as_of: Option<String> = plan.as_of().map(str::to_string);
    let layers: Option<Vec<String>> = plan.layers();
    let mut res = match plan {
        QueryPlan::AtomicClaim { claim, .. } => {
            exec_atomic_claim(c, plan, claim, margin, as_of.as_deref(), layers.as_deref(), t0).await
        }
        QueryPlan::NegatedClaim { positive_claim, .. } => {
            exec_negated_claim(
                c,
                plan,
                positive_claim,
                margin,
                as_of.as_deref(),
                layers.as_deref(),
                t0,
            )
            .await
        }
        QueryPlan::UniversalCheck {
            node_kind,
            subject_query,
            predicate_template,
            props,
            ..
        } => {
            exec_universal_check(
                c,
                plan,
                node_kind.as_deref(),
                subject_query.as_deref(),
                predicate_template,
                props,
                margin,
                as_of.as_deref(),
                layers.as_deref(),
                t0,
            )
            .await
        }
        QueryPlan::CounterexampleSearch {
            search_query,
            predicate_template,
            ..
        } => {
            exec_counterexample_search(
                c,
                plan,
                search_query,
                predicate_template,
                margin,
                as_of.as_deref(),
                layers.as_deref(),
                t0,
            )
            .await
        }
        QueryPlan::SymbolicCheck { check, .. } => {
            exec_symbolic(
                c,
                plan,
                check,
                as_of.as_deref(),
                opts.known_at.as_deref(),
                layers.as_deref(),
                t0,
            )
            .await
        }
        QueryPlan::ChoiceQuestion {
            query,
            node_kind,
            funnel,
            hops,
            ..
        } => {
            exec_choice(
                c,
                plan,
                query,
                node_kind.as_deref(),
                *funnel,
                *hops,
                margin,
                as_of.as_deref(),
                opts.known_at.as_deref(),
                layers.as_deref(),
                t0,
            )
            .await
        }
        QueryPlan::ListMatching {
            search_query,
            predicate_template,
            node_kind,
            props,
            max_candidates,
            max_hops,
            ..
        } => {
            exec_list_matching(
                c,
                plan,
                search_query,
                predicate_template,
                node_kind.as_deref(),
                props,
                *max_candidates,
                *max_hops,
                margin,
                as_of.as_deref(),
                layers.as_deref(),
                t0,
            )
            .await
        }
        QueryPlan::GlobalSummary {
            query,
            summary_layer,
            limit,
            ..
        } => {
            exec_global_summary(
                c,
                plan,
                query,
                summary_layer.as_deref(),
                *limit,
                margin,
                t0,
            )
            .await
        }
        QueryPlan::EvidencePack {
            query,
            mode,
            node_kind,
            props,
            top_k,
            hops,
            max_edges,
            ..
        } => {
            exec_evidence_pack(
                c,
                plan,
                query,
                mode,
                node_kind.as_deref(),
                props,
                *top_k,
                *hops,
                *max_edges,
                margin,
                as_of.as_deref(),
                opts.known_at.as_deref(),
                layers.as_deref(),
                opts.include_node_props,
                opts.surface_unmaterialized,
                t0,
            )
            .await
        }
        QueryPlan::CrossLayerContradictions {
            source_layers,
            reference_layers,
            rel_labels,
            focus_query,
            min_similarity,
            max_pairs,
            include_proposed_source,
            record,
            ..
        } => {
            exec_cross_layer_contradictions(
                c,
                plan,
                source_layers,
                reference_layers,
                rel_labels,
                focus_query.as_deref(),
                *min_similarity,
                *max_pairs,
                *include_proposed_source,
                *record,
                margin,
                as_of.as_deref(),
                t0,
            )
            .await
        }
        QueryPlan::BatchAtomicClaims {
            claims,
            concurrency,
            ..
        } => {
            exec_batch_atomic_claims(
                c,
                plan,
                claims,
                *concurrency,
                margin,
                as_of.as_deref(),
                layers.as_deref(),
                t0,
            )
            .await
        }
    }?;

    let want_spans = opts.include_source_spans
        || matches!(
            plan,
            QueryPlan::EvidencePack {
                include_source_spans: true,
                ..
            }
        );
    if want_spans && res.source_spans.is_empty() {
        let per_item = opts.max_spans_per_item.or(match plan {
            QueryPlan::EvidencePack {
                max_spans_per_item, ..
            } => *max_spans_per_item,
            _ => None,
        });
        res.source_spans = resolve_source_spans_for_result(c, &res, per_item).await;
    }

    Ok(res)
}

struct ParsedSummary<'a> {
    node: &'a Node,
    id: String,
    meta: epistia::SummaryNodeMeta,
    recall_rrf: Option<f32>,
    from_macro_drilldown: bool,
}

struct ScoredSummary<'a> {
    item: ParsedSummary<'a>,
    p_relevant: f32,
    effective_p: f32,
}

fn summary_noul_p_true(ans: &epistia::Answer) -> f32 {
    match ans.value {
        AnswerValue::Bool(true) => ans.probability.clamp(0.0, 1.0),
        AnswerValue::Bool(false) => (1.0 - ans.probability).clamp(0.0, 1.0),
        _ => 0.5,
    }
}

/// Evaluate a slice of candidate summaries against `query` in compact C1-batched Kev calls
/// (<= 8 questions per batch), returning `(p_relevant_by_id, decision_ids, judge_calls, judge_ms)`.
async fn score_summaries_with_kev(
    c: &Epistia,
    query: &str,
    candidates: &[&ParsedSummary<'_>],
    margin: f32,
) -> Result<(HashMap<String, f32>, Vec<String>, usize, u64), String> {
    let mut scores: HashMap<String, f32> = HashMap::new();
    let mut decision_ids: Vec<String> = Vec::new();
    let mut judge_calls = 0usize;
    let mut judge_ms = 0u64;

    if candidates.is_empty() || c.judge_provider().is_none() {
        return Ok((scores, decision_ids, judge_calls, judge_ms));
    }

    const BATCH_SIZE: usize = 8;
    for chunk in candidates.chunks(BATCH_SIZE) {
        let summaries_json: Vec<Value> = chunk
            .iter()
            .enumerate()
            .map(|(i, ps)| {
                let mut snippet = ps.meta.clean_summary.clone();
                if snippet.chars().count() > 650 {
                    snippet = snippet.chars().take(650).collect::<String>() + "…";
                }
                json!({
                    "key": format!("s{i}"),
                    "level": ps.meta.level,
                    "title": ps.node.label,
                    "members": ps.meta.member_count,
                    "hubs": ps.meta.hubs,
                    "summary": snippet,
                })
            })
            .collect();

        let state = json!({
            "question": query,
            "community_summaries": summaries_json,
        });

        let mut qs = Questions::new();
        for (i, ps) in chunk.iter().enumerate() {
            qs = qs.noul_with(
                format!("s{i}"),
                format!(
                    "Does community summary s{i} (\"{}\") contain substantive information that helps answer the user's question \"{query}\"?",
                    ps.node.label
                ),
                "This summary directly addresses or contributes meaningful evidence/themes toward answering the user's question.",
                "This summary is off-topic or contains no substantive information relevant to the user's question.",
            );
        }

        let opts = ReasonOpts {
            margin,
            ..ReasonOpts::default()
        };
        let j = c
            .judge_with(state, qs, opts)
            .await
            .map_err(|e| e.to_string())?;
        judge_calls += 1;
        judge_ms += j.duration_ms;
        if let Some(did) = j.decision_id {
            decision_ids.push(did);
        }
        for (i, ps) in chunk.iter().enumerate() {
            if let Some(ans) = j.answers.get(&format!("s{i}")) {
                scores.insert(ps.id.clone(), summary_noul_p_true(ans));
            }
        }
    }

    Ok((scores, decision_ids, judge_calls, judge_ms))
}

/// Corpus-wide sensemaking over the community summaries overlay layer (default `"summaries"`):
/// - Supports 2-level hierarchy (Level-1 macro themes -> Level-0 sub-communities) with
///   top-down Kev drilldown when Level-1 themes exist.
/// - Ranks candidates by query match + community importance (`member_count`, `internal_edges`)
///   rather than alphabetically.
/// - Runs a C1-batched Kev Relevance & Abstention Gate when a judge is configured so off-topic
///   queries return `NoneRelevant` and weak matches return `Uncertain` instead of fake `Confident`.
async fn exec_global_summary(
    c: &Epistia,
    plan: &QueryPlan,
    query: &str,
    summary_layer: Option<&str>,
    limit: Option<usize>,
    margin: f32,
    t0: Instant,
) -> Result<AskResult, String> {
    let ns = c.namespace();
    let layer = summary_layer
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("summaries");
    let norm_layer = epistia::normalize_layer_name(layer).map_err(|e| e.to_string())?;
    let lim = limit.unwrap_or(12).clamp(1, 50);

    let all_summaries = c
        .store()
        .list_nodes_in_layer(ns, &norm_layer, Some("summary"), 500)
        .await
        .map_err(|e| e.to_string())?;

    if all_summaries.is_empty() {
        return Ok(AskResult {
            namespace: ns.to_string(),
            plan: plan.clone(),
            status: AskStatus::NoEvidence,
            reason: format!(
                "No community summaries found on overlay layer '{}' in namespace '{}'. Build the summaries layer first (Studio Maintain -> Build Summaries Layer, or `epistia-ingest --build-summaries`).",
                norm_layer, ns
            ),
            data: json!({
                "summary_layer": norm_layer,
                "total_summaries": 0,
                "returned_summaries": 0,
                "kev_verified": false,
                "summaries": [],
            }),
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: Vec::new(),
            source_spans: Vec::new(),
            telemetry: json!({ "total_ms": t0.elapsed().as_millis() as u64, "judge_calls": 0 }),
            narration: None,
        });
    }

    // 1. Hybrid/text recall over the `summaries` overlay layer for query-targeted ranking.
    let recall_lim = (lim * 2).clamp(12, 32);
    let mut recall_opts = if c.embedder().is_some() {
        RecallOpts::hybrid(recall_lim)
    } else {
        RecallOpts::text_only(recall_lim)
    };
    recall_opts.kind = Some("summary".into());
    recall_opts.layers = Some(vec![norm_layer.clone()]);
    let hits = c
        .recall(query, recall_opts)
        .await
        .map_err(|e| e.to_string())?;
    let recall_map: HashMap<String, f32> = hits.into_iter().map(|h| (h.id, h.rrf)).collect();

    // 2. Parse metadata & split into Level-1 macro themes vs Level-0 communities (sorted by importance).
    let mut l1_pool: Vec<ParsedSummary<'_>> = Vec::new();
    let mut l0_pool: Vec<ParsedSummary<'_>> = Vec::new();
    for n in &all_summaries {
        let Some(id) = n.id.clone() else { continue };
        let meta = epistia::parse_summary_meta(&n.body, n.slug.as_deref(), n.confidence);
        let recall_rrf = recall_map.get(&id).copied();
        let ps = ParsedSummary {
            node: n,
            id,
            meta,
            recall_rrf,
            from_macro_drilldown: false,
        };
        if ps.meta.level >= 1 {
            l1_pool.push(ps);
        } else {
            l0_pool.push(ps);
        }
    }

    let importance_cmp = |a: &ParsedSummary<'_>, b: &ParsedSummary<'_>| {
        let ra = a.recall_rrf.unwrap_or(0.0);
        let rb = b.recall_rrf.unwrap_or(0.0);
        rb.total_cmp(&ra)
            .then_with(|| b.meta.member_count.cmp(&a.meta.member_count))
            .then_with(|| b.meta.internal_edges.cmp(&a.meta.internal_edges))
            .then_with(|| a.node.label.cmp(&b.node.label))
    };
    l1_pool.sort_by(importance_cmp);
    l0_pool.sort_by(importance_cmp);

    let total_l1 = l1_pool.len();
    let total_l0 = l0_pool.len();

    // 3. Kev-verified top-down hierarchical scoring (when a judge is configured).
    if c.judge_provider().is_some() {
        let mut all_decision_ids: Vec<String> = Vec::new();
        let mut total_judge_calls = 0usize;
        let mut total_judge_ms = 0u64;
        let mut kev_scores: HashMap<String, f32> = HashMap::new();
        let mut drilldown_child_ids: HashSet<String> = HashSet::new();

        // Phase A: If Level-1 macro themes exist, score them first and drill down into relevant themes' Level-0 children!
        let l1_eval_count = l1_pool.len().min(12);
        if l1_eval_count > 0 {
            let l1_refs: Vec<&ParsedSummary<'_>> = l1_pool.iter().take(l1_eval_count).collect();
            let (s1, d1, calls1, ms1) =
                score_summaries_with_kev(c, query, &l1_refs, margin).await?;
            kev_scores.extend(s1.clone());
            all_decision_ids.extend(d1);
            total_judge_calls += calls1;
            total_judge_ms += ms1;

            let winning_l1: Vec<String> = l1_refs
                .iter()
                .filter(|ps| s1.get(&ps.id).copied().unwrap_or(0.0) >= (0.5 - margin))
                .map(|ps| ps.id.clone())
                .collect();

            if !winning_l1.is_empty() {
                let sg = c
                    .expand(
                        ExpandOpts::from(&winning_l1)
                            .hops(1)
                            .layers(&[&norm_layer]),
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                for e in &sg.edges {
                    if winning_l1.contains(&e.src) {
                        drilldown_child_ids.insert(e.dst.clone());
                    }
                }
            }
        }

        // Phase B: Select focused Level-0 candidate pool (drilldown children + hybrid recall + top largest clusters).
        for ps in &mut l0_pool {
            if drilldown_child_ids.contains(&ps.id) {
                ps.from_macro_drilldown = true;
            }
        }
        l0_pool.sort_by(|a, b| {
            b.from_macro_drilldown
                .cmp(&a.from_macro_drilldown)
                .then_with(|| b.recall_rrf.unwrap_or(0.0).total_cmp(&a.recall_rrf.unwrap_or(0.0)))
                .then_with(|| b.meta.member_count.cmp(&a.meta.member_count))
                .then_with(|| b.meta.internal_edges.cmp(&a.meta.internal_edges))
        });

        let l0_cap = lim.clamp(4, 16);
        let l0_refs: Vec<&ParsedSummary<'_>> = l0_pool.iter().take(l0_cap).collect();
        if !l0_refs.is_empty() {
            let (s0, d0, calls0, ms0) =
                score_summaries_with_kev(c, query, &l0_refs, margin).await?;
            kev_scores.extend(s0);
            all_decision_ids.extend(d0);
            total_judge_calls += calls0;
            total_judge_ms += ms0;
        }

        // Collect all scored candidates (L1 + L0) and apply deterministic epistemic thresholds.
        let accept_floor = (0.5 + margin).clamp(0.5, 0.99);
        let reject_floor = (0.5 - margin).clamp(0.01, 0.5);

        let mut relevant: Vec<ScoredSummary<'_>> = Vec::new();
        let mut borderline: Vec<ScoredSummary<'_>> = Vec::new();
        let mut rejected_count = 0usize;
        let mut max_p_rel = 0.0f32;

        for ps in l1_pool
            .into_iter()
            .take(l1_eval_count)
            .chain(l0_pool.into_iter().take(l0_cap))
        {
            let Some(&p_rel) = kev_scores.get(&ps.id) else {
                continue;
            };
            if p_rel > max_p_rel {
                max_p_rel = p_rel;
            }
            let faith = ps.meta.faithfulness_p.unwrap_or(1.0);
            let eff_p = epistia::combine_answer_and_path_p(p_rel, Some(faith), None);
            let sc = ScoredSummary {
                item: ps,
                p_relevant: p_rel,
                effective_p: eff_p,
            };
            if p_rel >= accept_floor {
                relevant.push(sc);
            } else if p_rel >= reject_floor {
                borderline.push(sc);
            } else {
                rejected_count += 1;
            }
        }

        let score_cmp = |a: &ScoredSummary<'_>, b: &ScoredSummary<'_>| {
            b.effective_p
                .total_cmp(&a.effective_p)
                .then_with(|| b.p_relevant.total_cmp(&a.p_relevant))
                .then_with(|| b.item.meta.level.cmp(&a.item.meta.level))
                .then_with(|| b.item.meta.member_count.cmp(&a.item.meta.member_count))
        };
        relevant.sort_by(score_cmp);
        borderline.sort_by(score_cmp);

        let evaluated_total = relevant.len() + borderline.len() + rejected_count;
        let (status, reason, selected_json): (AskStatus, String, Vec<Value>) =
            if !relevant.is_empty() {
                let best_eff = relevant[0].effective_p;
                let st = if best_eff >= accept_floor {
                    AskStatus::Confident
                } else {
                    AskStatus::Uncertain
                };

                // Partition relevant summaries into Level-1 macro themes vs Level-0 clusters so
                // relevant Level-1 themes get guaranteed top overview slots (up to min(3, lim/3))
                // ahead of the highest-effective_p Level-0 detail clusters.
                let mut rel_l1: Vec<&ScoredSummary<'_>> =
                    relevant.iter().filter(|s| s.item.meta.level >= 1).collect();
                let rel_l0: Vec<&ScoredSummary<'_>> =
                    relevant.iter().filter(|s| s.item.meta.level == 0).collect();
                rel_l1.sort_by(|a, b| {
                    b.p_relevant
                        .total_cmp(&a.p_relevant)
                        .then_with(|| b.effective_p.total_cmp(&a.effective_p))
                        .then_with(|| b.item.meta.member_count.cmp(&a.item.meta.member_count))
                });

                let l1_reserved = if rel_l1.is_empty() {
                    0
                } else {
                    (lim / 3).clamp(1, 3).min(rel_l1.len())
                };
                let mut picked: Vec<&ScoredSummary<'_>> = Vec::with_capacity(lim);
                for sc in rel_l1.iter().take(l1_reserved) {
                    picked.push(*sc);
                }
                for sc in &rel_l0 {
                    if picked.len() >= lim {
                        break;
                    }
                    picked.push(*sc);
                }
                for sc in rel_l1.iter().skip(l1_reserved) {
                    if picked.len() >= lim {
                        break;
                    }
                    picked.push(*sc);
                }

                let mut out_items: Vec<Value> = picked
                    .iter()
                    .map(|sc| summary_to_json(sc, "relevant"))
                    .collect();
                // If fewer than 3 strong hits, surface up to 2 borderline hits explicitly labeled `uncertain`.
                if out_items.len() < 3 && !borderline.is_empty() {
                    for sc in borderline.iter().take(2) {
                        out_items.push(summary_to_json(sc, "uncertain"));
                    }
                }
                let r = format!(
                    "Kev verified {} relevant community summaries (out of {} evaluated; {} off-topic filtered, max p={:.3}) from overlay layer '{}' ({} L1 themes, {} L0 clusters).",
                    out_items.len().min(relevant.len()),
                    evaluated_total,
                    rejected_count,
                    max_p_rel,
                    norm_layer,
                    total_l1,
                    total_l0,
                );
                (st, r, out_items)
            } else if !borderline.is_empty() {
                let out_items: Vec<Value> = borderline
                    .iter()
                    .take(lim)
                    .map(|sc| summary_to_json(sc, "uncertain"))
                    .collect();
                let r = format!(
                    "Uncertain global match: {} borderline community summaries scored within margin (±{:.2}) of 0.50 (max p={:.3}; {} rejected as off-topic).",
                    out_items.len(),
                    margin,
                    max_p_rel,
                    rejected_count,
                );
                (AskStatus::Uncertain, r, out_items)
            } else {
                let r = format!(
                    "None of the {} evaluated community summaries on layer '{}' contain substantive information relevant to this question (max Kev p_relevant={:.3} < {:.2}).",
                    evaluated_total,
                    norm_layer,
                    max_p_rel,
                    reject_floor,
                );
                (AskStatus::NoneRelevant, r, Vec::new())
            };

        return Ok(AskResult {
            namespace: ns.to_string(),
            plan: plan.clone(),
            status,
            reason,
            data: json!({
                "summary_layer": norm_layer,
                "total_summaries": all_summaries.len(),
                "level1_themes": total_l1,
                "level0_clusters": total_l0,
                "evaluated_summaries": evaluated_total,
                "returned_summaries": selected_json.len(),
                "rejected_off_topic": rejected_count,
                "max_p_relevant": max_p_rel,
                "kev_verified": true,
                "summaries": selected_json,
            }),
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: all_decision_ids,
            source_spans: Vec::new(),
            telemetry: json!({
                "total_ms": t0.elapsed().as_millis() as u64,
                "judge_calls": total_judge_calls,
                "judge_ms": total_judge_ms,
            }),
            narration: None,
        });
    }

    // 4. Offline / no-judge fallback: prefer Level-1 themes + query-matched Level-0 + largest clusters.
    let mut combined: Vec<ParsedSummary<'_>> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    // First: any summary matched by query recall (sorted by rrf desc, then member_count desc).
    let mut matched: Vec<ParsedSummary<'_>> = Vec::new();
    let mut unmatched_l1: Vec<ParsedSummary<'_>> = Vec::new();
    let mut unmatched_l0: Vec<ParsedSummary<'_>> = Vec::new();

    for ps in l1_pool {
        if ps.recall_rrf.is_some() {
            matched.push(ps);
        } else {
            unmatched_l1.push(ps);
        }
    }
    for ps in l0_pool {
        if ps.recall_rrf.is_some() {
            matched.push(ps);
        } else {
            unmatched_l0.push(ps);
        }
    }
    matched.sort_by(importance_cmp);
    unmatched_l1.sort_by(|a, b| {
        b.meta
            .member_count
            .cmp(&a.meta.member_count)
            .then_with(|| b.meta.internal_edges.cmp(&a.meta.internal_edges))
    });
    unmatched_l0.sort_by(|a, b| {
        b.meta
            .member_count
            .cmp(&a.meta.member_count)
            .then_with(|| b.meta.internal_edges.cmp(&a.meta.internal_edges))
    });

    for ps in matched
        .into_iter()
        .chain(unmatched_l1)
        .chain(unmatched_l0)
    {
        if combined.len() >= lim {
            break;
        }
        if seen.insert(ps.id.clone()) {
            combined.push(ps);
        }
    }

    let matched_count = combined.iter().filter(|p| p.recall_rrf.is_some()).count();
    let items: Vec<Value> = combined
        .iter()
        .map(|ps| {
            json!({
                "node_id": ps.id,
                "level": ps.meta.level,
                "title": ps.node.label,
                "summary": ps.meta.clean_summary,
                "layer": ps.node.layer,
                "member_count": ps.meta.member_count,
                "internal_edges": ps.meta.internal_edges,
                "hubs": ps.meta.hubs,
                "faithfulness_p": ps.meta.faithfulness_p,
                "rank_score": ps.recall_rrf,
                "matched_query": ps.recall_rrf.is_some(),
            })
        })
        .collect();

    Ok(AskResult {
        namespace: ns.to_string(),
        plan: plan.clone(),
        status: AskStatus::Confident,
        reason: format!(
            "Retrieved {} of {} community summaries from overlay layer '{}' ({} query-matched, rest ordered by community importance; no judge configured).",
            items.len(),
            all_summaries.len(),
            norm_layer,
            matched_count
        ),
        data: json!({
            "summary_layer": norm_layer,
            "total_summaries": all_summaries.len(),
            "level1_themes": total_l1,
            "level0_clusters": total_l0,
            "returned_summaries": items.len(),
            "matched_by_query": matched_count,
            "kev_verified": false,
            "summaries": items,
        }),
        counterexamples: Vec::new(),
        subject_checks: Vec::new(),
        decision_ids: Vec::new(),
        source_spans: Vec::new(),
        telemetry: json!({ "total_ms": t0.elapsed().as_millis() as u64, "judge_calls": 0 }),
        narration: None,
    })
}

fn summary_to_json(sc: &ScoredSummary<'_>, relevance_band: &str) -> Value {
    json!({
        "node_id": sc.item.id,
        "level": sc.item.meta.level,
        "title": sc.item.node.label,
        "summary": sc.item.meta.clean_summary,
        "layer": sc.item.node.layer,
        "member_count": sc.item.meta.member_count,
        "internal_edges": sc.item.meta.internal_edges,
        "hubs": sc.item.meta.hubs,
        "p_relevant": sc.p_relevant,
        "faithfulness_p": sc.item.meta.faithfulness_p,
        "effective_p": sc.effective_p,
        "relevance": relevance_band,
        "rank_score": sc.item.recall_rrf,
        "matched_query": true,
        "from_macro_drilldown": sc.item.from_macro_drilldown,
    })
}

fn layer_allowed(layer: &str, layers: Option<&[String]>) -> bool {
    match layers {
        None | Some([]) => true,
        Some(ls) => ls.iter().any(|l| l.eq_ignore_ascii_case(layer)),
    }
}

async fn filter_exact_by_layers(
    c: &Epistia,
    exact: Vec<(String, String)>,
    layers: Option<&[String]>,
) -> Vec<(String, String)> {
    let Some(ls) = layers.filter(|l| !l.is_empty()) else {
        return exact;
    };
    if exact.is_empty() {
        return exact;
    }
    let ids: Vec<String> = exact.iter().map(|(id, _)| id.clone()).collect();
    let Ok(nodes) = c.store().nodes_by_ids(c.namespace(), &ids).await else {
        return exact;
    };
    let ok_ids: HashSet<String> = nodes
        .into_iter()
        .filter(|n| layer_allowed(&n.layer, Some(ls)))
        .filter_map(|n| n.id)
        .collect();
    exact.into_iter().filter(|(id, _)| ok_ids.contains(id)).collect()
}

fn gate_str(g: Gate) -> &'static str {
    match g {
        Gate::Accepted => "accepted",
        Gate::BelowMargin => "below_margin",
    }
}

fn telemetry_json(calls: &[JudgeCallStats], total_ms: u64) -> Value {
    let total_state_bytes: usize = calls.iter().map(|c| c.state_bytes).sum();
    let total_request_bytes: usize = calls.iter().map(|c| c.request_bytes).sum();
    let total_input_tokens: u64 = calls.iter().map(|c| c.input_tokens).sum();
    let retried = calls.iter().any(|c| c.retried);
    json!({
        "duration_ms": total_ms,
        "judge_calls": calls.len(),
        "state_bytes": total_state_bytes,
        "request_bytes": total_request_bytes,
        "input_tokens": total_input_tokens,
        "retried": retried,
        "calls": calls,
    })
}

async fn build_claim_state(
    c: &Epistia,
    query: &str,
    as_of: Option<&str>,
    layers: Option<&[String]>,
) -> Result<Option<(Value, usize, usize, usize, Vec<String>)>, String> {
    let layers_vec = layers.map(|ls| ls.to_vec());
    let recall_opts = if c.embedder().is_some() {
        RecallOpts::hybrid(10).layers_opt(layers_vec.clone())
    } else {
        RecallOpts::text_only(10).layers_opt(layers_vec.clone())
    };
    let hits = c.recall(query, recall_opts).await.map_err(|e| e.to_string())?;
    let exact_raw = c
        .find_exact_label_matches(query, 4)
        .await
        .map_err(|e| e.to_string())?;
    let exact = filter_exact_by_layers(c, exact_raw, layers).await;
    if hits.is_empty() && exact.is_empty() {
        return Ok(None);
    }

    let ns = c.namespace();
    let mut connectivity_json: Option<Value> = None;
    let mut disconnected_multi_entity = false;
    let mut subject_reachable_ids: Option<HashSet<String>> = None;

    let mut subject_sub_edges: Vec<epistia::SubgraphEdge> = Vec::new();

    // When an exact subject entity is named in the claim (e.g. "GraphRAG" in
    // "GraphRAG uses Personalized PageRank"), compute its 2-hop graph neighborhood
    // so genuine 2-hop component/technique chains (e.g. System -> Architecture -> Technique)
    // remain reachable while disconnected entities from other papers/systems are still excluded.
    if let Some((subj_id, subj_label)) = exact.first() {
        let subj_sub = c
            .expand(
                ExpandOpts::from(std::slice::from_ref(subj_id))
                    .hops(2)
                    .bidirectional(true)
                    .as_of_opt(as_of.map(str::to_string))
                    .layers_opt(layers_vec.clone()),
            )
            .await
            .map_err(|e| e.to_string())?;
        let reachable: HashSet<String> = subj_sub.nodes.iter().map(|n| n.id.clone()).collect();
        subject_sub_edges = subj_sub.edges;

        if exact.len() >= 2 {
            let exact_ids: Vec<String> = exact.iter().map(|(id, _)| id.clone()).collect();
            let exact_labels: Vec<&str> = exact.iter().map(|(_, l)| l.as_str()).collect();
            let conn = c
                .entity_pair_connectivity(&exact_ids)
                .await
                .map_err(|e| e.to_string())?;
            let any_exact_reachable = exact.iter().skip(1).any(|(id, _)| reachable.contains(id));
            disconnected_multi_entity = conn.direct_confirmed_edges.is_empty()
                && conn.shared_source_uris.is_empty()
                && !any_exact_reachable;
            connectivity_json = Some(if disconnected_multi_entity {
                json!({
                    "matched_entities": exact_labels,
                    "connected_in_graph": false,
                    "direct_confirmed_edges": [],
                    "shared_source_documents": [],
                    "note": "No confirmed direct edge and no shared source document links these entities in this graph. Evidence below is scoped to the subject entity to prevent cross-document entity conflation."
                })
            } else {
                json!({
                    "matched_entities": exact_labels,
                    "connected_in_graph": true,
                    "direct_confirmed_edges": conn.direct_confirmed_edges,
                    "shared_source_documents": conn.shared_source_uris,
                })
            });
        } else {
            // Single exact entity (subject) matched — check if top recall hits are
            // actually connected to the subject's graph neighborhood (or mention the subject).
            let subj_lower = subj_label.to_lowercase();
            let mut excluded_unrelated: Vec<String> = Vec::new();
            for h in hits.iter().take(6) {
                if h.id != *subj_id
                    && !reachable.contains(&h.id)
                    && !h.label.to_lowercase().contains(&subj_lower)
                {
                    excluded_unrelated.push(h.label.clone());
                }
            }
            if !excluded_unrelated.is_empty() {
                disconnected_multi_entity = true;
                connectivity_json = Some(json!({
                    "subject_entity": subj_label,
                    "connected_in_graph": false,
                    "unrelated_recall_hits_excluded": excluded_unrelated,
                    "note": "No confirmed graph edge connects the subject entity to the excluded recall hits from other parts of the graph; evidence below is scoped to the subject entity's own neighborhood and sources."
                }));
            }
        }
        subject_reachable_ids = Some(reachable);
    }

    let exact_set: HashSet<String> = if disconnected_multi_entity {
        exact.first().map(|(id, _)| id.clone()).into_iter().collect()
    } else {
        exact.iter().map(|(id, _)| id.clone()).collect()
    };
    let mut seeds: Vec<String> = Vec::new();
    let mut seed_set: HashSet<String> = HashSet::new();
    if disconnected_multi_entity {
        // Scope strictly to subject entity + hits connected to subject or mentioning subject
        // so unrelated papers' nodes never trigger co-occurrence bias in a 9B judge.
        if let Some((subj_id, subj_label)) = exact.first() {
            seed_set.insert(subj_id.clone());
            seeds.push(subj_id.clone());
            let subj_lower = subj_label.to_lowercase();
            for h in &hits {
                if seeds.len() >= 4 {
                    break;
                }
                let in_reach = subject_reachable_ids
                    .as_ref()
                    .is_some_and(|r| r.contains(&h.id));
                if (in_reach || h.label.to_lowercase().contains(&subj_lower))
                    && seed_set.insert(h.id.clone())
                {
                    seeds.push(h.id.clone());
                }
            }
        }
    } else {
        for (id, _) in &exact {
            if seed_set.insert(id.clone()) {
                seeds.push(id.clone());
            }
        }
        for h in &hits {
            if seeds.len() >= 8 {
                break;
            }
            if seed_set.insert(h.id.clone()) {
                seeds.push(h.id.clone());
            }
        }
    }

    // If any selected seed is 2 hops away from the primary subject in `subject_sub_edges`,
    // include its 1-hop bridge node(s) (pure graph topology, capped at +2) so the complete
    // 2-hop proof chain (`subject -> bridge -> target`) appears in the judge state.
    if let Some((subj_id, _)) = exact.first() {
        if !subject_sub_edges.is_empty() {
            let mut hop1_neighbors: HashSet<&str> = HashSet::new();
            for e in &subject_sub_edges {
                if e.src == *subj_id {
                    hop1_neighbors.insert(e.dst.as_str());
                } else if e.dst == *subj_id {
                    hop1_neighbors.insert(e.src.as_str());
                }
            }
            let current_seeds: Vec<String> = seeds.clone();
            let mut bridges_added = 0usize;
            for sid in &current_seeds {
                if bridges_added >= 2 {
                    break;
                }
                if sid == subj_id || hop1_neighbors.contains(sid.as_str()) {
                    continue;
                }
                for e in &subject_sub_edges {
                    let cand_bridge = if e.src == *sid && hop1_neighbors.contains(e.dst.as_str()) {
                        Some(&e.dst)
                    } else if e.dst == *sid && hop1_neighbors.contains(e.src.as_str()) {
                        Some(&e.src)
                    } else {
                        None
                    };
                    if let Some(mid) = cand_bridge {
                        if seed_set.insert(mid.clone()) {
                            seeds.push(mid.clone());
                            bridges_added += 1;
                            break;
                        }
                    }
                }
            }
        }
    }

    let sub = c
        .expand(
            ExpandOpts::from(&seeds)
                .hops(1)
                .bidirectional(true)
                .as_of_opt(as_of.map(str::to_string))
                .layers_opt(layers_vec),
        )
        .await
        .map_err(|e| e.to_string())?;

    // Prioritize edges connecting exact-matched entities / seeds first, and cap at 32
    // so high-degree hubs in large multi-paper graphs don't drown the state in noise.
    let mut scored_edges: Vec<(u8, usize)> = sub
        .edges
        .iter()
        .enumerate()
        .map(|(idx, e)| {
            let src_exact = exact_set.contains(&e.src);
            let dst_exact = exact_set.contains(&e.dst);
            let src_seed = seed_set.contains(&e.src);
            let dst_seed = seed_set.contains(&e.dst);
            let prio = if src_exact && dst_exact {
                0
            } else if src_seed && dst_seed {
                1
            } else if src_exact || dst_exact {
                2
            } else if src_seed || dst_seed {
                3
            } else {
                4
            };
            (prio, idx)
        })
        .collect();
    scored_edges.sort_by_key(|&(prio, idx)| (prio, idx));
    let kept_edges: Vec<_> = scored_edges
        .into_iter()
        .take(32)
        .map(|(_, idx)| &sub.edges[idx])
        .collect();

    let mut node_id_set: HashSet<String> = seeds.iter().cloned().collect();
    if !disconnected_multi_entity {
        for h in hits.iter().take(6) {
            node_id_set.insert(h.id.clone());
        }
    }
    for e in &kept_edges {
        node_id_set.insert(e.src.clone());
        node_id_set.insert(e.dst.clone());
    }
    let all_node_ids: Vec<String> = node_id_set.into_iter().collect();
    let nodes = c
        .store()
        .nodes_by_ids(ns, &all_node_ids)
        .await
        .map_err(|e| e.to_string())?;
    let label_by_id: HashMap<&str, &str> = nodes
        .iter()
        .filter_map(|n| Some((n.id.as_deref()?, n.label.as_str())))
        .collect();

    let rel_ids: Vec<String> = kept_edges.iter().map(|e| e.rel_id.clone()).collect();
    let rels: HashMap<String, Node> = c
        .store()
        .nodes_by_ids(ns, &rel_ids)
        .await
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|n| (n.id.clone().unwrap_or_default(), n))
        .collect();

    // Fetch per-edge verbatim provenance (`edge_evidence`) in one SQL batch so the judge
    // receives exact supporting quotes & notes for `kept_edges`, rather than only the first
    // few Intro mentions of high-degree hub nodes.
    let kept_edge_ids: Vec<String> = kept_edges.iter().map(|e| e.id.clone()).collect();
    let edge_ev_map = c
        .store()
        .edge_evidence_for_edges(ns, &kept_edge_ids)
        .await
        .map_err(|e| e.to_string())?;

    // Human-readable nodes & edges (src_label / dst_label / triple, no noisy raw UUIDs)
    // so the judge clearly attributes each relation to its exact source & target entity.
    let node_jsons: Vec<Value> = nodes
        .iter()
        .map(|n| json!({"label": n.label, "kind": n.kind, "body": n.body}))
        .collect();
    let edge_jsons: Vec<Value> = kept_edges
        .iter()
        .map(|e| {
            let rel = rels.get(&e.rel_id);
            let src_label = label_by_id.get(e.src.as_str()).copied().unwrap_or(e.src.as_str());
            let dst_label = label_by_id.get(e.dst.as_str()).copied().unwrap_or(e.dst.as_str());
            let rel_label = rel.map(|r| r.label.as_str()).unwrap_or("");
            let rel_body = rel.map(|r| r.body.as_str()).unwrap_or("");
            let mut obj = json!({
                "triple": format!("{src_label} --[{rel_label}]--> {dst_label}"),
                "src_label": src_label,
                "rel_label": rel_label,
                "dst_label": dst_label,
                "rel_body": rel_body,
                "status": e.status,
            });
            if let Some(ev_rows) = edge_ev_map.get(&e.id) {
                if let Some(note) = ev_rows
                    .iter()
                    .filter_map(|r| r.note.as_deref())
                    .map(str::trim)
                    .find(|s| !s.is_empty())
                {
                    obj["note"] = json!(truncate_span(note, 220));
                }
            }
            if let Some(vf) = &e.valid_from {
                obj["valid_from"] = json!(vf);
            }
            if let Some(vu) = &e.valid_until {
                obj["valid_until"] = json!(vu);
            }
            obj
        })
        .collect();

    // Language-agnostic query-token scoring (deduplicated) so verbatim edge quotes,
    // expanded quote-in-context spans, and multi-term passage windows most relevant
    // to the claim come first instead of arbitrary `char_start ASC` Intro text.
    let mut query_token_set: HashSet<String> = HashSet::new();
    let mut query_tokens: Vec<String> = Vec::new();
    for tok in query
        .to_lowercase()
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|t| t.chars().count() >= 3)
    {
        if query_token_set.insert(tok.to_string()) {
            query_tokens.push(tok.to_string());
        }
    }
    let overlap_score = |text: &str| -> usize {
        if query_tokens.is_empty() {
            return 0;
        }
        let low = text.to_lowercase();
        query_tokens.iter().filter(|tok| low.contains(tok.as_str())).count()
    };

    // Fetch mention spans first so we can batch-load all scoped source payloads once.
    let spans = c
        .store()
        .source_spans_for_nodes(ns, &seeds, CLAIM_SPAN_MARGIN_CHARS)
        .await
        .map_err(|e| e.to_string())?;

    // Collect strictly scoped source IDs from kept edge evidence, seed mentions, and seed nodes
    // (capped at 6 unique sources; never crosses into unrelated papers when disconnected).
    let mut scoped_source_ids: Vec<String> = Vec::new();
    let mut seen_src_ids: HashSet<String> = HashSet::new();
    for e in &kept_edges {
        if let Some(ev_rows) = edge_ev_map.get(&e.id) {
            for r in ev_rows {
                if !r.source_id.is_empty()
                    && scoped_source_ids.len() < 6
                    && seen_src_ids.insert(r.source_id.clone())
                {
                    scoped_source_ids.push(r.source_id.clone());
                }
            }
        }
    }
    for s in &spans {
        if scoped_source_ids.len() < 6 && seen_src_ids.insert(s.source_id.clone()) {
            scoped_source_ids.push(s.source_id.clone());
        }
    }
    for n in &nodes {
        if let Some(id) = n.id.as_deref() {
            if seed_set.contains(id) {
                if let Some(sid) = n.source_id.as_deref() {
                    if scoped_source_ids.len() < 6 && seen_src_ids.insert(sid.to_string()) {
                        scoped_source_ids.push(sid.to_string());
                    }
                }
            }
        }
    }
    let source_payloads: HashMap<String, (String, String)> = if scoped_source_ids.is_empty() {
        HashMap::new()
    } else {
        c.store()
            .sources_by_ids(&scoped_source_ids)
            .await
            .map_err(|e| e.to_string())?
    };

    let mut ranked_sources: Vec<(usize, Value)> = Vec::new();
    let mut seen_quote_keys: HashSet<String> = HashSet::new();

    // 1) Verbatim edge_evidence quotes from `kept_edges` (highest grounding signal).
    //    Keep prose quotes crisp and focused (avoiding noisy ±320B bloat), and expand
    //    bare Markdown table-row quotes to their full compact table + header + caption
    //    so column names and baseline comparison rows are never lost.
    for e in &kept_edges {
        if let Some(ev_rows) = edge_ev_map.get(&e.id) {
            for r in ev_rows {
                let Some(q) = r.quote.as_deref().map(str::trim).filter(|s| s.len() >= 12) else {
                    continue;
                };
                let is_table_quote = q.lines().any(is_md_table_row);
                let expanded = if is_table_quote {
                    source_payloads
                        .get(&r.source_id)
                        .and_then(|(uri, payload)| {
                            expand_quote_with_context(payload, q, MAX_CLAIM_SPAN_CHARS)
                                .map(|(txt, sec)| (uri.as_str(), txt, sec))
                        })
                } else {
                    None
                };
                let (text, uri_opt, derived_sec) = match expanded {
                    Some((uri, txt, sec)) => (txt, Some(uri), sec),
                    None => (truncate_span(q, MAX_CLAIM_SPAN_CHARS), None, None),
                };
                let qk: String = text.chars().take(80).collect::<String>().to_lowercase();
                if !seen_quote_keys.insert(qk) {
                    continue;
                }
                let score = overlap_score(&text) + 1 + usize::from(is_table_quote);
                let mut sj = json!({
                    "edge_quote": true,
                    "text": text,
                });
                if let Some(uri) = uri_opt {
                    sj["uri"] = json!(uri);
                }
                let section = r
                    .section
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or(derived_sec);
                if let Some(sec) = section {
                    sj["section"] = json!(sec);
                }
                ranked_sources.push((score, sj));
            }
        }
    }

    // 2) At most 1 high-coverage multi-term source window across strictly scoped source
    //    payloads when a claim names >= 3 distinct tokens (e.g. ternary/tabular claims
    //    combining subject + comparison target + dataset/metric) so complete grounded
    //    context appears without bloating the state with repeated paragraphs.
    if query_tokens.len() >= 3 && !source_payloads.is_empty() {
        let mut multi_windows: Vec<(usize, Value)> = Vec::new();
        for sid in &scoped_source_ids {
            if let Some((uri, payload)) = source_payloads.get(sid) {
                multi_windows.extend(best_multiterm_source_windows(
                    payload,
                    uri,
                    &query_tokens,
                    1,
                    1000,
                ));
            }
        }
        multi_windows.sort_by_key(|a| std::cmp::Reverse(a.0));
        if let Some((unique_hits, val)) = multi_windows.into_iter().next() {
            if unique_hits >= 3 {
                let text = val.get("text").and_then(Value::as_str).unwrap_or("");
                let qk: String = text.chars().take(80).collect::<String>().to_lowercase();
                if seen_quote_keys.insert(qk) {
                    ranked_sources.push((unique_hits + 2, val));
                }
            }
        }
    }

    // 3) Mention spans from `source_spans_for_nodes`, scored by query-token overlap
    for s in &spans {
        let text = truncate_span(&s.text, MAX_CLAIM_SPAN_CHARS);
        let qk: String = text.chars().take(80).collect::<String>().to_lowercase();
        if !seen_quote_keys.insert(qk) {
            continue;
        }
        let score = overlap_score(&text);
        ranked_sources.push((
            score,
            json!({"uri": s.uri, "char_start": s.char_start, "char_end": s.char_end, "text": text}),
        ));
    }
    // Stable sort by query-token overlap descending, then deduplicate heavily overlapping
    // spans so the judge sees concise, non-redundant evidence.
    ranked_sources.sort_by_key(|a| std::cmp::Reverse(a.0));
    let mut source_jsons: Vec<Value> = Vec::new();
    let mut accepted_texts: Vec<String> = Vec::new();
    for (_, v) in ranked_sources {
        if source_jsons.len() >= 6 {
            break;
        }
        let txt_low = v
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_lowercase();
        if is_heavily_redundant(&txt_low, &accepted_texts) {
            continue;
        }
        accepted_texts.push(txt_low);
        source_jsons.push(v);
    }

    let mut obj = serde_json::Map::new();
    if let Some(conn_v) = connectivity_json {
        obj.insert("entity_connectivity".into(), conn_v);
    }
    obj.insert("nodes".into(), json!(node_jsons));
    obj.insert("edges".into(), json!(edge_jsons));
    if !source_jsons.is_empty() {
        obj.insert("sources".into(), json!(source_jsons));
    }
    Ok(Some((
        Value::Object(obj),
        node_jsons.len(),
        edge_jsons.len(),
        source_jsons.len(),
        seeds,
    )))
}

fn floor_char_boundary_ask(s: &str, mut idx: usize) -> usize {
    if idx > s.len() {
        idx = s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary_ask(s: &str, mut idx: usize) -> usize {
    if idx > s.len() {
        return s.len();
    }
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn is_md_table_row(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|') && t.matches('|').count() >= 2
}

fn is_md_table_sep(line: &str) -> bool {
    let t = line.trim();
    is_md_table_row(t)
        && t.chars()
            .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
        && t.contains('-')
}

/// Extract nearest preceding Markdown document title (`# `) and section heading (`#`..`####`)
/// before `byte_offset` in `payload` (language-agnostic).
fn extract_markdown_heading_context(payload: &str, byte_offset: usize) -> Option<String> {
    let end = floor_char_boundary_ask(payload, byte_offset);
    let prefix = &payload[..end];
    let mut doc_title: Option<String> = None;
    let mut nearest: Option<String> = None;
    for raw in prefix.lines() {
        let line = raw.trim();
        if !line.starts_with('#') {
            continue;
        }
        let hashes = line.bytes().take_while(|&b| b == b'#').count();
        if hashes == 0 || hashes > 4 {
            continue;
        }
        let clean = line[hashes..].trim().trim_end_matches('#').trim();
        if clean.is_empty() {
            continue;
        }
        if doc_title.is_none() && hashes == 1 {
            doc_title = Some(clean.to_string());
        }
        nearest = Some(clean.to_string());
    }
    let combined = match (doc_title, nearest) {
        (Some(t), Some(h)) if !t.eq_ignore_ascii_case(&h) => format!("{t} > {h}"),
        (Some(t), _) => t,
        (None, Some(h)) => h,
        (None, None) => return None,
    };
    Some(truncate_span(&combined, 220))
}

/// If a slice `payload[win_start..win_end]` starts inside a Markdown table body (missing the
/// header + `|---|` separator lines), walk backwards over contiguous table lines in `payload`
/// and prepend the header, separator, and optional 1-line table caption directly above it.
fn prepend_table_header_if_needed(payload: &str, win_start: usize, win_end: usize) -> String {
    let s = floor_char_boundary_ask(payload, win_start);
    let e = ceil_char_boundary_ask(payload, win_end);
    let slice = &payload[s..e];
    let has_table_row = slice.lines().any(is_md_table_row);
    let has_table_sep = slice.lines().any(is_md_table_sep);
    if !has_table_row || has_table_sep || s == 0 {
        return slice.to_string();
    }

    let before_lines: Vec<&str> = payload[..s].lines().collect();
    if before_lines.is_empty() {
        return slice.to_string();
    }
    // Walk backwards across contiguous table rows until we find the separator + header row.
    let mut idx = before_lines.len();
    let mut sep_idx: Option<usize> = None;
    while idx > 0 {
        idx -= 1;
        let ln = before_lines[idx];
        if is_md_table_sep(ln) {
            sep_idx = Some(idx);
            break;
        }
        if !is_md_table_row(ln) {
            break;
        }
    }
    let Some(sep) = sep_idx else {
        return slice.to_string();
    };
    if sep == 0 || !is_md_table_row(before_lines[sep - 1]) {
        return slice.to_string();
    }
    let header_idx = sep - 1;
    let mut prefix_lines: Vec<&str> = Vec::new();
    // Optional preceding non-empty short caption line (skipping at most 1 blank line).
    let mut cap_idx = header_idx;
    let mut blanks_skipped = 0usize;
    while cap_idx > 0 {
        cap_idx -= 1;
        let ln = before_lines[cap_idx].trim();
        if ln.is_empty() {
            blanks_skipped += 1;
            if blanks_skipped > 1 {
                break;
            }
            continue;
        }
        if !is_md_table_row(ln) && ln.len() <= 240 {
            prefix_lines.push(before_lines[cap_idx]);
        }
        break;
    }
    prefix_lines.push(before_lines[header_idx]);
    prefix_lines.push(before_lines[sep]);
    // For compact tables (<= 15 preceding data rows), include all preceding rows
    // between the separator and `win_start` so comparison rows (e.g. baseline vs. method)
    // are never silently omitted beneath the prepended table header.
    let preceding_data_rows = &before_lines[sep + 1..];
    if preceding_data_rows.len() <= 15 {
        prefix_lines.extend_from_slice(preceding_data_rows);
    }
    format!("{}\n{}", prefix_lines.join("\n"), slice)
}

fn normalize_ws_lower_offsets(s: &str) -> (String, Vec<(usize, usize)>) {
    let mut norm = String::with_capacity(s.len());
    let mut map: Vec<(usize, usize)> = Vec::with_capacity(s.len());
    let mut last_space = false;
    for (idx, ch) in s.char_indices() {
        let end = idx + ch.len_utf8();
        if ch.is_whitespace() {
            if !norm.is_empty() && !last_space {
                norm.push(' ');
                map.push((idx, end));
                last_space = true;
            }
            continue;
        }
        last_space = false;
        let lo = ch.to_ascii_lowercase();
        norm.push(lo);
        for _ in 0..lo.len_utf8() {
            map.push((idx, end));
        }
    }
    while norm.ends_with(' ') {
        norm.pop();
        map.pop();
    }
    (norm, map)
}

/// Locate a verbatim `edge_evidence` quote inside `payload`, expand it to a clean line-bounded
/// surrounding context window (`±320` bytes), preserve Markdown table headers if inside a table,
/// and return `(expanded_text, preceding_heading_context)`.
fn expand_quote_with_context(
    payload: &str,
    quote: &str,
    max_bytes: usize,
) -> Option<(String, Option<String>)> {
    let (norm_q, _) = normalize_ws_lower_offsets(quote);
    if norm_q.len() < 12 {
        return None;
    }
    let (norm_h, map) = normalize_ws_lower_offsets(payload);
    if norm_h.is_empty() {
        return None;
    }
    let mut needles: Vec<&str> = vec![norm_q.as_str()];
    for cut in [80usize, 40] {
        if norm_q.len() > cut {
            let c = floor_char_boundary_ask(&norm_q, cut);
            if c >= 24 {
                needles.push(&norm_q[..c]);
            }
        }
    }
    let mut found: Option<(usize, usize)> = None;
    for needle in needles {
        if let Some(pos) = norm_h.find(needle) {
            let end_norm = pos + needle.len();
            if pos < map.len() && end_norm > 0 && end_norm <= map.len() {
                found = Some((map[pos].0, map[end_norm - 1].1));
                break;
            }
        }
    }
    let (m_start, m_end) = found?;
    let raw_start = floor_char_boundary_ask(payload, m_start.saturating_sub(320));
    let raw_end = ceil_char_boundary_ask(payload, (m_end + 320).min(payload.len()));
    // Snap to clean line boundaries so Markdown table rows and sentences aren't torn mid-line.
    let win_start = payload[..raw_start]
        .rfind('\n')
        .map(|i| i + 1)
        .unwrap_or(0);
    let win_end = payload[raw_end..]
        .find('\n')
        .map(|i| raw_end + i)
        .unwrap_or(payload.len());

    let text = prepend_table_header_if_needed(payload, win_start, win_end);
    let section = extract_markdown_heading_context(payload, m_start);
    Some((truncate_span(text.trim(), max_bytes), section))
}

/// Scan a scoped source payload in line-aligned sliding windows (~1200 bytes, step ~500 bytes)
/// and return up to `max_windows` non-overlapping windows with the highest count of distinct
/// `query_tokens` (`>= 2`), preserving Markdown table headers and preceding headings.
fn best_multiterm_source_windows(
    payload: &str,
    uri: &str,
    query_tokens: &[String],
    max_windows: usize,
    max_bytes: usize,
) -> Vec<(usize, Value)> {
    if query_tokens.len() < 2 || payload.is_empty() || max_windows == 0 {
        return Vec::new();
    }
    let mut line_starts: Vec<usize> = vec![0];
    for (idx, b) in payload.bytes().enumerate() {
        if b == b'\n' && idx + 1 < payload.len() {
            line_starts.push(idx + 1);
        }
    }
    const TARGET_WIN_BYTES: usize = 1200;
    const STEP_BYTES: usize = 500;

    let mut candidates: Vec<(usize, usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < line_starts.len() {
        let start = line_starts[i];
        let mut end = payload.len();
        let mut j = i + 1;
        while j < line_starts.len() {
            if line_starts[j] - start >= TARGET_WIN_BYTES {
                end = line_starts[j];
                break;
            }
            j += 1;
        }
        let low = payload[start..end].to_lowercase();
        let hits = query_tokens
            .iter()
            .filter(|tok| low.contains(tok.as_str()))
            .count();
        if hits >= 2 {
            candidates.push((hits, start, end));
        }
        if end >= payload.len() {
            break;
        }
        let next_min = start + STEP_BYTES;
        while i < line_starts.len() && line_starts[i] < next_min {
            i += 1;
        }
    }
    if candidates.is_empty() {
        return Vec::new();
    }
    // Sort by unique token hits descending, then earlier position for stability.
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut chosen: Vec<(usize, usize, usize)> = Vec::new();
    let mut out: Vec<(usize, Value)> = Vec::new();
    for (hits, start, end) in candidates {
        if out.len() >= max_windows {
            break;
        }
        let overlaps = chosen.iter().any(|&(_, cs, ce)| {
            let ov = end.min(ce).saturating_sub(start.max(cs));
            let len = (end - start).max(1);
            ov * 2 >= len
        });
        if overlaps {
            continue;
        }
        chosen.push((hits, start, end));
        let text = prepend_table_header_if_needed(payload, start, end);
        let mut sj = json!({
            "uri": uri,
            "char_start": start,
            "char_end": end,
            "text": truncate_span(text.trim(), max_bytes),
        });
        if let Some(sec) = extract_markdown_heading_context(payload, end) {
            sj["section"] = json!(sec);
        }
        out.push((hits, sj));
    }
    out
}

fn is_heavily_redundant(candidate_low: &str, accepted: &[String]) -> bool {
    if candidate_low.len() < 40 {
        return accepted.iter().any(|a| a.contains(candidate_low));
    }
    // Sample a middle 80-char slice (char-boundary safe) to catch shifted overlapping spans.
    let mid = floor_char_boundary_ask(candidate_low, candidate_low.len() / 4);
    let end = floor_char_boundary_ask(candidate_low, (mid + 80).min(candidate_low.len()));
    let probe = &candidate_low[mid..end];
    probe.len() >= 32 && accepted.iter().any(|a| a.contains(probe))
}

fn truncate_span(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &s[..end])
}

/// Ensure `state + questions` fits inside Kev's discovered state budget (D31)
/// by trimming trailing `sources` spans first if needed.
async fn fit_state_to_budget(
    judge: &dyn epistia::Judge,
    state: &mut Value,
    questions: &Questions,
) -> Result<usize, String> {
    let caps = judge.caps().await.map_err(|e| e.to_string())?;
    let budget = epistia::judge::budget::state_budget(&caps);
    let q_len = questions.serialized_len();
    loop {
        let total = state.to_string().len() + q_len;
        if total <= budget {
            break;
        }
        let popped = state
            .get_mut("sources")
            .and_then(Value::as_array_mut)
            .and_then(|arr| arr.pop())
            .is_some();
        if !popped {
            break;
        }
    }
    Ok(state
        .get("sources")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0))
}

pub(crate) fn layer_allowed_pub(layer: &str, layers: Option<&[String]>) -> bool {
    layer_allowed(layer, layers)
}

pub(crate) fn gate_str_pub(g: Gate) -> &'static str {
    gate_str(g)
}

pub(crate) fn telemetry_json_pub(calls: &[JudgeCallStats], total_ms: u64) -> Value {
    telemetry_json(calls, total_ms)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn exec_atomic_claim_pub(
    c: &Epistia,
    plan: &QueryPlan,
    claim: &str,
    margin: f32,
    as_of: Option<&str>,
    layers: Option<&[String]>,
    t0: Instant,
) -> Result<AskResult, String> {
    exec_atomic_claim(c, plan, claim, margin, as_of, layers, t0).await
}

async fn exec_atomic_claim(
    c: &Epistia,
    plan: &QueryPlan,
    claim: &str,
    margin: f32,
    as_of: Option<&str>,
    layers: Option<&[String]>,
    t0: Instant,
) -> Result<AskResult, String> {
    let judge = c
        .judge_provider()
        .ok_or("no judge configured (cannot evaluate claims without Kev)")?;
    let ns = c.namespace().to_string();
    let Some((mut state, n_cnt, e_cnt, _s_cnt, supporting_node_ids)) =
        build_claim_state(c, claim, as_of, layers).await?
    else {
        return Ok(AskResult {
            namespace: ns,
            plan: plan.clone(),
            status: AskStatus::NoEvidence,
            reason: format!("No relevant nodes were found to evaluate '{claim}'."),
            data: json!({ "claim": claim, "evidence_nodes": 0, "supporting_node_ids": [] }),
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: Vec::new(),
            source_spans: Vec::new(),
            telemetry: telemetry_json(&[], t0.elapsed().as_millis() as u64),
            narration: None,
        });
    };

    let questions = Questions::new().noul(
        "claim",
        format!(
            "Judging ONLY from the state text (without conflating different systems or entities), is this exact statement supported? \"{claim}\""
        ),
    );
    let s_cnt = fit_state_to_budget(judge.as_ref(), &mut state, &questions).await?;
    let opts = ReasonOpts {
        margin,
        as_of: as_of.map(str::to_string),
        layers: layers.map(|ls| ls.to_vec()),
        ..Default::default()
    };
    let jud = epistia::reason::ask_logged(c.store(), judge.as_ref(), &ns, &state, &questions, &opts)
        .await
        .map_err(|e| e.to_string())?;
    let stat = epistia::reason::call_stats_for(&state, questions.qtype_label(), &jud);
    let a = jud.answers.get("claim").ok_or("claim answer missing")?;
    let p_true = a.probabilities.get("true").copied().unwrap_or(0.0);
    let supported = matches!(a.value, AnswerValue::Bool(true));

    let (status, reason) = if a.gate == Gate::BelowMargin {
        (
            AskStatus::Uncertain,
            format!(
                "Evidence for '{claim}' fell below the decision margin (p_true={p_true:.3}, margin={:.3} < {margin:.2}).",
                a.margin
            ),
        )
    } else if supported {
        (
            AskStatus::Supported,
            format!("Graph evidence supports '{claim}' (p_true={p_true:.3}, margin={:.3}).", a.margin),
        )
    } else {
        (
            AskStatus::Refuted,
            format!("Graph evidence does not support '{claim}' (p_true={p_true:.3}, margin={:.3}).", a.margin),
        )
    };

    let decision_ids = jud.decision_id.into_iter().collect();
    Ok(AskResult {
        namespace: ns,
        plan: plan.clone(),
        status,
        reason,
        data: json!({
            "claim": claim,
            "p_true": p_true,
            "probability": a.probability,
            "margin": a.margin,
            "margin_threshold": margin,
            "gate": gate_str(a.gate),
            "evidence_nodes": n_cnt,
            "evidence_edges": e_cnt,
            "source_spans": s_cnt,
            "supporting_node_ids": supporting_node_ids,
        }),
        counterexamples: Vec::new(),
        subject_checks: Vec::new(),
        decision_ids,
        source_spans: Vec::new(),
        telemetry: telemetry_json(&[stat], t0.elapsed().as_millis() as u64),
        narration: None,
    })
}

async fn exec_negated_claim(
    c: &Epistia,
    plan: &QueryPlan,
    positive_claim: &str,
    margin: f32,
    as_of: Option<&str>,
    layers: Option<&[String]>,
    t0: Instant,
) -> Result<AskResult, String> {
    let judge = c
        .judge_provider()
        .ok_or("no judge configured (cannot evaluate negated claims without Kev)")?;
    let ns = c.namespace().to_string();

    // No relevant nodes at all -> open_world_unproven (never collapse absence into proof).
    let Some((mut state, n_cnt, e_cnt, _s_cnt, supporting_node_ids)) =
        build_claim_state(c, positive_claim, as_of, layers).await?
    else {
        return Ok(AskResult {
            namespace: ns.clone(),
            plan: plan.clone(),
            status: AskStatus::OpenWorldUnproven,
            reason: format!(
                "No evidence for '{positive_claim}' was found in namespace '{ns}'; under an open-world graph, absence of evidence does not prove the negation."
            ),
            data: json!({
                "positive_claim": positive_claim,
                "evidence_nodes": 0,
            }),
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: Vec::new(),
            source_spans: Vec::new(),
            telemetry: telemetry_json(&[], t0.elapsed().as_millis() as u64),
            narration: None,
        });
    };

    // Single C1 forward pass: check both whether the positive claim IS supported AND
    // whether the state explicitly contradicts/rules it out (distinguishing explicit
    // evidence-of-absence from mere omission under an open-world graph!).
    let questions = Questions::new()
        .noul(
            "positive",
            format!(
                "Judging ONLY from the state text (without conflating different systems or entities), is this exact statement supported? \"{positive_claim}\""
            ),
        )
        .noul(
            "explicit_refutation",
            format!(
                "Judging ONLY from the state text, is there an explicit statement that \"{positive_claim}\" is false or NOT the case (rather than merely omitting it)?"
            ),
        );
    let s_cnt = fit_state_to_budget(judge.as_ref(), &mut state, &questions).await?;
    let opts = ReasonOpts {
        margin,
        as_of: as_of.map(str::to_string),
        layers: layers.map(|ls| ls.to_vec()),
        ..Default::default()
    };
    let jud = epistia::reason::ask_logged(c.store(), judge.as_ref(), &ns, &state, &questions, &opts)
        .await
        .map_err(|e| e.to_string())?;
    let stat = epistia::reason::call_stats_for(&state, questions.qtype_label(), &jud);
    let pos = jud.answers.get("positive").ok_or("positive answer missing")?;
    let expl = jud
        .answers
        .get("explicit_refutation")
        .ok_or("explicit_refutation answer missing")?;

    let p_pos = pos.probabilities.get("true").copied().unwrap_or(0.0);
    let p_expl = expl.probabilities.get("true").copied().unwrap_or(0.0);
    let pos_supported = matches!(pos.value, AnswerValue::Bool(true)) && pos.gate == Gate::Accepted;
    let explicitly_ruled_out =
        matches!(expl.value, AnswerValue::Bool(true)) && expl.gate == Gate::Accepted;

    let mut counterexamples = Vec::new();
    let (status, reason) = if pos_supported {
        counterexamples.push(json!({
            "positive_claim": positive_claim,
            "p_true": p_pos,
            "margin": pos.margin,
        }));
        (
            AskStatus::Refuted,
            format!(
                "Negation is refuted: the graph supports '{positive_claim}' (p_true={p_pos:.3}, margin={:.3}).",
                pos.margin
            ),
        )
    } else if pos.gate == Gate::BelowMargin {
        (
            AskStatus::Uncertain,
            format!(
                "Evidence on '{positive_claim}' fell below the decision margin (p_true={p_pos:.3}, margin={:.3} < {margin:.2}).",
                pos.margin
            ),
        )
    } else if explicitly_ruled_out {
        (
            AskStatus::Supported,
            format!(
                "Negation is supported: graph evidence explicitly rules out '{positive_claim}' (p_positive={p_pos:.3}, p_explicit_refutation={p_expl:.3})."
            ),
        )
    } else {
        (
            AskStatus::OpenWorldUnproven,
            format!(
                "No support for '{positive_claim}' was found (p_positive={p_pos:.3}), and no explicit refutation was recorded (p_explicit_refutation={p_expl:.3}); under an open-world graph, absence of evidence does not prove the negation."
            ),
        )
    };

    let decision_ids = jud.decision_id.into_iter().collect();
    Ok(AskResult {
        namespace: ns,
        plan: plan.clone(),
        status,
        reason,
        data: json!({
            "positive_claim": positive_claim,
            "p_positive": p_pos,
            "positive_gate": gate_str(pos.gate),
            "p_explicit_refutation": p_expl,
            "explicit_refutation_gate": gate_str(expl.gate),
            "margin_threshold": margin,
            "evidence_nodes": n_cnt,
            "evidence_edges": e_cnt,
            "source_spans": s_cnt,
            "supporting_node_ids": supporting_node_ids,
        }),
        counterexamples,
        subject_checks: Vec::new(),
        decision_ids,
        source_spans: Vec::new(),
        telemetry: telemetry_json(&[stat], t0.elapsed().as_millis() as u64),
        narration: None,
    })
}

async fn resolve_subjects(
    c: &Epistia,
    node_kind: Option<&str>,
    subject_query: Option<&str>,
    layers: Option<&[String]>,
) -> Result<Vec<Node>, String> {
    let ns = c.namespace();
    let layers_vec = layers.map(|ls| ls.to_vec());
    let query = subject_query.map(str::trim).filter(|s| !s.is_empty());
    if let Some(q) = query {
        let kind_filter = node_kind.map(str::trim).filter(|s| !s.is_empty());
        let fetch = if kind_filter.is_some() { 60 } else { 25 };
        let opts = if c.embedder().is_some() {
            RecallOpts::hybrid(fetch).layers_opt(layers_vec)
        } else {
            RecallOpts::text_only(fetch).layers_opt(layers_vec)
        };
        let mut hits = c.recall(q, opts).await.map_err(|e| e.to_string())?;
        if let Some(k) = kind_filter {
            hits.retain(|h| epistia::kind_matches_filter(&h.kind, k));
            hits.truncate(25);
        }
        let ids: Vec<String> = hits.into_iter().map(|h| h.id).collect();
        c.store().nodes_by_ids(ns, &ids).await.map_err(|e| e.to_string())
    } else {
        let kind_filter = node_kind.map(str::trim).filter(|s| !s.is_empty());
        let mut nodes = c
            .list_nodes_by_kind(None, DEFAULT_SUBJECT_LIMIT * 4)
            .await
            .map_err(|e| e.to_string())?;
        if let Some(ls) = layers.filter(|l| !l.is_empty()) {
            nodes.retain(|n| layer_allowed(&n.layer, Some(ls)));
        }
        if let Some(k) = kind_filter {
            nodes.retain(|n| epistia::kind_matches_filter(&n.kind, k));
        }
        nodes.truncate(DEFAULT_SUBJECT_LIMIT);
        Ok(nodes)
    }
}

#[allow(clippy::too_many_arguments)]
async fn exec_universal_check(
    c: &Epistia,
    plan: &QueryPlan,
    node_kind: Option<&str>,
    subject_query: Option<&str>,
    predicate_template: &str,
    props: &[PropCondition],
    margin: f32,
    as_of: Option<&str>,
    layers: Option<&[String]>,
    t0: Instant,
) -> Result<AskResult, String> {
    let ns = c.namespace().to_string();
    let subjects: Vec<Node> = resolve_subjects(c, node_kind, subject_query, layers)
        .await?
        .into_iter()
        .filter(|n| matches_prop_conditions(&n.props, props))
        .collect();
    if subjects.is_empty() {
        return Ok(AskResult {
            namespace: ns.clone(),
            plan: plan.clone(),
            status: AskStatus::OpenWorldUnproven,
            reason: format!("No matching subject nodes were found in namespace '{ns}' to evaluate universal check."),
            data: json!({ "subjects_checked": 0, "predicate_template": predicate_template }),
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: Vec::new(),
            source_spans: Vec::new(),
            telemetry: telemetry_json(&[], t0.elapsed().as_millis() as u64),
            narration: None,
        });
    }

    let mut label_by_id: HashMap<String, String> = HashMap::new();
    let mut claims: Vec<(String, String)> = Vec::with_capacity(subjects.len());
    for n in &subjects {
        let id = n.id.clone().unwrap_or_default();
        label_by_id.insert(id.clone(), n.label.clone());
        claims.push((id, substitute_subject(predicate_template, &n.label)));
    }

    let opts = ReasonOpts {
        margin,
        as_of: as_of.map(str::to_string),
        layers: layers.map(|ls| ls.to_vec()),
        ..Default::default()
    };
    let (checks, stats) = c
        .entail_claims_batch(&claims, 1, opts)
        .await
        .map_err(|e| e.to_string())?;

    let mut verdicts = Vec::with_capacity(checks.len());
    let mut counterexamples = Vec::new();
    let mut uncertain_labels = Vec::new();
    let mut supported_count = 0usize;
    let mut decision_ids = Vec::new();
    let mut seen_dids = HashSet::new();

    for ch in checks {
        if let Some(did) = &ch.decision_id {
            if seen_dids.insert(did.clone()) {
                decision_ids.push(did.clone());
            }
        }
        let label = label_by_id
            .get(&ch.subject_id)
            .cloned()
            .unwrap_or_else(|| ch.subject_id.clone());
        let p_true = ch.answer.probabilities.get("true").copied().unwrap_or(0.0);
        let st = if ch.answer.gate == Gate::BelowMargin {
            uncertain_labels.push(label.clone());
            "uncertain"
        } else if matches!(ch.answer.value, AnswerValue::Bool(true)) {
            supported_count += 1;
            "supported"
        } else {
            counterexamples.push(json!({
                "node_id": ch.subject_id,
                "label": label,
                "claim": ch.claim,
                "p_true": p_true,
                "margin": ch.answer.margin,
            }));
            "refuted"
        };
        verdicts.push(SubjectVerdict {
            node_id: ch.subject_id,
            label,
            claim: ch.claim,
            status: st.to_string(),
            p_true,
            margin: ch.answer.margin,
            gate: gate_str(ch.answer.gate).to_string(),
            decision_id: ch.decision_id,
        });
    }

    let total = verdicts.len();
    let (status, reason) = if !counterexamples.is_empty() {
        (
            AskStatus::CounterexampleFound,
            format!(
                "Universal claim refuted: {} counterexample(s) found out of {total} checked node(s) in namespace '{ns}'.",
                counterexamples.len()
            ),
        )
    } else if supported_count == total {
        (
            AskStatus::SupportedWithinKnownGraph,
            format!(
                "Universal claim holds for all {total} known matching node(s) in namespace '{ns}' (open-world caveat: unrecorded entities are not covered)."
            ),
        )
    } else {
        (
            AskStatus::Uncertain,
            format!(
                "Universal claim is uncertain: {supported_count}/{total} supported, {} below decision margin ({:?}).",
                uncertain_labels.len(),
                uncertain_labels
            ),
        )
    };

    Ok(AskResult {
        namespace: ns,
        plan: plan.clone(),
        status,
        reason,
        data: json!({
            "subjects_checked": total,
            "supported_count": supported_count,
            "counterexample_count": counterexamples.len(),
            "uncertain_count": uncertain_labels.len(),
            "margin_threshold": margin,
        }),
        counterexamples,
        subject_checks: verdicts,
        decision_ids,
        source_spans: Vec::new(),
        telemetry: telemetry_json(&stats, t0.elapsed().as_millis() as u64),
        narration: None,
    })
}

#[allow(clippy::too_many_arguments)]
async fn exec_counterexample_search(
    c: &Epistia,
    plan: &QueryPlan,
    search_query: &str,
    predicate_template: &str,
    margin: f32,
    as_of: Option<&str>,
    layers: Option<&[String]>,
    t0: Instant,
) -> Result<AskResult, String> {
    let ns = c.namespace().to_string();
    let subjects = resolve_subjects(c, None, Some(search_query), layers).await?;
    if subjects.is_empty() {
        return Ok(AskResult {
            namespace: ns.clone(),
            plan: plan.clone(),
            status: AskStatus::OpenWorldUnproven,
            reason: format!(
                "No candidate counterexamples matched '{search_query}' in namespace '{ns}'; under an open-world graph, absence of a counterexample does not prove universal non-existence."
            ),
            data: json!({ "candidates_checked": 0, "search_query": search_query }),
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: Vec::new(),
            source_spans: Vec::new(),
            telemetry: telemetry_json(&[], t0.elapsed().as_millis() as u64),
            narration: None,
        });
    }

    let mut label_by_id: HashMap<String, String> = HashMap::new();
    let mut claims: Vec<(String, String)> = Vec::with_capacity(subjects.len());
    for n in &subjects {
        let id = n.id.clone().unwrap_or_default();
        label_by_id.insert(id.clone(), n.label.clone());
        claims.push((id, substitute_subject(predicate_template, &n.label)));
    }

    let opts = ReasonOpts {
        margin,
        as_of: as_of.map(str::to_string),
        layers: layers.map(|ls| ls.to_vec()),
        ..Default::default()
    };
    let (checks, stats) = c
        .entail_claims_batch(&claims, 1, opts)
        .await
        .map_err(|e| e.to_string())?;

    let mut verdicts = Vec::with_capacity(checks.len());
    let mut counterexamples = Vec::new();
    let mut uncertain_labels = Vec::new();
    let mut decision_ids = Vec::new();
    let mut seen_dids = HashSet::new();

    for ch in checks {
        if let Some(did) = &ch.decision_id {
            if seen_dids.insert(did.clone()) {
                decision_ids.push(did.clone());
            }
        }
        let label = label_by_id
            .get(&ch.subject_id)
            .cloned()
            .unwrap_or_else(|| ch.subject_id.clone());
        let p_true = ch.answer.probabilities.get("true").copied().unwrap_or(0.0);
        let st = if ch.answer.gate == Gate::BelowMargin {
            uncertain_labels.push(label.clone());
            "uncertain"
        } else if matches!(ch.answer.value, AnswerValue::Bool(true)) {
            counterexamples.push(json!({
                "node_id": ch.subject_id,
                "label": label,
                "claim": ch.claim,
                "p_true": p_true,
                "margin": ch.answer.margin,
            }));
            "supported"
        } else {
            "refuted"
        };
        verdicts.push(SubjectVerdict {
            node_id: ch.subject_id,
            label,
            claim: ch.claim,
            status: st.to_string(),
            p_true,
            margin: ch.answer.margin,
            gate: gate_str(ch.answer.gate).to_string(),
            decision_id: ch.decision_id,
        });
    }

    let total = verdicts.len();
    let (status, reason) = if !counterexamples.is_empty() {
        (
            AskStatus::CounterexampleFound,
            format!(
                "Universal negation refuted: found {} positive counterexample(s) among {total} checked candidate(s) in namespace '{ns}'.",
                counterexamples.len()
            ),
        )
    } else if !uncertain_labels.is_empty() {
        (
            AskStatus::Uncertain,
            format!(
                "No confirmed counterexample found, but {} candidate(s) fell below decision margin ({:?}).",
                uncertain_labels.len(),
                uncertain_labels
            ),
        )
    } else {
        (
            AskStatus::OpenWorldUnproven,
            format!(
                "No counterexample found among {total} checked candidate(s) in namespace '{ns}'; under an open-world graph, absence of a recorded counterexample does not prove universal non-existence."
            ),
        )
    };

    Ok(AskResult {
        namespace: ns,
        plan: plan.clone(),
        status,
        reason,
        data: json!({
            "candidates_checked": total,
            "counterexample_count": counterexamples.len(),
            "uncertain_count": uncertain_labels.len(),
            "margin_threshold": margin,
        }),
        counterexamples,
        subject_checks: verdicts,
        decision_ids,
        source_spans: Vec::new(),
        telemetry: telemetry_json(&stats, t0.elapsed().as_millis() as u64),
        narration: None,
    })
}

fn resolved_tag_json(rt: &epistia::ResolvedTag) -> Value {
    json!({
        "tag_id": rt.tag_id,
        "tag_label": rt.tag_label,
        "tag_body": rt.tag_body,
        "directional": rt.directional,
        "induced": rt.induced,
        "query_flipped": rt.query_flipped,
        "newly_assigned": rt.newly_assigned,
        "matched_relations": rt.matched_relations,
    })
}

fn tag_note(rt: &epistia::ResolvedTag) -> String {
    let kind = if rt.induced { "induced" } else { "existing" };
    let flip = if rt.query_flipped { ", flipped" } else { "" };
    format!(
        " [tag '{}' ({}{}, {} rels)]",
        rt.tag_label,
        kind,
        flip,
        rt.matched_relations.len()
    )
}

async fn exec_symbolic(
    c: &Epistia,
    plan: &QueryPlan,
    check: &SymbolicKind,
    as_of: Option<&str>,
    known_at: Option<&str>,
    layers: Option<&[String]>,
    t0: Instant,
) -> Result<AskResult, String> {
    let ns = c.namespace().to_string();
    match check {
        SymbolicKind::SharedTargets {
            rel_label,
            rel_description,
            directional,
            tag_threshold,
            auto_induce,
            expect_unique,
        } => {
            let resolved_tag = if let Some(rl) = rel_label.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                c.resolve_or_induce_tag(
                    rl,
                    &epistia::TagResolveOpts {
                        description: rel_description.clone(),
                        directional: *directional,
                        threshold: *tag_threshold,
                        auto_induce: *auto_induce,
                        source: "query_induced".to_string(),
                        ..Default::default()
                    },
                )
                .await
                .map_err(|e| e.to_string())?
            } else {
                None
            };

            let groups = if let Some(rt) = &resolved_tag {
                c.shared_targets_for_tag_as_of(&rt.tag_id, &rt.tag_label, rt.query_flipped, as_of)
                    .await
                    .map_err(|e| e.to_string())?
            } else {
                c.shared_targets_as_of(rel_label.as_deref(), as_of)
                    .await
                    .map_err(|e| e.to_string())?
            };
            let suffix = resolved_tag.as_ref().map(tag_note).unwrap_or_default();
            let counterexamples: Vec<Value> = if *expect_unique {
                groups.iter().map(|g| json!(g)).collect()
            } else {
                Vec::new()
            };
            let (status, reason) = if *expect_unique {
                if groups.is_empty() {
                    (
                        AskStatus::SupportedWithinKnownGraph,
                        format!(
                            "Deterministic SQL check found no shared targets in namespace '{ns}'{suffix} (open-world caveat: applies to confirmed edges in this graph)."
                        ),
                    )
                } else {
                    (
                        AskStatus::CounterexampleFound,
                        format!(
                            "Deterministic SQL check refuted uniqueness: found {} shared target group(s) in namespace '{ns}'{suffix}.",
                            groups.len()
                        ),
                    )
                }
            } else if groups.is_empty() {
                (
                    AskStatus::NoneRelevant,
                    format!("No targets are shared by ≥ 2 confirmed sources in namespace '{ns}'{suffix}."),
                )
            } else {
                (
                    AskStatus::Confident,
                    format!(
                        "Found {} target(s) shared by ≥ 2 confirmed sources in namespace '{ns}'{suffix}.",
                        groups.len()
                    ),
                )
            };
            let (decision_ids, call_stats) = match &resolved_tag {
                Some(rt) => (rt.decision_ids.clone(), rt.call_stats.clone()),
                None => (Vec::new(), Vec::new()),
            };
            Ok(AskResult {
                namespace: ns,
                plan: plan.clone(),
                status,
                reason,
                data: json!({
                    "shared_targets": groups,
                    "rel_label": rel_label,
                    "resolved_tag": resolved_tag.as_ref().map(resolved_tag_json),
                }),
                counterexamples,
                subject_checks: Vec::new(),
                decision_ids,
                source_spans: Vec::new(),
                telemetry: telemetry_json(&call_stats, t0.elapsed().as_millis() as u64),
                narration: None,
            })
        }
        SymbolicKind::RelationCounts {
            rel_label,
            rel_description,
            directional,
            tag_threshold,
            auto_induce,
        } => {
            let resolved_tag = if let Some(rl) = rel_label.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                c.resolve_or_induce_tag(
                    rl,
                    &epistia::TagResolveOpts {
                        description: rel_description.clone(),
                        directional: *directional,
                        threshold: *tag_threshold,
                        auto_induce: *auto_induce,
                        source: "query_induced".to_string(),
                        ..Default::default()
                    },
                )
                .await
                .map_err(|e| e.to_string())?
            } else {
                None
            };

            let (counts, breakdown) = if let Some(rt) = &resolved_tag {
                let (agg, br) = c
                    .relation_counts_for_tag_as_of(
                        &rt.tag_id,
                        &rt.tag_label,
                        rt.query_flipped,
                        as_of,
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                (agg.into_iter().collect::<Vec<_>>(), Some(br))
            } else {
                let c_list = c
                    .relation_counts_as_of(rel_label.as_deref(), as_of)
                    .await
                    .map_err(|e| e.to_string())?;
                (c_list, None)
            };
            let suffix = resolved_tag.as_ref().map(tag_note).unwrap_or_default();
            let (status, reason) = if counts.is_empty() {
                (
                    AskStatus::NoEvidence,
                    format!("No confirmed edges matched in namespace '{ns}'{suffix}."),
                )
            } else {
                let total_edges: usize = counts.iter().map(|r| r.edge_count).sum();
                (
                    AskStatus::Confident,
                    format!(
                        "Counted {total_edges} confirmed edge(s) across {} relation group(s) in namespace '{ns}'{suffix}.",
                        counts.len()
                    ),
                )
            };
            let (decision_ids, call_stats) = match &resolved_tag {
                Some(rt) => (rt.decision_ids.clone(), rt.call_stats.clone()),
                None => (Vec::new(), Vec::new()),
            };
            Ok(AskResult {
                namespace: ns,
                plan: plan.clone(),
                status,
                reason,
                data: json!({
                    "relation_counts": counts,
                    "relation_breakdown": breakdown,
                    "rel_label": rel_label,
                    "resolved_tag": resolved_tag.as_ref().map(resolved_tag_json),
                }),
                counterexamples: Vec::new(),
                subject_checks: Vec::new(),
                decision_ids,
                source_spans: Vec::new(),
                telemetry: telemetry_json(&call_stats, t0.elapsed().as_millis() as u64),
                narration: None,
            })
        }
        SymbolicKind::MissingRelation {
            kind,
            rel_label,
            rel_description,
            directional,
            tag_threshold,
            auto_induce,
            outgoing,
            expect_none_missing,
        } => {
            let resolved_tag = c
                .resolve_or_induce_tag(
                    rel_label,
                    &epistia::TagResolveOpts {
                        description: rel_description.clone(),
                        directional: *directional,
                        threshold: *tag_threshold,
                        auto_induce: *auto_induce,
                        source: "query_induced".to_string(),
                        ..Default::default()
                    },
                )
                .await
                .map_err(|e| e.to_string())?;

            let mut missing_raw = if let Some(rt) = &resolved_tag {
                c.nodes_missing_relation_for_tag_as_of(
                    kind.as_deref(),
                    &rt.tag_id,
                    *outgoing,
                    rt.query_flipped,
                    as_of,
                )
                .await
                .map_err(|e| e.to_string())?
            } else {
                c.nodes_missing_relation_as_of(kind.as_deref(), rel_label, *outgoing, as_of)
                    .await
                    .map_err(|e| e.to_string())?
            };
            if let Some(ls) = layers.filter(|l| !l.is_empty()) {
                missing_raw.retain(|n| layer_allowed(&n.layer, Some(ls)));
            }

            // Open-world tentative awareness: if a node lacks a `confirmed` edge for `rel_label`
            // but has a `tentative` (`judge_p >= min_tentative_p`) matching edge,
            // classify it as `uncertain` rather than a hard missing counterexample.
            let mut missing = Vec::with_capacity(missing_raw.len());
            let mut uncertain_nodes: Vec<Value> = Vec::new();
            let norm_rel = rel_label.trim().to_lowercase();
            let min_tp = c.default_min_tentative_p();
            for n in missing_raw {
                let mut tentative_hit: Option<(String, f64)> = None;
                if let (Some(tp), Some(nid)) = (min_tp, n.id.as_deref()) {
                    let edges = c
                        .store()
                        .resolved_edges_for_node(&ns, nid)
                        .await
                        .map_err(|e| e.to_string())?;
                    for e in edges {
                        if e.status != "tentative" || !layer_allowed(&e.layer, layers) {
                            continue;
                        }
                        let Some(jp) = e.judge_p else { continue };
                        if jp + 1e-6 < tp as f64 {
                            continue;
                        }
                        let dir_ok = if *outgoing { e.src == nid } else { e.dst == nid };
                        if dir_ok && e.rel_label.trim().to_lowercase() == norm_rel {
                            tentative_hit = Some((e.id, jp));
                            break;
                        }
                    }
                }
                if let Some((eid, jp)) = tentative_hit {
                    uncertain_nodes.push(json!({
                        "id": n.id,
                        "label": n.label,
                        "kind": n.kind,
                        "body": n.body,
                        "tentative_edge_id": eid,
                        "tentative_p": jp,
                        "certainty": "tentative",
                    }));
                } else {
                    missing.push(n);
                }
            }

            let suffix = resolved_tag.as_ref().map(tag_note).unwrap_or_default();
            let missing_json: Vec<Value> = missing
                .iter()
                .map(|n| json!({"id": n.id, "label": n.label, "kind": n.kind, "body": n.body}))
                .collect();
            let counterexamples = if *expect_none_missing {
                missing_json.clone()
            } else {
                Vec::new()
            };
            let unc_note = if uncertain_nodes.is_empty() {
                String::new()
            } else {
                format!(" ({} additional node(s) have a tentative '{rel_label}' edge and are marked uncertain)", uncertain_nodes.len())
            };
            let (status, reason) = if *expect_none_missing {
                if missing.is_empty() && uncertain_nodes.is_empty() {
                    (
                        AskStatus::SupportedWithinKnownGraph,
                        format!(
                            "Every known matching node in namespace '{ns}' has a confirmed '{rel_label}' relation{suffix} (open-world caveat)."
                        ),
                    )
                } else if missing.is_empty() {
                    (
                        AskStatus::Uncertain,
                        format!(
                            "No hard counterexamples in namespace '{ns}', but {} node(s) only have a tentative '{rel_label}' relation{suffix}.",
                            uncertain_nodes.len()
                        ),
                    )
                } else {
                    (
                        AskStatus::CounterexampleFound,
                        format!(
                            "Found {} node(s) in namespace '{ns}' lacking a confirmed '{rel_label}' relation{suffix}{unc_note}.",
                            missing.len()
                        ),
                    )
                }
            } else if missing.is_empty() && uncertain_nodes.is_empty() {
                (
                    AskStatus::NoneRelevant,
                    format!("No matching nodes in namespace '{ns}' are missing '{rel_label}'{suffix}."),
                )
            } else if missing.is_empty() {
                (
                    AskStatus::Uncertain,
                    format!(
                        "No nodes are definitively missing '{rel_label}'{suffix}, but {} node(s) only have a tentative edge.",
                        uncertain_nodes.len()
                    ),
                )
            } else {
                (
                    AskStatus::Confident,
                    format!(
                        "Found {} node(s) in namespace '{ns}' without a confirmed '{rel_label}' relation{suffix}{unc_note}.",
                        missing.len()
                    ),
                )
            };
            let (decision_ids, call_stats) = match &resolved_tag {
                Some(rt) => (rt.decision_ids.clone(), rt.call_stats.clone()),
                None => (Vec::new(), Vec::new()),
            };
            Ok(AskResult {
                namespace: ns,
                plan: plan.clone(),
                status,
                reason,
                data: json!({
                    "missing_nodes": missing_json,
                    "uncertain_nodes": uncertain_nodes,
                    "kind": kind,
                    "rel_label": rel_label,
                    "outgoing": outgoing,
                    "resolved_tag": resolved_tag.as_ref().map(resolved_tag_json),
                }),
                counterexamples,
                subject_checks: Vec::new(),
                decision_ids,
                source_spans: Vec::new(),
                telemetry: telemetry_json(&call_stats, t0.elapsed().as_millis() as u64),
                narration: None,
            })
        }
        SymbolicKind::QueryNodes {
            kinds,
            layers: check_layers,
            slug_prefix,
            props,
            include_body,
            order_by,
            limit,
            offset,
        } => {
            if let Some(ts) = as_of.map(str::trim).filter(|s| !s.is_empty()) {
                return Err(format!(
                    "SymbolicKind::QueryNodes does not support bi-temporal `as_of` ('{ts}'); use `props` filters or `list_matching` instead"
                ));
            }
            let effective_layers = match (check_layers.as_ref(), layers) {
                (Some(c_layers), Some(q_layers)) => {
                    let allowed: std::collections::HashSet<&str> =
                        q_layers.iter().map(String::as_str).collect();
                    Some(
                        c_layers
                            .iter()
                            .filter(|l| allowed.contains(l.as_str()))
                            .cloned()
                            .collect::<Vec<_>>(),
                    )
                }
                (Some(c_layers), None) => Some(c_layers.clone()),
                (None, Some(q_layers)) => Some(q_layers.to_vec()),
                (None, None) => None,
            };
            let page_limit = limit.unwrap_or(50).clamp(1, 500);
            let page_offset = offset.unwrap_or(0);
            let mut filter = epistia::NodeFilter::new()
                .order_by(match order_by.as_deref() {
                    None | Some("updated_desc") => epistia::NodeOrder::UpdatedDesc,
                    Some("created_desc") => epistia::NodeOrder::CreatedDesc,
                    Some("label_asc") => epistia::NodeOrder::LabelAsc,
                    Some(s) if s.starts_with("prop_asc:") => {
                        epistia::NodeOrder::PropAsc(s["prop_asc:".len()..].trim().to_string())
                    }
                    Some(s) if s.starts_with("prop_desc:") => {
                        epistia::NodeOrder::PropDesc(s["prop_desc:".len()..].trim().to_string())
                    }
                    Some(other) => return Err(format!("unknown QueryNodes order_by: '{other}'")),
                })
                .limit(page_limit)
                .offset(page_offset);
            if let Some(ks) = kinds {
                filter = filter.kinds(ks.iter().cloned());
            }
            if let Some(ls) = effective_layers.as_ref() {
                filter = filter.layers(ls.iter().cloned());
            }
            if let Some(sp) = slug_prefix.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                filter = filter.slug_prefix(sp.to_string());
            }
            if let Some(ts) = as_of.map(str::trim).filter(|s| !s.is_empty()) {
                filter = filter.as_of(ts);
            }
            if let Some(ts) = known_at.map(str::trim).filter(|s| !s.is_empty()) {
                filter = filter.known_at(ts);
            }
            for p in props {
                filter = filter.prop(prop_condition_to_filter(p)?);
            }
            let total_matching = c.count_nodes(&filter).await.map_err(|e| e.to_string())?;
            let nodes = c.query_nodes(&filter).await.map_err(|e| e.to_string())?;
            let returned = nodes.len();
            let node_items: Vec<Value> = nodes
                .into_iter()
                .map(|n| {
                    let mut obj = json!({
                        "id": n.id,
                        "label": n.label,
                        "kind": n.kind,
                        "slug": n.slug,
                        "layer": n.layer,
                        "props": n.props,
                    });
                    if *include_body {
                        obj["body"] = Value::String(n.body);
                    }
                    obj
                })
                .collect();
            let status = if total_matching == 0 {
                AskStatus::NoneRelevant
            } else {
                AskStatus::Confident
            };
            Ok(AskResult {
                namespace: ns,
                plan: plan.clone(),
                status,
                reason: format!(
                    "Deterministic SQL query matched {total_matching} node(s) (returned {returned}, offset {page_offset})."
                ),
                data: json!({
                    "op": "query_nodes",
                    "nodes": node_items,
                    "total_matching": total_matching,
                    "returned": returned,
                    "limit": page_limit,
                    "offset": page_offset,
                    "layers": effective_layers,
                }),
                counterexamples: Vec::new(),
                subject_checks: Vec::new(),
                decision_ids: Vec::new(),
                source_spans: Vec::new(),
                telemetry: json!({
                    "llm_calls": 0,
                    "judge_calls": 0,
                    "elapsed_ms": t0.elapsed().as_millis() as u64,
                }),
                narration: None,
            })
        }
        SymbolicKind::QueryEdges {
            src,
            dst,
            rel_id,
            rel_label,
            statuses,
            layers: check_layers,
            props,
            limit,
            offset,
        } => {
            let effective_layers = match (check_layers.as_ref(), layers) {
                (Some(c_layers), Some(q_layers)) => {
                    let allowed: std::collections::HashSet<&str> =
                        q_layers.iter().map(String::as_str).collect();
                    Some(
                        c_layers
                            .iter()
                            .filter(|l| allowed.contains(l.as_str()))
                            .cloned()
                            .collect::<Vec<_>>(),
                    )
                }
                (Some(c_layers), None) => Some(c_layers.clone()),
                (None, Some(q_layers)) => Some(q_layers.to_vec()),
                (None, None) => None,
            };
            let page_limit = limit.unwrap_or(100).clamp(1, 500);
            let page_offset = offset.unwrap_or(0);
            let mut filter = epistia::EdgeFilter::new()
                .limit(page_limit)
                .offset(page_offset);
            if let Some(s) = src.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                filter = filter.src(s);
            }
            if let Some(d) = dst.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                filter = filter.dst(d);
            }
            if let Some(rid) = rel_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                filter = filter.rel_id(rid);
            }
            if let Some(rl) = rel_label.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                filter = filter.rel_label(rl);
            }
            if let Some(sts) = statuses {
                let mut parsed = Vec::with_capacity(sts.len());
                for s in sts {
                    let st = epistia::EdgeStatus::parse_str(s)
                        .ok_or_else(|| format!("unknown edge status: '{s}'"))?;
                    parsed.push(st);
                }
                filter = filter.statuses(parsed);
            }
            if let Some(ls) = effective_layers.as_ref() {
                filter = filter.layers(ls.iter().cloned());
            }
            if let Some(ts) = as_of.map(str::trim).filter(|s| !s.is_empty()) {
                filter = filter.as_of(ts);
            }
            if let Some(ts) = known_at.map(str::trim).filter(|s| !s.is_empty()) {
                filter = filter.known_at(ts);
            }
            for p in props {
                filter = filter.prop(prop_condition_to_filter(p)?);
            }
            let edges = c.query_edges(&filter).await.map_err(|e| e.to_string())?;
            let returned = edges.len();
            let edge_items: Vec<Value> = edges
                .into_iter()
                .map(|e| {
                    json!({
                        "id": e.id,
                        "src": e.src,
                        "src_label": e.src_label,
                        "rel_id": e.rel_id,
                        "rel_label": e.rel_label,
                        "dst": e.dst,
                        "dst_label": e.dst_label,
                        "status": e.status,
                        "judge_p": e.judge_p,
                        "layer": e.layer,
                        "valid_from": e.valid_from,
                        "valid_until": e.valid_until,
                        "props": e.props,
                    })
                })
                .collect();
            let status = if returned == 0 {
                AskStatus::NoneRelevant
            } else {
                AskStatus::Confident
            };
            Ok(AskResult {
                namespace: ns,
                plan: plan.clone(),
                status,
                reason: format!(
                    "Deterministic SQL query_edges returned {returned} edge(s) (limit={page_limit}, offset={page_offset})."
                ),
                data: json!({
                    "op": "query_edges",
                    "returned": returned,
                    "limit": page_limit,
                    "offset": page_offset,
                    "edges": edge_items,
                }),
                counterexamples: Vec::new(),
                subject_checks: Vec::new(),
                decision_ids: Vec::new(),
                source_spans: Vec::new(),
                telemetry: telemetry_json(&[], t0.elapsed().as_millis() as u64),
                narration: None,
            })
        }
        SymbolicKind::Traverse {
            mode,
            start_ids,
            start_slugs,
            target_ids,
            target_slugs,
            direction,
            rel_labels,
            layers: check_layers,
            stop_layers,
            max_hops,
            max_nodes,
            max_edges,
            include_tentative,
        } => {
            exec_traverse(
                c,
                plan,
                mode,
                start_ids,
                start_slugs,
                target_ids,
                target_slugs,
                direction.as_deref(),
                rel_labels,
                check_layers.as_deref(),
                layers,
                stop_layers,
                *max_hops,
                *max_nodes,
                *max_edges,
                *include_tentative,
                as_of,
                t0,
            )
            .await
        }
        SymbolicKind::CheckInvariants {
            rules,
            max_violations_per_rule,
        } => {
            exec_check_invariants(
                c,
                plan,
                rules,
                *max_violations_per_rule,
                layers,
                as_of,
                t0,
            )
            .await
        }
    }
}

fn prop_condition_to_filter(p: &crate::plan::PropCondition) -> Result<epistia::PropFilter, String> {
    let path = p.path.trim().to_string();
    match p.op.as_str() {
        "eq" => Ok(epistia::PropFilter::Eq(
            path,
            p.value
                .clone()
                .ok_or_else(|| "PropCondition op 'eq' requires value".to_string())?,
        )),
        "ne" => Ok(epistia::PropFilter::Ne(
            path,
            p.value
                .clone()
                .ok_or_else(|| "PropCondition op 'ne' requires value".to_string())?,
        )),
        "missing_or_eq" => Ok(epistia::PropFilter::MissingOrEq(
            path,
            p.value
                .clone()
                .ok_or_else(|| "PropCondition op 'missing_or_eq' requires value".to_string())?,
        )),
        "in" => {
            let vals = match p.value.clone() {
                Some(serde_json::Value::Array(arr)) => arr,
                _ => return Err("PropCondition op 'in' requires an array 'value'".to_string()),
            };
            Ok(epistia::PropFilter::In(path, vals))
        }
        "not_in" => {
            let vals = match p.value.clone() {
                Some(serde_json::Value::Array(arr)) => arr,
                _ => return Err("PropCondition op 'not_in' requires an array 'value'".to_string()),
            };
            Ok(epistia::PropFilter::NotIn(path, vals))
        }
        "gte" => Ok(epistia::PropFilter::Gte(
            path,
            p.value
                .clone()
                .ok_or_else(|| "PropCondition op 'gte' requires value".to_string())?,
        )),
        "lte" => Ok(epistia::PropFilter::Lte(
            path,
            p.value
                .clone()
                .ok_or_else(|| "PropCondition op 'lte' requires value".to_string())?,
        )),
        "gt" => Ok(epistia::PropFilter::Gt(
            path,
            p.value
                .clone()
                .ok_or_else(|| "PropCondition op 'gt' requires value".to_string())?,
        )),
        "lt" => Ok(epistia::PropFilter::Lt(
            path,
            p.value
                .clone()
                .ok_or_else(|| "PropCondition op 'lt' requires value".to_string())?,
        )),
        "missing_or_lte" => Ok(epistia::PropFilter::MissingOrLte(
            path,
            p.value
                .clone()
                .ok_or_else(|| "PropCondition op 'missing_or_lte' requires value".to_string())?,
        )),
        "missing_or_gt" => Ok(epistia::PropFilter::MissingOrGt(
            path,
            p.value
                .clone()
                .ok_or_else(|| "PropCondition op 'missing_or_gt' requires value".to_string())?,
        )),
        "exists" => Ok(epistia::PropFilter::Exists(path)),
        other => Err(format!("unknown PropCondition op: '{other}'")),
    }
}

#[allow(clippy::too_many_arguments)]
async fn exec_choice(
    c: &Epistia,
    plan: &QueryPlan,
    query: &str,
    node_kind: Option<&str>,
    funnel: Option<usize>,
    hops: Option<u8>,
    margin: f32,
    as_of: Option<&str>,
    known_at: Option<&str>,
    layers: Option<&[String]>,
    t0: Instant,
) -> Result<AskResult, String> {
    let ns = c.namespace().to_string();
    let opts = ReasonOpts {
        margin,
        as_of: as_of.map(str::to_string),
        known_at: known_at.map(str::to_string),
        layers: layers.map(|ls| ls.to_vec()),
        ..Default::default()
    };
    let ra = c
        .reason_with_kind(
            query,
            opts,
            funnel.unwrap_or(20).clamp(1, 100),
            hops.unwrap_or(1).clamp(1, 4),
            node_kind,
        )
        .await
        .map_err(|e| e.to_string())?;

    let winner_id = match &ra.answer.value {
        AnswerValue::Choice(s) => s.clone(),
        _ => String::new(),
    };
    let p_none = ra.answer.probabilities.get("none").copied().unwrap_or(0.0);

    let mut ranked: Vec<(&String, &f32)> = ra.answer.probabilities.iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(a.1));

    let mut top_ids: Vec<(String, f32)> = Vec::new();
    for (id, &prob) in &ranked {
        if id.as_str() == "none" {
            continue;
        }
        if top_ids.len() >= 3 {
            break;
        }
        if prob >= 0.05 || (id.as_str() == winner_id.as_str() && top_ids.is_empty()) {
            top_ids.push(((*id).clone(), prob));
        }
    }
    let fetch_ids: Vec<String> = top_ids.iter().map(|(id, _)| id.clone()).collect();
    let loaded: HashMap<String, Node> = c
        .store()
        .nodes_by_ids(&ns, &fetch_ids)
        .await
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter_map(|n| n.id.clone().map(|id| (id, n)))
        .collect();
    let top_answers: Vec<Value> = top_ids
        .iter()
        .enumerate()
        .map(|(i, (id, prob))| {
            if let Some(n) = loaded.get(id) {
                json!({"rank": i + 1, "id": n.id, "label": n.label, "kind": n.kind, "body": n.body, "probability": prob})
            } else {
                json!({"rank": i + 1, "id": id, "probability": prob})
            }
        })
        .collect();

    let winner_label = loaded
        .get(&winner_id)
        .map(|n| n.label.clone())
        .unwrap_or_else(|| winner_id.clone());

    let effective_p = ra.effective_probability();
    let relies_on_tentative = ra.relies_on_tentative();
    let mut decision_ids = ra.round_decisions.clone();
    let mut call_stats = ra.call_stats.clone();
    let mut low_confidence_leads: Vec<Value> = Vec::new();
    let mut low_confidence_fallback = false;

    // Progressive low-confidence fallback: if Pass 1 (`confirmed` + `tentative >= min_tentative_p`)
    // returned `none`, and the namespace actually contains `low`-band (`0.30..min_tentative_p`)
    // proposed edges, run a widened second pass strictly to surface uncertain leads (never promoted
    // to `Confident`).
    if winner_id == "none" && c.include_tentative() {
        let min_tp = c.min_tentative_p() as f64;
        let low_min = epistia::DEFAULT_LOW_CONFIDENCE_MIN_P as f64;
        let has_low_band = c
            .store()
            .proposed_edges(&ns)
            .await
            .map_err(|e| e.to_string())?
            .iter()
            .any(|e| e.judge_p.is_some_and(|p| p >= low_min && p < min_tp));
        if has_low_band {
            let low_opts = ReasonOpts {
                margin,
                as_of: as_of.map(str::to_string),
                min_tentative_p: Some(epistia::DEFAULT_LOW_CONFIDENCE_MIN_P),
                layers: layers.map(|ls| ls.to_vec()),
                ..Default::default()
            };
            let ra2_opt = match c
                .reason_with_kind(
                    query,
                    low_opts,
                    funnel.unwrap_or(20).clamp(1, 100),
                    hops.unwrap_or(1).clamp(1, 4),
                    node_kind,
                )
                .await
            {
                Ok(r) => Some(r),
                Err(epistia::Error::NoCandidates) => None,
                Err(e) => return Err(e.to_string()),
            };
            if let Some(ra2) = ra2_opt {
                low_confidence_fallback = true;
                decision_ids.extend(ra2.round_decisions.iter().cloned());
                call_stats.extend(ra2.call_stats.iter().cloned());
                let mut r2: Vec<(&String, &f32)> = ra2.answer.probabilities.iter().collect();
                r2.sort_by(|a, b| b.1.total_cmp(a.1));
                let lead_ids: Vec<(String, f32)> = r2
                    .into_iter()
                    .filter(|(id, prob)| id.as_str() != "none" && **prob >= 0.15)
                    .take(3)
                    .map(|(id, &p)| (id.clone(), p))
                    .collect();
                if !lead_ids.is_empty() {
                    let fetch2: Vec<String> = lead_ids.iter().map(|(id, _)| id.clone()).collect();
                    let loaded2: HashMap<String, Node> = c
                        .store()
                        .nodes_by_ids(&ns, &fetch2)
                        .await
                        .map_err(|e| e.to_string())?
                        .into_iter()
                        .filter_map(|n| n.id.clone().map(|id| (id, n)))
                        .collect();
                    let eff2 = ra2.effective_probability();
                    for (rank, (id, prob)) in lead_ids.into_iter().enumerate() {
                        let eff_item = epistia::combine_answer_and_path_p(
                            prob,
                            ra2.provenance.min_edge_p,
                            ra2.provenance.path_p,
                        );
                        if let Some(n) = loaded2.get(&id) {
                            low_confidence_leads.push(json!({
                                "rank": rank + 1,
                                "id": n.id,
                                "label": n.label,
                                "kind": n.kind,
                                "body": n.body,
                                "answer_p": prob,
                                "effective_p": eff_item.min(eff2),
                                "min_edge_p": ra2.provenance.min_edge_p,
                                "certainty": "low_confidence",
                            }));
                        }
                    }
                }
            }
        }
    }

    let (status, reason) = if winner_id == "none" {
        if !low_confidence_leads.is_empty() {
            let lead_names: Vec<&str> = low_confidence_leads
                .iter()
                .filter_map(|v| v["label"].as_str())
                .collect();
            (
                AskStatus::Uncertain,
                format!(
                    "No confirmed or tentative candidate answered '{query}' (p_none={p_none:.3}); low-confidence fallback (edges p >= {:.2}) surfaced uncertain lead(s): {}.",
                    epistia::DEFAULT_LOW_CONFIDENCE_MIN_P,
                    lead_names.join(", ")
                ),
            )
        } else if ra.answer.gate == Gate::Accepted {
            (
                AskStatus::NoneRelevant,
                format!("No candidate answered '{query}' (p_none={p_none:.3}, margin={:.3}).", ra.answer.margin),
            )
        } else {
            (
                AskStatus::Uncertain,
                format!(
                    "Uncertain whether any candidate answers '{query}' (p_none={p_none:.3}, margin={:.3} < {margin:.2}).",
                    ra.answer.margin
                ),
            )
        }
    } else if ra.answer.gate == Gate::BelowMargin {
        (
            AskStatus::Uncertain,
            format!(
                "Top candidate '{winner_label}' fell below margin ({:.3} < {margin:.2}, p_none={p_none:.3}).",
                ra.answer.margin
            ),
        )
    } else if relies_on_tentative {
        (
            AskStatus::Uncertain,
            format!(
                "Tentatively selected '{winner_label}' (answer_p={:.3}, min_edge_p={:.3}, effective_p={effective_p:.3}): supported only by tentative edge(s).",
                ra.answer.probability,
                ra.provenance.min_edge_p.unwrap_or(effective_p)
            ),
        )
    } else {
        (
            AskStatus::Confident,
            format!(
                "Selected '{winner_label}' (p={:.3}, margin={:.3}, p_none={p_none:.3}).",
                ra.answer.probability, ra.answer.margin
            ),
        )
    };

    let certainty = if winner_id == "none" {
        if !low_confidence_leads.is_empty() { "low_confidence" } else { "none" }
    } else if relies_on_tentative {
        "tentative"
    } else if ra.answer.gate == Gate::BelowMargin {
        "uncertain"
    } else {
        "confirmed"
    };

    Ok(AskResult {
        namespace: ns,
        plan: plan.clone(),
        status,
        reason,
        data: json!({
            "query": query,
            "winner_id": winner_id,
            "winner": loaded.get(&winner_id).map(|n| json!({"id": n.id, "label": n.label, "kind": n.kind, "body": n.body})),
            "top_answers": top_answers,
            "probability": ra.answer.probability,
            "effective_probability": effective_p,
            "min_edge_p": ra.provenance.min_edge_p,
            "tentative_edge_ids": ra.provenance.tentative_edge_ids,
            "certainty": certainty,
            "low_confidence_fallback": low_confidence_fallback,
            "low_confidence_leads": low_confidence_leads,
            "p_none": p_none,
            "margin": ra.answer.margin,
            "margin_threshold": margin,
            "gate": gate_str(ra.answer.gate),
            "rounds": ra.rounds,
            "pruned_count": ra.pruned.len(),
        }),
        counterexamples: Vec::new(),
        subject_checks: Vec::new(),
        decision_ids,
        source_spans: Vec::new(),
        telemetry: telemetry_json(&call_stats, t0.elapsed().as_millis() as u64),
        narration: None,
    })
}

const LIST_DEFAULT_MAX_CANDIDATES: usize = 25;
const LIST_MAX_CANDIDATES_CAP: usize = 50;
const LIST_FRONTIER_MAX_NODES: usize = 20;
const LIST_BEAM_WIDTH: usize = 6;
const LIST_BRIDGE_MIN_PROB: f32 = 0.35;

fn substitute_subject(template: &str, label: &str) -> String {
    if epistia::reason::atomic_guard(label).is_err() {
        let clean = label.replace('"', "'");
        template.replace("{subject}", &format!("\"{clean}\""))
    } else {
        template.replace("{subject}", label)
    }
}

fn truncate_body_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in s.chars().enumerate() {
        if idx >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

#[allow(clippy::too_many_arguments)]
async fn exec_list_matching(
    c: &Epistia,
    plan: &QueryPlan,
    search_query: &str,
    predicate_template: &str,
    node_kind: Option<&str>,
    props: &[PropCondition],
    max_candidates: Option<usize>,
    max_hops: Option<u8>,
    margin: f32,
    as_of: Option<&str>,
    layers: Option<&[String]>,
    t0: Instant,
) -> Result<AskResult, String> {
    let ns = c.namespace().to_string();
    let layers_vec = layers.map(|ls| ls.to_vec());
    let max_cands = max_candidates
        .unwrap_or(LIST_DEFAULT_MAX_CANDIDATES)
        .clamp(1, LIST_MAX_CANDIDATES_CAP);
    let max_h = max_hops.unwrap_or(2).clamp(1, 3);
    let effective_kind = node_kind
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("topic");

    // Step 0: Anchor discovery (exact label matches + top-5 hybrid/text recall, 0 judge calls).
    let exact_search_raw = c
        .find_exact_label_matches(search_query, 6)
        .await
        .map_err(|e| e.to_string())?;
    let exact_search = filter_exact_by_layers(c, exact_search_raw, layers).await;
    let recall_opts = if c.embedder().is_some() {
        RecallOpts::hybrid(12).layers_opt(layers_vec.clone())
    } else {
        RecallOpts::text_only(12).layers_opt(layers_vec.clone())
    };
    let recall_hits = c
        .recall(search_query, recall_opts)
        .await
        .map_err(|e| e.to_string())?;

    let mut anchor_ids: Vec<String> = Vec::new();
    let mut anchor_seen: HashSet<String> = HashSet::new();
    for (id, _) in &exact_search {
        if anchor_seen.insert(id.clone()) {
            anchor_ids.push(id.clone());
        }
    }
    let sq_tokens: Vec<String> = search_query
        .split(|ch: char| !ch.is_alphanumeric())
        .map(|t| t.to_ascii_lowercase())
        .filter(|t| t.len() >= 3)
        .collect();
    for h in recall_hits.iter().take(6) {
        if anchor_ids.len() >= 8 {
            break;
        }
        // When exact anchors already matched, only add recall hits that are topic-role
        // label variants (e.g. `gpt-4o-mini-2024-07-18` alongside `GPT-4o-mini`) so
        // document/claim bridges like `Table 1` are cleanly gated by Judge-Guided Hop 2!
        let include = if exact_search.is_empty() {
            anchor_ids.len() < 5
        } else {
            let lbl_low = h.label.to_ascii_lowercase();
            epistia::structural_role(&h.kind) == "topic"
                && sq_tokens.iter().any(|t| lbl_low.contains(t.as_str()))
        };
        if include && anchor_seen.insert(h.id.clone()) {
            anchor_ids.push(h.id.clone());
        }
    }

    // Identify exact object anchors from the predicate (outside `{subject}`) so we never
    // test `"LOCOMO benchmark was evaluated on LOCOMO benchmark"` as a subject candidate.
    let pred_obj = predicate_template.replace("{subject}", " ");
    let mut object_anchors: HashSet<String> = c
        .find_exact_label_matches(&pred_obj, 6)
        .await
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    let sq_norm = search_query.trim().to_ascii_lowercase();
    for (id, lbl) in &exact_search {
        if lbl.trim().to_ascii_lowercase() == sq_norm {
            object_anchors.insert(id.clone());
        }
    }

    if anchor_ids.is_empty() && recall_hits.is_empty() {
        return Ok(AskResult {
            namespace: ns.clone(),
            plan: plan.clone(),
            status: AskStatus::NoEvidence,
            reason: format!(
                "No candidate nodes matched '{search_query}' in namespace '{ns}' (open-world caveat: absence in the graph does not prove none exist)."
            ),
            data: json!({
                "search_query": search_query,
                "predicate_template": predicate_template,
                "matches": [],
                "uncertain": [],
                "non_matches_count": 0,
                "candidates_discovered": 0,
                "candidates_checked": 0,
                "truncated": false,
                "hops_explored": 0,
                "bridges_followed": [],
                "margin_threshold": margin,
                "open_world_caveat": true,
            }),
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: Vec::new(),
            source_spans: Vec::new(),
            telemetry: telemetry_json(&[], t0.elapsed().as_millis() as u64),
            narration: None,
        });
    }

    // Precompute PPR from anchors (fast in-memory, < 2ms) to rank frontier & candidates.
    let ppr_scores: HashMap<String, f64> = if !anchor_ids.is_empty() {
        c.ppr(
            PprOpts::from(&anchor_ids)
                .damping(0.50)
                .top_k(60)
                .use_specificity(true)
                .bidirectional(true)
                .as_of_opt(as_of.map(str::to_string))
                .layers_opt(layers_vec.clone()),
        )
        .await
        .map_err(|e| e.to_string())?
        .hits
        .into_iter()
        .map(|h| (h.id, h.score))
        .collect()
    } else {
        HashMap::new()
    };

    // Step 1: Bidirectional Hop 1 expansion around anchors (includes topic, claim & document bridges!).
    let mut visited_expanded: HashSet<String> = anchor_ids.iter().cloned().collect();
    let mut discovered_hop: HashMap<String, u8> = HashMap::new();
    let mut priority_edge_ids: Vec<String> = Vec::new();
    let mut priority_edge_seen: HashSet<String> = HashSet::new();
    let mut current_frontier: Vec<String> = Vec::new();
    let mut frontier_edges_map: HashMap<String, Vec<(String, String, String)>> = HashMap::new();
    let mut hops_explored: u8 = 0;

    if !anchor_ids.is_empty() {
        let sub1 = c
            .expand(
                ExpandOpts::from(&anchor_ids)
                    .hops(1)
                    .bidirectional(true)
                    .as_of_opt(as_of.map(str::to_string))
                    .layers_opt(layers_vec.clone()),
            )
            .await
            .map_err(|e| e.to_string())?;
        hops_explored = 1;
        for sn in &sub1.nodes {
            if !visited_expanded.contains(&sn.id) && discovered_hop.insert(sn.id.clone(), 1).is_none() {
                current_frontier.push(sn.id.clone());
            }
        }
        for e in &sub1.edges {
            if priority_edge_seen.insert(e.id.clone()) {
                priority_edge_ids.push(e.id.clone());
            }
            frontier_edges_map
                .entry(e.src.clone())
                .or_default()
                .push((e.src.clone(), e.rel_id.clone(), e.dst.clone()));
            frontier_edges_map
                .entry(e.dst.clone())
                .or_default()
                .push((e.src.clone(), e.rel_id.clone(), e.dst.clone()));
        }
    }

    // Step 2: Judge-Guided Multi-Hop Beam Expansion (hop 1 -> max_h).
    // Only asks the judge to score frontier nodes that genuinely have unvisited next-hop neighbors!
    let mut all_stats: Vec<JudgeCallStats> = Vec::new();
    let mut decision_ids: Vec<String> = Vec::new();
    let mut seen_dids: HashSet<String> = HashSet::new();
    let mut bridges_followed: Vec<Value> = Vec::new();
    let predicate_desc = predicate_template.replace("{subject}", "a subject");

    for hop in 1..max_h {
        if current_frontier.is_empty() || c.judge_provider().is_none() {
            break;
        }
        // Probe next hop locally (<1ms SQLite) to find which frontier nodes actually lead
        // to NEW unvisited nodes — skip dead-end leaves without wasting judge questions!
        let probe = c
            .expand(
                ExpandOpts::from(&current_frontier)
                    .hops(1)
                    .bidirectional(true)
                    .as_of_opt(as_of.map(str::to_string))
                    .layers_opt(layers_vec.clone()),
            )
            .await
            .map_err(|e| e.to_string())?;
        let mut expandable_set: HashSet<String> = HashSet::new();
        let frontier_set: HashSet<&str> = current_frontier.iter().map(String::as_str).collect();
        for e in &probe.edges {
            let src_in = frontier_set.contains(e.src.as_str());
            let dst_in = frontier_set.contains(e.dst.as_str());
            if src_in && !visited_expanded.contains(&e.dst) && !discovered_hop.contains_key(&e.dst) {
                expandable_set.insert(e.src.clone());
            }
            if dst_in && !visited_expanded.contains(&e.src) && !discovered_hop.contains_key(&e.src) {
                expandable_set.insert(e.dst.clone());
            }
        }
        if expandable_set.is_empty() {
            break;
        }

        // Pre-rank expandable frontier with PPR (keeping top LIST_FRONTIER_MAX_NODES).
        let mut expandable: Vec<String> = expandable_set.into_iter().collect();
        expandable.sort_by(|a, b| {
            let sa = ppr_scores.get(a).copied().unwrap_or(0.0);
            let sb = ppr_scores.get(b).copied().unwrap_or(0.0);
            sb.total_cmp(&sa)
        });
        expandable.truncate(LIST_FRONTIER_MAX_NODES);

        let mut f_node_ids: HashSet<String> = expandable.iter().cloned().collect();
        let mut f_rel_ids: HashSet<String> = HashSet::new();
        let mut f_triples_raw: Vec<(String, String, String)> = Vec::new();
        let mut f_triple_seen: HashSet<(String, String, String)> = HashSet::new();
        for fid in &expandable {
            if let Some(es) = frontier_edges_map.get(fid) {
                for (s, r, d) in es.iter().take(4) {
                    if f_triple_seen.insert((s.clone(), r.clone(), d.clone())) {
                        f_node_ids.insert(s.clone());
                        f_node_ids.insert(d.clone());
                        f_rel_ids.insert(r.clone());
                        f_triples_raw.push((s.clone(), r.clone(), d.clone()));
                    }
                }
            }
        }
        f_triples_raw.truncate(40);

        let f_nodes_vec: Vec<String> = f_node_ids.into_iter().collect();
        let f_nodes_map: HashMap<String, Node> = c
            .store()
            .nodes_by_ids(&ns, &f_nodes_vec)
            .await
            .map_err(|e| e.to_string())?
            .into_iter()
            .filter_map(|n| n.id.clone().map(|id| (id, n)))
            .collect();
        let f_rels_vec: Vec<String> = f_rel_ids.into_iter().collect();
        let f_rels_map: HashMap<String, Node> = c
            .store()
            .nodes_by_ids(&ns, &f_rels_vec)
            .await
            .map_err(|e| e.to_string())?
            .into_iter()
            .filter_map(|n| n.id.clone().map(|id| (id, n)))
            .collect();

        let state_nodes: Vec<Value> = expandable
            .iter()
            .filter_map(|id| f_nodes_map.get(id))
            .map(|n| {
                json!({
                    "label": n.label,
                    "kind": n.kind,
                    "body": truncate_body_chars(&n.body, 220),
                })
            })
            .collect();
        let state_edges: Vec<Value> = f_triples_raw
            .iter()
            .map(|(s, r, d)| {
                let sl = f_nodes_map.get(s).map(|n| n.label.as_str()).unwrap_or(s);
                let rl = f_rels_map.get(r).map(|n| n.label.as_str()).unwrap_or("");
                let dl = f_nodes_map.get(d).map(|n| n.label.as_str()).unwrap_or(d);
                json!(format!("{sl} --[{rl}]--> {dl}"))
            })
            .collect();
        let frontier_state = json!({
            "query_context": search_query,
            "target_predicate": predicate_desc,
            "frontier_nodes": state_nodes,
            "connecting_edges": state_edges,
        });

        let mut questions = Questions::new();
        let mut indexed_frontier: Vec<(String, String, String)> = Vec::new();
        for fid in &expandable {
            if let Some(n) = f_nodes_map.get(fid) {
                let qid = format!("f_{}", indexed_frontier.len());
                questions = questions.noul(
                    qid,
                    format!(
                        "Judging ONLY from the state, is \"{}\" relevant as a matching subject or as a useful intermediate bridge to find subjects where \"{}\" holds?",
                        n.label, predicate_desc
                    ),
                );
                indexed_frontier.push((fid.clone(), n.label.clone(), n.kind.clone()));
            }
        }
        if indexed_frontier.is_empty() {
            break;
        }

        let jud = c
            .judge_with(frontier_state.clone(), questions, ReasonOpts { margin, ..Default::default() })
            .await
            .map_err(|e| e.to_string())?;
        if let Some(did) = &jud.decision_id {
            if seen_dids.insert(did.clone()) {
                decision_ids.push(did.clone());
            }
        }
        all_stats.push(JudgeCallStats {
            decision_id: jud.decision_id.clone(),
            qtype: "noul".into(),
            duration_ms: jud.duration_ms,
            state_bytes: frontier_state.to_string().len(),
            request_bytes: jud.raw_request.len(),
            input_tokens: jud.usage.input_tokens,
            retried: jud.retried,
        });

        let mut scored_bridges: Vec<(String, String, String, f32)> = Vec::new();
        for (idx, (fid, lbl, knd)) in indexed_frontier.into_iter().enumerate() {
            let qid = format!("f_{idx}");
            let p_rel = jud
                .answers
                .get(&qid)
                .and_then(|a| a.probabilities.get("true").copied())
                .unwrap_or(0.0);
            if p_rel >= LIST_BRIDGE_MIN_PROB {
                scored_bridges.push((fid, lbl, knd, p_rel));
            }
        }
        scored_bridges.sort_by(|a, b| b.3.total_cmp(&a.3));
        scored_bridges.truncate(LIST_BEAM_WIDTH);
        if scored_bridges.is_empty() {
            break;
        }

        let bridge_ids: Vec<String> = scored_bridges.iter().map(|(id, _, _, _)| id.clone()).collect();
        for (id, lbl, knd, p_rel) in &scored_bridges {
            visited_expanded.insert(id.clone());
            bridges_followed.push(json!({
                "id": id,
                "label": lbl,
                "kind": knd,
                "hop": hop,
                "p_relevant": (*p_rel * 1000.0).round() / 1000.0,
            }));
        }

        let sub_next = c
            .expand(
                ExpandOpts::from(&bridge_ids)
                    .hops(1)
                    .bidirectional(true)
                    .as_of_opt(as_of.map(str::to_string))
                    .layers_opt(layers_vec.clone()),
            )
            .await
            .map_err(|e| e.to_string())?;
        hops_explored = hop + 1;
        let mut next_frontier: Vec<String> = Vec::new();
        for sn in &sub_next.nodes {
            if !visited_expanded.contains(&sn.id)
                && discovered_hop.insert(sn.id.clone(), hop + 1).is_none()
            {
                next_frontier.push(sn.id.clone());
            }
        }
        for e in &sub_next.edges {
            if priority_edge_seen.insert(e.id.clone()) {
                priority_edge_ids.push(e.id.clone());
            }
            frontier_edges_map
                .entry(e.src.clone())
                .or_default()
                .push((e.src.clone(), e.rel_id.clone(), e.dst.clone()));
            frontier_edges_map
                .entry(e.dst.clone())
                .or_default()
                .push((e.src.clone(), e.rel_id.clone(), e.dst.clone()));
        }
        current_frontier = next_frontier;
    }

    // Step 3: Assemble & rank candidate pool (hops + PPR + direct recall), filtered by structural kind.
    let mut cand_id_set: HashSet<String> = HashSet::new();
    for id in discovered_hop.keys() {
        cand_id_set.insert(id.clone());
    }
    for id in ppr_scores.keys() {
        cand_id_set.insert(id.clone());
    }
    for h in &recall_hits {
        cand_id_set.insert(h.id.clone());
    }
    // Exclude exact object anchors so we never test the anchor object as its own subject.
    for obj_id in &object_anchors {
        cand_id_set.remove(obj_id);
    }

    let cand_id_vec: Vec<String> = cand_id_set.into_iter().collect();
    let loaded_nodes = c
        .store()
        .nodes_by_ids(&ns, &cand_id_vec)
        .await
        .map_err(|e| e.to_string())?;

    let recall_rank_map: HashMap<String, usize> = recall_hits
        .iter()
        .enumerate()
        .map(|(i, h)| (h.id.clone(), i))
        .collect();

    let mut filtered_cands: Vec<(Node, u8, f64, usize)> = loaded_nodes
        .into_iter()
        .filter(|n| {
            layer_allowed(&n.layer, layers)
                && epistia::kind_matches_filter(&n.kind, effective_kind)
                && matches_prop_conditions(&n.props, props)
        })
        .map(|n| {
            let id = n.id.clone().unwrap_or_default();
            let hop_d = discovered_hop.get(&id).copied().unwrap_or(99);
            let ppr_s = ppr_scores.get(&id).copied().unwrap_or(0.0);
            let rec_r = recall_rank_map.get(&id).copied().unwrap_or(usize::MAX);
            (n, hop_d, ppr_s, rec_r)
        })
        .collect();

    filtered_cands.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    let candidates_discovered = filtered_cands.len();
    filtered_cands.truncate(max_cands);
    let truncated = candidates_discovered > filtered_cands.len();

    if filtered_cands.is_empty() {
        return Ok(AskResult {
            namespace: ns.clone(),
            plan: plan.clone(),
            status: AskStatus::NoEvidence,
            reason: format!(
                "No '{effective_kind}' candidates were found for '{search_query}' in namespace '{ns}' (open-world caveat: absence in the graph does not prove none exist)."
            ),
            data: json!({
                "search_query": search_query,
                "predicate_template": predicate_template,
                "matches": [],
                "uncertain": [],
                "non_matches_count": 0,
                "candidates_discovered": 0,
                "candidates_checked": 0,
                "truncated": false,
                "hops_explored": hops_explored,
                "bridges_followed": bridges_followed,
                "margin_threshold": margin,
                "open_world_caveat": true,
            }),
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids,
            source_spans: Vec::new(),
            telemetry: telemetry_json(&all_stats, t0.elapsed().as_millis() as u64),
            narration: None,
        });
    }

    // Step 4: Final C1-batched entailment with bridge edges prioritized!
    let mut node_meta_by_id: HashMap<String, (String, String, u8)> = HashMap::new();
    let mut claims: Vec<(String, String)> = Vec::with_capacity(filtered_cands.len());
    for (n, hop_d, _, _) in &filtered_cands {
        let id = n.id.clone().unwrap_or_default();
        node_meta_by_id.insert(id.clone(), (n.label.clone(), n.kind.clone(), *hop_d));
        claims.push((id, substitute_subject(predicate_template, &n.label)));
    }

    let opts = ReasonOpts {
        margin,
        as_of: as_of.map(str::to_string),
        layers: layers_vec,
        ..Default::default()
    };
    let (checks, final_stats) = c
        .entail_claims_batch_focused(&claims, 1, &priority_edge_ids, opts)
        .await
        .map_err(|e| e.to_string())?;
    all_stats.extend(final_stats);

    let mut verdicts: Vec<SubjectVerdict> = Vec::with_capacity(checks.len());
    let mut matches: Vec<Value> = Vec::new();
    let mut uncertain: Vec<Value> = Vec::new();
    let mut non_matches_count: usize = 0;

    for ch in checks {
        if let Some(did) = &ch.decision_id {
            if seen_dids.insert(did.clone()) {
                decision_ids.push(did.clone());
            }
        }
        let (label, kind, hop_d) = node_meta_by_id
            .get(&ch.subject_id)
            .cloned()
            .unwrap_or_else(|| (ch.subject_id.clone(), String::new(), 99));
        let p_true = ch.answer.probabilities.get("true").copied().unwrap_or(0.0);
        let st = if ch.answer.gate == Gate::BelowMargin {
            uncertain.push(json!({
                "node_id": ch.subject_id,
                "label": label,
                "kind": kind,
                "claim": ch.claim,
                "p_true": p_true,
                "margin": ch.answer.margin,
                "certainty": if p_true >= 0.50 { "tentative" } else { "low_confidence" },
                "hop": if hop_d < 99 { Value::from(hop_d) } else { Value::Null },
            }));
            "uncertain"
        } else if p_true > 0.5 {
            matches.push(json!({
                "node_id": ch.subject_id,
                "label": label,
                "kind": kind,
                "claim": ch.claim,
                "p_true": p_true,
                "margin": ch.answer.margin,
                "certainty": "confirmed",
                "hop": if hop_d < 99 { Value::from(hop_d) } else { Value::Null },
            }));
            "supported"
        } else {
            non_matches_count += 1;
            "refuted"
        };
        verdicts.push(SubjectVerdict {
            node_id: ch.subject_id,
            label,
            claim: ch.claim,
            status: st.to_string(),
            p_true,
            margin: ch.answer.margin,
            gate: gate_str(ch.answer.gate).to_string(),
            decision_id: ch.decision_id,
        });
    }

    matches.sort_by(|a, b| {
        b["p_true"]
            .as_f64()
            .unwrap_or(0.0)
            .total_cmp(&a["p_true"].as_f64().unwrap_or(0.0))
    });
    uncertain.sort_by(|a, b| {
        b["p_true"]
            .as_f64()
            .unwrap_or(0.0)
            .total_cmp(&a["p_true"].as_f64().unwrap_or(0.0))
    });

    let checked = verdicts.len();
    let trunc_note = if truncated {
        format!(" (truncated from {candidates_discovered} discovered candidates)")
    } else {
        String::new()
    };
    let (status, reason) = if !matches.is_empty() {
        let match_labels: Vec<&str> = matches
            .iter()
            .filter_map(|m| m["label"].as_str())
            .collect();
        let unc_part = if uncertain.is_empty() {
            String::new()
        } else {
            format!(" and {} uncertain", uncertain.len())
        };
        (
            AskStatus::Confident,
            format!(
                "Found {} matching node(s){unc_part} among {checked} checked candidates{trunc_note} in namespace '{ns}': {} (open-world caveat: unrecorded entities may exist).",
                matches.len(),
                match_labels.join(", ")
            ),
        )
    } else if !uncertain.is_empty() {
        let unc_labels: Vec<&str> = uncertain
            .iter()
            .filter_map(|u| u["label"].as_str())
            .collect();
        (
            AskStatus::Uncertain,
            format!(
                "No candidate met the decision margin ({margin:.2}) among {checked} checked candidates{trunc_note}, but {} fell in the uncertain band: {}.",
                uncertain.len(),
                unc_labels.join(", ")
            ),
        )
    } else {
        (
            AskStatus::NoneRelevant,
            format!(
                "No matching nodes found among {checked} checked candidates{trunc_note} in namespace '{ns}' (open-world caveat: absence in the graph does not prove none exist)."
            ),
        )
    };

    Ok(AskResult {
        namespace: ns,
        plan: plan.clone(),
        status,
        reason,
        data: json!({
            "search_query": search_query,
            "predicate_template": predicate_template,
            "matches": matches,
            "uncertain": uncertain,
            "non_matches_count": non_matches_count,
            "candidates_discovered": candidates_discovered,
            "candidates_checked": checked,
            "truncated": truncated,
            "hops_explored": hops_explored,
            "bridges_followed": bridges_followed,
            "margin_threshold": margin,
            "open_world_caveat": true,
        }),
        counterexamples: Vec::new(),
        subject_checks: verdicts,
        decision_ids,
        source_spans: Vec::new(),
        telemetry: telemetry_json(&all_stats, t0.elapsed().as_millis() as u64),
        narration: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistia::{Edge, Node};

    #[tokio::test]
    async fn build_claim_state_preserves_two_hop_bridge_and_excludes_disconnected() {
        let db = Epistia::builder()
            .sqlite(":memory:")
            .namespace("two_hop_test")
            .build()
            .await
            .expect("open in-memory db");

        let sys_a = db
            .add_node(Node::new("topic", "SysAlpha", "Memory framework Alpha."))
            .await
            .unwrap();
        let sub_a = db
            .add_node(Node::new("topic", "Alpha Design", "Internal indexing module of Alpha."))
            .await
            .unwrap();
        let tech_a = db
            .add_node(Node::new("topic", "OccurrenceMatrix", "Sparse passage-entity matrix."))
            .await
            .unwrap();
        let sys_b = db
            .add_node(Node::new("topic", "SysBeta", "Unrelated framework Beta."))
            .await
            .unwrap();
        let tech_b = db
            .add_node(Node::new("topic", "QuantumCache", "Exotic cache used only by Beta."))
            .await
            .unwrap();
        let r_has = db
            .add_node(Node::new("relation", "consists_of", "System consists of module."))
            .await
            .unwrap();
        let r_uses = db
            .add_node(Node::new("relation", "uses", "Entity uses technique."))
            .await
            .unwrap();

        for (s, r, d) in [(&sys_a, &r_has, &sub_a), (&sub_a, &r_uses, &tech_a), (&sys_b, &r_uses, &tech_b)] {
            let mut edge = Edge::proposed(s, r, d);
            edge.status = epistia::EdgeStatus::Confirmed;
            edge.weight = 0.95;
            db.add_edge(edge).await.unwrap();
        }

        // 1) Genuine 2-hop claim (`SysAlpha -> Alpha Design -> OccurrenceMatrix`):
        //    Must NOT mark disconnected and MUST include the bridging node `Alpha Design` + both edges!
        let (state_ok, _, edge_cnt, _, _) = build_claim_state(
            &db,
            "SysAlpha uses OccurrenceMatrix",
            None,
            None,
        )
        .await
        .expect("build_claim_state ok")
        .expect("state present");
        assert!(edge_cnt >= 2, "expected both 2-hop edges in state, got {edge_cnt}");
        let nodes_str = state_ok["nodes"].to_string();
        assert!(
            nodes_str.contains("Alpha Design") && nodes_str.contains("OccurrenceMatrix"),
            "expected bridge node and 2-hop target in state: {nodes_str}"
        );
        if let Some(conn) = state_ok.get("entity_connectivity") {
            assert_eq!(conn["connected_in_graph"], json!(true));
        }

        // 2) Adversarial cross-system swap (`SysAlpha uses QuantumCache`):
        //    No 1-hop or 2-hop path exists -> MUST still flag `connected_in_graph: false`!
        let (state_bad, _, _, _, _) = build_claim_state(
            &db,
            "SysAlpha uses QuantumCache",
            None,
            None,
        )
        .await
        .expect("build_claim_state bad")
        .expect("state present");
        assert_eq!(
            state_bad["entity_connectivity"]["connected_in_graph"],
            json!(false),
            "disconnected entity must remain flagged: {}",
            state_bad
        );
    }

    #[test]
    fn expand_quote_preserves_markdown_table_header_and_heading() {
        let doc = concat!(
            "# Alpha Paper\n\n",
            "## Introduction\n",
            "Alpha is a retrieval architecture.\n\n",
            "## Evaluation Results\n",
            "Table 4: QA performance across benchmarks.\n\n",
            "| Method | BenchX-F1 | BenchY-F1 |\n",
            "| --- | --- | --- |\n",
            "| None | 20.1 | 30.0 |\n",
            "| Dense | 24.5 | 38.2 |\n",
            "| Sparse | 25.0 | 39.1 |\n",
            "| Hybrid | 26.2 | 41.0 |\n",
            "| Rerank | 27.1 | 42.3 |\n",
            "| Alpha | 31.4 | 59.5 |\n",
            "| BaselineX | 30.5 | 45.1 |\n\n",
            "We compare Alpha and BaselineX on BenchY in Table 4 above.\n"
        );
        let bare_row = "| Alpha | 31.4 | 59.5 |";
        let (expanded, section) =
            expand_quote_with_context(doc, bare_row, 1600).expect("quote found");
        assert!(
            expanded.contains("| Method | BenchX-F1 | BenchY-F1 |"),
            "must preserve Markdown table header: {expanded}"
        );
        assert!(
            expanded.contains("Table 4: QA performance"),
            "must preserve preceding table caption: {expanded}"
        );
        assert!(
            expanded.contains("| BaselineX | 30.5 | 45.1 |"),
            "must include neighboring comparison row: {expanded}"
        );
        assert_eq!(
            section.as_deref(),
            Some("Alpha Paper > Evaluation Results")
        );
    }

    #[test]
    fn multiterm_source_window_surfaces_ternary_table_and_paragraph() {
        let filler = "Background discussion on general systems without benchmark details.\n".repeat(40);
        let doc = format!(
            "# Alpha Study\n\n## Intro\nAlpha is introduced here.\n{filler}\n## Experiments\nTable 4: Main QA Results.\n| Method | BenchY |\n| --- | --- |\n| Alpha | 59.5 |\n| BaselineX | 45.1 |\n\nIn summary, Alpha beats BaselineX strongly on BenchY.\n"
        );
        let tokens = vec![
            "alpha".to_string(),
            "baselinex".to_string(),
            "benchy".to_string(),
        ];
        let wins = best_multiterm_source_windows(&doc, "paper://alpha", &tokens, 2, 1600);
        assert!(!wins.is_empty(), "expected multi-term window");
        assert_eq!(wins[0].0, 3, "top window should match all 3 claim tokens");
        let txt = wins[0].1["text"].as_str().unwrap();
        assert!(txt.contains("59.5") && txt.contains("45.1"), "expected table values in window: {txt}");
        assert_eq!(
            wins[0].1["section"].as_str(),
            Some("Alpha Study > Experiments")
        );
    }
}
