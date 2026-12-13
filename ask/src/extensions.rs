//! Extensions to `epistia-ask` execution:
//! - Pure-Rust `PropCondition` evaluator (`matches_prop_conditions`)
//! - `QueryPlan::EvidencePack` (`fast` 0-LLM/0-Judge vs `verified` Judge-filtered)
//! - `SymbolicKind::Traverse` (`neighborhood`, `reachable`, `path_between`)
//! - `QueryPlan::CrossLayerContradictions` (layer-vs-layer calibrated conflict scan)
//! - `QueryPlan::BatchAtomicClaims` (bounded-parallel focused claim verification)
//! - `SymbolicKind::CheckInvariants` (declarative 0-LLM batch invariant rules)

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use epistia::{
    AnswerValue, EdgeStatus, Epistia, ExpandOpts, Gate, JudgeCallStats, Node, NodeFilter,
    PropFilter, Questions, ReasonOpts, RecallOpts, ResolvedEdgeRow,
};
use serde_json::{json, Value};

use crate::execute::{
    exec_atomic_claim_pub, gate_str_pub, layer_allowed_pub, telemetry_json_pub, AskResult,
    AskStatus,
};
use crate::plan::{BatchClaimItem, InvariantRule, PropCondition, QueryPlan};

/// Broad, non-exclusive relations skipped by default during cross-layer `same_src_rel`
/// contradiction pairing unless the caller explicitly whitelists them via `rel_labels`.
const NON_EXCLUSIVE_RELATIONS: &[&str] = &[
    "uses",
    "cites",
    "references",
    "mentions",
    "related_to",
    "associated_with",
    "evaluated_on",
    "outperforms",
    "compares",
    "compares_with",
    "contrasts_with",
    "describes",
    "enables",
    "supports",
    "includes",
    "contains",
    "part_of",
    "has_part",
    "member_of",
    "similar_to",
    "inspired_by",
    "depends_on",
];

// ---------------------------------------------------------------------------
// Shared `PropCondition` helpers (1-to-1 with SQLite/Postgres `PropFilter`)
// ---------------------------------------------------------------------------

pub fn prop_conditions_to_filters(props: &[PropCondition]) -> Result<Vec<PropFilter>, String> {
    let mut out = Vec::with_capacity(props.len());
    for p in props {
        let path = p.path.trim().to_string();
        let pf = match p.op.as_str() {
            "eq" => PropFilter::Eq(
                path,
                p.value
                    .clone()
                    .ok_or_else(|| "PropCondition op 'eq' requires value".to_string())?,
            ),
            "ne" => PropFilter::Ne(
                path,
                p.value
                    .clone()
                    .ok_or_else(|| "PropCondition op 'ne' requires value".to_string())?,
            ),
            "missing_or_eq" => PropFilter::MissingOrEq(
                path,
                p.value
                    .clone()
                    .ok_or_else(|| "PropCondition op 'missing_or_eq' requires value".to_string())?,
            ),
            "in" => {
                let arr = p
                    .value
                    .as_ref()
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "PropCondition op 'in' requires an array value".to_string())?;
                PropFilter::In(path, arr.clone())
            }
            "not_in" => {
                let arr = p
                    .value
                    .as_ref()
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        "PropCondition op 'not_in' requires an array value".to_string()
                    })?;
                PropFilter::NotIn(path, arr.clone())
            }
            "gte" => PropFilter::Gte(
                path,
                p.value
                    .clone()
                    .ok_or_else(|| "PropCondition op 'gte' requires value".to_string())?,
            ),
            "lte" => PropFilter::Lte(
                path,
                p.value
                    .clone()
                    .ok_or_else(|| "PropCondition op 'lte' requires value".to_string())?,
            ),
            "gt" => PropFilter::Gt(
                path,
                p.value
                    .clone()
                    .ok_or_else(|| "PropCondition op 'gt' requires value".to_string())?,
            ),
            "lt" => PropFilter::Lt(
                path,
                p.value
                    .clone()
                    .ok_or_else(|| "PropCondition op 'lt' requires value".to_string())?,
            ),
            "missing_or_lte" => PropFilter::MissingOrLte(
                path,
                p.value.clone().ok_or_else(|| {
                    "PropCondition op 'missing_or_lte' requires value".to_string()
                })?,
            ),
            "missing_or_gt" => PropFilter::MissingOrGt(
                path,
                p.value
                    .clone()
                    .ok_or_else(|| "PropCondition op 'missing_or_gt' requires value".to_string())?,
            ),
            "exists" => PropFilter::Exists(path),
            other => return Err(format!("unknown PropCondition op: '{other}'")),
        };
        out.push(pf);
    }
    Ok(out)
}

fn lookup_prop_path<'a>(props: &'a Value, path: &str) -> Option<&'a Value> {
    let trimmed = path.trim();
    let rel = trimmed.strip_prefix("$.").unwrap_or(trimmed);
    let mut cur = props;
    for seg in rel.split('.') {
        if seg.is_empty() {
            return None;
        }
        cur = cur.get(seg)?;
    }
    Some(cur)
}

fn json_ord(a: &Value, b: &Value) -> Option<std::cmp::Ordering> {
    match (a, b) {
        (Value::Number(na), Value::Number(nb)) => {
            na.as_f64().zip(nb.as_f64()).and_then(|(x, y)| x.partial_cmp(&y))
        }
        (Value::String(sa), Value::String(sb)) => Some(sa.cmp(sb)),
        (Value::Bool(ba), Value::Bool(bb)) => Some(ba.cmp(bb)),
        _ => None,
    }
}

fn json_eq_relaxed(a: &Value, b: &Value) -> bool {
    if a == b {
        return true;
    }
    if let (Value::Number(na), Value::Number(nb)) = (a, b) {
        if let (Some(fa), Some(fb)) = (na.as_f64(), nb.as_f64()) {
            return (fa - fb).abs() < 1e-12;
        }
    }
    false
}

/// Evaluate a slice of [`PropCondition`]s in pure Rust against a `node.props` JSON value.
pub fn matches_prop_conditions(props: &Option<Value>, conditions: &[PropCondition]) -> bool {
    if conditions.is_empty() {
        return true;
    }
    let null = Value::Null;
    let root = props.as_ref().unwrap_or(&null);
    for cond in conditions {
        let actual = lookup_prop_path(root, &cond.path);
        let ok = match cond.op.as_str() {
            "exists" => matches!(actual, Some(v) if !v.is_null()),
            "eq" => match (actual, cond.value.as_ref()) {
                (Some(a), Some(b)) => json_eq_relaxed(a, b),
                _ => false,
            },
            "ne" => match (actual, cond.value.as_ref()) {
                (None, Some(b)) | (Some(Value::Null), Some(b)) => !b.is_null(),
                (Some(a), Some(b)) => !json_eq_relaxed(a, b),
                _ => false,
            },
            "missing_or_eq" => match (actual, cond.value.as_ref()) {
                (None, _) | (Some(Value::Null), _) => true,
                (Some(a), Some(b)) => json_eq_relaxed(a, b),
                _ => false,
            },
            "in" => match (actual, cond.value.as_ref().and_then(Value::as_array)) {
                (Some(a), Some(arr)) => arr.iter().any(|b| json_eq_relaxed(a, b)),
                _ => false,
            },
            "not_in" => match (actual, cond.value.as_ref().and_then(Value::as_array)) {
                (_, Some(arr)) if arr.is_empty() => true,
                (None, Some(arr)) | (Some(Value::Null), Some(arr)) => {
                    !arr.iter().any(Value::is_null)
                }
                (Some(a), Some(arr)) => !arr.iter().any(|b| json_eq_relaxed(a, b)),
                _ => false,
            },
            "gte" => match (actual, cond.value.as_ref()) {
                (Some(a), Some(b)) => matches!(
                    json_ord(a, b),
                    Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
                ),
                _ => false,
            },
            "lte" => match (actual, cond.value.as_ref()) {
                (Some(a), Some(b)) => matches!(
                    json_ord(a, b),
                    Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                ),
                _ => false,
            },
            "gt" => match (actual, cond.value.as_ref()) {
                (Some(a), Some(b)) => matches!(json_ord(a, b), Some(std::cmp::Ordering::Greater)),
                _ => false,
            },
            "lt" => match (actual, cond.value.as_ref()) {
                (Some(a), Some(b)) => matches!(json_ord(a, b), Some(std::cmp::Ordering::Less)),
                _ => false,
            },
            "missing_or_lte" => match (actual, cond.value.as_ref()) {
                (None, _) | (Some(Value::Null), _) => true,
                (Some(a), Some(b)) => matches!(
                    json_ord(a, b),
                    Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                ),
                _ => false,
            },
            "missing_or_gt" => match (actual, cond.value.as_ref()) {
                (None, _) | (Some(Value::Null), _) => true,
                (Some(a), Some(b)) => matches!(json_ord(a, b), Some(std::cmp::Ordering::Greater)),
                _ => false,
            },
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// 1. QueryPlan::EvidencePack (`fast` vs `verified`)
// ---------------------------------------------------------------------------

fn compact_materialization_summary(props: &Option<Value>) -> Option<Value> {
    let p = props.as_ref()?.as_object()?;
    let state = p.get("materialization_state").and_then(Value::as_str);
    let tier = p.get("triage_tier").and_then(Value::as_str);
    if state.is_none() && tier.is_none() {
        return None;
    }
    let mut out = serde_json::Map::new();
    if let Some(s) = state {
        out.insert("materialization_state".into(), json!(s));
    }
    if let Some(t) = tier {
        out.insert("triage_tier".into(), json!(t));
    }
    if let Some(src) = p.get("triage_source").and_then(Value::as_str) {
        out.insert("triage_source".into(), json!(src));
    }
    if let Some(tp) = p.get("triage_p").and_then(Value::as_f64) {
        out.insert("triage_p".into(), json!(tp));
    }
    if let Some(tr) = p.get("triage_reason").and_then(Value::as_str) {
        out.insert("triage_reason".into(), json!(tr));
    }
    if let Some(ml) = p.get("materialized_layer").and_then(Value::as_str) {
        out.insert("materialized_layer".into(), json!(ml));
    }
    Some(Value::Object(out))
}

fn build_unmaterialized_candidate(
    node: &Node,
    score: f32,
    has_overlay_layer: bool,
) -> Option<Value> {
    let p = node.props.as_ref()?.as_object()?;
    let state = p.get("materialization_state").and_then(Value::as_str);
    let tier = p.get("triage_tier").and_then(Value::as_str);

    // Never surface already materialized or out_of_scope nodes.
    if matches!(state, Some("materialized") | Some("out_of_scope"))
        || tier == Some("out_of_scope")
    {
        return None;
    }

    let is_deferred_or_pending = matches!(state, Some("deferred") | Some("pending"))
        || (state.is_none() && tier == Some("deferred"));
    let is_unclassified_base =
        state == Some("unclassified") && node.layer == "base" && has_overlay_layer;

    if !is_deferred_or_pending && !is_unclassified_base {
        return None;
    }

    let node_id = node.id.clone()?;
    let resolved_state = state.unwrap_or("deferred");
    let resolved_tier = tier.unwrap_or(if resolved_state == "pending" {
        "eager"
    } else {
        "deferred"
    });

    let mut obj = serde_json::Map::new();
    obj.insert("node_id".into(), json!(node_id));
    obj.insert("label".into(), json!(node.label));
    obj.insert("kind".into(), json!(node.kind));
    obj.insert("layer".into(), json!(node.layer));
    obj.insert(
        "score".into(),
        json!(((score as f64) * 10_000.0).round() / 10_000.0),
    );
    obj.insert("materialization_state".into(), json!(resolved_state));
    obj.insert("triage_tier".into(), json!(resolved_tier));
    if let Some(tp) = p.get("triage_p").and_then(Value::as_f64) {
        obj.insert("triage_p".into(), json!(tp));
    }
    if let Some(tr) = p.get("triage_reason").and_then(Value::as_str) {
        obj.insert("triage_reason".into(), json!(tr));
    }
    Some(Value::Object(obj))
}

#[allow(clippy::too_many_arguments)]
pub async fn exec_evidence_pack(
    c: &Epistia,
    plan: &QueryPlan,
    query: &str,
    mode: &str,
    node_kind: Option<&str>,
    props: &[PropCondition],
    top_k: Option<usize>,
    hops: Option<u8>,
    max_edges: Option<usize>,
    margin: f32,
    as_of: Option<&str>,
    known_at: Option<&str>,
    layers: Option<&[String]>,
    include_node_props: bool,
    surface_unmaterialized: bool,
    t0: Instant,
) -> Result<AskResult, String> {
    let ns = c.namespace().to_string();
    let mode_norm = mode.trim().to_ascii_lowercase();
    let verified = mode_norm == "verified";
    if verified && c.judge_provider().is_none() {
        return Err(
            "EvidencePack mode='verified' requires a configured judge; use mode='fast' for offline retrieval"
                .into(),
        );
    }

    let k = top_k.unwrap_or(12).clamp(1, 50);
    let h = hops.unwrap_or(1).min(2);
    let edge_cap = max_edges.unwrap_or(80).clamp(1, 400);
    let layers_vec = layers.map(|ls| ls.to_vec());

    // 1. Hybrid recall (or FTS5 text-only when no embedder is configured)
    let recall_limit = (k * 3).min(80);
    let mut recall_opts = if c.embedder().is_some() {
        RecallOpts::hybrid(recall_limit)
    } else {
        RecallOpts::text_only(recall_limit)
    };
    recall_opts = recall_opts
        .layers_opt(layers_vec.clone())
        .as_of_opt(as_of.map(str::to_string))
        .known_at_opt(known_at.map(str::to_string));
    let hits = c.recall(query, recall_opts).await.map_err(|e| e.to_string())?;

    if hits.is_empty() {
        let mut data = json!({
            "query": query,
            "mode": mode_norm,
            "seeds": [],
            "nodes": [],
            "edges": [],
        });
        if surface_unmaterialized {
            data["unmaterialized_candidates"] = json!([]);
        }
        return Ok(AskResult {
            namespace: ns.clone(),
            plan: plan.clone(),
            status: AskStatus::NoEvidence,
            reason: format!("No nodes matched evidence query '{query}' in namespace '{ns}'."),
            data,
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: Vec::new(),
            source_spans: Vec::new(),
            telemetry: telemetry_json_pub(&[], t0.elapsed().as_millis() as u64),
            narration: None,
        });
    }

    let hit_ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
    let hit_scores: HashMap<String, f32> = hits.iter().map(|h| (h.id.clone(), h.rrf)).collect();
    let loaded = if known_at.is_some() || as_of.is_some() {
        let mut out = Vec::with_capacity(hit_ids.len());
        for id in &hit_ids {
            if let Some(n) = c
                .get_node_at(id, as_of, known_at)
                .await
                .map_err(|e| e.to_string())?
            {
                out.push(n);
            }
        }
        out
    } else {
        c.store()
            .nodes_by_ids(&ns, &hit_ids)
            .await
            .map_err(|e| e.to_string())?
    };
    let by_id: HashMap<String, Node> = loaded
        .into_iter()
        .filter_map(|n| n.id.clone().map(|id| (id, n)))
        .collect();

    let has_overlay_layer = match layers {
        None => true,
        Some(ls) => ls.iter().any(|l| l != "base"),
    };

    let mut seeds: Vec<Node> = Vec::new();
    let mut unmaterialized_candidates: Vec<Value> = Vec::new();
    for id in &hit_ids {
        let Some(n) = by_id.get(id) else {
            continue;
        };
        if !layer_allowed_pub(&n.layer, layers) {
            continue;
        }
        if let Some(kf) = node_kind.map(str::trim).filter(|s| !s.is_empty()) {
            if !epistia::kind_matches_filter(&n.kind, kf) {
                continue;
            }
        }
        if !matches_prop_conditions(&n.props, props) {
            continue;
        }
        if surface_unmaterialized && unmaterialized_candidates.len() < k {
            let rrf = hit_scores.get(id).copied().unwrap_or(0.0);
            if let Some(cand) = build_unmaterialized_candidate(n, rrf, has_overlay_layer) {
                unmaterialized_candidates.push(cand);
            }
        }
        if seeds.len() < k {
            seeds.push(n.clone());
        }
    }

    if seeds.is_empty() {
        let mut data = json!({
            "query": query,
            "mode": mode_norm,
            "seeds": [],
            "nodes": [],
            "edges": [],
        });
        if surface_unmaterialized {
            data["unmaterialized_candidates"] = Value::Array(unmaterialized_candidates);
        }
        return Ok(AskResult {
            namespace: ns.clone(),
            plan: plan.clone(),
            status: AskStatus::NoEvidence,
            reason: format!(
                "No nodes matching filters/layers were found for evidence query '{query}'."
            ),
            data,
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: Vec::new(),
            source_spans: Vec::new(),
            telemetry: telemetry_json_pub(&[], t0.elapsed().as_millis() as u64),
            narration: None,
        });
    }

    let seed_ids: Vec<String> = seeds
        .iter()
        .filter_map(|n| n.id.clone())
        .collect();

    // 2. Bounded k-hop expansion (respecting layers & as_of)
    let mut sub_nodes_map: HashMap<String, Node> = seeds
        .iter()
        .filter_map(|n| n.id.clone().map(|id| (id, n.clone())))
        .collect();
    let mut expanded_edges: Vec<ResolvedEdgeRow> = Vec::new();

    if h > 0 && !seed_ids.is_empty() {
        let sub = c
            .expand(
                ExpandOpts::from(&seed_ids)
                    .hops(h)
                    .bidirectional(true)
                    .as_of_opt(as_of.map(str::to_string))
                    .known_at_opt(known_at.map(str::to_string))
                    .layers_opt(layers_vec.clone()),
            )
            .await
            .map_err(|e| e.to_string())?;
        let extra_ids: Vec<String> = sub
            .nodes
            .iter()
            .map(|n| n.id.clone())
            .filter(|id| !sub_nodes_map.contains_key(id))
            .collect();
        if !extra_ids.is_empty() {
            let extra_nodes = c
                .store()
                .nodes_by_ids(&ns, &extra_ids)
                .await
                .map_err(|e| e.to_string())?;
            for n in extra_nodes {
                if layer_allowed_pub(&n.layer, layers) {
                    if let Some(id) = n.id.clone() {
                        sub_nodes_map.insert(id, n);
                    }
                }
            }
        }
        let edge_ids: Vec<String> = sub.edges.iter().map(|e| e.id.clone()).take(edge_cap).collect();
        if !edge_ids.is_empty() {
            let rows = c
                .store()
                .resolved_edges_by_ids(&edge_ids)
                .await
                .map_err(|e| e.to_string())?;
            for r in rows {
                if layer_allowed_pub(&r.layer, layers) {
                    expanded_edges.push(r);
                }
            }
        }
    }

    // 3. Optional calibrated Judge relevance gate (`mode == "verified"`)
    let mut call_stats: Vec<JudgeCallStats> = Vec::new();
    let mut decision_ids: Vec<String> = Vec::new();
    let mut relevance_by_id: HashMap<String, (f32, f32, Gate)> = HashMap::new();

    if verified {
        let judge = c.judge_provider().expect("checked above");
        let check_seeds: Vec<&Node> = seeds.iter().take(16).collect();
        let edges_brief: Vec<String> = expanded_edges
            .iter()
            .take(40)
            .map(|e| format!("{} -[{}]-> {}", e.src_label, e.rel_label, e.dst_label))
            .collect();

        // Batch up to 8 candidates per C1 Judge call
        for chunk in check_seeds.chunks(8) {
            let items_json: Vec<Value> = chunk
                .iter()
                .map(|n| {
                    json!({
                        "id": n.id,
                        "label": n.label,
                        "kind": n.kind,
                        "layer": n.layer,
                        "body": clip_str(&n.body, 500),
                    })
                })
                .collect();
            let state = json!({
                "query": query,
                "candidates": items_json,
                "graph_edges": edges_brief,
            });
            let mut qs = Questions::new();
            for (idx, n) in chunk.iter().enumerate() {
                qs = qs.noul(
                    format!("r_{idx}"),
                    format!(
                        "Does candidate '{}' contain relevant evidence for answering: \"{query}\"?",
                        n.label
                    ),
                );
            }
            let opts = ReasonOpts {
                margin,
                as_of: as_of.map(str::to_string),
                layers: layers_vec.clone(),
                ..Default::default()
            };
            let jud = epistia::reason::ask_logged(c.store(), judge.as_ref(), &ns, &state, &qs, &opts)
                .await
                .map_err(|e| e.to_string())?;
            call_stats.push(epistia::reason::call_stats_for(&state, qs.qtype_label(), &jud));
            if let Some(did) = jud.decision_id {
                decision_ids.push(did);
            }
            for (idx, n) in chunk.iter().enumerate() {
                if let Some(a) = jud.answers.get(&format!("r_{idx}")) {
                    let p_true = a.probabilities.get("true").copied().unwrap_or(0.0);
                    if let Some(id) = &n.id {
                        relevance_by_id.insert(id.clone(), (p_true, a.margin, a.gate));
                    }
                }
            }
        }
    }

    // Assemble seeds & nodes JSON
    let mut accepted_count = 0usize;
    let mut uncertain_count = 0usize;
    let mut seed_items: Vec<Value> = Vec::new();
    let mut kept_seed_ids: HashSet<String> = HashSet::new();

    for n in &seeds {
        let id = n.id.clone().unwrap_or_default();
        let rrf = hit_scores.get(&id).copied().unwrap_or(0.0);
        if verified {
            let (p_rel, m, g) = relevance_by_id
                .get(&id)
                .copied()
                .unwrap_or((0.5, 0.0, Gate::BelowMargin));
            if g == Gate::Accepted && p_rel < 0.5 {
                continue; // pruned as irrelevant by calibrated Judge
            }
            if g == Gate::Accepted && p_rel >= 0.5 {
                accepted_count += 1;
            } else {
                uncertain_count += 1;
            }
            kept_seed_ids.insert(id.clone());
            let mut entry = json!({
                "id": id,
                "label": n.label,
                "kind": n.kind,
                "slug": n.slug,
                "layer": n.layer,
                "body": n.body,
                "props": n.props,
                "recall_score": rrf,
                "p_relevant": p_rel,
                "margin": m,
                "gate": gate_str_pub(g),
            });
            if include_node_props {
                if let Some(mat) = compact_materialization_summary(&n.props) {
                    entry["materialization"] = mat;
                }
            }
            seed_items.push(entry);
        } else {
            kept_seed_ids.insert(id.clone());
            let mut entry = json!({
                "id": id,
                "label": n.label,
                "kind": n.kind,
                "slug": n.slug,
                "layer": n.layer,
                "body": n.body,
                "props": n.props,
                "recall_score": rrf,
            });
            if include_node_props {
                if let Some(mat) = compact_materialization_summary(&n.props) {
                    entry["materialization"] = mat;
                }
            }
            seed_items.push(entry);
        }
    }

    if verified {
        seed_items.sort_by(|a, b| {
            let pa = a["p_relevant"].as_f64().unwrap_or(0.0);
            let pb = b["p_relevant"].as_f64().unwrap_or(0.0);
            pb.total_cmp(&pa)
        });
    }

    // Attach deterministic parent/sibling document-part context (0 LLM, 0 Judge)
    // so downstream assistants never mistake a single chunk or record_group for the whole source.
    if !kept_seed_ids.is_empty() {
        let parent_ctx =
            compute_parent_contexts(c, &ns, &kept_seed_ids, layers, as_of).await;
        for item in &mut seed_items {
            if let Some(sid) = item.get("id").and_then(Value::as_str) {
                if let Some(ctx) = parent_ctx.get(sid) {
                    item["parent_context"] = ctx.clone();
                }
            }
        }
    }

    // Keep edges touching kept seeds (or all expanded edges in fast mode)
    let edge_items: Vec<Value> = expanded_edges
        .iter()
        .filter(|e| !verified || kept_seed_ids.contains(&e.src) || kept_seed_ids.contains(&e.dst))
        .map(resolved_edge_json)
        .collect();

    let mut neighbor_ids: HashSet<String> = HashSet::new();
    for e in &expanded_edges {
        if !verified || kept_seed_ids.contains(&e.src) || kept_seed_ids.contains(&e.dst) {
            if !kept_seed_ids.contains(&e.src) {
                neighbor_ids.insert(e.src.clone());
            }
            if !kept_seed_ids.contains(&e.dst) {
                neighbor_ids.insert(e.dst.clone());
            }
        }
    }
    let neighbor_items: Vec<Value> = neighbor_ids
        .iter()
        .filter_map(|id| sub_nodes_map.get(id))
        .map(|n| {
            json!({
                "id": n.id,
                "label": n.label,
                "kind": n.kind,
                "slug": n.slug,
                "layer": n.layer,
                "body": clip_str(&n.body, 500),
                "props": n.props,
            })
        })
        .collect();

    let (status, reason) = if verified {
        if accepted_count > 0 {
            (
                AskStatus::Confident,
                format!(
                    "Verified evidence pack retrieved {accepted_count} relevant seed(s) ({uncertain_count} uncertain), {} neighbor(s), and {} edge(s) for '{query}'.",
                    neighbor_items.len(),
                    edge_items.len()
                ),
            )
        } else if uncertain_count > 0 {
            (
                AskStatus::Uncertain,
                format!(
                    "Evidence pack found {uncertain_count} borderline candidate(s) below decision margin ({margin:.2}) for '{query}'."
                ),
            )
        } else {
            (
                AskStatus::NoneRelevant,
                format!(
                    "Calibrated judge rejected all recalled candidates as irrelevant to '{query}'."
                ),
            )
        }
    } else {
        (
            AskStatus::Confident,
            format!(
                "Fast evidence pack retrieved {} seed(s), {} neighbor(s), and {} edge(s) for '{query}' (0 LLM, 0 Judge).",
                seed_items.len(),
                neighbor_items.len(),
                edge_items.len()
            ),
        )
    };

    let mut data = json!({
        "query": query,
        "mode": mode_norm,
        "hops": h,
        "seeds": seed_items,
        "neighbors": neighbor_items,
        "edges": edge_items,
    });
    if surface_unmaterialized {
        data["unmaterialized_candidates"] = Value::Array(unmaterialized_candidates);
    }

    Ok(AskResult {
        namespace: ns,
        plan: plan.clone(),
        status,
        reason,
        data,
        counterexamples: Vec::new(),
        subject_checks: Vec::new(),
        decision_ids,
        source_spans: Vec::new(),
        telemetry: telemetry_json_pub(&call_stats, t0.elapsed().as_millis() as u64),
        narration: None,
    })
}

// ---------------------------------------------------------------------------
// 2. SymbolicKind::Traverse (`neighborhood`, `reachable`, `path_between`)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub async fn exec_traverse(
    c: &Epistia,
    plan: &QueryPlan,
    mode: &str,
    start_ids: &[String],
    start_slugs: &[String],
    target_ids: &[String],
    target_slugs: &[String],
    direction: Option<&str>,
    rel_labels: &[String],
    check_layers: Option<&[String]>,
    plan_layers: Option<&[String]>,
    stop_layers: &[String],
    max_hops: Option<u8>,
    max_nodes: Option<usize>,
    max_edges: Option<usize>,
    include_tentative: bool,
    as_of: Option<&str>,
    t0: Instant,
) -> Result<AskResult, String> {
    let ns = c.namespace().to_string();
    let mode_norm = mode.trim().to_ascii_lowercase();
    let dir_norm = direction
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_else(|| {
            if mode_norm == "neighborhood" {
                "both".to_string()
            } else {
                "out".to_string()
            }
        });
    let max_h = max_hops
        .unwrap_or(if mode_norm == "neighborhood" { 2 } else { 4 })
        .clamp(1, 8) as usize;
    let node_cap = max_nodes.unwrap_or(200).clamp(1, 1000);
    let edge_cap = max_edges.unwrap_or(500).clamp(1, 2000);

    let eff_layers: Option<Vec<String>> = check_layers
        .or(plan_layers)
        .map(|ls| {
            ls.iter()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty());

    let stop_set: HashSet<String> = stop_layers
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let rel_set: HashSet<String> = rel_labels
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    // Resolve start & target IDs (supporting both UUIDs and slugs)
    let resolved_starts = resolve_ids_and_slugs(c, &ns, start_ids, start_slugs).await?;
    let resolved_targets = resolve_ids_and_slugs(c, &ns, target_ids, target_slugs).await?;
    let target_set: HashSet<String> = resolved_targets.iter().cloned().collect();

    if resolved_starts.is_empty() {
        return Ok(AskResult {
            namespace: ns,
            plan: plan.clone(),
            status: AskStatus::NoEvidence,
            reason: "No matching start node(s) found for deterministic graph traversal.".into(),
            data: json!({ "op": "traverse", "mode": mode_norm, "nodes": [], "edges": [] }),
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: Vec::new(),
            source_spans: Vec::new(),
            telemetry: zero_sql_telemetry(t0),
            narration: None,
        });
    }

    // Load bi-temporally active edges (both SQLite & PostgreSQL enforce as_of here!)
    let statuses = if include_tentative {
        vec![EdgeStatus::Confirmed, EdgeStatus::Tentative, EdgeStatus::Proposed]
    } else {
        vec![EdgeStatus::Confirmed]
    };
    let all_edges = c
        .store()
        .resolved_edges(&ns, &statuses, as_of)
        .await
        .map_err(|e| e.to_string())?;

    // Build filtered adjacency lists
    let mut adj: HashMap<String, Vec<(String, usize)>> = HashMap::new();
    for (idx, e) in all_edges.iter().enumerate() {
        if !layer_allowed_pub(&e.layer, eff_layers.as_deref()) {
            continue;
        }
        if !rel_set.is_empty() && !rel_set.contains(&e.rel_label.trim().to_ascii_lowercase()) {
            continue;
        }
        if dir_norm == "out" || dir_norm == "both" {
            adj.entry(e.src.clone()).or_default().push((e.dst.clone(), idx));
        }
        if dir_norm == "in" || dir_norm == "both" {
            adj.entry(e.dst.clone()).or_default().push((e.src.clone(), idx));
        }
    }

    // Load start node metadata so we know their layers for stop_layers & layer checks
    let mut node_cache: HashMap<String, Node> = HashMap::new();
    for n in c
        .store()
        .nodes_by_ids(&ns, &resolved_starts)
        .await
        .map_err(|e| e.to_string())?
    {
        if let Some(id) = n.id.clone() {
            node_cache.insert(id, n);
        }
    }

    // BFS traversal
    let mut depth_map: HashMap<String, usize> = HashMap::new();
    let mut parent: HashMap<String, (String, usize)> = HashMap::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    let mut visited_order: Vec<String> = Vec::new();
    let mut traversed_edge_indices: Vec<usize> = Vec::new();
    let mut seen_edge_idx: HashSet<usize> = HashSet::new();
    let mut truncated = false;

    for sid in &resolved_starts {
        if depth_map.insert(sid.clone(), 0).is_none() {
            queue.push_back(sid.clone());
            visited_order.push(sid.clone());
        }
    }

    let mut found_targets: Vec<String> = Vec::new();
    while let Some(cur) = queue.pop_front() {
        let cur_depth = depth_map[&cur];
        if mode_norm == "path_between" && target_set.contains(&cur) && cur_depth > 0 {
            found_targets.push(cur.clone());
            continue; // shortest path to this target found; don't expand past target
        }
        if cur_depth >= max_h {
            continue;
        }
        // Respect stop_layers (after depth 0 so starting inside a stop_layer still works)
        if cur_depth > 0 && !stop_set.is_empty() {
            if let Some(n) = node_cache.get(&cur) {
                if stop_set.contains(&n.layer.to_ascii_lowercase()) {
                    continue;
                }
            }
        }
        let Some(neighbors) = adj.get(&cur) else {
            continue;
        };

        // Pre-fetch neighbor nodes if layer filtering or stop_layers needs their layer
        let missing_ids: Vec<String> = neighbors
            .iter()
            .map(|(nid, _)| nid.clone())
            .filter(|id| !node_cache.contains_key(id))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        if !missing_ids.is_empty() {
            let fetched = c
                .store()
                .nodes_by_ids(&ns, &missing_ids)
                .await
                .map_err(|e| e.to_string())?;
            for n in fetched {
                if let Some(id) = n.id.clone() {
                    node_cache.insert(id, n);
                }
            }
        }

        for (nxt, e_idx) in neighbors {
            if let Some(n) = node_cache.get(nxt) {
                if !layer_allowed_pub(&n.layer, eff_layers.as_deref()) {
                    continue;
                }
            }
            if traversed_edge_indices.len() < edge_cap {
                if seen_edge_idx.insert(*e_idx) {
                    traversed_edge_indices.push(*e_idx);
                }
            } else {
                truncated = true;
            }
            if !depth_map.contains_key(nxt) {
                if visited_order.len() >= node_cap {
                    truncated = true;
                    continue;
                }
                depth_map.insert(nxt.clone(), cur_depth + 1);
                parent.insert(nxt.clone(), (cur.clone(), *e_idx));
                visited_order.push(nxt.clone());
                queue.push_back(nxt.clone());
            }
        }
    }

    // Ensure all visited nodes are in node_cache
    let still_missing: Vec<String> = visited_order
        .iter()
        .filter(|id| !node_cache.contains_key(*id))
        .cloned()
        .collect();
    if !still_missing.is_empty() {
        let fetched = c
            .store()
            .nodes_by_ids(&ns, &still_missing)
            .await
            .map_err(|e| e.to_string())?;
        for n in fetched {
            if let Some(id) = n.id.clone() {
                node_cache.insert(id, n);
            }
        }
    }

    if mode_norm == "path_between" {
        let mut paths_json: Vec<Value> = Vec::new();
        let mut path_node_ids: HashSet<String> = HashSet::new();
        let mut path_edge_indices: Vec<usize> = Vec::new();
        let mut seen_pe: HashSet<usize> = HashSet::new();

        for tgt in &found_targets {
            let mut rev_nodes: Vec<String> = vec![tgt.clone()];
            let mut rev_edges: Vec<usize> = Vec::new();
            let mut cursor = tgt.clone();
            while let Some((prev, e_idx)) = parent.get(&cursor) {
                rev_edges.push(*e_idx);
                rev_nodes.push(prev.clone());
                cursor = prev.clone();
            }
            rev_nodes.reverse();
            rev_edges.reverse();
            for nid in &rev_nodes {
                path_node_ids.insert(nid.clone());
            }
            for &ei in &rev_edges {
                if seen_pe.insert(ei) {
                    path_edge_indices.push(ei);
                }
            }
            let steps: Vec<Value> = rev_edges
                .iter()
                .map(|&ei| resolved_edge_json(&all_edges[ei]))
                .collect();
            paths_json.push(json!({
                "start_id": rev_nodes.first(),
                "target_id": tgt,
                "length": rev_edges.len(),
                "node_ids": rev_nodes,
                "edge_ids": rev_edges.iter().map(|&ei| all_edges[ei].id.clone()).collect::<Vec<_>>(),
                "steps": steps,
            }));
        }

        let nodes_json: Vec<Value> = path_node_ids
            .iter()
            .filter_map(|id| node_cache.get(id))
            .map(|n| {
                let id = n.id.clone().unwrap_or_default();
                json!({
                    "id": id,
                    "label": n.label,
                    "kind": n.kind,
                    "slug": n.slug,
                    "layer": n.layer,
                    "depth": depth_map.get(&id).copied().unwrap_or(0),
                    "props": n.props,
                })
            })
            .collect();
        let edges_json: Vec<Value> = path_edge_indices
            .iter()
            .map(|&ei| resolved_edge_json(&all_edges[ei]))
            .collect();

        let status = if paths_json.is_empty() {
            AskStatus::NoneRelevant
        } else {
            AskStatus::Confident
        };
        let reason = if paths_json.is_empty() {
            format!(
                "No path found between start and target node(s) within {max_h} hop(s) (0 LLM, 0 Judge)."
            )
        } else {
            format!(
                "Found {} shortest path(s) connecting start and target node(s) within {max_h} hop(s) (0 LLM, 0 Judge).",
                paths_json.len()
            )
        };
        return Ok(AskResult {
            namespace: ns,
            plan: plan.clone(),
            status,
            reason,
            data: json!({
                "op": "traverse",
                "mode": "path_between",
                "direction": dir_norm,
                "max_hops": max_h,
                "paths": paths_json,
                "nodes": nodes_json,
                "edges": edges_json,
                "truncated": truncated,
            }),
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: Vec::new(),
            source_spans: Vec::new(),
            telemetry: zero_sql_telemetry(t0),
            narration: None,
        });
    }

    // neighborhood / reachable output
    let mut by_layer: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_depth: BTreeMap<usize, usize> = BTreeMap::new();
    let mut nodes_json: Vec<Value> = Vec::with_capacity(visited_order.len());
    for id in &visited_order {
        let d = depth_map.get(id).copied().unwrap_or(0);
        *by_depth.entry(d).or_insert(0) += 1;
        if let Some(n) = node_cache.get(id) {
            *by_layer.entry(n.layer.clone()).or_insert(0) += 1;
            nodes_json.push(json!({
                "id": id,
                "label": n.label,
                "kind": n.kind,
                "slug": n.slug,
                "layer": n.layer,
                "depth": d,
                "props": n.props,
            }));
        }
    }
    let edges_json: Vec<Value> = traversed_edge_indices
        .iter()
        .map(|&ei| resolved_edge_json(&all_edges[ei]))
        .collect();

    let reached_count = visited_order.len().saturating_sub(resolved_starts.len());
    let status = if visited_order.is_empty() {
        AskStatus::NoEvidence
    } else {
        AskStatus::Confident
    };
    Ok(AskResult {
        namespace: ns,
        plan: plan.clone(),
        status,
        reason: format!(
            "Deterministic {mode_norm} traversal from {} start node(s) reached {reached_count} neighbor(s) across {} edge(s) (max_hops={max_h}, truncated={truncated}, 0 LLM, 0 Judge).",
            resolved_starts.len(),
            edges_json.len()
        ),
        data: json!({
            "op": "traverse",
            "mode": mode_norm,
            "direction": dir_norm,
            "max_hops": max_h,
            "start_ids": resolved_starts,
            "nodes": nodes_json,
            "edges": edges_json,
            "by_layer": by_layer,
            "by_depth": by_depth,
            "truncated": truncated,
        }),
        counterexamples: Vec::new(),
        subject_checks: Vec::new(),
        decision_ids: Vec::new(),
        source_spans: Vec::new(),
        telemetry: zero_sql_telemetry(t0),
        narration: None,
    })
}

// ---------------------------------------------------------------------------
// 3. QueryPlan::CrossLayerContradictions
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub async fn exec_cross_layer_contradictions(
    c: &Epistia,
    plan: &QueryPlan,
    source_layers: &[String],
    reference_layers: &[String],
    rel_labels: &[String],
    focus_query: Option<&str>,
    min_similarity: Option<f32>,
    max_pairs: Option<usize>,
    include_proposed_source: bool,
    record: bool,
    margin: f32,
    as_of: Option<&str>,
    t0: Instant,
) -> Result<AskResult, String> {
    let judge = c
        .judge_provider()
        .ok_or("no judge configured (cross-layer contradiction audit requires a calibrated judge)")?;
    let ns = c.namespace().to_string();

    let src_set: HashSet<String> = source_layers
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let ref_set: HashSet<String> = reference_layers
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let explicit_rels: HashSet<String> = rel_labels
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let non_excl: HashSet<&str> = NON_EXCLUSIVE_RELATIONS.iter().copied().collect();
    let pair_cap = max_pairs.unwrap_or(40).clamp(1, 200);
    let sim_floor = min_similarity.unwrap_or(0.45).clamp(0.1, 0.99);

    let focus_tokens: HashSet<String> = focus_query
        .map(tokenize_words)
        .unwrap_or_default();

    // Load active edges (respecting as_of)
    let statuses = if include_proposed_source {
        vec![EdgeStatus::Confirmed, EdgeStatus::Tentative, EdgeStatus::Proposed]
    } else {
        vec![EdgeStatus::Confirmed]
    };
    let all_edges = c
        .store()
        .resolved_edges(&ns, &statuses, as_of)
        .await
        .map_err(|e| e.to_string())?;

    let src_edges: Vec<&ResolvedEdgeRow> = all_edges
        .iter()
        .filter(|e| src_set.contains(&e.layer.to_ascii_lowercase()))
        .filter(|e| {
            explicit_rels.is_empty()
                || explicit_rels.contains(&e.rel_label.trim().to_ascii_lowercase())
        })
        .filter(|e| edge_matches_focus(e, &focus_tokens))
        .collect();

    let ref_edges: Vec<&ResolvedEdgeRow> = all_edges
        .iter()
        .filter(|e| {
            ref_set.contains(&e.layer.to_ascii_lowercase())
                && e.status.eq_ignore_ascii_case("confirmed")
        })
        .filter(|e| {
            explicit_rels.is_empty()
                || explicit_rels.contains(&e.rel_label.trim().to_ascii_lowercase())
        })
        .filter(|e| edge_matches_focus(e, &focus_tokens))
        .collect();

    // Candidate pairing:
    // A. Same (src, dst) pair across source_layers vs reference_layers
    // B. Same (src, rel_label) -> different dst (skipping broad non-exclusive relations unless explicitly listed)
    enum PairCandidate {
        Edges {
            src_edge: Box<ResolvedEdgeRow>,
            ref_edge: Box<ResolvedEdgeRow>,
            basis: &'static str,
        },
        Claims {
            src_node: Box<Node>,
            ref_node: Box<Node>,
            similarity: f32,
        },
    }

    let mut pairs: Vec<PairCandidate> = Vec::new();
    let mut seen_edge_pairs: HashSet<(String, String)> = HashSet::new();

    for se in &src_edges {
        for re in &ref_edges {
            if pairs.len() >= pair_cap {
                break;
            }
            if se.id == re.id {
                continue;
            }
            let same_pair = se.src == re.src && se.dst == re.dst;
            let rel_low = se.rel_label.trim().to_ascii_lowercase();
            let same_src_rel = se.src == re.src
                && se.dst != re.dst
                && rel_low == re.rel_label.trim().to_ascii_lowercase()
                && (!explicit_rels.is_empty() || !non_excl.contains(rel_low.as_str()));
            if (same_pair || same_src_rel)
                && seen_edge_pairs.insert((se.id.clone(), re.id.clone())) {
                    pairs.push(PairCandidate::Edges {
                        src_edge: Box::new((*se).clone()),
                        ref_edge: Box::new((*re).clone()),
                        basis: if same_pair { "same_pair" } else { "same_src_rel" },
                    });
                }
        }
    }

    // Strategy C: Claim-node vs Claim-node overlap across source_layers and reference_layers
    if pairs.len() < pair_cap {
        let mut src_claims: Vec<Node> = Vec::new();
        for l in &src_set {
            let ns_nodes = c
                .store()
                .list_nodes_in_layer(&ns, l, Some("claim"), 200)
                .await
                .map_err(|e| e.to_string())?;
            src_claims.extend(ns_nodes);
        }
        let mut ref_claims: Vec<Node> = Vec::new();
        for l in &ref_set {
            let ns_nodes = c
                .store()
                .list_nodes_in_layer(&ns, l, Some("claim"), 200)
                .await
                .map_err(|e| e.to_string())?;
            ref_claims.extend(ns_nodes);
        }
        let mut scored_claim_pairs: Vec<(f32, Node, Node)> = Vec::new();
        for sc in &src_claims {
            let stoks = tokenize_words(&format!("{} {}", sc.label, sc.body));
            if !focus_tokens.is_empty() && stoks.is_disjoint(&focus_tokens) {
                continue;
            }
            for rc in &ref_claims {
                if sc.id == rc.id {
                    continue;
                }
                let rtoks = tokenize_words(&format!("{} {}", rc.label, rc.body));
                let sim = jaccard_similarity(&stoks, &rtoks);
                if sim >= sim_floor {
                    scored_claim_pairs.push((sim, sc.clone(), rc.clone()));
                }
            }
        }
        scored_claim_pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (sim, sc, rc) in scored_claim_pairs {
            if pairs.len() >= pair_cap {
                break;
            }
            pairs.push(PairCandidate::Claims {
                src_node: Box::new(sc),
                ref_node: Box::new(rc),
                similarity: sim,
            });
        }
    }

    if pairs.is_empty() {
        return Ok(AskResult {
            namespace: ns,
            plan: plan.clone(),
            status: AskStatus::NoEvidence,
            reason: format!(
                "No overlapping candidate edge or claim pairs found between source layer(s) {:?} and reference layer(s) {:?}.",
                source_layers, reference_layers
            ),
            data: json!({
                "source_layers": source_layers,
                "reference_layers": reference_layers,
                "checked_pairs": 0,
                "conflicts": [],
                "uncertain_pairs": [],
            }),
            counterexamples: Vec::new(),
            subject_checks: Vec::new(),
            decision_ids: Vec::new(),
            source_spans: Vec::new(),
            telemetry: telemetry_json_pub(&[], t0.elapsed().as_millis() as u64),
            narration: None,
        });
    }

    // Hydrate edge evidence quotes for edge pairs
    let all_pair_edge_ids: Vec<String> = pairs
        .iter()
        .flat_map(|p| match p {
            PairCandidate::Edges { src_edge, ref_edge, .. } => {
                vec![src_edge.id.clone(), ref_edge.id.clone()]
            }
            PairCandidate::Claims { .. } => Vec::new(),
        })
        .collect();
    let ev_map = if all_pair_edge_ids.is_empty() {
        HashMap::new()
    } else {
        c.store()
            .edge_evidence_for_edges(&ns, &all_pair_edge_ids)
            .await
            .map_err(|e| e.to_string())?
    };

    // Judge candidate pairs in compact C1 batches of 6
    let mut conflicts: Vec<Value> = Vec::new();
    let mut uncertain_pairs: Vec<Value> = Vec::new();
    let mut decision_ids: Vec<String> = Vec::new();
    let mut stats: Vec<JudgeCallStats> = Vec::new();
    let mut recorded_count = 0usize;

    for chunk in pairs.chunks(6) {
        let mut pair_records: Vec<Value> = Vec::with_capacity(chunk.len());
        let mut qs = Questions::new();

        for (idx, cand) in chunk.iter().enumerate() {
            let pid = format!("p_{idx}");
            match cand {
                PairCandidate::Edges { src_edge, ref_edge, basis } => {
                    let src_quote = best_edge_quote(src_edge, &ev_map);
                    let ref_quote = best_edge_quote(ref_edge, &ev_map);
                    let stmt_a = format!(
                        "{} --[{}]--> {} (layer={}, quote={})",
                        src_edge.src_label, src_edge.rel_label, src_edge.dst_label, src_edge.layer, src_quote
                    );
                    let stmt_b = format!(
                        "{} --[{}]--> {} (layer={}, quote={})",
                        ref_edge.src_label, ref_edge.rel_label, ref_edge.dst_label, ref_edge.layer, ref_quote
                    );
                    pair_records.push(json!({
                        "pair_id": pid,
                        "basis": basis,
                        "candidate": stmt_a,
                        "reference": stmt_b,
                    }));
                    qs = qs.noul(
                        pid.clone(),
                        format!(
                            "For pair {pid}, does candidate '{} --[{}]--> {}' genuinely contradict reference '{} --[{}]--> {}' (mutually incompatible at the same time)?",
                            src_edge.src_label, src_edge.rel_label, src_edge.dst_label,
                            ref_edge.src_label, ref_edge.rel_label, ref_edge.dst_label
                        ),
                    );
                }
                PairCandidate::Claims { src_node, ref_node, similarity } => {
                    pair_records.push(json!({
                        "pair_id": pid,
                        "basis": "claim_overlap",
                        "similarity": (*similarity * 1000.0).round() / 1000.0,
                        "candidate": format!("{} — {} (layer={})", src_node.label, clip_str(&src_node.body, 400), src_node.layer),
                        "reference": format!("{} — {} (layer={})", ref_node.label, clip_str(&ref_node.body, 400), ref_node.layer),
                    }));
                    qs = qs.noul(
                        pid.clone(),
                        format!(
                            "For pair {pid}, does candidate claim '{}' genuinely contradict reference claim '{}' (mutually incompatible)?",
                            clip_str(&src_node.label, 120),
                            clip_str(&ref_node.label, 120)
                        ),
                    );
                }
            }
        }

        let state = json!({
            "task": "cross_layer_contradiction_audit",
            "pairs": pair_records,
        });
        let opts = ReasonOpts {
            margin,
            as_of: as_of.map(str::to_string),
            ..Default::default()
        };
        let jud = epistia::reason::ask_logged(c.store(), judge.as_ref(), &ns, &state, &qs, &opts)
            .await
            .map_err(|e| e.to_string())?;
        stats.push(epistia::reason::call_stats_for(&state, qs.qtype_label(), &jud));
        let did = jud.decision_id.clone();
        if let Some(d) = &did {
            decision_ids.push(d.clone());
        }

        for (idx, cand) in chunk.iter().enumerate() {
            let pid = format!("p_{idx}");
            let Some(ans) = jud.answers.get(&pid) else {
                continue;
            };
            let p_contra = ans.probabilities.get("true").copied().unwrap_or(0.0);
            let is_conflict = ans.gate == Gate::Accepted && matches!(ans.value, AnswerValue::Bool(true));
            let is_uncertain = ans.gate == Gate::BelowMargin;
            if !is_conflict && !is_uncertain {
                continue;
            }

            let entry = match cand {
                PairCandidate::Edges { src_edge, ref_edge, basis } => {
                    let mut recorded_id: Option<String> = None;
                    if is_conflict && record {
                        let cid = c
                            .store()
                            .add_contradiction(
                                &src_edge.id,
                                &ref_edge.id,
                                p_contra,
                                did.as_deref(),
                            )
                            .await
                            .map_err(|e| e.to_string())?;
                        recorded_id = Some(cid);
                        recorded_count += 1;
                    }
                    json!({
                        "kind": "edge_pair",
                        "basis": basis,
                        "p_contradict": p_contra,
                        "margin": ans.margin,
                        "gate": gate_str_pub(ans.gate),
                        "decision_id": did,
                        "recorded_contradiction_id": recorded_id,
                        "edge_a_id": src_edge.id,
                        "edge_a": resolved_edge_json(src_edge),
                        "edge_b_id": ref_edge.id,
                        "edge_b": resolved_edge_json(ref_edge),
                    })
                }
                PairCandidate::Claims { src_node, ref_node, similarity } => json!({
                    "kind": "claim_pair",
                    "basis": "claim_overlap",
                    "similarity": (*similarity * 1000.0).round() / 1000.0,
                    "p_contradict": p_contra,
                    "margin": ans.margin,
                    "gate": gate_str_pub(ans.gate),
                    "decision_id": did,
                    "node_a_id": src_node.id,
                    "node_a": { "id": src_node.id, "label": src_node.label, "layer": src_node.layer, "body": clip_str(&src_node.body, 400) },
                    "node_b_id": ref_node.id,
                    "node_b": { "id": ref_node.id, "label": ref_node.label, "layer": ref_node.layer, "body": clip_str(&ref_node.body, 400) },
                }),
            };

            if is_conflict {
                conflicts.push(entry);
            } else {
                uncertain_pairs.push(entry);
            }
        }
    }

    let (status, reason) = if !conflicts.is_empty() {
        (
            AskStatus::Conflicting,
            format!(
                "Found {} cross-layer contradiction(s) ({} uncertain pair(s)) across {} checked pair(s) between {:?} and {:?}.",
                conflicts.len(),
                uncertain_pairs.len(),
                pairs.len(),
                source_layers,
                reference_layers
            ),
        )
    } else if !uncertain_pairs.is_empty() {
        (
            AskStatus::Uncertain,
            format!(
                "No confirmed contradictions found, but {} pair(s) fell below decision margin ({margin:.2}) across {} checked pair(s).",
                uncertain_pairs.len(),
                pairs.len()
            ),
        )
    } else {
        (
            AskStatus::SupportedWithinKnownGraph,
            format!(
                "No contradictions detected across {} checked cross-layer pair(s) between {:?} and {:?}.",
                pairs.len(),
                source_layers,
                reference_layers
            ),
        )
    };

    Ok(AskResult {
        namespace: ns,
        plan: plan.clone(),
        status,
        reason,
        data: json!({
            "source_layers": source_layers,
            "reference_layers": reference_layers,
            "checked_pairs": pairs.len(),
            "recorded_count": recorded_count,
            "conflicts": conflicts,
            "uncertain_pairs": uncertain_pairs,
        }),
        counterexamples: Vec::new(),
        subject_checks: Vec::new(),
        decision_ids,
        source_spans: Vec::new(),
        telemetry: telemetry_json_pub(&stats, t0.elapsed().as_millis() as u64),
        narration: None,
    })
}

// ---------------------------------------------------------------------------
// 4. QueryPlan::BatchAtomicClaims (bounded-parallel focused claim checks)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub async fn exec_batch_atomic_claims(
    c: &Epistia,
    plan: &QueryPlan,
    claims: &[BatchClaimItem],
    concurrency: Option<usize>,
    margin: f32,
    as_of: Option<&str>,
    layers: Option<&[String]>,
    t0: Instant,
) -> Result<AskResult, String> {
    if c.judge_provider().is_none() {
        return Err("no judge configured (cannot evaluate BatchAtomicClaims without a judge)".into());
    }
    let ns = c.namespace().to_string();
    let conc = concurrency.unwrap_or(4).clamp(1, 16);
    let sem = Arc::new(tokio::sync::Semaphore::new(conc));

    let mut join_set = tokio::task::JoinSet::new();
    for (idx, item) in claims.iter().enumerate() {
        let sem = Arc::clone(&sem);
        let c_owned = c.with_namespace(&ns);
        let id = item.id_or_index(idx);
        let claim_text = item.claim_text().trim().to_string();
        let as_of_owned = as_of.map(str::to_string);
        let layers_owned = layers.map(|ls| ls.to_vec());
        let sub_plan = QueryPlan::AtomicClaim {
            claim: claim_text.clone(),
            as_of: as_of_owned.clone(),
            layers: layers_owned.clone(),
        };
        join_set.spawn(async move {
            let _permit = sem
                .acquire_owned()
                .await
                .map_err(|e| format!("semaphore error: {e}"))?;
            let sub_t0 = Instant::now();
            let res = exec_atomic_claim_pub(
                &c_owned,
                &sub_plan,
                &claim_text,
                margin,
                as_of_owned.as_deref(),
                layers_owned.as_deref(),
                sub_t0,
            )
            .await?;
            Ok::<(usize, String, String, AskResult), String>((idx, id, claim_text, res))
        });
    }

    let mut completed: Vec<(usize, String, String, AskResult)> = Vec::with_capacity(claims.len());
    while let Some(joined) = join_set.join_next().await {
        let item = joined.map_err(|e| format!("claim task join error: {e}"))??;
        completed.push(item);
    }
    completed.sort_by_key(|(idx, _, _, _)| *idx);

    let mut supported = 0usize;
    let mut refuted = 0usize;
    let mut uncertain = 0usize;
    let mut no_evidence = 0usize;
    let mut conflicting = 0usize;
    let mut decision_ids: Vec<String> = Vec::new();
    let mut seen_dids: HashSet<String> = HashSet::new();
    let mut claim_entries: Vec<Value> = Vec::with_capacity(completed.len());
    let mut total_judge_calls = 0usize;

    for (_, id, claim_text, res) in completed {
        match res.status {
            AskStatus::Supported => supported += 1,
            AskStatus::Refuted => refuted += 1,
            AskStatus::Uncertain => uncertain += 1,
            AskStatus::NoEvidence => no_evidence += 1,
            AskStatus::Conflicting => conflicting += 1,
            _ => uncertain += 1,
        }
        for d in &res.decision_ids {
            if seen_dids.insert(d.clone()) {
                decision_ids.push(d.clone());
            }
        }
        total_judge_calls += res
            .telemetry
            .get("judge_calls")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        claim_entries.push(json!({
            "id": id,
            "claim": claim_text,
            "status": res.status,
            "reason": res.reason,
            "p_true": res.data.get("p_true"),
            "probability": res.data.get("probability"),
            "margin": res.data.get("margin"),
            "gate": res.data.get("gate"),
            "evidence_nodes": res.data.get("evidence_nodes"),
            "evidence_edges": res.data.get("evidence_edges"),
            "supporting_node_ids": res.data.get("supporting_node_ids"),
            "decision_id": res.decision_ids.first(),
        }));
    }

    let total = claim_entries.len();
    let status = if conflicting > 0 {
        AskStatus::Conflicting
    } else if refuted > 0 {
        AskStatus::CounterexampleFound
    } else if supported == total {
        AskStatus::Supported
    } else if supported > 0 || uncertain > 0 {
        AskStatus::Uncertain
    } else {
        AskStatus::NoEvidence
    };

    Ok(AskResult {
        namespace: ns,
        plan: plan.clone(),
        status,
        reason: format!(
            "Evaluated {total} atomic claim(s) (concurrency={conc}): {supported} supported, {refuted} refuted, {uncertain} uncertain, {no_evidence} no_evidence."
        ),
        data: json!({
            "total": total,
            "concurrency": conc,
            "counts": {
                "supported": supported,
                "refuted": refuted,
                "uncertain": uncertain,
                "no_evidence": no_evidence,
                "conflicting": conflicting,
            },
            "claims": claim_entries,
        }),
        counterexamples: Vec::new(),
        subject_checks: Vec::new(),
        decision_ids,
        source_spans: Vec::new(),
        telemetry: json!({
            "llm_calls": 0,
            "judge_calls": total_judge_calls,
            "duration_ms": t0.elapsed().as_millis() as u64,
        }),
        narration: None,
    })
}

// ---------------------------------------------------------------------------
// 5. SymbolicKind::CheckInvariants (declarative 0-LLM batch invariants)
// ---------------------------------------------------------------------------

pub async fn exec_check_invariants(
    c: &Epistia,
    plan: &QueryPlan,
    rules: &[InvariantRule],
    max_violations_per_rule: Option<usize>,
    plan_layers: Option<&[String]>,
    as_of: Option<&str>,
    t0: Instant,
) -> Result<AskResult, String> {
    let ns = c.namespace().to_string();
    let v_cap = max_violations_per_rule.unwrap_or(50).clamp(1, 500);

    // Load active edges once if any rule checks relation cardinality
    let any_rel_rule = rules.iter().any(|r| r.require_relation.is_some());
    let any_tentative = rules
        .iter()
        .any(|r| r.require_relation.as_ref().is_some_and(|rr| rr.include_tentative));

    let all_edges: Vec<ResolvedEdgeRow> = if any_rel_rule {
        let statuses = if any_tentative {
            vec![EdgeStatus::Confirmed, EdgeStatus::Tentative, EdgeStatus::Proposed]
        } else {
            vec![EdgeStatus::Confirmed]
        };
        c.store()
            .resolved_edges(&ns, &statuses, as_of)
            .await
            .map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };

    // Build edge adjacency by node ID + prefetch neighbor layers/kinds when needed
    let mut out_edges: HashMap<String, Vec<usize>> = HashMap::new();
    let mut in_edges: HashMap<String, Vec<usize>> = HashMap::new();
    let mut endpoint_ids: HashSet<String> = HashSet::new();
    for (idx, e) in all_edges.iter().enumerate() {
        out_edges.entry(e.src.clone()).or_default().push(idx);
        in_edges.entry(e.dst.clone()).or_default().push(idx);
        endpoint_ids.insert(e.src.clone());
        endpoint_ids.insert(e.dst.clone());
    }
    let needs_neighbor_layer = rules.iter().any(|r| {
        r.require_relation
            .as_ref()
            .is_some_and(|rr| rr.target_layers.as_ref().is_some_and(|v| !v.is_empty()))
    });
    let neighbor_layer_map: HashMap<String, String> = if needs_neighbor_layer && !endpoint_ids.is_empty()
    {
        let ids: Vec<String> = endpoint_ids.into_iter().collect();
        c.store()
            .nodes_by_ids(&ns, &ids)
            .await
            .map_err(|e| e.to_string())?
            .into_iter()
            .filter_map(|n| n.id.map(|id| (id, n.layer)))
            .collect()
    } else {
        HashMap::new()
    };

    let mut rule_reports: Vec<Value> = Vec::with_capacity(rules.len());
    let mut all_counterexamples: Vec<Value> = Vec::new();
    let mut rules_passed = 0usize;
    let mut total_violations = 0usize;

    for rule in rules {
        let mut filter = NodeFilter::new().limit(5000);
        if let Some(ks) = &rule.kinds {
            if !ks.is_empty() {
                filter = filter.kinds(ks.clone());
            }
        }
        let eff_layers: Option<Vec<String>> = rule
            .layers
            .as_deref()
            .or(plan_layers)
            .map(|ls| {
                ls.iter()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty());
        if let Some(ls) = eff_layers {
            filter = filter.layers(ls);
        }
        if let Some(sp) = &rule.slug_prefix {
            if !sp.trim().is_empty() {
                filter = filter.slug_prefix(sp.trim());
            }
        }
        for pf in prop_conditions_to_filters(&rule.props)? {
            filter = filter.prop(pf);
        }

        let subjects = c.query_nodes(&filter).await.map_err(|e| e.to_string())?;
        let checked = subjects.len();
        let mut violations: Vec<Value> = Vec::new();
        let mut violation_count = 0usize;

        for subj in &subjects {
            let sid = subj.id.clone().unwrap_or_default();
            let mut reasons: Vec<String> = Vec::new();

            if !rule.require_props.is_empty()
                && !matches_prop_conditions(&subj.props, &rule.require_props)
            {
                reasons.push("failed require_props condition".to_string());
            }

            if let Some(req) = &rule.require_relation {
                let dir = req
                    .direction
                    .as_deref()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .unwrap_or_else(|| "out".to_string());
                let rel_wl: HashSet<String> = req
                    .rel_labels
                    .iter()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect();
                let tgt_layers: Option<Vec<String>> = req.target_layers.as_ref().map(|v| {
                    v.iter()
                        .map(|s| s.trim().to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect()
                });
                let tgt_kinds: Option<Vec<String>> = req.target_kinds.as_ref().map(|v| {
                    v.iter()
                        .map(|s| s.trim().to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect()
                });

                let mut matched_edges = 0usize;
                let mut check_edge = |e: &ResolvedEdgeRow, neighbor_id: &str, neighbor_kind: &str| {
                    if !req.include_tentative && !e.status.eq_ignore_ascii_case("confirmed") {
                        return;
                    }
                    if !rel_wl.is_empty() && !rel_wl.contains(&e.rel_label.trim().to_ascii_lowercase()) {
                        return;
                    }
                    if let Some(tks) = tgt_kinds.as_deref() {
                        if !tks.is_empty()
                            && !tks
                                .iter()
                                .any(|k| epistia::kind_matches_filter(neighbor_kind, k))
                        {
                            return;
                        }
                    }
                    if let Some(tls) = tgt_layers.as_deref() {
                        if !tls.is_empty() {
                            let n_layer = neighbor_layer_map
                                .get(neighbor_id)
                                .map(String::as_str)
                                .unwrap_or("base");
                            if !layer_allowed_pub(n_layer, Some(tls)) {
                                return;
                            }
                        }
                    }
                    matched_edges += 1;
                };

                if dir == "out" || dir == "both" {
                    if let Some(idxs) = out_edges.get(&sid) {
                        for &i in idxs {
                            let e = &all_edges[i];
                            check_edge(e, &e.dst, &e.dst_kind);
                        }
                    }
                }
                if dir == "in" || dir == "both" {
                    if let Some(idxs) = in_edges.get(&sid) {
                        for &i in idxs {
                            let e = &all_edges[i];
                            check_edge(e, &e.src, &e.src_kind);
                        }
                    }
                }

                if matched_edges < req.min_count {
                    reasons.push(format!(
                        "matched {matched_edges} relation(s), required >= {}",
                        req.min_count
                    ));
                }
                if let Some(max_c) = req.max_count {
                    if matched_edges > max_c {
                        reasons.push(format!(
                            "matched {matched_edges} relation(s), allowed <= {max_c}"
                        ));
                    }
                }
            }

            if !reasons.is_empty() {
                violation_count += 1;
                if violations.len() < v_cap {
                    let v_obj = json!({
                        "rule_id": rule.id,
                        "node_id": sid,
                        "label": subj.label,
                        "kind": subj.kind,
                        "slug": subj.slug,
                        "layer": subj.layer,
                        "reason": reasons.join("; "),
                    });
                    if all_counterexamples.len() < 100 {
                        all_counterexamples.push(v_obj.clone());
                    }
                    violations.push(v_obj);
                }
            }
        }

        let passed = violation_count == 0;
        if passed {
            rules_passed += 1;
        }
        total_violations += violation_count;
        rule_reports.push(json!({
            "id": rule.id,
            "description": rule.description,
            "passed": passed,
            "checked_nodes": checked,
            "passed_nodes": checked.saturating_sub(violation_count),
            "violation_count": violation_count,
            "violations": violations,
        }));
    }

    let status = if total_violations == 0 {
        AskStatus::SupportedWithinKnownGraph
    } else {
        AskStatus::CounterexampleFound
    };
    Ok(AskResult {
        namespace: ns,
        plan: plan.clone(),
        status,
        reason: format!(
            "Checked {} invariant rule(s): {rules_passed}/{} passed, {total_violations} total violation(s) (0 LLM, 0 Judge).",
            rules.len(),
            rules.len()
        ),
        data: json!({
            "op": "check_invariants",
            "rules_total": rules.len(),
            "rules_passed": rules_passed,
            "total_violations": total_violations,
            "rules": rule_reports,
        }),
        counterexamples: all_counterexamples,
        subject_checks: Vec::new(),
        decision_ids: Vec::new(),
        source_spans: Vec::new(),
        telemetry: zero_sql_telemetry(t0),
        narration: None,
    })
}

// ---------------------------------------------------------------------------
// Small internal helpers
// ---------------------------------------------------------------------------

async fn resolve_ids_and_slugs(
    c: &Epistia,
    ns: &str,
    ids: &[String],
    slugs: &[String],
) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for id in ids {
        let t = id.trim();
        if !t.is_empty() && seen.insert(t.to_string()) {
            out.push(t.to_string());
        }
    }
    for slug in slugs {
        let t = slug.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(n) = c
            .store()
            .get_node_by_slug(ns, t)
            .await
            .map_err(|e| e.to_string())?
        {
            if let Some(id) = n.id {
                if seen.insert(id.clone()) {
                    out.push(id);
                }
            }
        }
    }
    Ok(out)
}

/// Deterministic parent & sibling discovery for document-part / dataset-group nodes
/// connected via `part_of` (child -> parent) or `contains` (parent -> child) edges.
async fn compute_parent_contexts(
    c: &Epistia,
    ns: &str,
    seed_ids: &HashSet<String>,
    layers: Option<&[String]>,
    as_of: Option<&str>,
) -> HashMap<String, Value> {
    let Ok(edges) = c
        .store()
        .resolved_edges(
            ns,
            &[EdgeStatus::Confirmed, EdgeStatus::Tentative, EdgeStatus::Proposed],
            as_of,
        )
        .await
    else {
        return HashMap::new();
    };

    // Map child_id -> (parent_id, parent_label, parent_kind) and parent_id -> Vec<(child_id, child_label)>
    let mut child_to_parent: HashMap<String, (String, String, String)> = HashMap::new();
    let mut parent_to_children: HashMap<String, Vec<(String, String)>> = HashMap::new();
    let mut seen_pc: HashSet<(String, String)> = HashSet::new();

    for e in &edges {
        if !layer_allowed_pub(&e.layer, layers) {
            continue;
        }
        let rel_low = e.rel_label.trim().to_ascii_lowercase();
        let pair = if rel_low == "part_of" || rel_low == "belongs_to" {
            Some((
                e.src.clone(),
                e.src_label.clone(),
                e.dst.clone(),
                e.dst_label.clone(),
                e.dst_kind.clone(),
            ))
        } else if rel_low == "contains" || rel_low == "has_part" {
            Some((
                e.dst.clone(),
                e.dst_label.clone(),
                e.src.clone(),
                e.src_label.clone(),
                e.src_kind.clone(),
            ))
        } else {
            None
        };
        if let Some((cid, clbl, pid, plbl, pkind)) = pair {
            if seen_pc.insert((pid.clone(), cid.clone())) {
                parent_to_children
                    .entry(pid.clone())
                    .or_default()
                    .push((cid.clone(), clbl));
            }
            if seed_ids.contains(&cid) {
                child_to_parent.entry(cid).or_insert((pid, plbl, pkind));
            }
        }
    }

    let mut out: HashMap<String, Value> = HashMap::new();
    for (cid, (pid, plbl, pkind)) in child_to_parent {
        let Some(children) = parent_to_children.get_mut(&pid) else {
            continue;
        };
        if children.len() < 2 {
            continue; // only attach sibling context when the parent has multiple parts
        }
        children.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let total = children.len();
        let pos = children
            .iter()
            .position(|(id, _)| id == &cid)
            .map(|i| i + 1)
            .unwrap_or(1);
        let others: Vec<String> = children
            .iter()
            .filter(|(id, _)| id != &cid)
            .take(8)
            .map(|(_, lbl)| lbl.clone())
            .collect();
        let more_suffix = if total.saturating_sub(1) > others.len() {
            format!(", +{} more", total - 1 - others.len())
        } else {
            String::new()
        };
        let summary = format!(
            "Part {pos} of {total} in {pkind} '{plbl}' (other parts: {}{more_suffix})",
            others.join(", ")
        );
        out.insert(
            cid,
            json!({
                "parent_id": pid,
                "parent_label": plbl,
                "parent_kind": pkind,
                "position": pos,
                "sibling_count": total,
                "other_siblings": others,
                "summary": summary,
            }),
        );
    }
    out
}

fn resolved_edge_json(e: &ResolvedEdgeRow) -> Value {
    json!({
        "id": e.id,
        "src": e.src,
        "src_label": e.src_label,
        "src_kind": e.src_kind,
        "rel_id": e.rel_id,
        "rel": e.rel_label,
        "dst": e.dst,
        "dst_label": e.dst_label,
        "dst_kind": e.dst_kind,
        "layer": e.layer,
        "status": e.status,
        "judge_p": e.judge_p,
        "valid_from": e.valid_from,
        "valid_until": e.valid_until,
    })
}

fn zero_sql_telemetry(t0: Instant) -> Value {
    json!({
        "llm_calls": 0,
        "judge_calls": 0,
        "duration_ms": t0.elapsed().as_millis() as u64,
    })
}

fn clip_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn tokenize_words(s: &str) -> HashSet<String> {
    s.split(|ch: char| !ch.is_alphanumeric())
        .map(|w| w.to_ascii_lowercase())
        .filter(|w| w.len() >= 3)
        .collect()
}

fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f32;
    let union = a.union(b).count() as f32;
    if union == 0.0 {
        0.0
    } else {
        inter / union
    }
}

fn edge_matches_focus(e: &ResolvedEdgeRow, focus_tokens: &HashSet<String>) -> bool {
    if focus_tokens.is_empty() {
        return true;
    }
    let hay = tokenize_words(&format!("{} {} {}", e.src_label, e.rel_label, e.dst_label));
    !hay.is_disjoint(focus_tokens)
}

fn best_edge_quote(
    e: &ResolvedEdgeRow,
    ev_map: &HashMap<String, Vec<epistia::EdgeEvidenceRow>>,
) -> String {
    if let Some(rows) = ev_map.get(&e.id) {
        for r in rows {
            if let Some(q) = r.quote.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                return clip_str(q, 300);
            }
            if let Some(n) = r.note.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                return clip_str(n, 300);
            }
        }
    }
    if let Some(raw) = e.evidence.as_deref() {
        if let Ok(v) = serde_json::from_str::<Value>(raw) {
            if let Some(q) = v.get("quote").and_then(Value::as_str) {
                return clip_str(q, 300);
            }
            if let Some(n) = v.get("note").and_then(Value::as_str) {
                return clip_str(n, 300);
            }
        }
    }
    String::new()
}
