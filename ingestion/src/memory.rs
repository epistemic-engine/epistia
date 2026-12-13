//! Operational Memory Engine (Spoor 1 & Spoor 2) built on top of `epistia` + `epistia-ingest`.
//!
//! Keeps `Epistia::add_node` 100% deterministic while offering two higher-level memory operations:
//! - **Spoor 1 (`remember_structured`)**: accepts caller-supplied nodes/edges with zero extra LLM
//!   calls, performing two-stage semantic entity deduplication (deterministic tiers + optional
//!   Kev borderline verification when `verify=true`), relation reuse + synonym corroboration,
//!   extended P4 contradiction checks (`same_pair` + `same_src_rel`), and honest
//!   `related_existing_nodes` suggestions (never inventing speculative `related_to` edges).
//! - **Spoor 2 (`remember_note`)**: absorbs a free-text memory note ("decision, fact, or change")
//!   by pulling 3-track existing graph context (`select_context`) + `reference_date`, running a
//!   single memory-tailored LLM extraction pass (`extract_memory_note`), and delegating storage,
//!   dedup, corroboration, and verification to `remember_structured`.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use epistia::judge::Questions;
use epistia::reason::ask_logged;
use epistia::{
    AnswerValue, Epistia, Edge, EdgeEvidenceInput, EdgeStatus, Gate, Node, ReasonOpts,
    VariantLinkOpts, DEFAULT_LAYER,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::context::{select_context, ContextOpts};
use crate::extract::{extract_memory_note, find_quote_span};
use crate::llm::Llm;
use crate::units::{ReadingUnit, DEFAULT_MAX_UNIT_CHARS};
use crate::{
    canonical_active_rel_stem, cosine_sim, digit_bearing_tokens,
    find_synonym_edge_for_corroboration, ingest_document, kinds_compatible_for_merge, norm_key,
    should_semantically_merge, variant_qualifiers, verify_pending, IngestOpts,
    DEFAULT_RELATION_REUSE_THRESHOLD, DEFAULT_SEMANTIC_DEDUP_THRESHOLD,
};

/// Minimum cosine similarity for Kev borderline entity-resolution when `verify=true`.
pub const DEFAULT_BORDERLINE_DEDUP_FLOOR: f32 = 0.78;
/// Minimum cosine similarity for surfacing `related_existing_nodes` suggestions.
pub const DEFAULT_RELATED_COSINE_FLOOR: f32 = 0.72;
/// Maximum `same-(src, rel)` confirmed candidates checked by P4 per newly confirmed edge.
const MAX_SAME_SRC_REL_P4_CANDIDATES: usize = 5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RememberNodeInput {
    pub kind: String,
    pub label: String,
    pub body: String,
    #[serde(default)]
    pub layer: Option<String>,
    #[serde(default)]
    pub props: Option<Value>,
    #[serde(default)]
    pub quote: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RememberEdgeInput {
    pub src: String,
    pub rel_label: String,
    #[serde(default)]
    pub rel_body: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub quote: Option<String>,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
    #[serde(default)]
    pub layer: Option<String>,
    #[serde(default)]
    pub props: Option<Value>,
    pub dst: String,
}

#[derive(Debug, Clone)]
pub struct RememberStructuredOpts {
    pub layer: String,
    pub source_uri: String,
    pub source_text: Option<String>,
    /// Enable semantic entity deduplication against existing `node_vec` entries (default `true`).
    pub semantic_dedup: bool,
    /// Cosine threshold for general multi-word semantic dedup (default `0.88`).
    pub dedup_threshold: f32,
    /// Cosine threshold for same-label semantic relation reuse (default `0.75`).
    pub relation_reuse_threshold: f32,
    /// When `true` (and `verify == true` with a judge configured), verify borderline cosine
    /// candidates (`0.78..dedup_threshold`) in one C1-batched Kev `noul` call.
    pub kev_borderline_dedup: bool,
    /// Run P1 entailment + extended P4 contradiction checks (`same_pair` + `same_src_rel`).
    pub verify: bool,
    /// Run focused `link_variants` on newly created nodes when a judge is configured.
    pub link_variants: bool,
    /// Allow self-loop edges (`src == dst`) during structured/note remember (default `false`).
    pub allow_self_loops: bool,
    /// Max `related_existing_nodes` suggestions returned per newly created node (default `3`).
    pub related_limit: usize,
}

impl Default for RememberStructuredOpts {
    fn default() -> Self {
        Self {
            layer: DEFAULT_LAYER.to_string(),
            source_uri: "mcp://session".to_string(),
            source_text: None,
            semantic_dedup: true,
            dedup_threshold: DEFAULT_SEMANTIC_DEDUP_THRESHOLD,
            relation_reuse_threshold: DEFAULT_RELATION_REUSE_THRESHOLD,
            kev_borderline_dedup: true,
            verify: false,
            link_variants: false,
            allow_self_loops: false,
            related_limit: 3,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RememberNodeRef {
    pub label: String,
    pub id: String,
    pub canonical_label: String,
    pub merged: bool,
    #[serde(default)]
    pub props_merged: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticMergeRecord {
    pub input_label: String,
    pub canonical_id: String,
    pub canonical_label: String,
    pub cosine: f32,
    /// `"semantic_tier"` or `"kev_verified"`.
    pub via: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelatedNodeSuggestion {
    pub for_node_id: String,
    pub for_label: String,
    pub existing_id: String,
    pub existing_label: String,
    pub existing_kind: String,
    pub existing_body: String,
    pub cosine: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RememberEntailmentRecord {
    pub edge_id: String,
    pub status: String,
    pub probability: f32,
    pub margin: f32,
    pub gate: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RememberContradictionRecord {
    pub new_edge_id: String,
    pub existing_edge_id: String,
    pub contradiction_id: Option<String>,
    pub contradicts: bool,
    pub probability: f32,
    pub margin: f32,
    pub gate: String,
    /// `"same_pair"` or `"same_src_rel"`.
    pub scope: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RememberReport {
    pub source_id: String,
    pub nodes_created: usize,
    pub nodes_reused: usize,
    pub nodes_semantically_merged: usize,
    pub nodes: Vec<RememberNodeRef>,
    pub merged_nodes: Vec<SemanticMergeRecord>,
    pub related_existing_nodes: Vec<RelatedNodeSuggestion>,
    pub edges_proposed: usize,
    pub edges_corroborated: usize,
    pub edges_synonym_corroborated: usize,
    #[serde(default)]
    pub edges_self_loop_skipped: usize,
    pub edge_ids: Vec<String>,
    pub corroborated_edge_ids: Vec<String>,
    pub verified: bool,
    pub entailments: Vec<RememberEntailmentRecord>,
    pub contradictions: Vec<RememberContradictionRecord>,
    pub variants_linked: usize,
    pub entail_ms: u64,
    pub contradict_ms: u64,
    pub duration_ms: u64,
}

#[derive(Debug, Clone)]
pub struct RememberNoteOpts {
    pub source_uri: String,
    /// Optional ISO-8601 date (`YYYY-MM-DD`); defaults to today UTC so relative phrases
    /// like "starting today" / "vanaf nu" anchor cleanly to `valid_from`.
    pub reference_date: Option<String>,
    pub layer: String,
    pub verify: bool,
    pub link_variants: bool,
    pub semantic_dedup: bool,
    pub dedup_threshold: f32,
    pub kev_borderline_dedup: bool,
}

impl Default for RememberNoteOpts {
    fn default() -> Self {
        Self {
            source_uri: "epistia://memory/note".to_string(),
            reference_date: None,
            layer: DEFAULT_LAYER.to_string(),
            verify: true,
            link_variants: true,
            semantic_dedup: true,
            dedup_threshold: DEFAULT_SEMANTIC_DEDUP_THRESHOLD,
            kev_borderline_dedup: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RememberNoteReport {
    /// `"single_note"` or `"multi_unit_document"`.
    pub mode: String,
    pub reference_date: String,
    pub extracted_nodes: usize,
    pub extracted_edges: usize,
    #[serde(flatten)]
    pub report: RememberReport,
}

fn gate_label(g: Gate) -> String {
    match g {
        Gate::Accepted => "accepted".to_string(),
        Gate::BelowMargin => "below_margin".to_string(),
    }
}

fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

fn truncate_preview(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn non_empty_props(props: &Option<Value>) -> Option<Value> {
    props
        .as_ref()
        .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
        .cloned()
}

/// RFC 7396 in-memory JSON Merge Patch for combining props of intra-batch duplicate nodes.
fn merge_json_objects(base: &mut Value, patch: &Value) {
    let (Some(b_map), Some(p_map)) = (base.as_object_mut(), patch.as_object()) else {
        return;
    };
    for (k, pv) in p_map {
        if pv.is_null() {
            b_map.remove(k);
        } else if pv.is_object() {
            if let Some(bv) = b_map.get_mut(k).filter(|v| v.is_object()) {
                merge_json_objects(bv, pv);
            } else {
                let mut sub = Value::Object(Map::new());
                merge_json_objects(&mut sub, pv);
                b_map.insert(k.clone(), sub);
            }
        } else {
            b_map.insert(k.clone(), pv.clone());
        }
    }
}

/// Spoor 1: store structured operational memory nodes & edges with semantic entity dedup,
/// optional Kev borderline entity verification, multi-source synonym corroboration,
/// extended P4 contradiction checks (`same_pair` + `same_src_rel`), and honest
/// `related_existing_nodes` suggestions.
pub async fn remember_structured(
    c: &Epistia,
    nodes_in: &[RememberNodeInput],
    edges_in: &[RememberEdgeInput],
    opts: &RememberStructuredOpts,
) -> Result<RememberReport, String> {
    let t0 = Instant::now();
    if nodes_in.is_empty() && edges_in.is_empty() {
        return Err("remember_structured requires at least one node or edge".into());
    }

    let ns = c.namespace();
    let default_layer = if opts.layer.trim().is_empty() {
        DEFAULT_LAYER.to_string()
    } else {
        epistia::normalize_layer_name(&opts.layer).map_err(|e| e.to_string())?
    };

    let payload = opts.source_text.clone().unwrap_or_else(|| {
        let mut lines = Vec::new();
        for n in nodes_in {
            lines.push(format!("[{}] {}: {}", n.kind, n.label, n.body));
        }
        for e in edges_in {
            let detail = e
                .note
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| e.rel_body.as_deref().map(str::trim).filter(|s| !s.is_empty()))
                .unwrap_or("");
            if detail.is_empty() {
                lines.push(format!("{} —[{}]→ {}", e.src, e.rel_label, e.dst));
            } else {
                lines.push(format!("{} —[{} ({})]→ {}", e.src, e.rel_label, detail, e.dst));
            }
        }
        lines.join("\n")
    });

    let source_id = c
        .add_source(&opts.source_uri, Some("text/plain"), &payload)
        .await
        .map_err(|e| e.to_string())?;
    let payload_end = payload.len() as i64;

    let mut report = RememberReport {
        source_id: source_id.clone(),
        ..Default::default()
    };

    // Map normalized input label -> (resolved_id, canonical_label, merged_flag)
    let mut entity_map: HashMap<String, (String, String, bool)> = HashMap::new();
    let mut mention_requests: Vec<(String, Option<String>)> = Vec::new();
    let mut pending_prop_merges: Vec<(String, Value)> = Vec::new();

    struct UnmatchedNode {
        input_label: String,
        key: String,
        node: Node,
        quotes: Vec<Option<String>>,
    }
    let mut unmatched: Vec<UnmatchedNode> = Vec::new();
    let mut unmatched_idx: HashMap<String, usize> = HashMap::new();
    // Ordered list of (input_label, key) so `report.nodes` preserves input order.
    let mut input_order: Vec<(String, String)> = Vec::new();

    // Pass 1: exact match against batch and existing DB labels
    for n in nodes_in {
        let label = n.label.trim();
        let kind = n.kind.trim();
        if label.is_empty() || kind.is_empty() || kind == "label" || kind == "relation" {
            continue;
        }
        let node_layer = match n.layer.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => epistia::normalize_layer_name(raw).map_err(|e| e.to_string())?,
            None => default_layer.clone(),
        };
        if let Some(pr) = &n.props {
            epistia::validate_props_object(pr).map_err(|e| e.to_string())?;
        }
        let key = norm_key(label);
        input_order.push((label.to_string(), key.clone()));

        if let Some((id, _, _)) = entity_map.get(&key) {
            if let Some(pr) = non_empty_props(&n.props) {
                pending_prop_merges.push((id.clone(), pr));
            }
            mention_requests.push((id.clone(), n.quote.clone()));
            continue;
        }
        if let Some(existing_id) = c
            .find_entity(label, Some(kind))
            .await
            .map_err(|e| e.to_string())?
        {
            let canon_label = c
                .store()
                .get_node(ns, &existing_id)
                .await
                .ok()
                .flatten()
                .map(|x| x.label)
                .unwrap_or_else(|| label.to_string());
            entity_map.insert(key, (existing_id.clone(), canon_label, false));
            report.nodes_reused += 1;
            if let Some(pr) = non_empty_props(&n.props) {
                pending_prop_merges.push((existing_id.clone(), pr));
            }
            mention_requests.push((existing_id, n.quote.clone()));
            continue;
        }

        if let Some(&idx) = unmatched_idx.get(&key) {
            unmatched[idx].quotes.push(n.quote.clone());
            if let Some(pr) = non_empty_props(&n.props) {
                match &mut unmatched[idx].node.props {
                    Some(existing_pr) => merge_json_objects(existing_pr, &pr),
                    slot @ None => *slot = Some(pr),
                }
            }
        } else {
            let id = uuid::Uuid::now_v7().to_string();
            let mut node = Node::new(kind, label, n.body.trim())
                .id(&id)
                .source_id(&source_id)
                .layer(&node_layer);
            if let Some(pr) = &n.props {
                node = node.props(pr.clone());
            }
            let idx = unmatched.len();
            unmatched_idx.insert(key.clone(), idx);
            unmatched.push(UnmatchedNode {
                input_label: label.to_string(),
                key,
                node,
                quotes: vec![n.quote.clone()],
            });
        }
    }

    // Pre-scan relations in `edges_in` so any unmatched relation texts are embedded
    // in the EXACT SAME single D32 batch call as unmatched content nodes!
    let mut rel_ids: HashMap<(String, String), String> = HashMap::new();
    let mut rel_vec_cache: HashMap<(String, String), Vec<f32>> = HashMap::new();
    let mut unmatched_rel_keys: Vec<((String, String), String)> = Vec::new();
    let mut unmatched_rel_seen: HashSet<(String, String)> = HashSet::new();
    if c.embedder().is_some() {
        for e in edges_in {
            let rel_label = e.rel_label.trim();
            if rel_label.is_empty() {
                continue;
            }
            let explicit_body = e.rel_body.as_deref().map(str::trim).filter(|s| !s.is_empty());
            let resolved_body = explicit_body.unwrap_or(rel_label);
            let rkey = (norm_key(rel_label), norm_key(resolved_body));
            if rel_ids.contains_key(&rkey) || !unmatched_rel_seen.insert(rkey.clone()) {
                continue;
            }
            if let Some(existing) = c
                .find_relation(rel_label, explicit_body)
                .await
                .map_err(|er| er.to_string())?
            {
                rel_ids.insert(rkey, existing);
            } else {
                unmatched_rel_keys.push((rkey, c.embed_node_text(rel_label, resolved_body)));
            }
        }
    }

    // Pass 2: ONE batched embed call (D32: unmatched content nodes + unmatched relations)
    // -> semantic dedup (tiers + chunked Kev borderline) + intra-batch dedup + honest
    // `related_existing_nodes` + zero-double-embed insertion.
    let mut newly_created_ids: Vec<String> = Vec::new();
    let mut pending_preembedded: Vec<(Node, Option<Vec<f32>>)> = Vec::new();
    let mut pending_unembedded: Vec<Node> = Vec::new();

    if !unmatched.is_empty() || !unmatched_rel_keys.is_empty() {
        if let Some(embedder) = c.embedder() {
            let node_count = unmatched.len();
            let mut texts: Vec<String> = Vec::with_capacity(node_count + unmatched_rel_keys.len());
            for u in &unmatched {
                texts.push(c.embed_node_text(&u.node.label, &u.node.body));
            }
            for (_, rtext) in &unmatched_rel_keys {
                texts.push(rtext.clone());
            }
            let mut vectors = embedder.embed(&texts).await.map_err(|e| e.to_string())?;
            if vectors.len() != texts.len() {
                return Err(format!(
                    "embedder returned {} vectors for {} unmatched items",
                    vectors.len(),
                    texts.len()
                ));
            }
            let rel_vectors = vectors.split_off(node_count);
            for ((rkey, _), rvec) in unmatched_rel_keys.into_iter().zip(rel_vectors) {
                rel_vec_cache.insert(rkey, rvec);
            }

            let thresh = opts.dedup_threshold.clamp(0.5, 1.0);
            let dedup_floor = (thresh - 0.28).max(0.58).min(thresh);
            let query_floor = dedup_floor.min(DEFAULT_RELATED_COSINE_FLOOR);

            // Stage A: gather KNN candidates per unmatched node against existing DB nodes ONLY,
            // resolve deterministic tier merges, and collect borderline candidates for chunked Kev verification.
            struct StagedNode {
                unmatched: UnmatchedNode,
                vec: Vec<f32>,
                resolved_merge: Option<(String, String, f32, String)>, // (id, label, sim, via)
                borderline_cand: Option<(String, String, String, f32)>, // (id, label, kind, sim)
                related_cands: Vec<(String, String, String, f32)>,
            }
            let mut staged: Vec<StagedNode> = Vec::with_capacity(unmatched.len());

            for (u, vec) in unmatched.into_iter().zip(vectors) {
                let db_cands = c
                    .nearest_content_nodes(&vec, 8, query_floor)
                    .await
                    .unwrap_or_default();

                let mut best_tier: Option<(String, String, f32)> = None;
                let mut best_borderline: Option<(String, String, String, f32)> = None;

                if opts.semantic_dedup {
                    for (cid, clabel, ckind, sim) in &db_cands {
                        if should_semantically_merge(
                            &u.node.label,
                            &u.node.kind,
                            clabel,
                            ckind,
                            *sim,
                            thresh,
                        ) {
                            if best_tier.as_ref().is_none_or(|(_, _, bsim)| *sim > *bsim) {
                                best_tier = Some((cid.clone(), clabel.clone(), *sim));
                            }
                        } else if opts.verify
                            && opts.kev_borderline_dedup
                            && c.judge_provider().is_some()
                            && *sim >= DEFAULT_BORDERLINE_DEDUP_FLOOR
                            && kinds_compatible_for_merge(&u.node.kind, ckind)
                            && digit_bearing_tokens(&u.node.label) == digit_bearing_tokens(clabel)
                            && variant_qualifiers(&u.node.label) == variant_qualifiers(clabel)
                            && best_borderline
                                .as_ref()
                                .is_none_or(|(_, _, _, bsim)| *sim > *bsim)
                        {
                            best_borderline = Some((
                                cid.clone(),
                                clabel.clone(),
                                ckind.clone(),
                                *sim,
                            ));
                        }
                    }
                }

                let related_cands: Vec<(String, String, String, f32)> = if opts.related_limit > 0 {
                    db_cands
                        .into_iter()
                        .filter(|(_, _, _, sim)| *sim >= DEFAULT_RELATED_COSINE_FLOOR)
                        .take(opts.related_limit + 2)
                        .collect()
                } else {
                    Vec::new()
                };

                let has_tier = best_tier.is_some();
                staged.push(StagedNode {
                    unmatched: u,
                    vec,
                    resolved_merge: best_tier
                        .map(|(id, lbl, sim)| (id, lbl, sim, "semantic_tier".to_string())),
                    borderline_cand: if !has_tier { best_borderline } else { None },
                    related_cands,
                });
            }

            // Stage B: C1-batched Kev `noul` chunks for borderline entity pairs (respecting max_questions & state_budget)
            let borderline_indices: Vec<usize> = staged
                .iter()
                .enumerate()
                .filter_map(|(idx, s)| s.borderline_cand.as_ref().map(|_| idx))
                .collect();

            if !borderline_indices.is_empty() {
                if let Some(judge) = c.judge_provider() {
                    let cand_ids: Vec<String> = borderline_indices
                        .iter()
                        .filter_map(|&idx| {
                            staged[idx].borderline_cand.as_ref().map(|(id, _, _, _)| id.clone())
                        })
                        .collect();
                    let cand_nodes: HashMap<String, Node> = c
                        .store()
                        .nodes_by_ids(ns, &cand_ids)
                        .await
                        .unwrap_or_default()
                        .into_iter()
                        .filter_map(|n| n.id.clone().map(|id| (id, n)))
                        .collect();

                    let caps = judge.caps().await.ok();
                    let max_q = caps
                        .as_ref()
                        .map(|cp| (cp.max_questions as usize).clamp(1, 16))
                        .unwrap_or(12);
                    let max_bytes = caps
                        .as_ref()
                        .map(epistia::judge::budget::state_budget)
                        .unwrap_or(24_000);

                    struct BorderlineItem {
                        staged_idx: usize,
                        qid: String,
                        prompt: String,
                        pair_json: Value,
                        cid: String,
                        clabel: String,
                        sim: f32,
                    }
                    let items: Vec<BorderlineItem> = borderline_indices
                        .iter()
                        .map(|&idx| {
                            let s = &staged[idx];
                            let (cid, clabel, ckind, sim) = s.borderline_cand.as_ref().unwrap();
                            let cbody = cand_nodes
                                .get(cid)
                                .map(|n| n.body.as_str())
                                .unwrap_or("");
                            let qid = format!("same_{idx}");
                            let pair_json = json!({
                                "pair_id": qid,
                                "incoming": {
                                    "label": s.unmatched.node.label,
                                    "kind": s.unmatched.node.kind,
                                    "body": truncate_preview(&s.unmatched.node.body, 280),
                                },
                                "existing": {
                                    "label": clabel,
                                    "kind": ckind,
                                    "body": truncate_preview(cbody, 280),
                                },
                                "cosine": round3(*sim),
                            });
                            let prompt = format!(
                                "Do incoming entity \"{}\" and existing entity \"{}\" refer to the exact same real-world entity or system (merely alternate names/aliases, NOT distinct versions or separate systems)?",
                                s.unmatched.node.label, clabel
                            );
                            BorderlineItem {
                                staged_idx: idx,
                                qid,
                                prompt,
                                pair_json,
                                cid: cid.clone(),
                                clabel: clabel.clone(),
                                sim: *sim,
                            }
                        })
                        .collect();

                    let ropts = ReasonOpts {
                        margin: c.default_margin(),
                        ..Default::default()
                    };
                    let mut start = 0usize;
                    while start < items.len() {
                        let mut end = start + 1;
                        while end < items.len() && (end - start) < max_q {
                            let cand_state = json!({
                                "entity_resolution_pairs": items[start..=end]
                                    .iter()
                                    .map(|it| &it.pair_json)
                                    .collect::<Vec<_>>()
                            });
                            let mut cand_qs = Questions::new();
                            for it in &items[start..=end] {
                                cand_qs = cand_qs.noul(it.qid.clone(), it.prompt.clone());
                            }
                            if cand_state.to_string().len() + cand_qs.serialized_len() > max_bytes {
                                break;
                            }
                            end += 1;
                        }

                        let chunk = &items[start..end];
                        let state = json!({
                            "entity_resolution_pairs": chunk
                                .iter()
                                .map(|it| &it.pair_json)
                                .collect::<Vec<_>>()
                        });
                        let mut questions = Questions::new();
                        for it in chunk {
                            questions = questions.noul(it.qid.clone(), it.prompt.clone());
                        }
                        match ask_logged(c.store(), judge.as_ref(), ns, &state, &questions, &ropts).await {
                            Ok(jud) => {
                                for it in chunk {
                                    if let Some(ans) = jud.answers.get(&it.qid) {
                                        if matches!(ans.value, AnswerValue::Bool(true))
                                            && ans.gate == Gate::Accepted
                                        {
                                            staged[it.staged_idx].resolved_merge = Some((
                                                it.cid.clone(),
                                                it.clabel.clone(),
                                                it.sim,
                                                "kev_verified".to_string(),
                                            ));
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("epistia-ingest WARN: Kev borderline entity dedup failed: {e}");
                            }
                        }
                        start = end;
                    }
                }
            }

            // Stage C: finalize DB merges AND run intra-batch dedup after Stage B (so Kev-rejected
            // borderline nodes still participate in intra-batch dedup + prop merging).
            let mut related_node_ids_needed: HashSet<String> = HashSet::new();
            let mut raw_related: Vec<(String, String, String, String, String, f32)> = Vec::new();
            let mut accepted_in_batch: Vec<(String, String, String, Vec<f32>, usize)> = Vec::new();

            for mut s in staged {
                if opts.semantic_dedup && s.resolved_merge.is_none() {
                    let mut best_intra: Option<(String, String, f32, usize)> = None;
                    for (aid, alabel, akind, avec, p_idx) in &accepted_in_batch {
                        let sim = cosine_sim(&s.vec, avec);
                        if sim >= dedup_floor
                            && should_semantically_merge(
                                &s.unmatched.node.label,
                                &s.unmatched.node.kind,
                                alabel,
                                akind,
                                sim,
                                thresh,
                            )
                            && best_intra
                                .as_ref()
                                .is_none_or(|(_, _, bsim, _)| sim > *bsim)
                            {
                                best_intra = Some((aid.clone(), alabel.clone(), sim, *p_idx));
                            }
                    }
                    if let Some((canon_id, canon_label, sim, p_idx)) = best_intra {
                        if let Some(pr) = non_empty_props(&s.unmatched.node.props) {
                            match &mut pending_preembedded[p_idx].0.props {
                                Some(existing_pr) => merge_json_objects(existing_pr, &pr),
                                slot @ None => *slot = Some(pr),
                            }
                        }
                        s.resolved_merge = Some((
                            canon_id,
                            canon_label,
                            sim,
                            "semantic_tier".to_string(),
                        ));
                    }
                }

                let u = s.unmatched;
                if let Some((canon_id, canon_label, sim, via)) = s.resolved_merge {
                    entity_map.insert(u.key, (canon_id.clone(), canon_label.clone(), true));
                    report.nodes_reused += 1;
                    report.nodes_semantically_merged += 1;
                    if let Some(pr) = non_empty_props(&u.node.props) {
                        // Only queue DB `PropsPatch::Merge` if `canon_id` is an existing DB node
                        // (intra-batch targets were already merged directly into `pending_preembedded`).
                        if !accepted_in_batch.iter().any(|(aid, _, _, _, _)| aid == &canon_id) {
                            pending_prop_merges.push((canon_id.clone(), pr));
                        }
                    }
                    report.merged_nodes.push(SemanticMergeRecord {
                        input_label: u.input_label,
                        canonical_id: canon_id.clone(),
                        canonical_label: canon_label,
                        cosine: round3(sim),
                        via,
                    });
                    for q in u.quotes {
                        mention_requests.push((canon_id.clone(), q));
                    }
                } else {
                    let id = u.node.id.clone().unwrap_or_else(|| uuid::Uuid::now_v7().to_string());
                    let lbl = u.node.label.clone();
                    let kind = u.node.kind.clone();
                    entity_map.insert(u.key, (id.clone(), lbl.clone(), false));
                    newly_created_ids.push(id.clone());
                    let p_idx = pending_preembedded.len();
                    pending_preembedded.push((u.node, Some(s.vec.clone())));
                    accepted_in_batch.push((id.clone(), lbl.clone(), kind, s.vec, p_idx));
                    report.nodes_created += 1;
                    for q in u.quotes {
                        mention_requests.push((id.clone(), q));
                    }
                    let mut kept = 0usize;
                    for (cid, clbl, ckind, sim) in s.related_cands {
                        if cid == id || kept >= opts.related_limit {
                            continue;
                        }
                        related_node_ids_needed.insert(cid.clone());
                        raw_related.push((id.clone(), lbl.clone(), cid, clbl, ckind, sim));
                        kept += 1;
                    }
                }
            }

            if !raw_related.is_empty() {
                let ids_vec: Vec<String> = related_node_ids_needed.into_iter().collect();
                let bodies: HashMap<String, String> = c
                    .store()
                    .nodes_by_ids(ns, &ids_vec)
                    .await
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|n| n.id.map(|id| (id, truncate_preview(&n.body, 200))))
                    .collect();
                for (fid, flbl, eid, elbl, ekind, sim) in raw_related {
                    let ebody = bodies.get(&eid).cloned().unwrap_or_default();
                    report.related_existing_nodes.push(RelatedNodeSuggestion {
                        for_node_id: fid,
                        for_label: flbl,
                        existing_id: eid,
                        existing_label: elbl,
                        existing_kind: ekind,
                        existing_body: ebody,
                        cosine: round3(sim),
                    });
                }
            }
        } else {
            // No embedder configured (offline / text-only mode)
            for u in unmatched {
                let id = u.node.id.clone().unwrap_or_else(|| uuid::Uuid::now_v7().to_string());
                let lbl = u.node.label.clone();
                entity_map.insert(u.key, (id.clone(), lbl, false));
                newly_created_ids.push(id.clone());
                pending_unembedded.push(u.node);
                report.nodes_created += 1;
                for q in u.quotes {
                    mention_requests.push((id.clone(), q));
                }
            }
        }
    }

    // Persist new content nodes first so relation/edge lookups can resolve all endpoints
    if !pending_preembedded.is_empty() {
        c.add_nodes_preembedded(pending_preembedded)
            .await
            .map_err(|e| e.to_string())?;
    }
    if !pending_unembedded.is_empty() {
        c.add_nodes(pending_unembedded)
            .await
            .map_err(|e| e.to_string())?;
    }

    // Apply `PropsPatch::Merge` for reused or semantically merged existing DB nodes (0 embedder calls)
    let mut merged_prop_ids: HashSet<String> = HashSet::new();
    for (existing_id, patch) in pending_prop_merges {
        if let Ok(Some(existing_node)) = c.store().get_node(ns, &existing_id).await {
            if !c.layer_is_readonly(&existing_node.layer).await.unwrap_or(true) {
                if let Err(e) = c
                    .update_node(&existing_id, epistia::NodeUpdate::merge_props(patch))
                    .await
                {
                    eprintln!("epistia-ingest WARN: props merge failed on {existing_id}: {e}");
                } else {
                    merged_prop_ids.insert(existing_id);
                }
            }
        }
    }

    // Build `report.nodes` in input order
    for (input_lbl, key) in input_order {
        if let Some((id, canon_lbl, merged)) = entity_map.get(&key) {
            report.nodes.push(RememberNodeRef {
                label: input_lbl,
                id: id.clone(),
                canonical_label: canon_lbl.clone(),
                merged: *merged,
                props_merged: merged_prop_ids.contains(id),
            });
        }
    }

    // Pass 3: resolve edges with relation reuse + multi-source synonym corroboration
    let mut existing_rel_vecs: Option<HashMap<String, Vec<f32>>> = None;
    let mut pending_rel_nodes: Vec<(Node, Option<Vec<f32>>)> = Vec::new();
    let mut pending_rel_unembedded: Vec<Node> = Vec::new();

    struct PendingNewEdge {
        src: String,
        rel_id: String,
        rel_label: String,
        dst: String,
        note: Option<String>,
        quote: Option<String>,
        valid_from: Option<String>,
        valid_until: Option<String>,
        layer: String,
        props: Option<Value>,
    }
    let mut pending_edges: Vec<PendingNewEdge> = Vec::new();
    let mut edge_seen: HashSet<(String, String, String)> = HashSet::new();
    let mut corroborated_for_verify: Vec<String> = Vec::new();

    for e in edges_in {
        let src_key = norm_key(&e.src);
        let src = if let Some((id, _, _)) = entity_map.get(&src_key) {
            id.clone()
        } else if let Some(id) = c.find_entity(&e.src, None).await.map_err(|er| er.to_string())? {
            entity_map.insert(src_key, (id.clone(), e.src.trim().to_string(), false));
            id
        } else {
            continue;
        };
        let dst_key = norm_key(&e.dst);
        let dst = if let Some((id, _, _)) = entity_map.get(&dst_key) {
            id.clone()
        } else if let Some(id) = c.find_entity(&e.dst, None).await.map_err(|er| er.to_string())? {
            entity_map.insert(dst_key, (id.clone(), e.dst.trim().to_string(), false));
            id
        } else {
            continue;
        };
        let rel_label = e.rel_label.trim();
        if rel_label.is_empty() {
            continue;
        }
        if !opts.allow_self_loops && src == dst {
            report.edges_self_loop_skipped += 1;
            continue;
        }
        if !edge_seen.insert((src.clone(), norm_key(rel_label), dst.clone())) {
            continue;
        }

        let explicit_body = e.rel_body.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let resolved_body = explicit_body.unwrap_or(rel_label);
        let clean_note = e
            .note
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let clean_quote = e
            .quote
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);

        // Check exact or synonymous existing edge for corroboration!
        let existing_exact = c
            .store()
            .find_edge_by_endpoints_and_rel(ns, &src, rel_label, &dst)
            .await
            .map_err(|er| er.to_string())?;
        let (existing_match, via_synonym) = match existing_exact {
            Some(ex) => (Some(ex), false),
            None => {
                let syn = find_synonym_edge_for_corroboration(
                    c,
                    &src,
                    &dst,
                    rel_label,
                    resolved_body,
                    &mut rel_vec_cache,
                    &mut existing_rel_vecs,
                )
                .await?;
                let is_syn = syn.is_some();
                (syn, is_syn)
            }
        };

        if let Some(existing) = existing_match {
            mention_requests.push((src.clone(), clean_quote.clone()));
            mention_requests.push((dst.clone(), clean_quote.clone()));
            let needs_score = c
                .store()
                .upsert_edge_evidence(
                    ns,
                    EdgeEvidenceInput {
                        edge_id: existing.id.clone(),
                        source_id: source_id.clone(),
                        section: None,
                        quote: clean_quote.clone(),
                        note: clean_note.clone(),
                    },
                )
                .await
                .map_err(|er| er.to_string())?;
            report.edges_corroborated += 1;
            if let Some(ep) = &e.props {
                epistia::validate_props_object(ep).map_err(|er| er.to_string())?;
                let _ = c
                    .store()
                    .update_edge(ns, &existing.id, &epistia::EdgeUpdate::merge_props(ep.clone()))
                    .await;
            }
            if via_synonym {
                report.edges_synonym_corroborated += 1;
            }
            if !report.corroborated_edge_ids.contains(&existing.id) {
                report.corroborated_edge_ids.push(existing.id.clone());
            }
            if needs_score && !corroborated_for_verify.contains(&existing.id) {
                corroborated_for_verify.push(existing.id);
            }
            continue;
        }

        // Reuse existing exact or semantically equivalent relation node
        let rkey = (norm_key(rel_label), norm_key(resolved_body));
        let rel_id = if let Some(id) = rel_ids.get(&rkey) {
            id.clone()
        } else if let Some(existing) = c
            .find_relation(rel_label, explicit_body)
            .await
            .map_err(|er| er.to_string())?
        {
            rel_ids.insert(rkey, existing.clone());
            existing
        } else if let Some(embedder) = c.embedder() {
            let text = c.embed_node_text(rel_label, resolved_body);
            let vec = if let Some(cached) = rel_vec_cache.get(&rkey) {
                cached.clone()
            } else {
                let mut vs = embedder.embed(&[text]).await.map_err(|er| er.to_string())?;
                let v = vs.pop().ok_or("embedder returned 0 vectors for relation")?;
                rel_vec_cache.insert(rkey.clone(), v.clone());
                v
            };
            let rel_thresh = opts.relation_reuse_threshold.clamp(0.0, 1.0);
            let found_sem = if rel_thresh > 0.0 {
                c.store()
                    .find_similar_relation_same_label(ns, rel_label, &vec, rel_thresh)
                    .await
                    .ok()
                    .flatten()
                    .map(|(id, _)| id)
            } else {
                None
            };
            if let Some(sem_id) = found_sem {
                rel_ids.insert(rkey, sem_id.clone());
                sem_id
            } else {
                let id = uuid::Uuid::now_v7().to_string();
                pending_rel_nodes.push((
                    Node::new("relation", rel_label, resolved_body)
                        .id(&id)
                        .source_id(&source_id),
                    Some(vec),
                ));
                rel_ids.insert(rkey, id.clone());
                id
            }
        } else {
            let id = uuid::Uuid::now_v7().to_string();
            pending_rel_unembedded.push(
                Node::new("relation", rel_label, resolved_body)
                    .id(&id)
                    .source_id(&source_id),
            );
            rel_ids.insert(rkey, id.clone());
            id
        };

        let vf = e
            .valid_from
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let vu = e
            .valid_until
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let edge_layer = match e.layer.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => epistia::normalize_layer_name(raw).map_err(|er| er.to_string())?,
            None => default_layer.clone(),
        };
        if let Some(ep) = &e.props {
            epistia::validate_props_object(ep).map_err(|er| er.to_string())?;
        }
        pending_edges.push(PendingNewEdge {
            src,
            rel_id,
            rel_label: rel_label.to_string(),
            dst,
            note: clean_note,
            quote: clean_quote,
            valid_from: vf,
            valid_until: vu,
            layer: edge_layer,
            props: e.props.clone(),
        });
    }

    if !pending_rel_nodes.is_empty() {
        c.add_nodes_preembedded(pending_rel_nodes)
            .await
            .map_err(|e| e.to_string())?;
    }
    if !pending_rel_unembedded.is_empty() {
        c.add_nodes(pending_rel_unembedded)
            .await
            .map_err(|e| e.to_string())?;
    }

    // Pass 4: record exact quote-anchored mentions
    let mut mention_seen: HashSet<(String, i64, i64)> = HashSet::new();
    for (nid, quote_opt) in mention_requests {
        let (s, e) = if let Some(q) = quote_opt.as_deref().filter(|q| !q.trim().is_empty()) {
            find_quote_span(&payload, Some(q), 0, payload.len())
        } else {
            (0, payload_end)
        };
        if mention_seen.insert((nid.clone(), s, e)) {
            c.add_mention(&nid, &source_id, s, e)
                .await
                .map_err(|er| er.to_string())?;
        }
    }

    // Insert new proposed edges + seed initial `edge_evidence` rows
    #[allow(clippy::type_complexity)]
    let mut new_edge_meta: Vec<(String, String, String, String, Option<String>, Option<String>)> =
        Vec::new();
    for pe in pending_edges {
        let mut edge = Edge::proposed(&pe.src, &pe.rel_id, &pe.dst).layer(&pe.layer);
        let mut ev_map = Map::new();
        if let Some(n) = &pe.note {
            ev_map.insert("note".into(), json!(n));
        }
        if let Some(q) = &pe.quote {
            ev_map.insert("quote".into(), json!(q));
        }
        if !ev_map.is_empty() {
            edge.evidence = Some(Value::Object(ev_map).to_string());
        }
        edge.valid_from = pe.valid_from.clone();
        edge.valid_until = pe.valid_until.clone();
        edge.props = pe.props.clone();

        let eid = c.add_edge(edge).await.map_err(|er| er.to_string())?;
        let _ = c
            .store()
            .upsert_edge_evidence(
                ns,
                EdgeEvidenceInput {
                    edge_id: eid.clone(),
                    source_id: source_id.clone(),
                    section: None,
                    quote: pe.quote.clone(),
                    note: pe.note.clone(),
                },
            )
            .await;
        report.edge_ids.push(eid.clone());
        new_edge_meta.push((eid, pe.src, pe.rel_label, pe.dst, pe.valid_from, pe.valid_until));
    }
    report.edges_proposed = report.edge_ids.len();

    // Pass 5: verification (P1 entailment + extended P4 contradiction checks)
    let mut verify_targets: Vec<String> = report.edge_ids.clone();
    for cid in corroborated_for_verify {
        if !verify_targets.contains(&cid) {
            verify_targets.push(cid);
        }
    }

    if opts.verify && !verify_targets.is_empty() {
        if let Some(j) = c.judge_provider() {
            report.verified = true;
            let verify_opts = ReasonOpts {
                margin: c.default_margin(),
                ..Default::default()
            };

            // Collect P4 candidates BEFORE entailment (both same_pair and same_src_rel!)
            let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
            let mut p4_candidates: Vec<(String, String, &'static str)> = Vec::new();

            for (new_eid, src, rel_label, dst, new_vf, new_vu) in &new_edge_meta {
                // Scope 1: exact same endpoint pair (forward & reverse)
                for (a, b) in [(src.as_str(), dst.as_str()), (dst.as_str(), src.as_str())] {
                    if let Ok(existing) = c.store().edges_between(ns, a, b).await {
                        for ex in existing {
                            if ex.status == "confirmed"
                                && ex.id != *new_eid
                                && epistia::intervals_overlap(
                                    new_vf.as_deref(),
                                    new_vu.as_deref(),
                                    ex.valid_from.as_deref(),
                                    ex.valid_until.as_deref(),
                                )
                            {
                                let key = (new_eid.clone(), ex.id.clone());
                                if seen_pairs.insert(key) {
                                    p4_candidates.push((new_eid.clone(), ex.id, "same_pair"));
                                }
                            }
                        }
                    }
                }

                // Scope 2: same `(src, synonymous rel)` pointing to a DIFFERENT `dst`
                // Catches operational memory updates like `Kev runs_on MacMini` vs `Kev runs_on LlamaBox`!
                let new_stem = canonical_active_rel_stem(rel_label);
                let new_norm = norm_key(rel_label);
                if let Ok(node_edges) = c.store().resolved_edges_for_node(ns, src).await {
                    let mut added_for_edge = 0usize;
                    for ex in node_edges {
                        if added_for_edge >= MAX_SAME_SRC_REL_P4_CANDIDATES {
                            break;
                        }
                        if ex.src == *src
                            && ex.dst != *dst
                            && ex.status == "confirmed"
                            && ex.id != *new_eid
                            && (norm_key(&ex.rel_label) == new_norm
                                || canonical_active_rel_stem(&ex.rel_label) == new_stem)
                            && epistia::intervals_overlap(
                                new_vf.as_deref(),
                                new_vu.as_deref(),
                                ex.valid_from.as_deref(),
                                ex.valid_until.as_deref(),
                            )
                        {
                            let key = (new_eid.clone(), ex.id.clone());
                            if seen_pairs.insert(key) {
                                p4_candidates.push((new_eid.clone(), ex.id, "same_src_rel"));
                                added_for_edge += 1;
                            }
                        }
                    }
                }
            }

            // P1 entailment (corroboration-aware)
            let entail_t0 = Instant::now();
            let ents = epistia::reason::entail_selection_with_alpha(
                c.store(),
                j.as_ref(),
                ns,
                &verify_targets,
                &verify_opts,
                c.corroboration_alpha(),
            )
            .await
            .map_err(|e| e.to_string())?;
            report.entail_ms = entail_t0.elapsed().as_millis() as u64;

            let confirmed_new: HashSet<String> = ents
                .iter()
                .filter(|r| r.status == EdgeStatus::Confirmed)
                .map(|r| r.edge_id.clone())
                .collect();

            for ent in &ents {
                report.entailments.push(RememberEntailmentRecord {
                    edge_id: ent.edge_id.clone(),
                    status: ent.status.as_str().to_string(),
                    probability: ent.answer.probability,
                    margin: ent.answer.margin,
                    gate: gate_label(ent.answer.gate),
                });
            }

            // P4 contradiction check (C1-batched; never auto-supersede!)
            let rejected_new: HashSet<String> = ents
                .iter()
                .filter(|r| r.status == EdgeStatus::Rejected)
                .map(|r| r.edge_id.clone())
                .collect();
            let filtered_p4: Vec<(String, String, &'static str)> = p4_candidates
                .into_iter()
                .filter(|(new_eid, _, scope)| {
                    !rejected_new.contains(new_eid)
                        && (*scope != "same_src_rel" || confirmed_new.contains(new_eid))
                })
                .collect();
            let contradict_t0 = Instant::now();
            if !filtered_p4.is_empty() {
                let raw_pairs: Vec<(String, String)> = filtered_p4
                    .iter()
                    .map(|(a, b, _)| (a.clone(), b.clone()))
                    .collect();
                match c.contradict_batch(&raw_pairs, verify_opts.clone()).await {
                    Ok(results) => {
                        for ((new_eid, old_eid, ans, row_id), (_, _, scope)) in
                            results.into_iter().zip(filtered_p4.iter())
                        {
                            let is_conflict = row_id.is_some();
                            if is_conflict || ans.gate == Gate::BelowMargin {
                                report.contradictions.push(RememberContradictionRecord {
                                    new_edge_id: new_eid,
                                    existing_edge_id: old_eid,
                                    contradiction_id: row_id,
                                    contradicts: matches!(ans.value, AnswerValue::Bool(true)),
                                    probability: ans.probability,
                                    margin: ans.margin,
                                    gate: gate_label(ans.gate),
                                    scope: (*scope).to_string(),
                                });
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("epistia-ingest WARN: P4 contradict_batch failed: {e}");
                    }
                }
            }
            report.contradict_ms = contradict_t0.elapsed().as_millis() as u64;
        }
    }

    // Pass 6: optional focused variant linking on newly created nodes
    if opts.link_variants && !newly_created_ids.is_empty() && c.judge_provider().is_some() {
        let vopts = VariantLinkOpts {
            focus_node_ids: Some(newly_created_ids),
            ..Default::default()
        };
        if let Ok(vrep) = c.link_entity_variants(&vopts).await {
            report.variants_linked = vrep.variant_links_created + vrep.alias_links_created;
        }
    }

    report.duration_ms = t0.elapsed().as_millis() as u64;
    Ok(report)
}

/// Spoor 2: absorb a free-text memory note (decision, fact, preference, or update) into Epistia.
///
/// Pulls existing graph context (`select_context`) + `reference_date`, extracts grounded
/// nodes & named relations via a single memory-tailored LLM call (`extract_memory_note`),
/// and persists + verifies through [`remember_structured`] (semantic dedup, corroboration,
/// extended P4 `same_pair` + `same_src_rel`, never silently auto-superseding).
///
/// Notes longer than `DEFAULT_MAX_UNIT_CHARS` automatically delegate to `ingest_document`.
pub async fn remember_note(
    c: &Epistia,
    llm: &dyn Llm,
    text: &str,
    opts: &RememberNoteOpts,
) -> Result<RememberNoteReport, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("remember_note requires non-empty text".into());
    }
    let ref_date = opts
        .reference_date
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| epistia::now_utc_iso()[..10].to_string());

    // Oversized text falls back cleanly to multi-unit `ingest_document`
    if trimmed.chars().count() > DEFAULT_MAX_UNIT_CHARS {
        let iopts = IngestOpts {
            layer: opts.layer.clone(),
            reference_date: Some(ref_date.clone()),
            semantic_dedup_threshold: opts.semantic_dedup.then_some(opts.dedup_threshold),
            skip_unchanged: false,
            verbose: false,
            ..Default::default()
        };
        let irep = ingest_document(c, llm, &opts.source_uri, "Memory Note", trimmed, &iopts).await?;
        let mut rep = RememberReport {
            source_id: irep.source_id,
            nodes_created: irep.nodes_created,
            nodes_reused: irep.nodes_reused,
            nodes_semantically_merged: irep.nodes_semantically_merged,
            edges_proposed: irep.edges_proposed,
            edges_corroborated: irep.edges_corroborated,
            edges_synonym_corroborated: irep.edges_synonym_corroborated,
            edge_ids: irep.proposed_edge_ids.clone(),
            corroborated_edge_ids: irep.corroborated_edge_ids.clone(),
            duration_ms: irep.duration_ms,
            ..Default::default()
        };
        if opts.verify && c.judge_provider().is_some() {
            let mut ids = irep.proposed_edge_ids;
            ids.extend(irep.corroborated_edge_ids);
            if !ids.is_empty() {
                let vrep = verify_pending(c, Some(&ids), true).await?;
                rep.verified = true;
                rep.entailments = vrep.entailments;
                rep.contradictions = vrep.contradictions;
                rep.entail_ms = vrep.duration_ms;
            }
        }
        if opts.link_variants && !irep.touched_node_ids.is_empty() && c.judge_provider().is_some() {
            let vopts = VariantLinkOpts {
                focus_node_ids: Some(irep.touched_node_ids),
                ..Default::default()
            };
            if let Ok(vrep) = c.link_entity_variants(&vopts).await {
                rep.variants_linked = vrep.variant_links_created + vrep.alias_links_created;
            }
        }
        return Ok(RememberNoteReport {
            mode: "multi_unit_document".to_string(),
            reference_date: ref_date,
            extracted_nodes: rep.nodes_created + rep.nodes_reused,
            extracted_edges: rep.edges_proposed + rep.edges_corroborated,
            report: rep,
        });
    }

    // Fast path: 1 ReadingUnit -> 3-track existing graph context -> 1 LLM pass -> Spoor 1 persist+verify
    let unit = crate::units::split_reading_units("Memory Note", trimmed, DEFAULT_MAX_UNIT_CHARS + 1)
        .into_iter()
        .next()
        .unwrap_or(ReadingUnit {
            heading: "Memory Note".to_string(),
            text: trimmed.to_string(),
            char_start: 0,
            char_end: trimmed.len(),
            prev_context: None,
            doc_outline: None,
            source_language: crate::units::detect_document_language(trimmed).map(String::from),
        });
    let ctx_opts = ContextOpts::default();
    let mut ctx = select_context(c, &unit, &[], &ctx_opts).await?;
    ctx.reference_date = Some(ref_date.clone());

    let ex = extract_memory_note(llm, &unit, &ctx, ctx_opts.max_prompt_chars).await?;
    let extracted_nodes = ex.nodes.len();
    let extracted_edges = ex.edges.len();

    if extracted_nodes == 0 && extracted_edges == 0 {
        let source_id = c
            .add_source(&opts.source_uri, Some("text/plain"), trimmed)
            .await
            .map_err(|e| e.to_string())?;
        return Ok(RememberNoteReport {
            mode: "single_note".to_string(),
            reference_date: ref_date,
            extracted_nodes: 0,
            extracted_edges: 0,
            report: RememberReport {
                source_id,
                ..Default::default()
            },
        });
    }

    let nodes_in: Vec<RememberNodeInput> = ex
        .nodes
        .into_iter()
        .map(|n| RememberNodeInput {
            kind: n.kind,
            label: n.label,
            body: n.body,
            layer: None,
            props: None,
            quote: n.quote,
        })
        .collect();
    let edges_in: Vec<RememberEdgeInput> = ex
        .edges
        .into_iter()
        .map(|e| RememberEdgeInput {
            src: e.src,
            rel_label: e.rel_label,
            rel_body: e.rel_body,
            note: e.note,
            quote: e.quote,
            valid_from: e.valid_from,
            valid_until: e.valid_until,
            layer: None,
            props: crate::extract::sanitize_edge_props(e.props.as_ref()),
            dst: e.dst,
        })
        .collect();

    let s_opts = RememberStructuredOpts {
        layer: opts.layer.clone(),
        source_uri: opts.source_uri.clone(),
        source_text: Some(trimmed.to_string()),
        semantic_dedup: opts.semantic_dedup,
        dedup_threshold: opts.dedup_threshold,
        relation_reuse_threshold: DEFAULT_RELATION_REUSE_THRESHOLD,
        kev_borderline_dedup: opts.kev_borderline_dedup,
        verify: opts.verify,
        link_variants: opts.link_variants,
        allow_self_loops: false,
        related_limit: 3,
    };

    let report = remember_structured(c, &nodes_in, &edges_in, &s_opts).await?;
    Ok(RememberNoteReport {
        mode: "single_note".to_string(),
        reference_date: ref_date,
        extracted_nodes,
        extracted_edges,
        report,
    })
}
