//! Reasoning patterns P1–P5 (§8) over the graph.
//!
//! C1: questions batch only against a SHARED state — P1 groups proposed
//! edges into states worth batching against; P5 asks identity + inversion
//! per new relation against one vocabulary state (same forward pass).
//!
//! D35: Epistia authors P1/P5 templates as atomic positive claims. Free-text
//! claims pass an atomicity guard — quantified/negated forms are refused
//! with a typed error rather than judged silently wrong.
//!
//! D39: below-margin judgements are flagged and returned; the core takes no
//! action. For P1 status transitions that means: BelowMargin leaves the edge
//! `proposed` (the caller decides); only gated answers confirm/reject.

use std::collections::{HashMap, HashSet};

use serde_json::{json, Value};
use uuid::Uuid;

use crate::embed::Embedder;
use crate::error::{Error, Result};
use crate::graph::{Decay, ExpandOpts, PprOpts};
use crate::judge::{budget, Answer, Gate, Judge, Judgement, Questions, ReasonOpts};
use crate::model::{kind_matches_filter, structural_role, Decision, EdgeRow, EdgeStatus, Hit, Node, RecallOpts};
use crate::store::GraphStore;

// -- result types -------------------------------------------------------------

/// answer → decision → subgraph → node (→ source via node.source_id).
#[derive(Debug, Clone)]
pub struct Provenance {
    pub decision_id: Option<String>,
    pub state_sha256: String,
    pub node_ids: Vec<String>,
    pub edge_ids: Vec<String>,
    /// Weakest supporting edge entailment probability (`None` when all supporting
    /// edges are manually confirmed without a `judge_p` or no edges were needed).
    pub min_edge_p: Option<f32>,
    /// Product of supporting tentative/uncertain edge probabilities (weak-link path confidence).
    pub path_p: Option<f32>,
    /// Subset of `edge_ids` supporting the answer whose status is `proposed` (`tentative` / `low`).
    pub tentative_edge_ids: Vec<String>,
}

/// Per-call judge telemetry for latency, payload size, token usage, and retry visibility.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct JudgeCallStats {
    pub decision_id: Option<String>,
    pub qtype: String,
    pub duration_ms: u64,
    pub state_bytes: usize,
    pub request_bytes: usize,
    pub input_tokens: u64,
    pub retried: bool,
}

#[derive(Debug, Clone)]
pub struct ReasonAnswer {
    /// The P2 choice answer: winning node id, probability, margin, gate.
    pub answer: Answer,
    /// Funnelled candidates with `p_relevant` filled from the P2 distribution
    /// (D38: judge-sourced only). Conditional on the funnel — check `pruned`.
    pub hits: Vec<Hit>,
    pub provenance: Provenance,
    /// Nodes dropped by the budget planner — never hidden (§8).
    pub pruned: Vec<String>,
    /// Number of P2 rounds executed (1 for direct single-call; >1 when the
    /// flexible multi-round tournament split candidates to stay under budget).
    pub rounds: usize,
    /// Every logged decision id across preliminary tournament rounds and the
    /// final comparison (last entry matches `provenance.decision_id`).
    pub round_decisions: Vec<String>,
    /// Per-call timing and byte/token stats across all judge calls in this query.
    pub call_stats: Vec<JudgeCallStats>,
}

impl ReasonAnswer {
    /// Combined answer probability taking weak-link supporting edge uncertainty into account:
    /// an answer relying on tentative/low edges cannot exceed their supporting probability.
    pub fn effective_probability(&self) -> f32 {
        if self.provenance.tentative_edge_ids.is_empty() {
            self.answer.probability
        } else {
            crate::corroboration::combine_answer_and_path_p(
                self.answer.probability,
                self.provenance.min_edge_p,
                self.provenance.path_p,
            )
        }
    }

    /// True when the winning candidate's supporting subgraph includes tentative/proposed edges.
    pub fn relies_on_tentative(&self) -> bool {
        !self.provenance.tentative_edge_ids.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct EdgeEntailment {
    pub edge_id: String,
    pub answer: Answer,
    /// Status after the pass: BelowMargin answers leave it `proposed` (D39).
    pub status: EdgeStatus,
}

/// Outcome of one atomic positive claim in a C1-batched `entail_claims_batch` pass.
#[derive(Debug, Clone)]
pub struct ClaimCheck {
    pub subject_id: String,
    pub claim: String,
    pub answer: Answer,
    pub decision_id: Option<String>,
}

// -- shared plumbing ----------------------------------------------------------

/// Every pattern logs its judge call (D8) — same path as the facade passthrough.
/// Public seam for multi-namespace clients (View, ingestion): the facade is
/// single-namespace (D13), but clients serving several namespaces log under
/// the namespace they actually queried.
pub async fn ask_logged(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    ns: &str,
    state: &Value,
    questions: &Questions,
    opts: &ReasonOpts,
) -> Result<Judgement> {
    let t0 = std::time::Instant::now();
    let mut jud = judge.ask(state, questions, opts).await?;
    if jud.duration_ms == 0 {
        jud.duration_ms = t0.elapsed().as_millis() as u64;
    }
    // usage: nodes and edges included in a judge state (Manage MD5, CH_JUDGE)
    if let Some(nodes) = state.get("nodes").and_then(|n| n.as_array()) {
        let ids: Vec<String> = nodes
            .iter()
            .filter_map(|n| n.get("id").and_then(|i| i.as_str()).map(String::from))
            .collect();
        store.record_usage(&ids, crate::store::sqlite::CH_JUDGE);
    }
    if let Some(edges) = state.get("edges").and_then(|e| e.as_array()) {
        let ids: Vec<String> = edges
            .iter()
            .filter_map(|e| e.get("id").and_then(|i| i.as_str()).map(String::from))
            .collect();
        store.record_edge_usage(&ids, crate::store::sqlite::CH_EDGE_JUDGE);
    }
    let decision = Decision {
        id: Uuid::now_v7().to_string(),
        namespace: Some(ns.to_string()),
        qtype: questions.qtype_label().to_string(),
        state_sha256: jud.state_sha256.clone(),
        model: judge.model().to_string(),
        request: jud.raw_request.clone(),
        response: jud.raw_response.clone(),
    };
    store.log_decision(&decision).await?;
    jud.decision_id = Some(decision.id);
    Ok(jud)
}

/// Build structured telemetry for a logged `Judgement`.
pub fn call_stats_for(state: &Value, qtype: &str, jud: &Judgement) -> JudgeCallStats {
    JudgeCallStats {
        decision_id: jud.decision_id.clone(),
        qtype: qtype.to_string(),
        duration_ms: jud.duration_ms,
        state_bytes: state.to_string().len(),
        request_bytes: jud.raw_request.len(),
        input_tokens: jud.usage.input_tokens,
        retried: jud.retried,
    }
}

fn edge_note(evidence: Option<&str>) -> Option<String> {
    evidence
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .and_then(|v| v.get("note").and_then(Value::as_str).map(|s| s.trim().to_string()))
        .filter(|s| !s.is_empty())
}

fn edge_quote(evidence: Option<&str>) -> Option<String> {
    evidence
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .and_then(|v| v.get("quote").and_then(Value::as_str).map(|s| s.trim().to_string()))
        .filter(|s| s.len() >= 12)
}

fn edge_section(evidence: Option<&str>) -> Option<String> {
    evidence
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .and_then(|v| v.get("section").and_then(Value::as_str).map(|s| s.trim().to_string()))
        .filter(|s| !s.is_empty())
}

/// Extract language-agnostic Markdown document title (first `# ` heading) and the
/// nearest preceding heading (`#`..`####`) before `byte_offset` in `payload`.
/// Provides document/section grounding for anaphoric quotes ("it", "the system")
/// without any hardcoded language keywords.
pub(crate) fn extract_preceding_headings(payload: &str, byte_offset: usize) -> Option<String> {
    let end = floor_char_boundary(payload, byte_offset.min(payload.len()));
    let prefix = &payload[..end];
    let mut doc_title: Option<String> = None;
    let mut nearest_heading: Option<String> = None;
    for raw_line in prefix.lines() {
        let line = raw_line.trim();
        if !line.starts_with('#') {
            continue;
        }
        let hashes = line.bytes().take_while(|&b| b == b'#').count();
        if hashes == 0 || hashes > 4 {
            continue;
        }
        let rest = line[hashes..].trim();
        if rest.is_empty() {
            continue;
        }
        let clean = rest.trim_end_matches('#').trim();
        if clean.is_empty() {
            continue;
        }
        if doc_title.is_none() && hashes == 1 {
            doc_title = Some(clean.to_string());
        }
        nearest_heading = Some(clean.to_string());
    }
    let combined = match (doc_title, nearest_heading) {
        (Some(t), Some(h)) if !t.eq_ignore_ascii_case(&h) => format!("{t} > {h}"),
        (Some(t), _) => t,
        (None, Some(h)) => h,
        (None, None) => return None,
    };
    let capped_end = floor_char_boundary(&combined, 220);
    Some(combined[..capped_end].to_string())
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx > s.len() {
        idx = s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx > s.len() {
        return s.len();
    }
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn normalize_ws_lower_with_offsets(s: &str) -> (String, Vec<(usize, usize)>) {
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

fn find_quote_in_text(haystack: &str, quote: &str) -> Option<(usize, usize)> {
    let (norm_q, _) = normalize_ws_lower_with_offsets(quote);
    if norm_q.len() < 12 {
        return None;
    }
    let (norm_h, map) = normalize_ws_lower_with_offsets(haystack);
    if norm_h.is_empty() {
        return None;
    }
    // Try full quote first, then progressively shorter prefixes (handles minor LLM tail ellipsis/paraphrase)
    let mut candidates: Vec<&str> = vec![norm_q.as_str()];
    if norm_q.len() > 80 {
        let c80 = floor_char_boundary(&norm_q, 80);
        if c80 >= 24 {
            candidates.push(&norm_q[..c80]);
        }
    }
    if norm_q.len() > 40 {
        let c40 = floor_char_boundary(&norm_q, 40);
        if c40 >= 24 {
            candidates.push(&norm_q[..c40]);
        }
    }
    for needle in candidates {
        if let Some(pos) = norm_h.find(needle) {
            let end = pos + needle.len();
            if pos < map.len() && end > pos && end <= map.len() {
                return Some((map[pos].0, map[end - 1].1));
            }
        }
    }
    None
}

/// Focus P1 `state.sources` onto verified source-text windows containing each
/// proposed edge's `evidence.quote` (always extracted verbatim from `source.payload`,
/// never trusting unverified quote strings). Eliminates hub-node span bloat where
/// 15–25 unrelated spans from across a paper drown out the actual supporting sentence.
fn select_quote_focused_spans(
    group: &[EdgeRow],
    spans: Vec<crate::model::SourceSpan>,
) -> Vec<crate::model::SourceSpan> {
    if spans.is_empty() {
        return spans;
    }
    const QUOTE_WINDOW_MARGIN: usize = 300;
    let mut matched_windows: Vec<crate::model::SourceSpan> = Vec::new();
    let mut unmatched_edges = 0usize;

    for e in group {
        let Some(quote) = edge_quote(e.evidence.as_deref()) else {
            unmatched_edges += 1;
            continue;
        };
        let mut found = false;
        for sp in &spans {
            if let Some((ms, me)) = find_quote_in_text(&sp.text, &quote) {
                let lo = floor_char_boundary(&sp.text, ms.saturating_sub(QUOTE_WINDOW_MARGIN));
                let hi = ceil_char_boundary(&sp.text, me.saturating_add(QUOTE_WINDOW_MARGIN));
                if lo < hi {
                    matched_windows.push(crate::model::SourceSpan {
                        source_id: sp.source_id.clone(),
                        uri: sp.uri.clone(),
                        char_start: sp.char_start + lo,
                        char_end: sp.char_start + hi,
                        text: sp.text[lo..hi].to_string(),
                    });
                    found = true;
                    break;
                }
            }
        }
        if !found {
            unmatched_edges += 1;
        }
    }

    if matched_windows.is_empty() {
        return spans;
    }

    // Deduplicate identical/contained windows while preserving order.
    let mut deduped: Vec<crate::model::SourceSpan> = Vec::with_capacity(matched_windows.len());
    for w in matched_windows {
        let covered = deduped.iter().any(|existing| {
            existing.source_id == w.source_id
                && existing.char_start <= w.char_start
                && existing.char_end >= w.char_end
        });
        if !covered {
            deduped.push(w);
        }
    }

    // If any edge in the group lacked a quote (e.g. manual MCP remember) or its
    // quote didn't match, keep up to 4 fallback endpoint spans after the focused ones.
    if unmatched_edges > 0 {
        let mut added_fallback = 0usize;
        for sp in spans {
            if added_fallback >= 4 {
                break;
            }
            let covered = deduped.iter().any(|existing| {
                existing.source_id == sp.source_id
                    && existing.char_start <= sp.char_start
                    && existing.char_end >= sp.char_end
            });
            if !covered {
                deduped.push(sp);
                added_fallback += 1;
            }
        }
    }

    deduped
}

fn node_json(n: &Node) -> Value {
    if n.layer != crate::model::DEFAULT_LAYER {
        json!({"id": n.id, "label": n.label, "kind": n.kind, "layer": n.layer, "body": n.body})
    } else {
        json!({"id": n.id, "label": n.label, "kind": n.kind, "body": n.body})
    }
}

// -- P2: reason() — answer by selection over a pruned subgraph -----------------
//
// When all funnelled candidates + their expanded subgraph fit inside
// `state_budget(caps)` without pruning (and within `max_choice - 1` options),
// P2 executes in a single judge call (`rounds = 1`).
//
// When a wide query or tight host `max_state_bytes` cap would otherwise force
// heavy pruning or overflow option/memory limits, P2 automatically switches to
// a flexible multi-round tournament: candidates are split into budget-safe
// groups, each group is judged against its local subgraph, the top candidates
// advance (halving the pool each round, up to top-3 per group), and the process
// repeats for as many rounds as needed until the finalists fit into a single
// calibrated finale call.

const TOURNAMENT_ADVANCE_K: usize = 3;
const MAX_P2_EDGES: usize = 48;

#[allow(clippy::too_many_arguments)]
async fn build_p2_call(
    store: &dyn GraphStore,
    ns: &str,
    query: &str,
    group: &[Hit],
    hops: u8,
    as_of: Option<&str>,
    known_at: Option<&str>,
    min_tentative_p: Option<f32>,
    layers: Option<&[String]>,
    caps: &crate::judge::JudgeCaps,
) -> Result<(Questions, budget::PlannedState)> {
    let max_choice_slots = budget::funnel_limit(caps, true);
    if group.len() > max_choice_slots {
        return Err(Error::TooManyOptions {
            got: group.len() + 1,
            max: caps.max_choice as usize,
        });
    }

    let query_exact_ids: Vec<String> = store
        .find_exact_label_matches(ns, query, 4)
        .await?
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    let mut seeds: Vec<String> = Vec::new();
    let mut seed_dedup: HashSet<String> = HashSet::new();
    for qid in &query_exact_ids {
        if seed_dedup.insert(qid.clone()) {
            seeds.push(qid.clone());
        }
    }
    for h in group.iter().take(8) {
        if seed_dedup.insert(h.id.clone()) {
            seeds.push(h.id.clone());
        }
    }
    let mut sub = store
        .expand(
            ns,
            &ExpandOpts::from(&seeds)
                .hops(hops)
                .bidirectional(true)
                .min_tentative_p(min_tentative_p)
                .as_of_opt(as_of.map(str::to_string))
                .known_at_opt(known_at.map(str::to_string))
                .layers_opt(layers.map(|ls| ls.to_vec())),
            &Decay::default(),
        )
        .await?;

    // Cap high-degree hub expansions so dense graphs (e.g. 40+ edge hubs) don't
    // blow the state budget and trigger runaway multi-round tournament timeouts.
    // Prioritize edges connecting a candidate directly to an exact query-matched target
    // (`prio = 0`) and balance remaining slots round-robin across candidates so one
    // high-degree hub never starves competing multi-winner candidates of their edges.
    if sub.edges.len() > MAX_P2_EDGES {
        let query_exact_set: HashSet<&str> = query_exact_ids.iter().map(String::as_str).collect();
        let seed_set: HashSet<&str> = seeds.iter().map(String::as_str).collect();
        let group_set: HashSet<&str> = group.iter().map(|h| h.id.as_str()).collect();
        let mut order: Vec<(u8, usize)> = sub
            .edges
            .iter()
            .enumerate()
            .map(|(idx, e)| {
                let qs = query_exact_set.contains(e.src.as_str());
                let qd = query_exact_set.contains(e.dst.as_str());
                let ss = seed_set.contains(e.src.as_str());
                let sd = seed_set.contains(e.dst.as_str());
                let gs = group_set.contains(e.src.as_str());
                let gd = group_set.contains(e.dst.as_str());
                let prio = if (qs && gd) || (qd && gs) {
                    0
                } else if gs && gd {
                    1
                } else if ss && sd {
                    2
                } else if (ss || sd) && (gs || gd) {
                    3
                } else if gs || gd {
                    4
                } else {
                    5
                };
                (prio, idx)
            })
            .collect();
        order.sort_by_key(|&(prio, idx)| (prio, idx));

        let mut keep_idx: HashSet<usize> = HashSet::with_capacity(MAX_P2_EDGES);
        // Pass 1: always take all prio 0..=1 edges (direct candidate <-> query_target & candidate <-> candidate)
        for &(prio, idx) in &order {
            if keep_idx.len() >= MAX_P2_EDGES {
                break;
            }
            if prio <= 1 {
                keep_idx.insert(idx);
            }
        }
        // Pass 2: round-robin up to 4 edges per candidate so no single hub monopolizes remaining slots.
        if keep_idx.len() < MAX_P2_EDGES && !group.is_empty() {
            let mut per_cand: HashMap<&str, Vec<usize>> = HashMap::new();
            for &(_, idx) in &order {
                if keep_idx.contains(&idx) {
                    continue;
                }
                let e = &sub.edges[idx];
                if group_set.contains(e.src.as_str()) {
                    per_cand.entry(e.src.as_str()).or_default().push(idx);
                }
                if e.dst != e.src && group_set.contains(e.dst.as_str()) {
                    per_cand.entry(e.dst.as_str()).or_default().push(idx);
                }
            }
            for round in 0..4usize {
                if keep_idx.len() >= MAX_P2_EDGES {
                    break;
                }
                for h in group {
                    if keep_idx.len() >= MAX_P2_EDGES {
                        break;
                    }
                    if let Some(list) = per_cand.get(h.id.as_str()) {
                        if let Some(&idx) = list.get(round) {
                            keep_idx.insert(idx);
                        }
                    }
                }
            }
        }
        // Pass 3: fill any leftover slots in priority order.
        for &(_, idx) in &order {
            if keep_idx.len() >= MAX_P2_EDGES {
                break;
            }
            keep_idx.insert(idx);
        }

        let kept_edges: Vec<_> = sub
            .edges
            .into_iter()
            .enumerate()
            .filter_map(|(i, e)| keep_idx.contains(&i).then_some(e))
            .collect();
        let mut keep_nodes: HashSet<String> = seeds.iter().cloned().collect();
        for h in group {
            keep_nodes.insert(h.id.clone());
        }
        for e in &kept_edges {
            keep_nodes.insert(e.src.clone());
            keep_nodes.insert(e.dst.clone());
        }
        sub.edges = kept_edges;
        sub.nodes.retain(|n| keep_nodes.contains(&n.id));
    }

    // Load subgraph nodes plus any group candidate nodes not already in `sub`
    // so option descriptions always carry full node bodies.
    let mut all_node_ids: Vec<String> = sub.nodes.iter().map(|n| n.id.clone()).collect();
    let mut seen: HashSet<String> = all_node_ids.iter().cloned().collect();
    for h in group {
        if seen.insert(h.id.clone()) {
            all_node_ids.push(h.id.clone());
        }
    }
    let nodes: HashMap<String, Node> = store
        .nodes_by_ids(ns, &all_node_ids)
        .await?
        .into_iter()
        .map(|n| (n.id.clone().unwrap_or_default(), n))
        .collect();
    let rel_ids: Vec<String> = sub.edges.iter().map(|e| e.rel_id.clone()).collect();
    let rels: HashMap<String, Node> = store
        .nodes_by_ids(ns, &rel_ids)
        .await?
        .into_iter()
        .map(|n| (n.id.clone().unwrap_or_default(), n))
        .collect();

    // P2 candidates = the group's hits; `none` reserves one slot (D41).
    let mut options: Vec<(String, Option<String>)> = group
        .iter()
        .map(|h| {
            let body = nodes.get(&h.id).map(|n| n.body.clone()).unwrap_or_default();
            (h.id.clone(), Some(format!("{}: {}", h.label, body)))
        })
        .collect();
    options.push(("none".to_string(), None));
    let questions = Questions::new().choice_dyn(
        "answer",
        format!(
            "Which candidate node best answers the query: \"{query}\"? Answer 'none' if no candidate answers it."
        ),
        options,
    );

    let planned = budget::plan_state(query, &sub, &nodes, &rels, questions.serialized_len(), caps)?;
    Ok((questions, planned))
}

fn split_initial_groups(pool: &[Hit], max_group: usize) -> Vec<Vec<Hit>> {
    let target = (pool.len().div_ceil(2)).min(max_group.max(2)).max(2);
    let mut groups: Vec<Vec<Hit>> = pool.chunks(target).map(|c| c.to_vec()).collect();
    // Avoid a degenerate 1-element trailing group when we can rebalance cleanly.
    if groups.len() >= 2 && groups.last().is_some_and(|g| g.len() == 1) {
        let orphan = groups.pop().unwrap().pop().unwrap();
        let prev = groups.last_mut().unwrap();
        if prev.len() < max_group {
            prev.push(orphan);
        } else if prev.len() >= 2 {
            let moved = prev.pop().unwrap();
            groups.push(vec![moved, orphan]);
        } else {
            prev.push(orphan);
        }
    }
    groups
}

#[allow(clippy::too_many_arguments)]
pub async fn reason_query(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    embedder: Option<&dyn Embedder>,
    ns: &str,
    query: &str,
    opts: &ReasonOpts,
    funnel: usize,
    hops: u8,
) -> Result<ReasonAnswer> {
    reason_query_with_kind(store, judge, embedder, ns, query, opts, funnel, hops, None).await
}

/// HippoRAG-inspired multi-hop candidate promotion via Personalized PageRank (PPR)
/// with local Node Specificity over confirmed bidirectional edges.
///
/// - When `kind_filter = Some(k)`, promotes top PPR-ranked nodes matching `k`
///   (e.g. bridging entities across 1–3 hops from concept/fact seeds) ahead of
///   weak tail recall hits so they always enter the P2 candidate funnel.
/// - When `kind_filter = None`, injects up to 5 high-scoring non-seed PPR
///   bridging nodes right after the top 3 direct recall hits (without disturbing
///   tiny-funnel queries where `limit <= 3`).
#[allow(clippy::too_many_arguments)]
async fn promote_ppr_candidates(
    store: &dyn GraphStore,
    ns: &str,
    query: &str,
    mut hits: Vec<Hit>,
    raw_hits: &[Hit],
    kind_filter: Option<&str>,
    limit: usize,
    as_of: Option<&str>,
    known_at: Option<&str>,
    min_tentative_p: Option<f32>,
    layers: Option<&[String]>,
) -> Result<Vec<Hit>> {
    let mut seed_seen: HashSet<String> = HashSet::new();
    let mut exact_seed_ids: Vec<String> = Vec::new();
    let mut ppr_seeds: Vec<String> = Vec::new();
    for (id, _) in store.find_exact_label_matches(ns, query, 6).await? {
        if seed_seen.insert(id.clone()) {
            exact_seed_ids.push(id.clone());
            ppr_seeds.push(id);
        }
    }
    for h in raw_hits.iter().take(6) {
        if seed_seen.insert(h.id.clone()) {
            ppr_seeds.push(h.id.clone());
        }
    }
    if ppr_seeds.is_empty() {
        return Ok(hits);
    }

    // Direct 1-hop neighbors of exact query-matched targets (e.g. all systems sharing a
    // confirmed edge to a benchmark or model named in the query) ensure multi-winner
    // queries don't miss valid candidates hidden behind high-degree specificity penalties.
    let mut direct_target_neighbors: Vec<Hit> = Vec::new();
    if !exact_seed_ids.is_empty() {
        let exact_set: HashSet<&str> = exact_seed_ids.iter().map(String::as_str).collect();
        let sub1 = store
            .expand(
                ns,
                &ExpandOpts::from(&exact_seed_ids)
                    .hops(1)
                    .bidirectional(true)
                    .min_tentative_p(min_tentative_p)
                    .as_of_opt(as_of.map(str::to_string))
                    .known_at_opt(known_at.map(str::to_string))
                    .layers_opt(layers.map(|ls| ls.to_vec())),
                &Decay::default(),
            )
            .await?;
        let nb_ids: Vec<String> = sub1
            .nodes
            .iter()
            .filter(|n| !exact_set.contains(n.id.as_str()))
            .map(|n| n.id.clone())
            .collect();
        if !nb_ids.is_empty() {
            for n in store.nodes_by_ids(ns, &nb_ids).await? {
                let Some(id) = n.id else { continue };
                let kind_ok = match kind_filter {
                    Some(k) => kind_matches_filter(&n.kind, k),
                    None => structural_role(&n.kind) == "topic",
                };
                if kind_ok {
                    direct_target_neighbors.push(Hit {
                        id,
                        label: n.label,
                        kind: n.kind,
                        rank: 1,
                        rrf: 0.0,
                        via: crate::model::HitSource::Text,
                        p_relevant: None,
                    });
                }
            }
        }
    }

    let ppr_opts = PprOpts::from(&ppr_seeds)
        .damping(0.50)
        .top_k(24)
        .use_specificity(true)
        .bidirectional(true)
        .min_tentative_p(min_tentative_p)
        .as_of_opt(as_of.map(str::to_string))
        .known_at_opt(known_at.map(str::to_string))
        .layers_opt(layers.map(|ls| ls.to_vec()));
    let ppr = store.ppr_rank(ns, &ppr_opts, &Decay::default()).await?;
    if ppr.hits.is_empty() && direct_target_neighbors.is_empty() {
        return Ok(hits);
    }
    let ppr_score_by_id: HashMap<&str, f32> = ppr
        .hits
        .iter()
        .map(|ph| (ph.id.as_str(), ph.score as f32))
        .collect();
    // Sort direct 1-hop target neighbors by PPR score descending (stable on label) so
    // the strongest connected candidates enter first.
    direct_target_neighbors.sort_by(|a, b| {
        let sa = ppr_score_by_id.get(a.id.as_str()).copied().unwrap_or(0.0);
        let sb = ppr_score_by_id.get(b.id.as_str()).copied().unwrap_or(0.0);
        sb.total_cmp(&sa).then_with(|| a.label.cmp(&b.label))
    });

    if let Some(k) = kind_filter {
        let max_promote = (limit / 2).clamp(6, 12);
        let mut emitted: HashSet<String> = HashSet::new();
        let mut ordered: Vec<Hit> = Vec::with_capacity(limit);
        // 1) Top 3 PPR-ranked matching nodes first so strong multi-concept winners
        //    always keep the lead even when a broad query word has many 1-hop neighbors.
        let mut ppr_matching: Vec<Hit> = Vec::new();
        for ph in ppr.hits {
            if kind_matches_filter(&ph.kind, k) {
                ppr_matching.push(Hit {
                    id: ph.id,
                    label: ph.label,
                    kind: ph.kind,
                    rank: 1,
                    rrf: ph.score as f32,
                    via: crate::model::HitSource::Text,
                    p_relevant: None,
                });
            }
        }
        for ph in ppr_matching.iter().take(3) {
            if ordered.len() >= max_promote {
                break;
            }
            if emitted.insert(ph.id.clone()) {
                ordered.push(ph.clone());
            }
        }
        // 2) Direct 1-hop matching neighbors of exact query-matched targets (already
        //    sorted by PPR score) so shared-target multi-winner entities compete side by side.
        for nb in direct_target_neighbors {
            if ordered.len() >= max_promote {
                break;
            }
            if emitted.insert(nb.id.clone()) {
                ordered.push(nb);
            }
        }
        // 3) Remaining PPR-ranked matching nodes up to max_promote.
        for ph in ppr_matching.into_iter().skip(3) {
            if ordered.len() >= max_promote {
                break;
            }
            if emitted.insert(ph.id.clone()) {
                ordered.push(ph);
            }
        }
        for h in hits {
            if ordered.len() >= limit {
                break;
            }
            if emitted.insert(h.id.clone()) {
                ordered.push(h);
            }
        }
        hits = ordered;
    } else if limit > 3 {
        let top3_has_topic = hits
            .iter()
            .take(3)
            .any(|h| structural_role(&h.kind) == "topic");
        if ppr_seeds.len() >= 2 || !top3_has_topic {
            let mut seen_ids: HashSet<String> = hits.iter().map(|x| x.id.clone()).collect();
            let mut bridges: Vec<Hit> = Vec::new();
            // Prefer topic-role bridging hubs first, then any other strong non-seed bridge.
            for prefer_topic in [true, false] {
                for ph in &ppr.hits {
                    if bridges.len() >= 6 {
                        break;
                    }
                    let is_topic = structural_role(&ph.kind) == "topic";
                    if prefer_topic && !is_topic {
                        continue;
                    }
                    if !ph.is_seed && ph.score >= 0.015 && seen_ids.insert(ph.id.clone()) {
                        bridges.push(Hit {
                            id: ph.id.clone(),
                            label: ph.label.clone(),
                            kind: ph.kind.clone(),
                            rank: 1,
                            rrf: ph.score as f32,
                            via: crate::model::HitSource::Text,
                            p_relevant: None,
                        });
                    }
                }
            }
            if !bridges.is_empty() {
                let insert_at = hits.len().min(3);
                let tail = hits.split_off(insert_at);
                hits.extend(bridges);
                hits.extend(tail);
                hits.truncate(limit);
            }
        }
    }
    Ok(hits)
}

#[allow(clippy::too_many_arguments)]
pub async fn reason_query_with_kind(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    embedder: Option<&dyn Embedder>,
    ns: &str,
    query: &str,
    opts: &ReasonOpts,
    funnel: usize,
    hops: u8,
    kind: Option<&str>,
) -> Result<ReasonAnswer> {
    let caps = judge.caps().await?;
    let max_choice_slots = budget::funnel_limit(&caps, true).max(1);
    let limit = funnel.max(1);
    let kind_filter = kind.map(str::trim).filter(|s| !s.is_empty());
    let overfetch = if kind_filter.is_some() {
        (limit * 3).max(40)
    } else {
        limit
    };
    let mut hits = match embedder {
        Some(e) => {
            let v = e.embed(&[query.to_string()]).await?;
            let raw = store
                .recall_vectorized(
                    ns,
                    query,
                    &v[0],
                    &RecallOpts::hybrid(overfetch)
                        .layers_opt(opts.layers.clone())
                        .as_of_opt(opts.as_of.clone())
                        .known_at_opt(opts.known_at.clone()),
                )
                .await?;
            let h = if let Some(k) = kind_filter {
                let mut matched: Vec<Hit> = raw
                    .iter()
                    .filter(|x| kind_matches_filter(&x.kind, k))
                    .take(limit)
                    .cloned()
                    .collect();
                matched = promote_ppr_candidates(
                    store,
                    ns,
                    query,
                    matched,
                    &raw,
                    Some(k),
                    limit,
                    opts.as_of.as_deref(),
                    opts.known_at.as_deref(),
                    opts.min_tentative_p,
                    opts.layers.as_deref(),
                )
                .await?;
                if matched.is_empty() {
                    raw.into_iter().take(limit).collect()
                } else {
                    matched
                }
            } else {
                promote_ppr_candidates(
                    store,
                    ns,
                    query,
                    raw.clone(),
                    &raw,
                    None,
                    limit,
                    opts.as_of.as_deref(),
                    opts.known_at.as_deref(),
                    opts.min_tentative_p,
                    opts.layers.as_deref(),
                )
                .await?
            };
            h
        }
        None => {
            let raw = store
                .recall_text(
                    ns,
                    query,
                    &RecallOpts::text_only(overfetch)
                        .layers_opt(opts.layers.clone())
                        .as_of_opt(opts.as_of.clone())
                        .known_at_opt(opts.known_at.clone()),
                )
                .await?;
            let h = if let Some(k) = kind_filter {
                let mut matched: Vec<Hit> = raw
                    .iter()
                    .filter(|x| kind_matches_filter(&x.kind, k))
                    .take(limit)
                    .cloned()
                    .collect();
                matched = promote_ppr_candidates(
                    store,
                    ns,
                    query,
                    matched,
                    &raw,
                    Some(k),
                    limit,
                    opts.as_of.as_deref(),
                    opts.known_at.as_deref(),
                    opts.min_tentative_p,
                    opts.layers.as_deref(),
                )
                .await?;
                if matched.is_empty() {
                    raw.into_iter().take(limit).collect()
                } else {
                    matched
                }
            } else {
                promote_ppr_candidates(
                    store,
                    ns,
                    query,
                    raw.clone(),
                    &raw,
                    None,
                    limit,
                    opts.as_of.as_deref(),
                    opts.known_at.as_deref(),
                    opts.min_tentative_p,
                    opts.layers.as_deref(),
                )
                .await?
            };
            h
        }
    };
    if hits.is_empty() {
        return Err(Error::NoCandidates);
    }

    let mut pool: Vec<Hit> = hits.clone();
    let mut rounds: usize = 0;
    let mut round_decisions: Vec<String> = Vec::new();
    let mut call_stats: Vec<JudgeCallStats> = Vec::new();

    // Flexible multi-round tournament: keep reducing the candidate pool until
    // all remaining finalists + their subgraph fit cleanly in one finale call
    // (or the pool is already <= TOURNAMENT_ADVANCE_K).
    while pool.len() > TOURNAMENT_ADVANCE_K {
        let fits_cleanly = pool.len() <= max_choice_slots
            && build_p2_call(
                store,
                ns,
                query,
                &pool,
                hops,
                opts.as_of.as_deref(),
                opts.known_at.as_deref(),
                opts.min_tentative_p,
                opts.layers.as_deref(),
                &caps,
            )
                .await
                .is_ok_and(|(_, planned)| planned.pruned.is_empty());
        if fits_cleanly {
            break;
        }

        let initial_groups = split_initial_groups(&pool, max_choice_slots);
        let mut stack: Vec<Vec<Hit>> = initial_groups.into_iter().rev().collect();
        let mut next_pool: Vec<Hit> = Vec::new();
        let mut seen_next: HashSet<String> = HashSet::new();

        while let Some(group) = stack.pop() {
            if group.len() == 1 {
                let h = group.into_iter().next().unwrap();
                if seen_next.insert(h.id.clone()) {
                    next_pool.push(h);
                }
                continue;
            }

            let built = build_p2_call(
                store,
                ns,
                query,
                &group,
                hops,
                opts.as_of.as_deref(),
                opts.known_at.as_deref(),
                opts.min_tentative_p,
                opts.layers.as_deref(),
                &caps,
            )
            .await;
            let needs_split = match &built {
                Ok((_, planned)) => !planned.pruned.is_empty() && group.len() >= 4,
                Err(Error::StateTooLarge { .. } | Error::TooManyOptions { .. }) => group.len() > 2,
                Err(_) => false,
            };
            if needs_split {
                let mid = group.len() / 2;
                let right = group[mid..].to_vec();
                let left = group[..mid].to_vec();
                stack.push(right);
                stack.push(left);
                continue;
            }

            let (questions, planned) = match built {
                Ok(v) => v,
                Err(Error::StateTooLarge { .. }) if group.len() == 2 => {
                    // Extreme case: even 2 seeds exceed the tight budget — pass
                    // them through without crashing so the finale/error surfaces cleanly.
                    for h in group {
                        if seen_next.insert(h.id.clone()) {
                            next_pool.push(h);
                        }
                    }
                    continue;
                }
                Err(e) => return Err(e),
            };

            let jud = ask_logged(store, judge, ns, &planned.state, &questions, opts).await?;
            if let Some(did) = &jud.decision_id {
                round_decisions.push(did.clone());
            }
            call_stats.push(call_stats_for(&planned.state, questions.qtype_label(), &jud));
            let answer = jud
                .answers
                .get("answer")
                .cloned()
                .ok_or_else(|| Error::Other("P2 tournament: answer missing".into()))?;

            // Rank substantive (non-"none") candidates in this group by judge probability
            // and advance up to half the group (capped at TOURNAMENT_ADVANCE_K = 3).
            let mut scored: Vec<(f32, Hit)> = group
                .into_iter()
                .map(|h| {
                    let p = answer.probabilities.get(&h.id).copied().unwrap_or(0.0);
                    (p, h)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            let keep = (scored.len() / 2).clamp(1, TOURNAMENT_ADVANCE_K);
            for (_, h) in scored.into_iter().take(keep) {
                if seen_next.insert(h.id.clone()) {
                    next_pool.push(h);
                }
            }
        }

        rounds += 1;
        // Strict shrinkage guard guarantees termination even under pathological budgets.
        if next_pool.is_empty() || next_pool.len() >= pool.len() {
            break;
        }
        pool = next_pool;
    }

    // Finale: single calibrated comparison across all surviving finalists (+ `none`).
    let (questions, planned) = build_p2_call(
        store,
        ns,
        query,
        &pool,
        hops,
        opts.as_of.as_deref(),
        opts.known_at.as_deref(),
        opts.min_tentative_p,
        opts.layers.as_deref(),
        &caps,
    )
    .await?;
    let jud = ask_logged(store, judge, ns, &planned.state, &questions, opts).await?;
    if let Some(did) = &jud.decision_id {
        round_decisions.push(did.clone());
    }
    call_stats.push(call_stats_for(&planned.state, questions.qtype_label(), &jud));
    rounds += 1;

    let answer = jud
        .answers
        .get("answer")
        .cloned()
        .ok_or_else(|| Error::Other("P2: answer missing".into()))?;
    for h in &mut hits {
        h.p_relevant = answer.probabilities.get(&h.id).copied();
    }

    // Weak-link confidence propagation: inspect edges supporting the winning node
    // (or all planned edges if none are directly incident to the winner).
    let winner_id = match &answer.value {
        crate::judge::AnswerValue::Choice(s) if s != "none" => Some(s.as_str()),
        _ => None,
    };
    let supporting: Vec<&budget::PlannedEdgeMeta> = match winner_id {
        Some(wid) => {
            let incident: Vec<&budget::PlannedEdgeMeta> = planned
                .edges_meta
                .iter()
                .filter(|e| e.src == wid || e.dst == wid)
                .collect();
            if incident.is_empty() {
                planned.edges_meta.iter().collect()
            } else {
                incident
            }
        }
        None => Vec::new(),
    };
    let mut tentative_edge_ids: Vec<String> = Vec::new();
    let mut min_edge_p: Option<f32> = None;
    let mut path_prod: Option<f32> = None;
    let has_confirmed_support = supporting.iter().any(|e| e.status == "confirmed");
    for e in &supporting {
        if e.status != "confirmed" {
            tentative_edge_ids.push(e.id.clone());
        }
        if let Some(p) = e.judge_p {
            min_edge_p = Some(match min_edge_p {
                Some(cur) => cur.min(p),
                None => p,
            });
            if e.status != "confirmed" {
                path_prod = Some(match path_prod {
                    Some(cur) => (cur * p).clamp(0.0, 1.0),
                    None => p,
                });
            }
        }
    }
    // If the winner ALSO has confirmed direct edges, only treat tentative edges as a
    // weak-link cap when NO confirmed supporting edge exists for the winner.
    if has_confirmed_support {
        tentative_edge_ids.clear();
        let conf_min = supporting
            .iter()
            .filter(|e| e.status == "confirmed")
            .filter_map(|e| e.judge_p)
            .reduce(f32::min);
        min_edge_p = conf_min;
        path_prod = conf_min;
    }

    Ok(ReasonAnswer {
        answer,
        hits,
        provenance: Provenance {
            decision_id: jud.decision_id,
            state_sha256: jud.state_sha256,
            node_ids: planned.node_ids,
            edge_ids: planned.edge_ids,
            min_edge_p,
            path_p: path_prod.or(min_edge_p),
            tentative_edge_ids,
        },
        pruned: planned.pruned,
        rounds,
        round_decisions,
        call_stats,
    })
}

// -- P1: edge entailment over shared states (C1) -------------------------------
//
// LIVE FINDING (2026-11-21): the proposed edges under judgement must NEVER
// appear in the state — the judge reads state edges as asserted facts and
// confirms them circularly (mimir→mac-mini scored 0.95 despite mismatched
// IPs). State = endpoint/relation nodes + CONFIRMED context edges only; the
// proposed triples live exclusively in the questions.

pub async fn entail_pending(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    ns: &str,
    opts: &ReasonOpts,
) -> Result<Vec<EdgeEntailment>> {
    entail_pending_with_alpha(store, judge, ns, opts, crate::corroboration::DEFAULT_CORROBORATION_ALPHA).await
}

pub async fn entail_pending_with_alpha(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    ns: &str,
    opts: &ReasonOpts,
    alpha: f32,
) -> Result<Vec<EdgeEntailment>> {
    let proposed = store.proposed_edges(ns).await?;
    entail_set(store, judge, ns, proposed, opts, alpha).await
}

/// P1 on a human-chosen selection of edges (View V3 debug action & post-ingest verification).
/// Supports both newly proposed edges and existing (`confirmed`/`proposed`/`rejected`) edges
/// that received new corroborating `edge_evidence` rows from additional sources.
pub async fn entail_selection(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    ns: &str,
    ids: &[String],
    opts: &ReasonOpts,
) -> Result<Vec<EdgeEntailment>> {
    entail_selection_with_alpha(
        store,
        judge,
        ns,
        ids,
        opts,
        crate::corroboration::DEFAULT_CORROBORATION_ALPHA,
    )
    .await
}

pub async fn entail_selection_with_alpha(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    ns: &str,
    ids: &[String],
    opts: &ReasonOpts,
    alpha: f32,
) -> Result<Vec<EdgeEntailment>> {
    let mut seen = HashSet::new();
    let mut selected = Vec::new();
    for id in ids {
        if !seen.insert(id.clone()) {
            continue;
        }
        if let Some(edge) = store.get_edge(ns, id).await? {
            if edge.status != "superseded" {
                selected.push(edge);
            }
        }
    }
    entail_set(store, judge, ns, selected, opts, alpha).await
}

const P1_SPAN_MARGIN_CHARS: usize = 250;
/// Cap P1 entailment batches to keep per-call state focused even when a cloud
/// judge advertises a large `max_questions` (e.g. 64) and 128 KB budget:
/// empirical A/B testing showed 52–66 KB / 22-question batches lose precision
/// compared to compact <=8-question / <=24 KB batches.
const P1_MAX_GROUP_QUESTIONS: usize = 8;
const P1_MAX_GROUP_BYTES: usize = 24 * 1024;

/// Minimal zero-dependency ordered concurrent join for borrowed async futures.
struct JoinAllOrdered<'a, T> {
    futs: Vec<Option<std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>>>,
    results: Vec<Option<T>>,
}

impl<'a, T: Unpin> std::future::Future for JoinAllOrdered<'a, T> {
    type Output = Vec<T>;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = &mut *self;
        let mut all_done = true;
        for i in 0..this.futs.len() {
            if let Some(fut) = this.futs[i].as_mut() {
                match fut.as_mut().poll(cx) {
                    std::task::Poll::Ready(val) => {
                        this.futs[i] = None;
                        this.results[i] = Some(val);
                    }
                    std::task::Poll::Pending => {
                        all_done = false;
                    }
                }
            }
        }
        if all_done {
            let out = this
                .results
                .iter_mut()
                .map(|r| r.take().expect("completed future result"))
                .collect();
            std::task::Poll::Ready(out)
        } else {
            std::task::Poll::Pending
        }
    }
}

async fn join_all_ordered<'a, T: Unpin>(
    futs: Vec<std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>>,
) -> Vec<T> {
    let n = futs.len();
    let results = (0..n).map(|_| None).collect();
    JoinAllOrdered {
        futs: futs.into_iter().map(Some).collect(),
        results,
    }
    .await
}

#[derive(Clone)]
struct P1Item {
    edge: EdgeRow,
    /// When `Some`, evaluates one specific `(edge_id, source_id)` row in `edge_evidence`
    /// independently against that source's text, then combines via damped log-odds.
    source_id: Option<String>,
    section: Option<String>,
    quote: Option<String>,
    note: Option<String>,
    qid: String,
}

fn select_p1_item_spans(
    group: &[P1Item],
    sources_map: &HashMap<String, (String, String)>,
    fallback_spans: Vec<crate::model::SourceSpan>,
) -> Vec<crate::model::SourceSpan> {
    const QUOTE_WINDOW_MARGIN: usize = 300;
    let has_scoped = group.iter().any(|it| it.source_id.is_some());
    if !has_scoped {
        let edges: Vec<EdgeRow> = group.iter().map(|it| it.edge.clone()).collect();
        return select_quote_focused_spans(&edges, fallback_spans);
    }

    let mut matched_windows: Vec<crate::model::SourceSpan> = Vec::new();
    let mut unmatched_sources: HashSet<String> = HashSet::new();

    for it in group {
        let Some(sid) = it.source_id.as_deref() else {
            continue;
        };
        let mut found = false;
        if let (Some(quote), Some((uri, payload))) = (it.quote.as_deref(), sources_map.get(sid)) {
            if let Some((ms, me)) = find_quote_in_text(payload, quote) {
                let lo = floor_char_boundary(payload, ms.saturating_sub(QUOTE_WINDOW_MARGIN));
                let hi = ceil_char_boundary(payload, me.saturating_add(QUOTE_WINDOW_MARGIN));
                if lo < hi {
                    matched_windows.push(crate::model::SourceSpan {
                        source_id: sid.to_string(),
                        uri: uri.clone(),
                        char_start: lo,
                        char_end: hi,
                        text: payload[lo..hi].to_string(),
                    });
                    found = true;
                }
            }
        }
        if !found {
            unmatched_sources.insert(sid.to_string());
        }
    }

    // Deduplicate identical/contained windows while preserving order.
    let mut deduped: Vec<crate::model::SourceSpan> = Vec::with_capacity(matched_windows.len());
    for w in matched_windows {
        let covered = deduped.iter().any(|existing| {
            existing.source_id == w.source_id
                && existing.char_start <= w.char_start
                && existing.char_end >= w.char_end
        });
        if !covered {
            deduped.push(w);
        }
    }

    // For items whose quote was absent or didn't match verbatim, add up to 4
    // fallback endpoint spans from those same source_id(s) (preserving source independence).
    if !unmatched_sources.is_empty() {
        let mut added = 0usize;
        for sp in &fallback_spans {
            if added >= 4 {
                break;
            }
            if !unmatched_sources.contains(&sp.source_id) {
                continue;
            }
            let covered = deduped.iter().any(|existing| {
                existing.source_id == sp.source_id
                    && existing.char_start <= sp.char_start
                    && existing.char_end >= sp.char_end
            });
            if !covered {
                deduped.push(sp.clone());
                added += 1;
            }
        }
    }

    if deduped.is_empty() {
        // Restrict fallback spans to the group's source_ids when available
        let group_sids: HashSet<&str> = group
            .iter()
            .filter_map(|it| it.source_id.as_deref())
            .collect();
        let scoped: Vec<crate::model::SourceSpan> = fallback_spans
            .iter()
            .filter(|sp| group_sids.contains(sp.source_id.as_str()))
            .cloned()
            .collect();
        if !scoped.is_empty() {
            return scoped;
        }
        return fallback_spans;
    }

    deduped
}

async fn entail_set(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    ns: &str,
    edges: Vec<EdgeRow>,
    opts: &ReasonOpts,
    alpha: f32,
) -> Result<Vec<EdgeEntailment>> {
    if edges.is_empty() {
        return Ok(Vec::new());
    }
    let caps = judge.caps().await?;
    let budget_bytes = budget::state_budget(&caps);
    let group_budget_bytes = budget_bytes.min(P1_MAX_GROUP_BYTES);
    let max_q = (caps.max_questions as usize).clamp(1, P1_MAX_GROUP_QUESTIONS);
    let concurrency = opts.concurrency.max(1);

    // Expand selected edges into per-source `P1Item`s when `edge_evidence` rows exist
    // (preserving source independence for log-odds corroboration), falling back cleanly
    // to legacy whole-edge evaluation for edges without `edge_evidence` rows.
    let edge_ids: Vec<String> = edges.iter().map(|e| e.id.clone()).collect();
    let ev_map = store.edge_evidence_for_edges(ns, &edge_ids).await?;

    let mut by_source: std::collections::BTreeMap<Option<String>, Vec<P1Item>> =
        std::collections::BTreeMap::new();
    let mut source_ids_to_fetch: Vec<String> = Vec::new();
    let mut source_ids_seen: HashSet<String> = HashSet::new();

    for e in edges {
        let rows = ev_map.get(&e.id).map(Vec::as_slice).unwrap_or(&[]);
        if rows.is_empty() {
            // Legacy edge without `edge_evidence`: only judge if still `proposed` or `tentative`
            if matches!(e.status.as_str(), "proposed" | "tentative") {
                let qid = e.id.clone();
                let section = edge_section(e.evidence.as_deref());
                let quote = edge_quote(e.evidence.as_deref());
                let note = edge_note(e.evidence.as_deref());
                by_source.entry(None).or_default().push(P1Item {
                    edge: e,
                    source_id: None,
                    section,
                    quote,
                    note,
                    qid,
                });
            }
            continue;
        }
        let unjudged: Vec<&crate::model::EdgeEvidenceRow> =
            rows.iter().filter(|r| r.judge_p.is_none()).collect();
        // If every evidence row is already judged (e.g. re-judging a tentative/proposed edge via UI),
        // re-evaluate all rows only when the edge itself is still `proposed` or `tentative`.
        let to_eval: Vec<&crate::model::EdgeEvidenceRow> = if !unjudged.is_empty() {
            unjudged
        } else if matches!(e.status.as_str(), "proposed" | "tentative") {
            rows.iter().collect()
        } else {
            continue;
        };
        for ev in to_eval {
            if source_ids_seen.insert(ev.source_id.clone()) {
                source_ids_to_fetch.push(ev.source_id.clone());
            }
            let qid = format!("{}::{}", e.id, ev.source_id);
            let section = ev
                .section
                .clone()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| edge_section(e.evidence.as_deref()));
            let quote = ev
                .quote
                .clone()
                .filter(|s| s.trim().len() >= 12)
                .or_else(|| edge_quote(e.evidence.as_deref()));
            let note = ev
                .note
                .clone()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| edge_note(e.evidence.as_deref()));
            by_source
                .entry(Some(ev.source_id.clone()))
                .or_default()
                .push(P1Item {
                    edge: e.clone(),
                    source_id: Some(ev.source_id.clone()),
                    section,
                    quote,
                    note,
                    qid,
                });
        }
    }

    if by_source.is_empty() {
        return Ok(Vec::new());
    }

    let sources_map = store.sources_by_ids(&source_ids_to_fetch).await?;

    let mut node_cache: HashMap<String, Node> = HashMap::new();
    async fn fetch_node(
        store: &dyn GraphStore,
        ns: &str,
        cache: &mut HashMap<String, Node>,
        id: &str,
    ) -> Result<Node> {
        if let Some(n) = cache.get(id) {
            return Ok(n.clone());
        }
        let n = store
            .get_node(ns, id)
            .await?
            .ok_or_else(|| Error::Other(format!("P1: node {id} missing")))?;
        cache.insert(id.to_string(), n.clone());
        Ok(n)
    }

    // Build all budget-fitted groups up front, keeping each `source_id` bucket separate
    // so per-source P1 probabilities remain statistically independent.
    let mut planned_groups: Vec<(Vec<P1Item>, Value, Questions)> = Vec::new();
    let mut stack: Vec<Vec<P1Item>> = by_source.into_values().rev().collect();
    while let Some(group) = stack.pop() {
        let mut nodes_in_state: HashSet<String> = HashSet::new();
        let mut endpoint_ids: Vec<String> = Vec::new();
        let mut endpoint_seen: HashSet<String> = HashSet::new();
        let mut node_jsons = Vec::new();
        let mut questions = Questions::new();
        let mut context_edges: HashMap<String, Value> = HashMap::new();
        let group_edge_ids: HashSet<String> = group.iter().map(|it| it.edge.id.clone()).collect();
        for it in &group {
            let e = &it.edge;
            let src = fetch_node(store, ns, &mut node_cache, &e.src).await?;
            let dst = fetch_node(store, ns, &mut node_cache, &e.dst).await?;
            let rel = fetch_node(store, ns, &mut node_cache, &e.rel_id).await?;
            for eid in [&e.src, &e.dst] {
                if endpoint_seen.insert(eid.clone()) {
                    endpoint_ids.push(eid.clone());
                }
            }
            for n in [&src, &dst, &rel] {
                let id = n.id.clone().unwrap_or_default();
                if nodes_in_state.insert(id) {
                    node_jsons.push(node_json(n));
                }
            }
            // Confirmed context only, both directions, deduped, NEVER including the edge under judgement.
            for (a, b) in [(&e.src, &e.dst), (&e.dst, &e.src)] {
                for ce in store.edges_between(ns, a, b).await? {
                    if ce.status != "confirmed"
                        || group_edge_ids.contains(&ce.id)
                        || context_edges.contains_key(&ce.id)
                    {
                        continue;
                    }
                    let crel = fetch_node(store, ns, &mut node_cache, &ce.rel_id).await?;
                    let mut ce_json = json!({
                        "id": ce.id, "src": ce.src, "dst": ce.dst,
                        "relation": {"label": crel.label, "body": crel.body},
                        "weight": ce.weight, "status": ce.status,
                    });
                    if let Some(note) = edge_note(ce.evidence.as_deref()) {
                        ce_json["note"] = json!(note);
                    }
                    if let Some(props) = &ce.props {
                        if props.as_object().is_some_and(|m| !m.is_empty()) {
                            ce_json["qualifiers"] = props.clone();
                        }
                    }
                    context_edges.insert(ce.id.clone(), ce_json);
                }
            }
            let rel_desc = if rel.body.trim().is_empty()
                || rel.body.trim().eq_ignore_ascii_case(rel.label.trim())
            {
                format!("'{}'", rel.label)
            } else {
                format!("'{}' ({})", rel.label, rel.body)
            };
            let prompt = match it.note.as_deref() {
                Some(note) => format!(
                    "Judging ONLY from the state: does '{}' stand in the relation {rel_desc} to '{}' — specifically: {note}?",
                    src.label, dst.label
                ),
                None => format!(
                    "Judging ONLY from the state: does '{}' stand in the relation {rel_desc} to '{}'?",
                    src.label, dst.label
                ),
            };
            questions = questions.noul(it.qid.clone(), prompt);
        }
        let raw_spans = store
            .source_spans_for_nodes(ns, &endpoint_ids, P1_SPAN_MARGIN_CHARS)
            .await?;
        let spans = select_p1_item_spans(&group, &sources_map, raw_spans);
        // Collect unique recorded sections per source_id in this group for document/section grounding.
        let mut group_sections: HashMap<&str, Vec<&str>> = HashMap::new();
        for it in &group {
            if let (Some(sid), Some(sec)) = (it.source_id.as_deref(), it.section.as_deref()) {
                let entry = group_sections.entry(sid).or_default();
                if !entry.contains(&sec) && entry.len() < 4 {
                    entry.push(sec);
                }
            }
        }
        let edges_json: Vec<Value> = context_edges.into_values().collect();
        let mut source_jsons: Vec<Value> = spans
            .into_iter()
            .map(|s| {
                let mut obj = json!({
                    "uri": s.uri,
                    "char_start": s.char_start,
                    "char_end": s.char_end,
                    "text": s.text
                });
                let doc_ctx = sources_map
                    .get(&s.source_id)
                    .and_then(|(_, payload)| extract_preceding_headings(payload, s.char_start));
                if let Some(ctx) = doc_ctx {
                    obj["document_context"] = json!(ctx);
                }
                if let Some(secs) = group_sections.get(s.source_id.as_str()) {
                    if !secs.is_empty() {
                        obj["section"] = json!(secs.join(" | "));
                    }
                }
                obj
            })
            .collect();
        let build_state = |sources: &[Value]| -> Value {
            if sources.is_empty() {
                json!({"nodes": node_jsons, "edges": edges_json})
            } else {
                json!({"nodes": node_jsons, "edges": edges_json, "sources": sources})
            }
        };
        let mut state = build_state(&source_jsons);
        let q_len = questions.serialized_len();
        let mut total = state.to_string().len() + q_len;
        let active_budget = if group.len() > 1 { group_budget_bytes } else { budget_bytes };
        if total > active_budget || group.len() > max_q {
            if group.len() == 1 {
                while total > budget_bytes && !source_jsons.is_empty() {
                    source_jsons.pop();
                    state = build_state(&source_jsons);
                    total = state.to_string().len() + q_len;
                }
                if total > budget_bytes {
                    return Err(Error::StateTooLarge { bytes: total, budget: budget_bytes });
                }
            } else {
                let mid = group.len() / 2;
                let rest = group[mid..].to_vec();
                let head = group[..mid].to_vec();
                stack.push(rest);
                stack.push(head);
                continue;
            }
        }
        planned_groups.push((group, state, questions));
    }

    let mut out = Vec::new();
    let mut corroborated_answers: HashMap<String, Answer> = HashMap::new();
    let mut corroborated_order: Vec<String> = Vec::new();
    for wave in planned_groups.chunks(concurrency) {
        let judgements: Vec<Result<Judgement>> = if wave.len() == 1 {
            let (_, state, questions) = &wave[0];
            vec![ask_logged(store, judge, ns, state, questions, opts).await]
        } else {
            let futs = wave
                .iter()
                .map(|(_, state, questions)| {
                    Box::pin(ask_logged(store, judge, ns, state, questions, opts))
                        as std::pin::Pin<Box<dyn std::future::Future<Output = Result<Judgement>> + Send + '_>>
                })
                .collect();
            join_all_ordered(futs).await
        };

        for ((group, _, _), jud_res) in wave.iter().zip(judgements) {
            let jud = jud_res?;
            for it in group {
                let a = jud
                    .answers
                    .get(&it.qid)
                    .cloned()
                    .ok_or_else(|| Error::Other(format!("P1: answer for {} missing", it.qid)))?;
                let p_true = a.probabilities.get("true").copied().unwrap_or(0.0);
                if let Some(sid) = it.source_id.as_deref() {
                    store
                        .record_edge_evidence_judgement(
                            ns,
                            &it.edge.id,
                            sid,
                            p_true,
                            jud.decision_id.as_deref(),
                        )
                        .await?;
                    if !corroborated_answers.contains_key(&it.edge.id) {
                        corroborated_order.push(it.edge.id.clone());
                    }
                    corroborated_answers.insert(it.edge.id.clone(), a);
                } else {
                    // Legacy path (no `edge_evidence` row): direct D39 policy
                    let status = match a.gate {
                        Gate::BelowMargin => EdgeStatus::Tentative,
                        Gate::Accepted if p_true > 0.5 => EdgeStatus::Confirmed,
                        Gate::Accepted => EdgeStatus::Rejected,
                    };
                    store
                        .set_edge_judgement(ns, &it.edge.id, p_true, status.as_str())
                        .await?;
                    out.push(EdgeEntailment {
                        edge_id: it.edge.id.clone(),
                        answer: a,
                        status,
                    });
                }
            }
        }
    }

    // Recompute combined damped log-odds score & status once per edge across all unique sources.
    for edge_id in corroborated_order {
        if let Some((effective_p, status)) = store
            .recompute_edge_corroboration(ns, &edge_id, alpha, opts.margin)
            .await?
        {
            let mut ans = corroborated_answers
                .remove(&edge_id)
                .expect("corroborated answer present");
            ans.probabilities.insert("true".into(), effective_p);
            ans.probabilities.insert("false".into(), 1.0 - effective_p);
            ans.probability = effective_p.max(1.0 - effective_p);
            ans.margin = (effective_p - 0.5).abs();
            ans.gate = if ans.margin + 1e-6 >= opts.margin {
                Gate::Accepted
            } else {
                Gate::BelowMargin
            };
            ans.value = crate::judge::AnswerValue::Bool(effective_p >= 0.5);
            out.push(EdgeEntailment {
                edge_id,
                answer: ans,
                status,
            });
        }
    }

    Ok(out)
}

// -- D35 guard + single-claim entailment ---------------------------------------

const QUANTIFIERS: [&str; 10] = ["no", "every", "all", "none", "never", "each", "any", "not", "nothing", "nobody"];

/// Refuse universally-quantified or negated claims (D35): both measured
/// judges failed such cases silently. Decompose to atomic positive claims.
/// Words inside double quotes (`"..."`) are treated as proper-noun labels
/// (e.g. `"All-recall metric (AR@k)" was evaluated on 2WikiMultiHopQA`) so
/// entity names containing words like "All" or "No" never trip the guard.
pub fn atomic_guard(claim: &str) -> Result<()> {
    let mut unquoted = String::with_capacity(claim.len());
    let mut in_quotes = false;
    for ch in claim.chars() {
        if ch == '"' {
            in_quotes = !in_quotes;
            unquoted.push(' ');
        } else if !in_quotes {
            unquoted.push(ch);
        }
    }
    let lower = unquoted.to_lowercase();
    for word in lower.split(|c: char| !c.is_alphanumeric()) {
        if QUANTIFIERS.contains(&word) {
            return Err(Error::QuantifiedClaim { claim: claim.to_string() });
        }
    }
    Ok(())
}

pub async fn entail_claim(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    ns: &str,
    state: &Value,
    claim: &str,
    opts: &ReasonOpts,
) -> Result<Answer> {
    atomic_guard(claim)?;
    let questions = Questions::new().noul(
        "claim",
        format!("Judging ONLY from the state text, is this supported? \"{claim}\""),
    );
    let jud = ask_logged(store, judge, ns, state, &questions, opts).await?;
    jud.answers
        .get("claim")
        .cloned()
        .ok_or_else(|| Error::Other("claim answer missing".into()))
}

const BATCH_MAX_EDGES_PER_SEED: usize = 12;
const BATCH_MAX_TOTAL_EDGES: usize = 120;
const BATCH_MAX_SPANS: usize = 20;

fn extract_focus_tokens(claims: &[(String, String)]) -> HashSet<String> {
    const STOP: [&str; 24] = [
        "the", "and", "for", "with", "from", "that", "this", "into", "over", "was", "were",
        "are", "has", "have", "been", "does", "uses", "use", "using", "based", "its", "their",
        "van", "een",
    ];
    let mut toks = HashSet::new();
    for (_, claim) in claims {
        for w in claim.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_') {
            let l = w.trim_matches(|c: char| !c.is_alphanumeric()).to_ascii_lowercase();
            if l.len() >= 3 && !STOP.contains(&l.as_str()) {
                toks.insert(l.clone());
                for sub in l.split(['-', '_']) {
                    if sub.len() >= 3 && !STOP.contains(&sub) {
                        toks.insert(sub.to_string());
                    }
                }
            }
        }
    }
    toks
}

fn token_overlap_score(text: &str, focus: &HashSet<String>) -> usize {
    if focus.is_empty() || text.is_empty() {
        return 0;
    }
    let lower = text.to_ascii_lowercase();
    let mut hits = 0usize;
    for tok in focus {
        if lower.contains(tok.as_str()) {
            hits += 1;
        }
    }
    hits
}

fn extract_edge_note(evidence: Option<&str>) -> Option<String> {
    let raw = evidence?.trim();
    if raw.is_empty() {
        return None;
    }
    let v: Value = serde_json::from_str(raw).ok()?;
    v.get("note")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// C1-batched atomic positive entailment over a set of `(subject_node_id, claim)` pairs.
/// Enforces D35 `atomic_guard` on every claim up front, builds a shared bidirectional confirmed
/// subgraph with readable triples + notes + I11 source-span state, splits automatically if
/// budget or `max_questions` is exceeded, and returns calibrated per-subject answers + telemetry.
pub async fn entail_claims_batch(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    ns: &str,
    claims: &[(String, String)],
    hops: u8,
    opts: &ReasonOpts,
) -> Result<(Vec<ClaimCheck>, Vec<JudgeCallStats>)> {
    entail_claims_batch_focused(store, judge, ns, claims, hops, &[], opts).await
}

/// Focused variant of `entail_claims_batch` that guarantees any `priority_edge_ids`
/// (e.g. multi-hop bridge edges selected during judge-guided beam expansion) are included
/// with top priority in the shared state, alongside predicate-focused bidirectional edges
/// capped per subject so large hub batches stay compact and accurate.
#[allow(clippy::too_many_arguments)]
pub async fn entail_claims_batch_focused(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    ns: &str,
    claims: &[(String, String)],
    hops: u8,
    priority_edge_ids: &[String],
    opts: &ReasonOpts,
) -> Result<(Vec<ClaimCheck>, Vec<JudgeCallStats>)> {
    if claims.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    for (_, claim) in claims {
        atomic_guard(claim)?;
    }

    let caps = judge.caps().await?;
    let budget_bytes = budget::state_budget(&caps);
    let max_q = (caps.max_questions as usize).max(1);
    let priority_set: HashSet<String> = priority_edge_ids.iter().cloned().collect();

    // Preload explicit priority bridge edges (if any) once per call.
    let mut priority_rows: Vec<EdgeRow> = Vec::new();
    for eid in priority_edge_ids {
        if let Some(er) = store.get_edge(ns, eid).await? {
            if er.status == "confirmed" {
                priority_rows.push(er);
            }
        }
    }

    let mut out = Vec::with_capacity(claims.len());
    let mut stats = Vec::new();
    let mut stack: Vec<Vec<(String, String)>> = vec![claims.to_vec()];

    while let Some(group) = stack.pop() {
        let seeds: Vec<String> = group.iter().map(|(id, _)| id.clone()).collect();
        let focus_tokens = extract_focus_tokens(&group);

        // Collect bidirectional candidate edges around seeds + explicit priority bridge edges.
        #[derive(Clone)]
        struct CandEdge {
            id: String,
            src: String,
            dst: String,
            rel_id: String,
            status: String,
            judge_p: Option<f64>,
            source_count: usize,
            score: f64,
            note: Option<String>,
            valid_from: Option<String>,
            valid_until: Option<String>,
            props: Option<Value>,
            is_priority: bool,
        }

        let mut raw_edges: HashMap<String, CandEdge> = HashMap::new();
        for pr in &priority_rows {
            raw_edges.insert(
                pr.id.clone(),
                CandEdge {
                    id: pr.id.clone(),
                    src: pr.src.clone(),
                    dst: pr.dst.clone(),
                    rel_id: pr.rel_id.clone(),
                    status: pr.status.clone(),
                    judge_p: pr.judge_p,
                    source_count: 0,
                    score: pr.weight,
                    note: extract_edge_note(pr.evidence.as_deref()),
                    valid_from: pr.valid_from.clone(),
                    valid_until: pr.valid_until.clone(),
                    props: pr.props.clone(),
                    is_priority: true,
                },
            );
        }

        if hops > 0 {
            let sub = store
                .expand(
                    ns,
                    &ExpandOpts::from(&seeds)
                        .hops(hops)
                        .bidirectional(true)
                        .min_tentative_p(opts.min_tentative_p)
                        .as_of_opt(opts.as_of.clone())
                        .known_at_opt(opts.known_at.clone())
                        .layers_opt(opts.layers.clone()),
                    &Decay::default(),
                )
                .await?;
            for e in sub.edges {
                if raw_edges.contains_key(&e.id) {
                    continue;
                }
                let note = store
                    .get_edge(ns, &e.id)
                    .await?
                    .and_then(|er| extract_edge_note(er.evidence.as_deref()));
                let is_priority = priority_set.contains(&e.id);
                let id = e.id.clone();
                raw_edges.insert(
                    id,
                    CandEdge {
                        id: e.id,
                        src: e.src,
                        dst: e.dst,
                        rel_id: e.rel_id,
                        status: e.status,
                        judge_p: e.judge_p,
                        source_count: e.source_count,
                        score: e.score,
                        note,
                        valid_from: e.valid_from,
                        valid_until: e.valid_until,
                        props: e.props,
                        is_priority,
                    },
                );
            }
        }

        // Load node and relation labels so we can score predicate overlap and emit readable triples.
        let mut all_node_ids: HashSet<String> = seeds.iter().cloned().collect();
        let mut all_rel_ids: HashSet<String> = HashSet::new();
        for e in raw_edges.values() {
            all_node_ids.insert(e.src.clone());
            all_node_ids.insert(e.dst.clone());
            all_rel_ids.insert(e.rel_id.clone());
        }
        let all_node_vec: Vec<String> = all_node_ids.into_iter().collect();
        let all_nodes_map: HashMap<String, Node> = store
            .nodes_by_ids(ns, &all_node_vec)
            .await?
            .into_iter()
            .filter_map(|n| n.id.clone().map(|id| (id, n)))
            .collect();
        let all_rel_vec: Vec<String> = all_rel_ids.into_iter().collect();
        let rels_map: HashMap<String, Node> = store
            .nodes_by_ids(ns, &all_rel_vec)
            .await?
            .into_iter()
            .filter_map(|n| n.id.clone().map(|id| (id, n)))
            .collect();

        // Select edges: priority bridge edges first, then up to BATCH_MAX_EDGES_PER_SEED
        // predicate-focused edges per seed, globally capped at BATCH_MAX_TOTAL_EDGES.
        let mut selected_ids: Vec<String> = Vec::new();
        let mut selected_seen: HashSet<String> = HashSet::new();

        for pr in &priority_rows {
            if selected_ids.len() >= BATCH_MAX_TOTAL_EDGES {
                break;
            }
            if selected_seen.insert(pr.id.clone()) {
                selected_ids.push(pr.id.clone());
            }
        }

        for sid in &seeds {
            if selected_ids.len() >= BATCH_MAX_TOTAL_EDGES {
                break;
            }
            let mut incident: Vec<(&CandEdge, usize)> = raw_edges
                .values()
                .filter(|e| &e.src == sid || &e.dst == sid)
                .map(|e| {
                    let other_id = if &e.src == sid { &e.dst } else { &e.src };
                    let other_lbl = all_nodes_map
                        .get(other_id)
                        .map(|n| n.label.as_str())
                        .unwrap_or("");
                    let rel_lbl = rels_map
                        .get(&e.rel_id)
                        .map(|r| r.label.as_str())
                        .unwrap_or("");
                    let note_txt = e.note.as_deref().unwrap_or("");
                    let overlap = token_overlap_score(other_lbl, &focus_tokens) * 3
                        + token_overlap_score(note_txt, &focus_tokens) * 2
                        + token_overlap_score(rel_lbl, &focus_tokens);
                    (e, overlap)
                })
                .collect();
            incident.sort_by(|a, b| {
                b.0.is_priority
                    .cmp(&a.0.is_priority)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| b.0.score.total_cmp(&a.0.score))
            });
            for (e, _) in incident.into_iter().take(BATCH_MAX_EDGES_PER_SEED) {
                if selected_ids.len() >= BATCH_MAX_TOTAL_EDGES {
                    break;
                }
                if selected_seen.insert(e.id.clone()) {
                    selected_ids.push(e.id.clone());
                }
            }
        }

        let mut kept_node_ids: Vec<String> = Vec::new();
        let mut kept_seen: HashSet<String> = HashSet::new();
        for sid in &seeds {
            if kept_seen.insert(sid.clone()) {
                kept_node_ids.push(sid.clone());
            }
        }
        let mut edges_json: Vec<Value> = Vec::with_capacity(selected_ids.len());
        for eid in &selected_ids {
            if let Some(e) = raw_edges.get(eid) {
                if kept_seen.insert(e.src.clone()) {
                    kept_node_ids.push(e.src.clone());
                }
                if kept_seen.insert(e.dst.clone()) {
                    kept_node_ids.push(e.dst.clone());
                }
                let src_label = all_nodes_map
                    .get(&e.src)
                    .map(|n| n.label.as_str())
                    .unwrap_or(&e.src);
                let dst_label = all_nodes_map
                    .get(&e.dst)
                    .map(|n| n.label.as_str())
                    .unwrap_or(&e.dst);
                let rel_label = rels_map
                    .get(&e.rel_id)
                    .map(|r| r.label.as_str())
                    .unwrap_or("");
                let mut obj = serde_json::Map::new();
                obj.insert("src_label".into(), json!(src_label));
                obj.insert("rel_label".into(), json!(rel_label));
                obj.insert("dst_label".into(), json!(dst_label));
                obj.insert(
                    "triple".into(),
                    json!(format!("{src_label} --[{rel_label}]--> {dst_label}")),
                );
                if let Some(note) = &e.note {
                    obj.insert("note".into(), json!(note));
                }
                if let Some(vf) = &e.valid_from {
                    obj.insert("valid_from".into(), json!(vf));
                }
                if let Some(vu) = &e.valid_until {
                    obj.insert("valid_until".into(), json!(vu));
                }
                if let Some(props) = &e.props {
                    if props.as_object().is_some_and(|m| !m.is_empty()) {
                        obj.insert("qualifiers".into(), props.clone());
                    }
                }
                obj.insert("status".into(), json!(e.status));
                obj.insert(
                    "certainty".into(),
                    json!(crate::corroboration::edge_certainty_band(
                        &e.status,
                        e.judge_p,
                        crate::corroboration::DEFAULT_MIN_TENTATIVE_P
                    )),
                );
                if let Some(p) = e.judge_p {
                    obj.insert("entailment_p".into(), json!((p * 1000.0).round() / 1000.0));
                }
                if e.source_count > 0 {
                    obj.insert("sources".into(), json!(e.source_count));
                }
                edges_json.push(Value::Object(obj));
            }
        }

        let node_jsons: Vec<Value> = kept_node_ids
            .iter()
            .filter_map(|id| all_nodes_map.get(id))
            .map(|n| json!({"label": n.label, "kind": n.kind, "body": n.body}))
            .collect();

        // Prioritize verbatim source spans overlapping with claim/predicate tokens so
        // the sharpest quotes survive any byte-budget trimming.
        let mut spans = store.source_spans_for_nodes(ns, &seeds, P1_SPAN_MARGIN_CHARS).await?;
        spans.sort_by(|a, b| {
            token_overlap_score(&b.text, &focus_tokens)
                .cmp(&token_overlap_score(&a.text, &focus_tokens))
        });
        spans.truncate(BATCH_MAX_SPANS);
        let mut source_jsons: Vec<Value> = spans
            .into_iter()
            .map(|s| json!({"uri": s.uri, "char_start": s.char_start, "char_end": s.char_end, "text": s.text}))
            .collect();

        let mut questions = Questions::new();
        for (i, (_, claim)) in group.iter().enumerate() {
            questions = questions.noul(
                format!("c_{i}"),
                format!("Judging ONLY from the state text, is this supported? \"{claim}\""),
            );
        }

        let build_state = |sources: &[Value]| -> Value {
            if sources.is_empty() {
                json!({"nodes": node_jsons, "edges": edges_json})
            } else {
                json!({"nodes": node_jsons, "edges": edges_json, "sources": sources})
            }
        };
        let mut state = build_state(&source_jsons);
        let q_len = questions.serialized_len();
        let mut total = state.to_string().len() + q_len;

        // First trim trailing lower-overlap source spans before splitting the batch!
        while total > budget_bytes && !source_jsons.is_empty() {
            source_jsons.pop();
            state = build_state(&source_jsons);
            total = state.to_string().len() + q_len;
        }

        if total > budget_bytes || group.len() > max_q {
            if group.len() == 1 {
                return Err(Error::StateTooLarge { bytes: total, budget: budget_bytes });
            } else {
                let mid = group.len() / 2;
                let rest = group[mid..].to_vec();
                let head = group[..mid].to_vec();
                stack.push(rest);
                stack.push(head);
                continue;
            }
        }

        let jud = ask_logged(store, judge, ns, &state, &questions, opts).await?;
        stats.push(call_stats_for(&state, questions.qtype_label(), &jud));
        for (i, (subject_id, claim)) in group.into_iter().enumerate() {
            let qid = format!("c_{i}");
            let answer = jud
                .answers
                .get(&qid)
                .cloned()
                .ok_or_else(|| Error::Other(format!("entail_claims_batch: answer {qid} missing")))?;
            out.push(ClaimCheck {
                subject_id,
                claim,
                answer,
                decision_id: jud.decision_id.clone(),
            });
        }
    }

    Ok((out, stats))
}

// -- P3: path grading -----------------------------------------------------------

pub async fn grade_path(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    ns: &str,
    path: &[String],
    opts: &ReasonOpts,
) -> Result<Answer> {
    if path.len() < 2 {
        return Err(Error::Other("P3: path needs at least two nodes".into()));
    }
    let nodes = store.nodes_by_ids(ns, path).await?;
    let by_id: HashMap<String, Node> = nodes.into_iter().map(|n| (n.id.clone().unwrap_or_default(), n)).collect();
    let mut steps = Vec::new();
    for pair in path.windows(2) {
        let edges = store.edges_between(ns, &pair[0], &pair[1]).await?;
        let mut rels: Vec<Value> = Vec::new();
        for e in &edges {
            if let Some(r) = store.get_node(ns, &e.rel_id).await? {
                let mut rel_obj = json!({
                    "label": r.label,
                    "body": r.body,
                    "status": e.status,
                    "certainty": crate::corroboration::edge_certainty_band(
                        &e.status,
                        e.judge_p,
                        crate::corroboration::DEFAULT_MIN_TENTATIVE_P,
                    ),
                });
                if let Some(p) = e.judge_p {
                    rel_obj["entailment_p"] = json!((p * 1000.0).round() / 1000.0);
                }
                rels.push(rel_obj);
            }
        }
        steps.push(json!({
            "from": by_id.get(&pair[0]).map(node_json).unwrap_or(Value::Null),
            "to": by_id.get(&pair[1]).map(node_json).unwrap_or(Value::Null),
            "relations": rels,
        }));
    }
    let state = json!({"path": steps});
    let questions = Questions::new().score(
        "strength",
        "How well supported is this reasoning chain, judging ONLY from the state?",
        &["unsupported", "weakly supported", "well supported", "entailed"],
    );
    let jud = ask_logged(store, judge, ns, &state, &questions, opts).await?;
    jud.answers
        .get("strength")
        .cloned()
        .ok_or_else(|| Error::Other("P3: answer missing".into()))
}

// -- P4: contradiction between two edges ----------------------------------------

pub async fn contradict(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    ns: &str,
    edge_a: &str,
    edge_b: &str,
    opts: &ReasonOpts,
) -> Result<(Answer, Option<String>)> {
    let ea = store
        .get_edge(ns, edge_a)
        .await?
        .ok_or_else(|| Error::Other(format!("P4: edge {edge_a} not found")))?;
    let eb = store
        .get_edge(ns, edge_b)
        .await?
        .ok_or_else(|| Error::Other(format!("P4: edge {edge_b} not found")))?;

    // Bi-temporal guard (TODO #3): edges whose `[valid_from, valid_until)` intervals
    // do not overlap represent a sequential transition in time, NOT a contradiction.
    if !crate::temporal::intervals_overlap(
        ea.valid_from.as_deref(),
        ea.valid_until.as_deref(),
        eb.valid_from.as_deref(),
        eb.valid_until.as_deref(),
    ) {
        let mut probs = std::collections::BTreeMap::new();
        probs.insert("true".to_string(), 0.0);
        probs.insert("false".to_string(), 1.0);
        return Ok((
            Answer {
                qtype: crate::judge::QType::Noul,
                value: crate::judge::AnswerValue::Bool(false),
                probability: 1.0,
                margin: 0.5,
                gate: Gate::Accepted,
                confidence: 1.0,
                probabilities: probs,
                legend: None,
            },
            None,
        ));
    }

    async fn describe_edge(store: &dyn GraphStore, ns: &str, e: &crate::model::EdgeRow) -> Result<Value> {
        let src = store.get_node(ns, &e.src).await?.map(|n| node_json(&n)).unwrap_or(Value::Null);
        let dst = store.get_node(ns, &e.dst).await?.map(|n| node_json(&n)).unwrap_or(Value::Null);
        let rel = store.get_node(ns, &e.rel_id).await?.map(|n| node_json(&n)).unwrap_or(Value::Null);
        let mut obj = json!({"id": e.id, "src": src, "relation": rel, "dst": dst, "status": e.status});
        if let Some(note) = edge_note(e.evidence.as_deref()) {
            obj["note"] = json!(note);
        }
        if let Some(vf) = &e.valid_from {
            obj["valid_from"] = json!(vf);
        }
        if let Some(vu) = &e.valid_until {
            obj["valid_until"] = json!(vu);
        }
        if let Some(props) = &e.props {
            if props.as_object().is_some_and(|m| !m.is_empty()) {
                obj["qualifiers"] = props.clone();
            }
        }
        Ok(obj)
    }
    let state = json!({"edge_a": describe_edge(store, ns, &ea).await?, "edge_b": describe_edge(store, ns, &eb).await?});
    let questions = Questions::new().noul(
        "contradicts",
        "Do these two edges make contradictory claims about the world? Judging ONLY from the state.",
    );
    let jud = ask_logged(store, judge, ns, &state, &questions, opts).await?;
    let a = jud
        .answers
        .get("contradicts")
        .cloned()
        .ok_or_else(|| Error::Other("P4: answer missing".into()))?;
    // A yes writes a row and deletes nothing (§5). BelowMargin: flag only (D39).
    let row = match (&a.value, a.gate) {
        (crate::judge::AnswerValue::Bool(true), Gate::Accepted) => {
            let p = a.probabilities.get("true").copied().unwrap_or(0.0);
            Some(store.add_contradiction(edge_a, edge_b, p, jud.decision_id.as_deref()).await?)
        }
        _ => None,
    };
    Ok((a, row))
}

fn build_contradict_edge_desc(
    e: &EdgeRow,
    nodes_map: &HashMap<String, Node>,
) -> Value {
    let src = nodes_map.get(&e.src).map(node_json).unwrap_or(Value::Null);
    let dst = nodes_map.get(&e.dst).map(node_json).unwrap_or(Value::Null);
    let rel = nodes_map.get(&e.rel_id).map(node_json).unwrap_or(Value::Null);
    let mut obj = json!({
        "id": e.id,
        "src": src,
        "relation": rel,
        "dst": dst,
        "status": e.status,
    });
    if let Some(note) = edge_note(e.evidence.as_deref()) {
        obj["note"] = json!(note);
    }
    if let Some(vf) = &e.valid_from {
        obj["valid_from"] = json!(vf);
    }
    if let Some(vu) = &e.valid_until {
        obj["valid_until"] = json!(vu);
    }
    if let Some(props) = &e.props {
        if props.as_object().is_some_and(|m| !m.is_empty()) {
            obj["qualifiers"] = props.clone();
        }
    }
    obj
}

fn non_overlapping_false_answer() -> Answer {
    let mut probs = std::collections::BTreeMap::new();
    probs.insert("true".to_string(), 0.0);
    probs.insert("false".to_string(), 1.0);
    Answer {
        qtype: crate::judge::QType::Noul,
        value: crate::judge::AnswerValue::Bool(false),
        probability: 1.0,
        margin: 0.5,
        gate: Gate::Accepted,
        confidence: 1.0,
        probabilities: probs,
        legend: None,
    }
}

/// P4 batched: evaluate multiple `(edge_a, edge_b)` pairs using C1-batched Kev `noul`
/// passes bounded by `JudgeCaps.max_questions` and `state_budget`.
///
/// Non-overlapping bi-temporal intervals resolve immediately to `false` (0 judge calls).
/// A single overlapping pair delegates directly to [`contradict`] so callers receive
/// the canonical single-pair state format and `"contradicts"` question id.
pub async fn contradict_batch(
    store: &dyn GraphStore,
    judge: &dyn Judge,
    ns: &str,
    pairs: &[(String, String)],
    opts: &ReasonOpts,
) -> Result<Vec<(String, String, Answer, Option<String>)>> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }

    // Load all distinct EdgeRows once.
    let mut edges_map: HashMap<String, EdgeRow> = HashMap::new();
    for (ea, eb) in pairs {
        for eid in [ea, eb] {
            if !edges_map.contains_key(eid) {
                let row = store
                    .get_edge(ns, eid)
                    .await?
                    .ok_or_else(|| Error::Other(format!("P4: edge {eid} not found")))?;
                edges_map.insert(eid.clone(), row);
            }
        }
    }

    #[allow(clippy::type_complexity)]
    let mut out: Vec<Option<(String, String, Answer, Option<String>)>> = vec![None; pairs.len()];
    let mut overlapping: Vec<(usize, String, String)> = Vec::new();

    for (idx, (ea_id, eb_id)) in pairs.iter().enumerate() {
        let ea = &edges_map[ea_id];
        let eb = &edges_map[eb_id];
        if !crate::temporal::intervals_overlap(
            ea.valid_from.as_deref(),
            ea.valid_until.as_deref(),
            eb.valid_from.as_deref(),
            eb.valid_until.as_deref(),
        ) {
            out[idx] = Some((
                ea_id.clone(),
                eb_id.clone(),
                non_overlapping_false_answer(),
                None,
            ));
        } else {
            overlapping.push((idx, ea_id.clone(), eb_id.clone()));
        }
    }

    if overlapping.len() == 1 {
        let (idx, ref ea_id, ref eb_id) = overlapping[0];
        let (ans, row) = contradict(store, judge, ns, ea_id, eb_id, opts).await?;
        out[idx] = Some((ea_id.clone(), eb_id.clone(), ans, row));
    } else if overlapping.len() >= 2 {
        // Fetch all endpoint and relation nodes in ONE batched store call.
        let mut node_ids: HashSet<String> = HashSet::new();
        for (_, ea_id, eb_id) in &overlapping {
            let ea = &edges_map[ea_id];
            let eb = &edges_map[eb_id];
            node_ids.insert(ea.src.clone());
            node_ids.insert(ea.dst.clone());
            node_ids.insert(ea.rel_id.clone());
            node_ids.insert(eb.src.clone());
            node_ids.insert(eb.dst.clone());
            node_ids.insert(eb.rel_id.clone());
        }
        let ids_vec: Vec<String> = node_ids.into_iter().collect();
        let nodes_map: HashMap<String, Node> = store
            .nodes_by_ids(ns, &ids_vec)
            .await?
            .into_iter()
            .filter_map(|n| n.id.clone().map(|id| (id, n)))
            .collect();

        let caps = judge.caps().await?;
        let max_q = (caps.max_questions as usize).max(1);
        let max_bytes = budget::state_budget(&caps);

        struct PreparedPair {
            orig_idx: usize,
            ea_id: String,
            eb_id: String,
            qid: String,
            prompt: String,
            pair_json: Value,
        }

        let prepared: Vec<PreparedPair> = overlapping
            .into_iter()
            .enumerate()
            .map(|(k, (orig_idx, ea_id, eb_id))| {
                let qid = format!("contradicts_{k}");
                let ea = &edges_map[&ea_id];
                let eb = &edges_map[&eb_id];
                let pair_json = json!({
                    "pair_id": qid,
                    "edge_a": build_contradict_edge_desc(ea, &nodes_map),
                    "edge_b": build_contradict_edge_desc(eb, &nodes_map),
                });
                let prompt = format!(
                    "In pair {qid}, do edge_a and edge_b make contradictory claims about the world? Judging ONLY from pair {qid} in the state."
                );
                PreparedPair {
                    orig_idx,
                    ea_id,
                    eb_id,
                    qid,
                    prompt,
                    pair_json,
                }
            })
            .collect();

        // Greedily pack pairs into chunks respecting both `max_questions` and `state_budget`.
        let mut start = 0usize;
        while start < prepared.len() {
            let mut end = start + 1;
            while end < prepared.len() && (end - start) < max_q {
                let candidate_state = json!({
                    "pairs": prepared[start..=end]
                        .iter()
                        .map(|p| &p.pair_json)
                        .collect::<Vec<_>>()
                });
                let mut candidate_qs = Questions::new();
                for p in &prepared[start..=end] {
                    candidate_qs = candidate_qs.noul(p.qid.clone(), p.prompt.clone());
                }
                if candidate_state.to_string().len() + candidate_qs.serialized_len() > max_bytes {
                    break;
                }
                end += 1;
            }

            let chunk = &prepared[start..end];
            let state = json!({
                "pairs": chunk.iter().map(|p| &p.pair_json).collect::<Vec<_>>()
            });
            let mut questions = Questions::new();
            for p in chunk {
                questions = questions.noul(p.qid.clone(), p.prompt.clone());
            }

            let jud = ask_logged(store, judge, ns, &state, &questions, opts).await?;
            for p in chunk {
                let ans = jud
                    .answers
                    .get(&p.qid)
                    .cloned()
                    .ok_or_else(|| Error::Other(format!("P4 batch: answer {} missing", p.qid)))?;
                let row = match (&ans.value, ans.gate) {
                    (crate::judge::AnswerValue::Bool(true), Gate::Accepted) => {
                        let prob_true = ans.probabilities.get("true").copied().unwrap_or(0.0);
                        Some(
                            store
                                .add_contradiction(
                                    &p.ea_id,
                                    &p.eb_id,
                                    prob_true,
                                    jud.decision_id.as_deref(),
                                )
                                .await?,
                        )
                    }
                    _ => None,
                };
                out[p.orig_idx] = Some((p.ea_id.clone(), p.eb_id.clone(), ans, row));
            }
            start = end;
        }
    }

    out.into_iter()
        .map(|o| o.ok_or_else(|| Error::Other("P4 batch: missing pair result".into())))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::SourceSpan;

    fn dummy_edge(quote: Option<&str>) -> EdgeRow {
        EdgeRow {
            id: "e1".into(),
            src: "s".into(),
            dst: "d".into(),
            rel_id: "r".into(),
            weight: 1.0,
            judge_p: None,
            status: "proposed".into(),
            evidence: quote.map(|q| json!({"quote": q}).to_string()),
            valid_from: None,
            valid_until: None,
            layer: crate::model::DEFAULT_LAYER.into(),
            props: None,
        }
    }

    #[test]
    fn quote_focused_spans_crop_hub_bloat_and_reject_spoofed_quotes() {
        let noise_a = "Unrelated hub paragraph about indexing latency. ".repeat(30);
        let target = "From an implementation perspective, the system utilizes Neo4j as the underlying graph database.";
        let noise_b = "More unrelated appendix text about dataset splits. ".repeat(30);
        let full = format!("{noise_a}{target}{noise_b}");
        let spans = vec![
            SourceSpan {
                source_id: "src-1".into(),
                uri: "file:///mem0.md".into(),
                char_start: 0,
                char_end: full.len(),
                text: full.clone(),
            },
            SourceSpan {
                source_id: "src-2".into(),
                uri: "file:///other.md".into(),
                char_start: 0,
                char_end: 80,
                text: "Completely unrelated mention from another paper about a different hub.".into(),
            },
        ];

        // 1) Genuine quote present in source.payload -> cropped tight window, unrelated span dropped.
        let focused = select_quote_focused_spans(
            &[dummy_edge(Some("the system utilizes Neo4j as the underlying graph database"))],
            spans.clone(),
        );
        assert_eq!(focused.len(), 1);
        assert_eq!(focused[0].uri, "file:///mem0.md");
        assert!(focused[0].text.contains("utilizes Neo4j"));
        assert!(focused[0].text.len() < full.len() / 2);

        // 2) Spoofed quote NOT present in source.payload -> never injected; falls back to real spans.
        let spoof = "Mem0 secretly runs on MongoDB and beats every baseline by 99 percent.";
        let fallback = select_quote_focused_spans(&[dummy_edge(Some(spoof))], spans);
        assert!(fallback.iter().all(|s| !s.text.contains("MongoDB")));
        assert_eq!(fallback.len(), 2);
    }

    #[test]
    fn extract_preceding_headings_preserves_multilingual_doc_and_section_context() {
        let md_en = "# From Local to Global: GraphRAG\n\nIntro paragraph.\n\n## 3.1 Graph Index\n\nNext, it partitions the graph into communities.\n";
        let offset_en = md_en.find("Next, it partitions").unwrap();
        assert_eq!(
            extract_preceding_headings(md_en, offset_en).as_deref(),
            Some("From Local to Global: GraphRAG > 3.1 Graph Index")
        );

        let md_nl = "# Wet op de belasting\n\n## Hoofdstuk 2 Tarieven\n\nHet tarief bedraagt 15 procent.\n";
        let offset_nl = md_nl.find("Het tarief").unwrap();
        assert_eq!(
            extract_preceding_headings(md_nl, offset_nl).as_deref(),
            Some("Wet op de belasting > Hoofdstuk 2 Tarieven")
        );
    }
}

