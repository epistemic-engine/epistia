//! Core Relation Tagging & Clustering Engine (TODO #2, MD1-aligned).
//!
//! Relations keep their free-text meaning (D19) and are never destructively merged.
//! Instead, `kind='label'` nodes + `label_meta` / `node_label` rows in core SQLite
//! (schema v4) organize relations into searchable, directional (`forward` / `flipped`)
//! or symmetric (`categorical`) semantic groups.
//!
//! Two complementary paths feed the same `resolve_or_induce_tag` pipeline:
//! 1. **Top-down (query-driven):** `epistia-ask` SQL checks (`shared_targets`,
//!    `relation_counts`, `missing_relation`) resolve a requested relation via 4 steps:
//!    - Step 1: Exact tag match + incremental watermark catch-up for newly added relations.
//!    - Step 2: Semantic + judge match against existing tags (reuses existing tag
//!      `forward` or `flipped` to prevent tag proliferation and capture inverses).
//!    - Step 3: On-the-fly induction evaluated against graph relations with a persistence
//!      guard (never persists dead 0-match tags).
//! 2. **Bottom-up (cluster-driven):** `cluster_and_induce_relations` clusters untagged
//!    relations via stored `node_vec` embeddings (union-find) and feeds each multi-label
//!    cluster into `resolve_or_induce_tag`.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::embed::embed_text;
use crate::error::Result;
use crate::judge::{budget, AnswerValue, Questions, ReasonOpts};
use crate::model::{
    Node, RecallOpts, RelationTag, ResolvedTag, TagResolveOpts, DEFAULT_TAG_THRESHOLD,
};
use crate::reason::{ask_logged, call_stats_for, JudgeCallStats};
use crate::Epistia;

/// Default cosine similarity threshold for bottom-up relation clustering (cross-label synonyms).
pub const DEFAULT_CLUSTER_THRESHOLD: f32 = 0.85;

#[derive(Debug, Clone)]
pub struct ClusterInduceOpts {
    /// Cosine similarity threshold for union-find clustering over stored relation embeddings.
    pub cluster_threshold: f32,
    /// Judge probability threshold for tag assignment/matching (None = `c.default_tag_threshold()`).
    pub tag_threshold: Option<f32>,
    /// Maximum number of clusters to evaluate in one run (sorted by total edge count DESC).
    pub max_clusters: usize,
    /// When `false` (default), only cluster-induce groups spanning >= 2 distinct relation labels
    /// (since identical-label variants are already handled by ingest relation reuse).
    /// When `true`, also induce tags for same-label multi-node clusters (useful on legacy DBs).
    pub include_same_label_clusters: bool,
}

impl Default for ClusterInduceOpts {
    fn default() -> Self {
        Self {
            cluster_threshold: DEFAULT_CLUSTER_THRESHOLD,
            tag_threshold: None,
            max_clusters: 25,
            include_same_label_clusters: false,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClusterInduceSummary {
    pub tag_id: String,
    pub tag_label: String,
    pub induced: bool,
    pub query_flipped: bool,
    pub cluster_labels: Vec<String>,
    pub matched_relations: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClusterInduceReport {
    pub untagged_relations_scanned: usize,
    pub clusters_found: usize,
    pub clusters_examined: usize,
    pub tags_induced: usize,
    pub tags_reused: usize,
    pub relations_assigned: usize,
    pub summaries: Vec<ClusterInduceSummary>,
}

fn norm(s: &str) -> String {
    s.trim().to_lowercase()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Resolve a requested relation concept to an existing `kind='label'` tag (Steps 1 & 2)
/// or induce a new tag on-the-fly with a persistence guard (Step 3).
///
/// Degraded-safe: when no judge is configured, Step 1 exact tag lookup still succeeds
/// (returning existing assignments with 0 judge calls), and Steps 2–3 return `Ok(None)`
/// so callers fall back cleanly to exact `rel_label` SQL checks.
pub async fn resolve_or_induce_tag(
    c: &Epistia,
    rel_query: &str,
    opts: &TagResolveOpts,
) -> Result<Option<ResolvedTag>> {
    let clean_query = rel_query.trim();
    if clean_query.is_empty() {
        return Ok(None);
    }

    let ns = c.namespace();
    let threshold = opts
        .threshold
        .unwrap_or_else(|| c.default_tag_threshold())
        .clamp(0.5, 0.99);

    let mut decision_ids: Vec<String> = Vec::new();
    let mut call_stats: Vec<JudgeCallStats> = Vec::new();

    // ── Step 1: Exact match on existing `kind='label'` tag (0 ms) ────────────
    if let Some(tag) = c.store().find_tag_by_label(ns, clean_query).await? {
        let newly_assigned = catch_up_tag_assignments(
            c,
            &tag,
            Some(threshold),
            &opts.source,
            &mut decision_ids,
            &mut call_stats,
        )
        .await?;
        let matched = c.store().tag_assignments_for_label(ns, &tag.id).await?;
        return Ok(Some(ResolvedTag {
            tag_id: tag.id,
            tag_label: tag.label,
            tag_body: tag.body,
            directional: tag.directional,
            induced: false,
            query_flipped: false,
            newly_assigned,
            matched_relations: matched,
            decision_ids,
            call_stats,
        }));
    }

    let Some(judge) = c.judge_provider() else {
        // Degraded mode without judge: cannot run Step 2 or Step 3.
        return Ok(None);
    };

    // Resolve human-readable definition for Step 2 & Step 3.
    let resolved_desc = resolve_description(c, ns, clean_query, opts.description.as_deref()).await?;
    let directional = opts.directional.unwrap_or(true);

    // ── Step 2: Semantic + Judge match against existing tags ─────────────────
    let existing_tags = c.store().list_relation_tags(ns).await?;
    if !existing_tags.is_empty() {
        let candidates = select_candidate_tags(c, clean_query, &resolved_desc, &existing_tags).await;
        if let Some((matched_tag, query_flipped)) = match_against_existing_tags(
            c,
            judge.as_ref(),
            clean_query,
            &resolved_desc,
            &candidates,
            threshold,
            &mut decision_ids,
            &mut call_stats,
        )
        .await?
        {
            let newly_assigned = catch_up_tag_assignments(
                c,
                &matched_tag,
                Some(threshold),
                &opts.source,
                &mut decision_ids,
                &mut call_stats,
            )
            .await?;
            let matched = c.store().tag_assignments_for_label(ns, &matched_tag.id).await?;
            return Ok(Some(ResolvedTag {
                tag_id: matched_tag.id,
                tag_label: matched_tag.label,
                tag_body: matched_tag.body,
                directional: matched_tag.directional,
                induced: false,
                query_flipped,
                newly_assigned,
                matched_relations: matched,
                decision_ids,
                call_stats,
            }));
        }
    }

    // ── Step 3: On-the-fly induction with persistence guard ──────────────────
    if !opts.auto_induce {
        return Ok(None);
    }

    let all_rels = c.store().relation_nodes_with_edges(ns, None).await?;
    if all_rels.is_empty() {
        return Ok(None);
    }
    let total_edges_in_ns: usize = all_rels.iter().map(|(_, _, cnt)| *cnt).sum();
    let latest_ts = all_rels.iter().map(|(_, ts, _)| ts.clone()).max();

    let candidate_rels =
        select_candidate_relations(c, clean_query, &resolved_desc, &all_rels).await;
    if candidate_rels.is_empty() {
        return Ok(None);
    }

    let matches = evaluate_relations_against_tag(
        c,
        judge.as_ref(),
        clean_query,
        &resolved_desc,
        directional,
        &candidate_rels,
        threshold,
        &mut decision_ids,
        &mut call_stats,
    )
    .await?;

    // Persistence guard: never persist dead 0-match tags. When the namespace has
    // active edges, require at least one matched relation that actually carries >= 1 edge.
    let edge_count_by_id: HashMap<&str, usize> = all_rels
        .iter()
        .filter_map(|(n, _, cnt)| n.id.as_deref().map(|id| (id, *cnt)))
        .collect();
    let min_matches = opts.min_matched_relations.max(1);
    let qualifying_count = if total_edges_in_ns > 0 {
        matches
            .iter()
            .filter(|(rel_id, _, _, _)| {
                edge_count_by_id.get(rel_id.as_str()).copied().unwrap_or(0) > 0
            })
            .count()
    } else {
        matches.len()
    };

    if qualifying_count < min_matches {
        return Ok(None);
    }

    // Persist the new `kind='label'` node (auto-embedded in `node_vec`), its metadata,
    // and every judged assignment above threshold.
    let tag_id = c
        .add_node(Node::new("label", clean_query.to_string(), resolved_desc.clone()))
        .await?;
    c.store()
        .upsert_label_meta(
            ns,
            &tag_id,
            directional,
            threshold,
            &opts.source,
            latest_ts.as_deref(),
        )
        .await?;
    for (rel_id, orientation, p, dec_id) in &matches {
        c.store()
            .upsert_node_label(
                ns,
                rel_id,
                &tag_id,
                orientation,
                *p,
                &opts.source,
                dec_id.as_deref(),
            )
            .await?;
    }

    let matched_relations = c.store().tag_assignments_for_label(ns, &tag_id).await?;
    Ok(Some(ResolvedTag {
        tag_id,
        tag_label: clean_query.to_string(),
        tag_body: resolved_desc,
        directional,
        induced: true,
        query_flipped: false,
        newly_assigned: matched_relations.len(),
        matched_relations,
        decision_ids,
        call_stats,
    }))
}

/// Incrementally evaluate any relation nodes created strictly after `tag.last_checked_at`
/// against `tag`, writing new `node_label` rows and advancing the tag's watermark.
pub async fn catch_up_tag_assignments(
    c: &Epistia,
    tag: &RelationTag,
    threshold_override: Option<f32>,
    source: &str,
    decision_ids: &mut Vec<String>,
    call_stats: &mut Vec<JudgeCallStats>,
) -> Result<usize> {
    let Some(judge) = c.judge_provider() else {
        return Ok(0);
    };
    let ns = c.namespace();
    let new_rels = c
        .store()
        .relation_nodes_with_edges(ns, tag.last_checked_at.as_deref())
        .await?;
    if new_rels.is_empty() {
        return Ok(0);
    }
    let latest_ts = new_rels.iter().map(|(_, ts, _)| ts.clone()).max();

    // Exclude any relation already assigned to this tag (idempotency guard).
    let already: HashSet<String> = c
        .store()
        .tag_assignments_for_label(ns, &tag.id)
        .await?
        .into_iter()
        .map(|m| m.rel_id)
        .collect();
    let pending: Vec<(Node, String, usize)> = new_rels
        .into_iter()
        .filter(|(n, _, _)| n.id.as_deref().is_some_and(|id| !already.contains(id)))
        .collect();

    let mut newly_assigned = 0usize;
    if !pending.is_empty() {
        let thresh = threshold_override.unwrap_or(tag.threshold).clamp(0.5, 0.99);
        let matches = evaluate_relations_against_tag(
            c,
            judge.as_ref(),
            &tag.label,
            &tag.body,
            tag.directional,
            &pending,
            thresh,
            decision_ids,
            call_stats,
        )
        .await?;
        for (rel_id, orientation, p, dec_id) in matches {
            c.store()
                .upsert_node_label(
                    ns,
                    &rel_id,
                    &tag.id,
                    &orientation,
                    p,
                    source,
                    dec_id.as_deref(),
                )
                .await?;
            newly_assigned += 1;
        }
    }

    if let Some(ts) = latest_ts {
        c.store().update_label_watermark(ns, &tag.id, &ts).await?;
    }
    Ok(newly_assigned)
}

/// Run incremental tag catch-up across all existing `kind='label'` tags in the namespace.
pub async fn assign_all_tags(c: &Epistia, threshold_override: Option<f32>) -> Result<usize> {
    let tags = c.store().list_relation_tags(c.namespace()).await?;
    let mut total = 0usize;
    let mut decs = Vec::new();
    let mut stats = Vec::new();
    for tag in &tags {
        total += catch_up_tag_assignments(
            c,
            tag,
            threshold_override,
            "nearline",
            &mut decs,
            &mut stats,
        )
        .await?;
    }
    Ok(total)
}

/// Bottom-up relation clustering & tag induction:
/// clusters untagged relation nodes via stored `node_vec` cosine similarity (union-find),
/// then passes each qualifying cluster through `resolve_or_induce_tag` so Step 2
/// automatically merges clusters into existing tags (or their inverses) when appropriate.
pub async fn cluster_and_induce_relations(
    c: &Epistia,
    opts: &ClusterInduceOpts,
) -> Result<ClusterInduceReport> {
    let ns = c.namespace();
    let mut report = ClusterInduceReport::default();

    // First bring any already-existing tags up to date on newly ingested relations.
    report.relations_assigned += assign_all_tags(c, opts.tag_threshold).await?;

    let untagged = c.store().relation_vectors(ns, true).await?;
    report.untagged_relations_scanned = untagged.len();
    if untagged.len() < 2 {
        return Ok(report);
    }

    // Anchor-based (star / medoid) clustering over untagged relations sorted by active edge
    // count DESC: each seed pulls only direct neighbors with `cosine >= cluster_threshold`
    // (capped at 12 neighbors), avoiding single-linkage transitive chaining across unrelated
    // relations that share generic `"Subject ... Object"` phrasing.
    let mut order: Vec<usize> = (0..untagged.len()).collect();
    order.sort_by(|&a, &b| {
        untagged[b]
            .3
            .cmp(&untagged[a].3)
            .then_with(|| untagged[a].1.cmp(&untagged[b].1))
    });

    let mut claimed = vec![false; untagged.len()];
    let mut clusters: Vec<(usize, Vec<usize>)> = Vec::new();
    for &seed in &order {
        if claimed[seed] || untagged[seed].3 == 0 {
            continue;
        }
        let mut neighbors: Vec<(f32, usize)> = Vec::new();
        for j in 0..untagged.len() {
            if j == seed || claimed[j] {
                continue;
            }
            let sim = cosine(&untagged[seed].4, &untagged[j].4);
            if sim >= opts.cluster_threshold {
                neighbors.push((sim, j));
            }
        }
        neighbors.sort_by(|a, b| b.0.total_cmp(&a.0));
        neighbors.truncate(12);

        let mut group = vec![seed];
        for (_, j) in neighbors {
            group.push(j);
        }
        if group.len() < 2 {
            continue;
        }
        if !opts.include_same_label_clusters {
            let distinct_labels: HashSet<String> =
                group.iter().map(|&idx| norm(&untagged[idx].1)).collect();
            if distinct_labels.len() < 2 {
                continue;
            }
        }
        for &idx in &group {
            claimed[idx] = true;
        }
        let total_edges: usize = group.iter().map(|&idx| untagged[idx].3).sum();
        clusters.push((total_edges, group));
    }

    clusters.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.len().cmp(&a.1.len())));
    report.clusters_found = clusters.len();

    let mut assigned_ids: HashSet<String> = HashSet::new();
    for (_, group) in clusters.into_iter().take(opts.max_clusters) {
        // Skip cluster if its members were already tagged by an earlier cluster in this run.
        if group.iter().all(|&idx| assigned_ids.contains(&untagged[idx].0)) {
            continue;
        }
        report.clusters_examined += 1;

        // Pick the highest-edge-count member as representative label & definition.
        let rep_idx = *group
            .iter()
            .max_by(|&&a, &&b| {
                untagged[a]
                    .3
                    .cmp(&untagged[b].3)
                    .then_with(|| untagged[b].1.len().cmp(&untagged[a].1.len()))
            })
            .unwrap();
        let rep_label = untagged[rep_idx].1.clone();
        let rep_body = untagged[rep_idx].2.clone();
        let mut cluster_labels: Vec<String> = group
            .iter()
            .map(|&idx| untagged[idx].1.clone())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        cluster_labels.sort();

        let resolve_opts = TagResolveOpts {
            description: if rep_body.trim().is_empty() {
                None
            } else {
                Some(rep_body)
            },
            directional: Some(true),
            threshold: opts.tag_threshold,
            auto_induce: true,
            min_matched_relations: 2,
            source: "cluster_induced".to_string(),
        };

        if let Some(resolved) = resolve_or_induce_tag(c, &rep_label, &resolve_opts).await? {
            if resolved.induced {
                report.tags_induced += 1;
            } else {
                report.tags_reused += 1;
            }
            report.relations_assigned += resolved.newly_assigned;
            for m in &resolved.matched_relations {
                assigned_ids.insert(m.rel_id.clone());
            }
            report.summaries.push(ClusterInduceSummary {
                tag_id: resolved.tag_id,
                tag_label: resolved.tag_label,
                induced: resolved.induced,
                query_flipped: resolved.query_flipped,
                cluster_labels,
                matched_relations: resolved.matched_relations.len(),
            });
        }
    }

    Ok(report)
}

// ── internals ────────────────────────────────────────────────────────────────

async fn resolve_description(
    c: &Epistia,
    ns: &str,
    clean_query: &str,
    explicit: Option<&str>,
) -> Result<String> {
    if let Some(d) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(d.to_string());
    }
    if let Some(existing_body) = c.store().find_relation_body_by_label(ns, clean_query).await? {
        let trimmed = existing_body.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    Ok(format!("Subject stands in relation '{clean_query}' to Object."))
}

async fn select_candidate_tags(
    c: &Epistia,
    rel_query: &str,
    desc: &str,
    existing: &[RelationTag],
) -> Vec<RelationTag> {
    // When there are <= 12 existing tags, test all of them in a single judge call
    // so inverses with different wording (e.g. `contains` vs `part_of`) are never missed.
    if existing.len() <= 12 {
        return existing.to_vec();
    }
    let mut picked: Vec<RelationTag> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let by_id: HashMap<&str, &RelationTag> =
        existing.iter().map(|t| (t.id.as_str(), t)).collect();

    if c.embedder().is_some() {
        let query_str = embed_text(rel_query, desc);
        if let Ok(hits) = c
            .recall(&query_str, RecallOpts::semantic_only(8).kind("label"))
            .await
        {
            for h in hits {
                if let Some(t) = by_id.get(h.id.as_str()) {
                    if seen.insert(t.id.clone()) {
                        picked.push((*t).clone());
                    }
                }
            }
        }
    }
    // Pad up to 10 with the highest-usage existing tags.
    let mut by_count: Vec<&RelationTag> = existing.iter().collect();
    by_count.sort_by_key(|a| std::cmp::Reverse(a.assigned_count));
    for t in by_count {
        if picked.len() >= 10 {
            break;
        }
        if seen.insert(t.id.clone()) {
            picked.push(t.clone());
        }
    }
    picked
}

#[allow(clippy::too_many_arguments)]
async fn match_against_existing_tags(
    c: &Epistia,
    judge: &dyn crate::judge::Judge,
    rel_query: &str,
    desc: &str,
    candidates: &[RelationTag],
    threshold: f32,
    decision_ids: &mut Vec<String>,
    call_stats: &mut Vec<JudgeCallStats>,
) -> Result<Option<(RelationTag, bool)>> {
    if candidates.is_empty() {
        return Ok(None);
    }

    let state = json!({
        "requested_relation": {
            "label": rel_query,
            "description": desc,
        },
        "existing_tags": candidates.iter().map(|t| json!({
            "id": t.id,
            "label": t.label,
            "body": t.body,
            "directional": t.directional,
        })).collect::<Vec<_>>(),
    });

    let mut qs = Questions::new();
    for t in candidates {
        if t.directional {
            qs = qs.choice_dyn(
                t.id.clone(),
                format!(
                    "Read requested relation '{rel_query}' ({desc}) subject→object. Does it express the same meaning as existing tag '{}' ({}) in the same direction (forward), the exact inverse object→subject direction (flipped), or neither (none)?",
                    t.label, t.body
                ),
                vec![
                    ("forward".to_string(), Some("same subject→object meaning and direction".to_string())),
                    ("flipped".to_string(), Some("exact inverse object→subject direction".to_string())),
                    ("none".to_string(), None),
                ],
            );
        } else {
            qs = qs.noul(
                t.id.clone(),
                format!(
                    "Does requested relation '{rel_query}' ({desc}) belong to the same relation category as existing tag '{}' ({})?",
                    t.label, t.body
                ),
            );
        }
    }

    let opts = ReasonOpts::default();
    let jud = ask_logged(c.store(), judge, c.namespace(), &state, &qs, &opts).await?;
    call_stats.push(call_stats_for(&state, "tag_match", &jud));
    if let Some(id) = &jud.decision_id {
        decision_ids.push(id.clone());
    }

    let by_id: HashMap<&str, &RelationTag> =
        candidates.iter().map(|t| (t.id.as_str(), t)).collect();
    let mut best: Option<(&RelationTag, bool, f32)> = None;
    for (tid, ans) in &jud.answers {
        let Some(&tag) = by_id.get(tid.as_str()) else {
            continue;
        };
        let eff_thresh = threshold.min(tag.threshold).max(DEFAULT_TAG_THRESHOLD * 0.85);
        let matched = match &ans.value {
            AnswerValue::Choice(choice) if choice == "forward" && ans.probability >= eff_thresh => {
                Some((false, ans.probability))
            }
            AnswerValue::Choice(choice) if choice == "flipped" && ans.probability >= eff_thresh => {
                Some((true, ans.probability))
            }
            AnswerValue::Bool(true) if ans.probability >= eff_thresh => {
                Some((false, ans.probability))
            }
            _ => None,
        };
        if let Some((flipped, p)) = matched {
            let better = match best {
                None => true,
                Some((_, best_flipped, best_p)) => {
                    p > best_p + 1e-4 || ((p - best_p).abs() <= 1e-4 && !flipped && best_flipped)
                }
            };
            if better {
                best = Some((tag, flipped, p));
            }
        }
    }

    Ok(best.map(|(tag, flipped, _)| (tag.clone(), flipped)))
}

async fn select_candidate_relations(
    c: &Epistia,
    rel_query: &str,
    desc: &str,
    all_rels: &[(Node, String, usize)],
) -> Vec<(Node, String, usize)> {
    // When the relation vocabulary is compact (<= 150 nodes), evaluate every relation
    // so inverses with distinct surface tokens are never missed.
    if all_rels.len() <= 150 {
        return all_rels.to_vec();
    }
    let Some(embedder) = c.embedder() else {
        return all_rels.iter().take(150).cloned().collect();
    };
    let text = embed_text(rel_query, desc);
    let Ok(vecs) = embedder.embed(&[text]).await else {
        return all_rels.iter().take(150).cloned().collect();
    };
    let Some(qvec) = vecs.first() else {
        return all_rels.iter().take(150).cloned().collect();
    };

    let rel_vecs = c.store().relation_vectors(c.namespace(), false).await.unwrap_or_default();
    let vec_by_id: HashMap<String, Vec<f32>> = rel_vecs
        .into_iter()
        .map(|(id, _, _, _, v)| (id, v))
        .collect();

    let norm_q = norm(rel_query);
    let mut scored: Vec<(f32, &(Node, String, usize))> = all_rels
        .iter()
        .map(|item| {
            let exact = norm(&item.0.label) == norm_q;
            let sim = item
                .0
                .id
                .as_deref()
                .and_then(|id| vec_by_id.get(id))
                .map(|v| cosine(qvec, v))
                .unwrap_or(0.0);
            let score = if exact { 2.0 } else { sim };
            (score, item)
        })
        .filter(|(s, _)| *s >= 0.35)
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.truncate(160);
    // Keep every node sharing a normalized label with the top-40 selected relations so
    // legacy un-deduped DBs don't drop 2 out of 41 `evaluated_on` variants at the cutoff.
    let mut picked_ids: HashSet<String> = HashSet::new();
    let mut core_labels: HashSet<String> = HashSet::new();
    let mut out: Vec<(Node, String, usize)> = Vec::new();
    for (idx, (_, item)) in scored.into_iter().enumerate() {
        if let Some(id) = &item.0.id {
            if picked_ids.insert(id.clone()) {
                if idx < 40 {
                    core_labels.insert(norm(&item.0.label));
                }
                out.push(item.clone());
            }
        }
    }
    for item in all_rels {
        if let Some(id) = &item.0.id {
            if core_labels.contains(&norm(&item.0.label)) && picked_ids.insert(id.clone()) {
                out.push(item.clone());
            }
        }
    }
    out
}

/// Evaluate `rels` against `(tag_label, tag_body, directional)` in C1-batched judge calls,
/// deduplicating identical `(norm_label, norm_body)` texts so duplicate legacy relation nodes
/// only consume a single judge question.
#[allow(clippy::too_many_arguments)]
async fn evaluate_relations_against_tag(
    c: &Epistia,
    judge: &dyn crate::judge::Judge,
    tag_label: &str,
    tag_body: &str,
    directional: bool,
    rels: &[(Node, String, usize)],
    threshold: f32,
    decision_ids: &mut Vec<String>,
    call_stats: &mut Vec<JudgeCallStats>,
) -> Result<Vec<(String, String, f32, Option<String>)>> {
    if rels.is_empty() {
        return Ok(Vec::new());
    }

    // Group identical (norm_label, norm_body) so legacy un-deduped graphs judge each distinct
    // relation text only once and apply the verdict to every identical copy.
    struct RelGroup {
        key_id: String,
        label: String,
        body: String,
        member_ids: Vec<String>,
    }
    let mut key_to_idx: HashMap<(String, String), usize> = HashMap::new();
    let mut groups: Vec<RelGroup> = Vec::new();
    for (node, _, _) in rels {
        let Some(id) = node.id.clone() else { continue };
        let k = (norm(&node.label), norm(&node.body));
        if let Some(&idx) = key_to_idx.get(&k) {
            groups[idx].member_ids.push(id);
        } else {
            let idx = groups.len();
            key_to_idx.insert(k, idx);
            groups.push(RelGroup {
                key_id: id.clone(),
                label: node.label.clone(),
                body: node.body.clone(),
                member_ids: vec![id],
            });
        }
    }

    let caps = judge.caps().await?;
    let max_q = (caps.max_questions as usize).max(1);
    let budget_bytes = budget::state_budget(&caps);

    let state = json!({
        "tag": {
            "label": tag_label,
            "body": tag_body,
            "directional": directional,
        }
    });
    let state_bytes = state.to_string().len();

    let make_question = |qs: Questions, g: &RelGroup| -> Questions {
        if directional {
            qs.choice_dyn(
                g.key_id.clone(),
                format!(
                    "Read relation '{}' ({}) subject→object. Does it mean the SUBJECT stands in '{}' ({}) to the OBJECT (forward), the OBJECT to the SUBJECT (flipped), or neither (none)?",
                    g.label, g.body, tag_label, tag_body
                ),
                vec![
                    ("forward".to_string(), Some("subject→object matches the tag direction".to_string())),
                    ("flipped".to_string(), Some("object→subject matches the tag direction".to_string())),
                    ("none".to_string(), None),
                ],
            )
        } else {
            qs.noul(
                g.key_id.clone(),
                format!(
                    "Does tag '{}' ({}) apply to relation '{}' ({})?",
                    tag_label, tag_body, g.label, g.body
                ),
            )
        }
    };

    let mut batches: Vec<Questions> = Vec::new();
    let mut current = Questions::new();
    for g in &groups {
        let candidate = make_question(current.clone(), g);
        let exceeds =
            candidate.len() > max_q || state_bytes + candidate.serialized_len() > budget_bytes;
        if exceeds && !current.is_empty() {
            batches.push(current);
            current = make_question(Questions::new(), g);
        } else {
            current = candidate;
        }
    }
    if !current.is_empty() {
        batches.push(current);
    }

    let group_by_key: HashMap<&str, &RelGroup> =
        groups.iter().map(|g| (g.key_id.as_str(), g)).collect();
    let opts = ReasonOpts::default();
    let mut out: Vec<(String, String, f32, Option<String>)> = Vec::new();

    for qs in batches {
        let jud = ask_logged(c.store(), judge, c.namespace(), &state, &qs, &opts).await?;
        call_stats.push(call_stats_for(&state, "tag_assign", &jud));
        if let Some(id) = &jud.decision_id {
            decision_ids.push(id.clone());
        }
        for (key_id, ans) in &jud.answers {
            if ans.probability < threshold {
                continue;
            }
            let orientation = if directional {
                match &ans.value {
                    AnswerValue::Choice(s) if s == "forward" || s == "flipped" => Some(s.clone()),
                    _ => None,
                }
            } else {
                match &ans.value {
                    AnswerValue::Bool(true) => Some("categorical".to_string()),
                    _ => None,
                }
            };
            if let (Some(orient), Some(g)) = (orientation, group_by_key.get(key_id.as_str())) {
                for rel_id in &g.member_ids {
                    out.push((
                        rel_id.clone(),
                        orient.clone(),
                        ans.probability,
                        jud.decision_id.clone(),
                    ));
                }
            }
        }
    }

    Ok(out)
}
