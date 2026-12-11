//! Pure-Rust deterministic Hierarchical Louvain modularity community detection (0 LLM).
//!
//! Operates strictly through [`GraphStore`] over active content edges in the
//! selected source layers (default `["base"]`, automatically excluding `summary`
//! and relation meta-nodes):
//! - Weights edges by calibrated confidence (`judge_p` / status) and multi-source
//!   corroboration (`1 + log2(source_count)`).
//! - Automatically splits oversized Level-0 communities (`> max_community_size`)
//!   recursively at higher modularity resolution so mega-clusters break into crisp
//!   thematic sub-communities.
//! - Optionally builds a 2nd-level macro hierarchy (`MacroCommunity`, Level 1) over
//!   the Level-0 super-graph so global sensemaking scales cleanly to large corpora.
//! - Emits deterministic SHA-256 fingerprints per community for incremental refresh.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::corroboration::edge_confidence_weight;
use crate::error::Result;
use crate::model::{CommunityEdge, Node, DEFAULT_LAYER};
use crate::store::GraphStore;

/// Configuration for Hierarchical Louvain community detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommunityOpts {
    /// Source layers to cluster (default: `["base"]`). `None` or empty uses all
    /// non-summary content nodes across layers.
    pub layers: Option<Vec<String>>,
    /// Include tentative judged edges (`judge_p >= 0.45`) with damped confidence weight.
    pub include_tentative: bool,
    /// Minimum member nodes required for a community to be emitted (default: `3`).
    pub min_community_size: usize,
    /// Soft maximum size for a Level-0 community before recursive subdivision (default: `35`; `0` disables).
    pub max_community_size: usize,
    /// Modularity resolution parameter `gamma` (default: `1.0`; higher -> finer clusters).
    pub resolution: f64,
    /// Build a 2nd-level macro hierarchy (`MacroCommunity`) over Level-0 clusters when ≥ 4 exist (default: `true`).
    pub build_hierarchy: bool,
    /// Maximum representative triples included per community for summarization (default: `30`).
    pub max_sample_triples: usize,
    /// Maximum member `(label, body_snippet)` pairs included per community (default: `24`).
    pub max_member_snippets: usize,
    /// Maximum top hub labels listed per community (default: `6`).
    pub max_top_hubs: usize,
}

impl Default for CommunityOpts {
    fn default() -> Self {
        Self {
            layers: Some(vec![DEFAULT_LAYER.to_string()]),
            include_tentative: false,
            min_community_size: 3,
            max_community_size: 35,
            resolution: 1.0,
            build_hierarchy: true,
            max_sample_triples: 30,
            max_member_snippets: 24,
            max_top_hubs: 6,
        }
    }
}

/// One representative verified (or tentative) fact inside a community, carrying epistemic provenance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommunityFact {
    pub src: String,
    pub rel: String,
    pub dst: String,
    pub status: String,
    pub judge_p: Option<f32>,
    pub source_count: usize,
}

/// One detected Level-0 thematic community with its member nodes, hubs, fingerprint, and facts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedCommunity {
    pub id: usize,
    /// Deterministic 16-hex SHA-256 fingerprint of members + internal edges (for incremental refresh).
    pub fingerprint: String,
    pub member_ids: Vec<String>,
    pub member_labels: Vec<String>,
    pub top_hubs: Vec<String>,
    pub internal_edges: usize,
    pub external_edges: usize,
    pub corroborated_edges: usize,
    pub avg_edge_p: Option<f32>,
    pub density: f32,
    pub sample_triples: Vec<(String, String, String)>,
    pub sample_facts: Vec<CommunityFact>,
    pub member_snippets: Vec<(String, String)>,
}

/// One Level-1 macro theme grouping one or more Level-0 communities.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroCommunity {
    pub id: usize,
    /// Deterministic 16-hex SHA-256 fingerprint derived from sorted child community fingerprints.
    pub fingerprint: String,
    /// Level-0 `DetectedCommunity.id`s belonging to this macro theme.
    pub child_community_ids: Vec<usize>,
    pub total_members: usize,
    pub total_internal_edges: usize,
    pub top_hubs: Vec<String>,
}

/// Output of Hierarchical Louvain community detection over a namespace.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CommunityDetectionResult {
    pub communities: Vec<DetectedCommunity>,
    pub macro_communities: Vec<MacroCommunity>,
    pub modularity: f64,
    pub nodes_analyzed: usize,
    pub edges_analyzed: usize,
}

/// Parsed structured metadata stored in a `kind = 'summary'` node's slug & footer.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SummaryNodeMeta {
    pub level: u8,
    pub community_id: usize,
    pub member_count: usize,
    pub internal_edges: usize,
    pub faithfulness_p: Option<f32>,
    pub decision_id: Option<String>,
    pub hubs: Vec<String>,
    /// Clean prose summary with the machine-readable `[EpistiaSummary ...]` footer stripped.
    pub clean_summary: String,
}

/// Deterministic unique node slug for a materialized community summary node.
pub fn summary_slug(level: u8, fingerprint: &str) -> String {
    let fp: String = fingerprint
        .chars()
        .filter(|c| c.is_ascii_hexdigit())
        .take(16)
        .collect::<String>()
        .to_ascii_lowercase();
    format!("sum-l{level}-{fp}")
}

/// Format a summary node's `body` with clean prose + machine-readable metadata footer.
#[allow(clippy::too_many_arguments)]
pub fn format_summary_body(
    prose: &str,
    level: u8,
    community_id: usize,
    member_count: usize,
    internal_edges: usize,
    faithfulness_p: Option<f32>,
    decision_id: Option<&str>,
    top_hubs: &[String],
) -> String {
    let mut parts = vec![
        format!("level={level}"),
        format!("id={community_id}"),
        format!("members={member_count}"),
        format!("edges={internal_edges}"),
    ];
    if let Some(fp) = faithfulness_p {
        parts.push(format!("faithfulness={fp:.3}"));
    }
    if let Some(did) = decision_id.filter(|s| !s.trim().is_empty()) {
        parts.push(format!("decision={did}"));
    }
    if !top_hubs.is_empty() {
        parts.push(format!("hubs={}", top_hubs.join(", ")));
    }
    format!("{}\n\n[EpistiaSummary {}]", prose.trim(), parts.join(" | "))
}

/// Parse structured metadata from a `kind = 'summary'` node (supports both the new
/// `[EpistiaSummary ...]` format and the legacy `[Community #...]` footer cleanly).
pub fn parse_summary_meta(body: &str, slug: Option<&str>, confidence: f64) -> SummaryNodeMeta {
    let mut meta = SummaryNodeMeta {
        level: slug
            .and_then(|s| s.strip_prefix("sum-l"))
            .and_then(|rest| rest.chars().next())
            .and_then(|c| c.to_digit(10))
            .map(|d| d as u8)
            .unwrap_or(0),
        faithfulness_p: (confidence > 0.0 && confidence <= 1.0).then_some(confidence as f32),
        clean_summary: body.trim().to_string(),
        ..Default::default()
    };

    if let Some(idx) = body.rfind("[EpistiaSummary ") {
        meta.clean_summary = body[..idx].trim().to_string();
        let tail = body[idx + "[EpistiaSummary ".len()..].trim();
        let inner = tail.strip_suffix(']').unwrap_or(tail);
        for seg in inner.split('|') {
            let seg = seg.trim();
            if let Some((k, v)) = seg.split_once('=') {
                let val = v.trim();
                match k.trim() {
                    "level" => {
                        if let Ok(n) = val.parse::<u8>() {
                            meta.level = n;
                        }
                    }
                    "id" => {
                        if let Ok(n) = val.parse::<usize>() {
                            meta.community_id = n;
                        }
                    }
                    "members" => {
                        if let Ok(n) = val.parse::<usize>() {
                            meta.member_count = n;
                        }
                    }
                    "edges" => {
                        if let Ok(n) = val.parse::<usize>() {
                            meta.internal_edges = n;
                        }
                    }
                    "faithfulness" => {
                        if let Ok(f) = val.parse::<f32>() {
                            meta.faithfulness_p = Some(f.clamp(0.0, 1.0));
                        }
                    }
                    "decision" => {
                        if !val.is_empty() {
                            meta.decision_id = Some(val.to_string());
                        }
                    }
                    "hubs" => {
                        meta.hubs = val
                            .split(',')
                            .map(|h| h.trim().to_string())
                            .filter(|h| !h.is_empty())
                            .collect();
                    }
                    _ => {}
                }
            }
        }
        return meta;
    }

    // Backward compatibility for v1 `[Community #1 · 90 members · 147 internal edges · Hubs: ...]`
    if let Some(idx) = body.rfind("[Community #") {
        meta.clean_summary = body[..idx].trim().to_string();
        let tail = body[idx + "[Community #".len()..].trim();
        let inner = tail.strip_suffix(']').unwrap_or(tail);
        for seg in inner.split('·') {
            let seg = seg.trim();
            if let Ok(id) = seg.parse::<usize>() {
                meta.community_id = id;
            } else if let Some(num) = seg.strip_suffix("members") {
                if let Ok(n) = num.trim().parse::<usize>() {
                    meta.member_count = n;
                }
            } else if let Some(num) = seg.strip_suffix("internal edges") {
                if let Ok(n) = num.trim().parse::<usize>() {
                    meta.internal_edges = n;
                }
            } else if let Some(hubs) = seg.strip_prefix("Hubs:") {
                meta.hubs = hubs
                    .split(',')
                    .map(|h| h.trim().to_string())
                    .filter(|h| !h.is_empty())
                    .collect();
            }
        }
    }

    meta
}

fn community_edge_weight(e: &CommunityEdge) -> f64 {
    let base = edge_confidence_weight(
        &e.status,
        e.judge_p.map(|p| p as f64),
        e.weight.max(0.05) as f64,
    )
    .max(0.05);
    let corrob_boost = 1.0 + (e.source_count.max(1) as f64).log2();
    base * corrob_boost
}

/// Detect communities (and optional Level-1 macro hierarchy) in `namespace` via
/// deterministic Louvain modularity optimization.
pub async fn detect_communities(
    store: &dyn GraphStore,
    namespace: &str,
    opts: &CommunityOpts,
) -> Result<CommunityDetectionResult> {
    let edges = store
        .community_graph_edges(namespace, opts.layers.as_deref(), opts.include_tentative)
        .await?;
    if edges.is_empty() {
        return Ok(CommunityDetectionResult::default());
    }

    // Collect deterministic sorted node IDs participating in active edges.
    let mut node_id_set: HashSet<String> = HashSet::new();
    for e in &edges {
        node_id_set.insert(e.src.clone());
        node_id_set.insert(e.dst.clone());
    }
    let mut node_ids: Vec<String> = node_id_set.into_iter().collect();
    node_ids.sort();

    let id_to_idx: HashMap<&str, usize> = node_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();

    // Build undirected weighted adjacency (confidence + multi-source corroboration weighted).
    let n = node_ids.len();
    let mut pair_weights: HashMap<(usize, usize), f64> = HashMap::new();
    for e in &edges {
        let Some(&u) = id_to_idx.get(e.src.as_str()) else {
            continue;
        };
        let Some(&v) = id_to_idx.get(e.dst.as_str()) else {
            continue;
        };
        if u == v {
            continue;
        }
        let w = community_edge_weight(e);
        let key = if u < v { (u, v) } else { (v, u) };
        *pair_weights.entry(key).or_insert(0.0) += w;
    }

    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut self_loops: Vec<f64> = vec![0.0; n];
    for ((u, v), w) in &pair_weights {
        adj[*u].push((*v, *w));
        adj[*v].push((*u, *w));
    }
    for nbrs in &mut adj {
        nbrs.sort_by_key(|(v, _)| *v);
    }

    let gamma = opts.resolution.clamp(0.1, 10.0);
    let (membership, modularity) = louvain_cluster(&adj, &mut self_loops, gamma);

    // Group node indices by initial Louvain community id.
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (idx, &cid) in membership.iter().enumerate() {
        groups.entry(cid).or_default().push(idx);
    }

    let min_size = opts.min_community_size.max(2);
    let max_size = opts.max_community_size;

    // Recursively subdivide oversized mega-clusters (e.g. > 35 nodes) at higher resolution
    // so Level-0 communities stay crisp and focused while Level-1 preserves their unity.
    let mut qualifying_groups: Vec<Vec<usize>> = Vec::new();
    for members in groups.into_values() {
        if members.len() < min_size {
            continue;
        }
        if max_size > 0 && members.len() > max_size {
            let sub = split_oversized_group(&members, &adj, min_size, max_size, gamma * 1.45, 0);
            qualifying_groups.extend(sub);
        } else {
            qualifying_groups.push(members);
        }
    }

    if qualifying_groups.is_empty() {
        return Ok(CommunityDetectionResult {
            communities: Vec::new(),
            macro_communities: Vec::new(),
            modularity,
            nodes_analyzed: n,
            edges_analyzed: edges.len(),
        });
    }

    // Load full Node records once for all qualifying community members.
    let needed_ids: Vec<String> = qualifying_groups
        .iter()
        .flat_map(|g| g.iter().map(|&i| node_ids[i].clone()))
        .collect();
    let loaded_nodes: HashMap<String, Node> = store
        .nodes_by_ids(namespace, &needed_ids)
        .await?
        .into_iter()
        .filter_map(|node| node.id.clone().map(|id| (id, node)))
        .collect();

    let mut communities: Vec<DetectedCommunity> = Vec::with_capacity(qualifying_groups.len());
    for members in qualifying_groups {
        let member_set: HashSet<usize> = members.iter().copied().collect();

        let mut int_deg: HashMap<usize, (usize, f64)> = HashMap::new();
        let mut internal_edges_list: Vec<&CommunityEdge> = Vec::new();
        let mut external_edges = 0usize;
        let mut corroborated_edges = 0usize;
        let mut p_sum = 0.0f64;
        let mut p_cnt = 0usize;

        for e in &edges {
            let Some(&u) = id_to_idx.get(e.src.as_str()) else {
                continue;
            };
            let Some(&v) = id_to_idx.get(e.dst.as_str()) else {
                continue;
            };
            let u_in = member_set.contains(&u);
            let v_in = member_set.contains(&v);
            if u_in && v_in {
                internal_edges_list.push(e);
                if e.source_count >= 2 {
                    corroborated_edges += 1;
                }
                if let Some(p) = e.judge_p {
                    p_sum += p as f64;
                    p_cnt += 1;
                }
                let w = community_edge_weight(e);
                let eu = int_deg.entry(u).or_insert((0, 0.0));
                eu.0 += 1;
                eu.1 += w;
                let ev = int_deg.entry(v).or_insert((0, 0.0));
                ev.0 += 1;
                ev.1 += w;
            } else if u_in || v_in {
                external_edges += 1;
            }
        }

        // Order members by internal weighted degree desc, then label asc for determinism.
        let mut ranked_members = members.clone();
        ranked_members.sort_by(|&a, &b| {
            let da = int_deg.get(&a).copied().unwrap_or((0, 0.0));
            let db = int_deg.get(&b).copied().unwrap_or((0, 0.0));
            db.1.total_cmp(&da.1)
                .then_with(|| db.0.cmp(&da.0))
                .then_with(|| {
                    let la = loaded_nodes
                        .get(&node_ids[a])
                        .map(|n| n.label.as_str())
                        .unwrap_or("");
                    let lb = loaded_nodes
                        .get(&node_ids[b])
                        .map(|n| n.label.as_str())
                        .unwrap_or("");
                    la.cmp(lb)
                })
        });

        let member_ids: Vec<String> = ranked_members.iter().map(|&i| node_ids[i].clone()).collect();
        let member_labels: Vec<String> = member_ids
            .iter()
            .map(|id| {
                loaded_nodes
                    .get(id)
                    .map(|n| n.label.clone())
                    .unwrap_or_else(|| id.clone())
            })
            .collect();
        let top_hubs: Vec<String> = member_labels
            .iter()
            .take(opts.max_top_hubs.max(1))
            .cloned()
            .collect();

        let member_snippets: Vec<(String, String)> = member_ids
            .iter()
            .take(opts.max_member_snippets.max(1))
            .filter_map(|id| {
                loaded_nodes.get(id).map(|n| {
                    let body = truncate_chars(n.body.trim(), 180);
                    (n.label.clone(), body)
                })
            })
            .collect();

        // Rank representative facts by corroboration + judge_p + edge weight.
        let mut ranked_edges = internal_edges_list;
        ranked_edges.sort_by(|a, b| {
            let sa = community_edge_weight(a);
            let sb = community_edge_weight(b);
            sb.total_cmp(&sa)
                .then_with(|| b.judge_p.unwrap_or(0.5).total_cmp(&a.judge_p.unwrap_or(0.5)))
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut seen_triples: HashSet<(String, String, String)> = HashSet::new();
        let mut sample_triples: Vec<(String, String, String)> = Vec::new();
        let mut sample_facts: Vec<CommunityFact> = Vec::new();
        for e in &ranked_edges {
            if sample_triples.len() >= opts.max_sample_triples.max(1) {
                break;
            }
            let sl = loaded_nodes
                .get(&e.src)
                .map(|n| n.label.clone())
                .unwrap_or_else(|| e.src.clone());
            let dl = loaded_nodes
                .get(&e.dst)
                .map(|n| n.label.clone())
                .unwrap_or_else(|| e.dst.clone());
            let triple = (sl.clone(), e.rel_label.clone(), dl.clone());
            if seen_triples.insert(triple.clone()) {
                sample_triples.push(triple);
                sample_facts.push(CommunityFact {
                    src: sl,
                    rel: e.rel_label.clone(),
                    dst: dl,
                    status: e.status.clone(),
                    judge_p: e.judge_p,
                    source_count: e.source_count,
                });
            }
        }

        let fingerprint = compute_community_fingerprint(&member_ids, &ranked_edges);
        let k = member_ids.len();
        let max_possible = (k * k.saturating_sub(1)) as f32;
        let density = if max_possible > 0.0 {
            ((ranked_edges.len() as f32) / max_possible).min(1.0)
        } else {
            0.0
        };
        let avg_edge_p = if p_cnt > 0 {
            Some((p_sum / p_cnt as f64) as f32)
        } else {
            None
        };

        communities.push(DetectedCommunity {
            id: 0,
            fingerprint,
            member_ids,
            member_labels,
            top_hubs,
            internal_edges: ranked_edges.len(),
            external_edges,
            corroborated_edges,
            avg_edge_p,
            density,
            sample_triples,
            sample_facts,
            member_snippets,
        });
    }

    // Sort Level-0 communities by member count desc, internal edges desc, fingerprint asc.
    communities.sort_by(|a, b| {
        b.member_ids
            .len()
            .cmp(&a.member_ids.len())
            .then_with(|| b.internal_edges.cmp(&a.internal_edges))
            .then_with(|| a.fingerprint.cmp(&b.fingerprint))
    });
    for (idx, comm) in communities.iter_mut().enumerate() {
        comm.id = idx + 1;
    }

    // Build Level-1 macro hierarchy over the Level-0 super-graph when >= 4 Level-0 clusters exist.
    let macro_communities = if opts.build_hierarchy && communities.len() >= 4 {
        build_macro_hierarchy(&communities, &edges, opts.max_top_hubs)
    } else {
        Vec::new()
    };

    Ok(CommunityDetectionResult {
        communities,
        macro_communities,
        modularity,
        nodes_analyzed: n,
        edges_analyzed: edges.len(),
    })
}

/// Recursively subdivide an oversized community using induced subgraph Louvain at higher gamma.
fn split_oversized_group(
    members: &[usize],
    full_adj: &[Vec<(usize, f64)>],
    min_size: usize,
    max_size: usize,
    gamma: f64,
    depth: usize,
) -> Vec<Vec<usize>> {
    if depth >= 2 || members.len() <= max_size {
        return vec![members.to_vec()];
    }
    let mut local_idx: HashMap<usize, usize> = HashMap::with_capacity(members.len());
    for (li, &gi) in members.iter().enumerate() {
        local_idx.insert(gi, li);
    }
    let m = members.len();
    let mut sub_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    for (li, &gi) in members.iter().enumerate() {
        for &(gnbr, w) in &full_adj[gi] {
            if let Some(&lnbr) = local_idx.get(&gnbr) {
                if lnbr != li {
                    sub_adj[li].push((lnbr, w));
                }
            }
        }
        sub_adj[li].sort_by_key(|(v, _)| *v);
    }
    let mut sub_loops = vec![0.0; m];
    let (sub_comm, _) = louvain_cluster(&sub_adj, &mut sub_loops, gamma.min(5.0));

    let mut sub_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (li, &cid) in sub_comm.iter().enumerate() {
        sub_groups.entry(cid).or_default().push(members[li]);
    }
    let qualifying: Vec<Vec<usize>> = sub_groups
        .into_values()
        .filter(|g| g.len() >= min_size)
        .collect();

    // Only accept the split if it genuinely partitioned the mega-cluster into >= 2 useful clusters.
    if qualifying.len() < 2 {
        return vec![members.to_vec()];
    }

    let mut out = Vec::new();
    for g in qualifying {
        if g.len() > max_size && depth + 1 < 2 {
            out.extend(split_oversized_group(
                &g,
                full_adj,
                min_size,
                max_size,
                gamma * 1.4,
                depth + 1,
            ));
        } else {
            out.push(g);
        }
    }
    out
}

/// Build Level-1 macro communities by clustering the Level-0 super-graph (inter-community edges).
fn build_macro_hierarchy(
    level0: &[DetectedCommunity],
    edges: &[CommunityEdge],
    max_top_hubs: usize,
) -> Vec<MacroCommunity> {
    let k = level0.len();
    if k < 4 {
        return Vec::new();
    }

    let mut node_to_c0: HashMap<&str, usize> = HashMap::new();
    for (ci, c) in level0.iter().enumerate() {
        for mid in &c.member_ids {
            node_to_c0.insert(mid.as_str(), ci);
        }
    }

    let mut pair_weights: HashMap<(usize, usize), f64> = HashMap::new();
    let mut self_loops: Vec<f64> = vec![0.0; k];
    for e in edges {
        let (Some(&ca), Some(&cb)) = (
            node_to_c0.get(e.src.as_str()),
            node_to_c0.get(e.dst.as_str()),
        ) else {
            continue;
        };
        let w = community_edge_weight(e);
        if ca == cb {
            // Moderate self-loop so strongly linked Level-0 clusters can still coalesce at gamma=0.5.
            self_loops[ca] += w * 0.25;
        } else {
            let key = if ca < cb { (ca, cb) } else { (cb, ca) };
            *pair_weights.entry(key).or_insert(0.0) += w;
        }
    }

    let mut super_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); k];
    for ((a, b), w) in pair_weights {
        super_adj[a].push((b, w));
        super_adj[b].push((a, w));
    }
    for nbrs in &mut super_adj {
        nbrs.sort_by_key(|(v, _)| *v);
    }

    let (macro_assign, _) = louvain_cluster(&super_adj, &mut self_loops, 0.55);

    let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (c0_idx, &mid) in macro_assign.iter().enumerate() {
        buckets.entry(mid).or_default().push(c0_idx);
    }

    // Keep multi-child macro clusters AND significant standalone islands (>= 10 members);
    // group remaining tiny isolated Level-0 clusters if needed, or emit up to 10 macro themes.
    let mut macros: Vec<MacroCommunity> = Vec::new();
    for c0_indices in buckets.into_values() {
        let total_members: usize = c0_indices.iter().map(|&i| level0[i].member_ids.len()).sum();
        if c0_indices.len() < 2 && total_members < 10 {
            continue;
        }
        let mut child_ids: Vec<usize> = c0_indices.iter().map(|&i| level0[i].id).collect();
        child_ids.sort();
        let total_internal_edges: usize = c0_indices
            .iter()
            .map(|&i| level0[i].internal_edges)
            .sum();

        // Collect unique top hubs across child communities (ordered by child size desc).
        let mut sorted_children = c0_indices.clone();
        sorted_children.sort_by(|&a, &b| level0[b].member_ids.len().cmp(&level0[a].member_ids.len()));
        let mut top_hubs: Vec<String> = Vec::new();
        let mut seen_hubs: HashSet<String> = HashSet::new();
        for &ci in &sorted_children {
            for h in &level0[ci].top_hubs {
                if top_hubs.len() >= max_top_hubs.max(6) {
                    break;
                }
                if seen_hubs.insert(h.to_ascii_lowercase()) {
                    top_hubs.push(h.clone());
                }
            }
        }

        let mut child_fps: Vec<&str> = c0_indices
            .iter()
            .map(|&i| level0[i].fingerprint.as_str())
            .collect();
        child_fps.sort();
        let mut h = Sha256::new();
        h.update(b"epistia-macro-v1:");
        for fp in child_fps {
            h.update(fp.as_bytes());
            h.update(b";");
        }
        let fingerprint = hex_prefix(&h.finalize(), 16);

        macros.push(MacroCommunity {
            id: 0,
            fingerprint,
            child_community_ids: child_ids,
            total_members,
            total_internal_edges,
            top_hubs,
        });
    }

    macros.sort_by(|a, b| {
        b.total_members
            .cmp(&a.total_members)
            .then_with(|| b.total_internal_edges.cmp(&a.total_internal_edges))
            .then_with(|| a.fingerprint.cmp(&b.fingerprint))
    });
    for (idx, m) in macros.iter_mut().enumerate() {
        m.id = idx + 1;
    }
    macros
}

fn compute_community_fingerprint(member_ids: &[String], internal_edges: &[&CommunityEdge]) -> String {
    let mut mids: Vec<&str> = member_ids.iter().map(String::as_str).collect();
    mids.sort();
    let mut esigs: Vec<String> = internal_edges
        .iter()
        .map(|e| {
            let p_bucket = e.judge_p.map(|p| (p * 100.0).round() as i32).unwrap_or(-1);
            format!("{}:{}:{}:{}", e.id, e.status, p_bucket, e.source_count)
        })
        .collect();
    esigs.sort();

    let mut h = Sha256::new();
    h.update(b"epistia-comm-v1:");
    for m in mids {
        h.update(m.as_bytes());
        h.update(b",");
    }
    h.update(b"|");
    for s in esigs {
        h.update(s.as_bytes());
        h.update(b";");
    }
    hex_prefix(&h.finalize(), 16)
}

fn hex_prefix(bytes: &[u8], hex_chars: usize) -> String {
    let mut out = String::with_capacity(hex_chars);
    for b in bytes {
        if out.len() >= hex_chars {
            break;
        }
        out.push_str(&format!("{b:02x}"));
    }
    out.truncate(hex_chars);
    out
}

/// Multi-level Louvain modularity maximization on an undirected weighted graph.
/// Returns `(community_id_per_original_node, final_modularity)`.
fn louvain_cluster(
    orig_adj: &[Vec<(usize, f64)>],
    orig_self_loops: &mut [f64],
    gamma: f64,
) -> (Vec<usize>, f64) {
    let orig_n = orig_adj.len();
    if orig_n == 0 {
        return (Vec::new(), 0.0);
    }

    let mut total_two_m = 0.0f64;
    for (i, nbrs) in orig_adj.iter().enumerate() {
        total_two_m += orig_self_loops[i];
        for &(_, w) in nbrs {
            total_two_m += w;
        }
    }
    if total_two_m <= 1e-12 {
        return ((0..orig_n).collect(), 0.0);
    }

    let mut cur_adj: Vec<Vec<(usize, f64)>> = orig_adj.to_vec();
    let mut cur_loops: Vec<f64> = orig_self_loops.to_vec();
    let mut orig_to_cur: Vec<usize> = (0..orig_n).collect();

    const MAX_LEVELS: usize = 12;
    const MAX_LOCAL_PASSES: usize = 24;
    const MIN_GAIN: f64 = 1e-7;

    for _level in 0..MAX_LEVELS {
        let n = cur_adj.len();
        let mut node_weight: Vec<f64> = vec![0.0; n];
        for i in 0..n {
            let mut deg = cur_loops[i];
            for &(_, w) in &cur_adj[i] {
                deg += w;
            }
            node_weight[i] = deg;
        }

        let mut comm: Vec<usize> = (0..n).collect();
        let mut sigma_tot: Vec<f64> = node_weight.clone();
        let mut any_moved_in_level = false;

        for _pass in 0..MAX_LOCAL_PASSES {
            let mut moved = false;
            for i in 0..n {
                let ki = node_weight[i];
                if ki <= 0.0 {
                    continue;
                }
                let old_c = comm[i];
                sigma_tot[old_c] -= ki;

                let mut comm_weights: BTreeMap<usize, f64> = BTreeMap::new();
                comm_weights.insert(old_c, 0.0);
                for &(nbr, w) in &cur_adj[i] {
                    *comm_weights.entry(comm[nbr]).or_insert(0.0) += w;
                }

                let mut best_c = old_c;
                let mut best_delta = 0.0f64;
                let ki_in_old = *comm_weights.get(&old_c).unwrap_or(&0.0);
                let remove_cost = ki_in_old - gamma * sigma_tot[old_c] * ki / total_two_m;

                for (cand_c, ki_in) in comm_weights {
                    let add_gain = ki_in - gamma * sigma_tot[cand_c] * ki / total_two_m;
                    let delta = add_gain - remove_cost;
                    if delta > best_delta + MIN_GAIN {
                        best_delta = delta;
                        best_c = cand_c;
                    }
                }

                comm[i] = best_c;
                sigma_tot[best_c] += ki;
                if best_c != old_c {
                    moved = true;
                    any_moved_in_level = true;
                }
            }
            if !moved {
                break;
            }
        }

        if !any_moved_in_level {
            break;
        }

        let mut remap: HashMap<usize, usize> = HashMap::new();
        let mut next_id = 0usize;
        for c in &mut comm {
            let mapped = *remap.entry(*c).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            *c = mapped;
        }
        let k = next_id;

        for cur_id in &mut orig_to_cur {
            *cur_id = comm[*cur_id];
        }

        if k >= n {
            break;
        }

        let mut next_loops: Vec<f64> = vec![0.0; k];
        let mut next_pairs: HashMap<(usize, usize), f64> = HashMap::new();
        for u in 0..n {
            let cu = comm[u];
            next_loops[cu] += cur_loops[u];
            for &(v, w) in &cur_adj[u] {
                if u < v {
                    let cv = comm[v];
                    if cu == cv {
                        next_loops[cu] += 2.0 * w;
                    } else {
                        let key = if cu < cv { (cu, cv) } else { (cv, cu) };
                        *next_pairs.entry(key).or_insert(0.0) += w;
                    }
                }
            }
        }
        let mut next_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); k];
        for ((cu, cv), w) in next_pairs {
            next_adj[cu].push((cv, w));
            next_adj[cv].push((cu, w));
        }
        for nbrs in &mut next_adj {
            nbrs.sort_by_key(|(v, _)| *v);
        }

        cur_adj = next_adj;
        cur_loops = next_loops;
    }

    let q = compute_modularity(orig_adj, orig_self_loops, &orig_to_cur, total_two_m, gamma);
    (orig_to_cur, q)
}

fn compute_modularity(
    adj: &[Vec<(usize, f64)>],
    self_loops: &[f64],
    comm: &[usize],
    two_m: f64,
    gamma: f64,
) -> f64 {
    if two_m <= 1e-12 {
        return 0.0;
    }
    let mut sum_in: HashMap<usize, f64> = HashMap::new();
    let mut sum_tot: HashMap<usize, f64> = HashMap::new();
    for (u, nbrs) in adj.iter().enumerate() {
        let cu = comm[u];
        let mut deg = self_loops[u];
        *sum_in.entry(cu).or_insert(0.0) += self_loops[u];
        for &(v, w) in nbrs {
            deg += w;
            if comm[v] == cu {
                *sum_in.entry(cu).or_insert(0.0) += w;
            }
        }
        *sum_tot.entry(cu).or_insert(0.0) += deg;
    }
    let mut q = 0.0f64;
    for (c, tot) in sum_tot {
        let inn = *sum_in.get(&c).unwrap_or(&0.0);
        q += (inn / two_m) - gamma * (tot / two_m).powi(2);
    }
    q
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Epistia, Edge, EdgeStatus, Node};

    #[tokio::test]
    async fn louvain_separates_two_cliques_and_respects_layers() {
        let c = Epistia::builder()
            .sqlite(":memory:")
            .namespace("comm")
            .build()
            .await
            .unwrap();
        let rel = c.relation("relates_to", "Related concept").await.unwrap();

        let mk_edge = |s: &str, d: &str, layer: &str, weight: f64| {
            let mut e = Edge::proposed(s, &rel, d).layer(layer);
            e.status = EdgeStatus::Confirmed;
            e.weight = weight;
            e
        };

        // Clique A: 4 strongly interconnected nodes on `base`
        let mut a = Vec::new();
        for name in ["Alpha1", "Alpha2", "Alpha3", "Alpha4"] {
            a.push(
                c.add_node(Node::new("concept", name, format!("{name} in cluster A")))
                    .await
                    .unwrap(),
            );
        }
        for i in 0..a.len() {
            for j in (i + 1)..a.len() {
                c.add_edge(mk_edge(&a[i], &a[j], "base", 1.0)).await.unwrap();
            }
        }

        // Clique B: 4 strongly interconnected nodes on `base`
        let mut b = Vec::new();
        for name in ["Beta1", "Beta2", "Beta3", "Beta4"] {
            b.push(
                c.add_node(Node::new("concept", name, format!("{name} in cluster B")))
                    .await
                    .unwrap(),
            );
        }
        for i in 0..b.len() {
            for j in (i + 1)..b.len() {
                c.add_edge(mk_edge(&b[i], &b[j], "base", 1.0)).await.unwrap();
            }
        }

        // Single weak bridge between Clique A and Clique B
        c.add_edge(mk_edge(&a[0], &b[0], "base", 0.2)).await.unwrap();

        // Extra clique C on an overlay layer `overlay` (must be excluded when clustering `base`)
        let mut ov = Vec::new();
        for name in ["Ov1", "Ov2", "Ov3"] {
            ov.push(
                c.add_node(Node::new("concept", name, "overlay node").layer("overlay"))
                    .await
                    .unwrap(),
            );
        }
        for i in 0..ov.len() {
            for j in (i + 1)..ov.len() {
                c.add_edge(mk_edge(&ov[i], &ov[j], "overlay", 1.0))
                    .await
                    .unwrap();
            }
        }

        let res = c
            .detect_communities(&CommunityOpts::default())
            .await
            .unwrap();
        assert_eq!(res.nodes_analyzed, 8);
        assert_eq!(res.communities.len(), 2, "expected 2 cliques on base");
        assert!(
            res.modularity > 0.35,
            "expected strong modularity, got {}",
            res.modularity
        );
        for comm in &res.communities {
            assert_eq!(comm.member_ids.len(), 4);
            assert_eq!(comm.fingerprint.len(), 16);
            let all_alpha = comm.member_labels.iter().all(|l| l.starts_with("Alpha"));
            let all_beta = comm.member_labels.iter().all(|l| l.starts_with("Beta"));
            assert!(
                all_alpha || all_beta,
                "mixed community: {:?}",
                comm.member_labels
            );
        }

        // Determinism check: identical graph produces identical fingerprints
        let res2 = c
            .detect_communities(&CommunityOpts::default())
            .await
            .unwrap();
        assert_eq!(res.communities[0].fingerprint, res2.communities[0].fingerprint);

        // Including both `base` and `overlay` discovers all 3 communities!
        let res_all = c
            .detect_communities(&CommunityOpts {
                layers: Some(vec!["base".into(), "overlay".into()]),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(res_all.communities.len(), 3);
    }

    #[tokio::test]
    async fn hierarchical_louvain_splits_oversized_and_builds_level1_macros() {
        let c = Epistia::builder()
            .sqlite(":memory:")
            .namespace("hier")
            .build()
            .await
            .unwrap();
        let rel = c.relation("relates_to", "Related concept").await.unwrap();
        let mk_edge = |s: &str, d: &str, weight: f64| {
            let mut e = Edge::proposed(s, &rel, d);
            e.status = EdgeStatus::Confirmed;
            e.weight = weight;
            e
        };

        // 4 dense 4-node cliques paired into 2 macro-regions (C1<->C2 and C3<->C4)
        let mut cliques: Vec<Vec<String>> = Vec::new();
        for prefix in ["A", "B", "C", "D"] {
            let mut g = Vec::new();
            for i in 1..=4 {
                g.push(
                    c.add_node(Node::new("concept", format!("{prefix}{i}"), "node"))
                        .await
                        .unwrap(),
                );
            }
            for i in 0..g.len() {
                for j in (i + 1)..g.len() {
                    c.add_edge(mk_edge(&g[i], &g[j], 1.0)).await.unwrap();
                }
            }
            cliques.push(g);
        }
        // Moderate bridges between A<->B and C<->D (so they form 2 macro communities!)
        c.add_edge(mk_edge(&cliques[0][0], &cliques[1][0], 0.4)).await.unwrap();
        c.add_edge(mk_edge(&cliques[0][1], &cliques[1][1], 0.4)).await.unwrap();
        c.add_edge(mk_edge(&cliques[2][0], &cliques[3][0], 0.4)).await.unwrap();
        c.add_edge(mk_edge(&cliques[2][1], &cliques[3][1], 0.4)).await.unwrap();

        let res = c
            .detect_communities(&CommunityOpts {
                max_community_size: 6,
                build_hierarchy: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(res.communities.len(), 4, "expected 4 Level-0 clusters");
        assert_eq!(res.macro_communities.len(), 2, "expected 2 Level-1 macro themes");
        for m in &res.macro_communities {
            assert_eq!(m.child_community_ids.len(), 2);
            assert_eq!(m.total_members, 8);
            assert_eq!(m.fingerprint.len(), 16);
        }

        // Roundtrip test for SummaryNodeMeta formatting & parsing
        let body = format_summary_body(
            "Clean synthesis text.",
            1,
            2,
            8,
            12,
            Some(0.923),
            Some("dec-123"),
            &["A1".into(), "B1".into()],
        );
        let slug = summary_slug(1, &res.macro_communities[0].fingerprint);
        let parsed = parse_summary_meta(&body, Some(&slug), 0.923);
        assert_eq!(parsed.level, 1);
        assert_eq!(parsed.community_id, 2);
        assert_eq!(parsed.member_count, 8);
        assert_eq!(parsed.internal_edges, 12);
        assert!((parsed.faithfulness_p.unwrap() - 0.923).abs() < 1e-3);
        assert_eq!(parsed.decision_id.as_deref(), Some("dec-123"));
        assert_eq!(parsed.hubs, vec!["A1", "B1"]);
        assert_eq!(parsed.clean_summary, "Clean synthesis text.");
    }
}
