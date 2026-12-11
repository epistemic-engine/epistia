//! PostgreSQL search (`tsvector` + `pgvector` hybrid RRF), bi-temporal graph expansion,
//! PPR multi-hop ranking, and symbolic / tag-aware SQL checks.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use pgvector::Vector;

use crate::corroboration::edge_confidence_weight;
use crate::error::{Error, Result};
use crate::graph::{
    run_ppr, Decay, ExpandOpts, PprHit, PprOpts, PprResult, Subgraph, SubgraphEdge, SubgraphNode,
};
use crate::model::{
    normalize_layer_name, EntityConnectivity, Hit, HitSource, Node, RecallMode, RecallOpts,
    RelationCount, SharedTargetGroup,
};
use crate::search::text::fts_query;
use crate::search::RRF_K;
use crate::temporal::{normalize_optional_timestamp, now_utc_iso};

use super::{normalize_label, parse_age_days, pg_err, PostgresStore};
use crate::store::{CH_EDGE_TRAVERSAL, CH_RECALL, CH_TRAVERSAL};

/// Convert a user query into a safe Postgres `to_tsquery('simple', ...)` OR expression
/// matching SQLite FTS5's stopword-stripped OR semantics without syntax injection.
fn pg_or_tsquery(query: &str) -> String {
    let fts = fts_query(query);
    let terms: Vec<String> = fts
        .split(" OR ")
        .filter_map(|part| {
            let cleaned: String = part
                .trim()
                .trim_matches('"')
                .chars()
                .filter(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if cleaned.is_empty() {
                None
            } else {
                Some(cleaned.to_lowercase())
            }
        })
        .collect();
    terms.join(" | ")
}

fn norm_layers_opt(layers: Option<&[String]>) -> Option<Vec<String>> {
    layers.map(|ls| {
        ls.iter()
            .filter_map(|l| normalize_layer_name(l).ok())
            .collect()
    })
}

fn decay_score(status: &str, judge_p: Option<f64>, weight: f64, created_at: &str, decay: &Decay) -> f64 {
    let base = edge_confidence_weight(status, judge_p, weight);
    match decay.half_life_days {
        Some(hl) if hl > 0.0 => {
            let age = parse_age_days(created_at);
            base * (0.5f64).powf(age / hl)
        }
        _ => base,
    }
}

impl PostgresStore {
    // ── Recall (Text, Semantic, Hybrid RRF) ──────────────────────────────────

    pub(crate) async fn pg_recall(
        &self,
        namespace: &str,
        query: &str,
        vec: Option<&[f32]>,
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        match opts.mode {
            RecallMode::TextOnly => self.pg_recall_text(namespace, query, opts).await,
            RecallMode::Hybrid | RecallMode::SemanticOnly => {
                let v = vec.ok_or(Error::NoEmbedder)?;
                self.pg_recall_vectorized(namespace, query, v, opts).await
            }
        }
    }

    pub(crate) async fn pg_recall_text(
        &self,
        namespace: &str,
        query: &str,
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        let tsq = pg_or_tsquery(query);
        if tsq.is_empty() {
            return Ok(Vec::new());
        }
        let client = self.client().await?;
        let lim = opts.limit.clamp(1, 500) as i64;
        let kind_opt = opts.kind.as_deref();
        let layers_opt = norm_layers_opt(opts.layers.as_deref());
        if let Some(ref ls) = layers_opt {
            if ls.is_empty() {
                return Ok(Vec::new());
            }
        }

        let rows = client
            .query(
                "WITH q AS (SELECT to_tsquery('simple', $1) AS tsq)
                 SELECT n.id, n.label, n.kind,
                        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(n.search_tsv, q.tsq) DESC, n.id ASC) AS rk
                 FROM node n, q
                 WHERE n.namespace = $2
                   AND n.deleted_at IS NULL
                   AND n.search_tsv @@ q.tsq
                   AND (($3::text IS NULL AND n.kind NOT IN ('relation', 'label', 'summary')) OR LOWER(n.kind) = LOWER($3))
                   AND ($4::text[] IS NULL OR n.layer = ANY($4))
                 ORDER BY rk ASC
                 LIMIT $5",
                &[&tsq, &namespace, &kind_opt, &layers_opt, &lim],
            )
            .await
            .map_err(pg_err)?;

        let mut hits: Vec<Hit> = rows
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                let rk = r.get::<_, i64>(3) as f32;
                Hit {
                    id: r.get(0),
                    label: r.get(1),
                    kind: r.get(2),
                    rank: (i + 1) as u32,
                    rrf: 1.0 / (RRF_K + rk),
                    via: HitSource::Text,
                    p_relevant: None,
                }
            })
            .collect();

        self.apply_usage_rerank(&mut hits, opts).await;
        let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
        self.pg_record_usage(&ids, CH_RECALL);
        Ok(hits)
    }

    pub(crate) async fn pg_recall_vectorized(
        &self,
        namespace: &str,
        query: &str,
        query_vec: &[f32],
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        if !self.has_node_vec_table().await {
            if matches!(opts.mode, RecallMode::SemanticOnly) {
                return Ok(Vec::new());
            }
            return self.pg_recall_text(namespace, query, opts).await;
        }
        let client = self.client().await?;
        let lim = opts.limit.clamp(1, 500) as i64;
        let kind_opt = opts.kind.as_deref();
        let layers_opt = norm_layers_opt(opts.layers.as_deref());
        if let Some(ref ls) = layers_opt {
            if ls.is_empty() {
                return Ok(Vec::new());
            }
        }
        let qv = Vector::from(query_vec.to_vec());

        // Vector arm
        let vec_rows = client
            .query(
                "SELECT n.id, n.label, n.kind,
                        ROW_NUMBER() OVER (ORDER BY v.embedding <=> $1 ASC) AS rk
                 FROM node_vec v
                 JOIN node n ON n.id = v.node_id
                 WHERE n.namespace = $2
                   AND n.deleted_at IS NULL
                   AND (($3::text IS NULL AND n.kind NOT IN ('relation', 'label', 'summary')) OR LOWER(n.kind) = LOWER($3))
                   AND ($4::text[] IS NULL OR n.layer = ANY($4))
                 ORDER BY v.embedding <=> $1 ASC
                 LIMIT 100",
                &[&qv, &namespace, &kind_opt, &layers_opt],
            )
            .await
            .map_err(pg_err)?;

        let mut merged: HashMap<String, (String, String, f32, bool, bool)> = HashMap::new();
        for r in vec_rows {
            let id: String = r.get(0);
            let label: String = r.get(1);
            let kind: String = r.get(2);
            let rk = r.get::<_, i64>(3) as f32;
            let score = 1.0 / (RRF_K + rk);
            merged.insert(id, (label, kind, score, false, true));
        }

        // Text arm (when Hybrid)
        if matches!(opts.mode, RecallMode::Hybrid) {
            let tsq = pg_or_tsquery(query);
            if !tsq.is_empty() {
                let text_rows = client
                    .query(
                        "WITH q AS (SELECT to_tsquery('simple', $1) AS tsq)
                         SELECT n.id, n.label, n.kind,
                                ROW_NUMBER() OVER (ORDER BY ts_rank_cd(n.search_tsv, q.tsq) DESC, n.id ASC) AS rk
                         FROM node n, q
                         WHERE n.namespace = $2
                           AND n.deleted_at IS NULL
                           AND n.search_tsv @@ q.tsq
                           AND (($3::text IS NULL AND n.kind NOT IN ('relation', 'label', 'summary')) OR LOWER(n.kind) = LOWER($3))
                           AND ($4::text[] IS NULL OR n.layer = ANY($4))
                         ORDER BY rk ASC
                         LIMIT 100",
                        &[&tsq, &namespace, &kind_opt, &layers_opt],
                    )
                    .await
                    .map_err(pg_err)?;
                for r in text_rows {
                    let id: String = r.get(0);
                    let label: String = r.get(1);
                    let kind: String = r.get(2);
                    let rk = r.get::<_, i64>(3) as f32;
                    let score = 1.0 / (RRF_K + rk);
                    merged
                        .entry(id)
                        .and_modify(|e| {
                            e.2 += score;
                            e.3 = true;
                        })
                        .or_insert((label, kind, score, true, false));
                }
            }
        }

        let mut items: Vec<(String, String, String, f32, HitSource)> = merged
            .into_iter()
            .map(|(id, (label, kind, rrf, vt, vv))| {
                let via = match (vt, vv) {
                    (true, true) => HitSource::Both,
                    (true, false) => HitSource::Text,
                    _ => HitSource::Semantic,
                };
                (id, label, kind, rrf, via)
            })
            .collect();
        items.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.0.cmp(&b.0)));
        items.truncate(lim as usize);

        let mut hits: Vec<Hit> = items
            .into_iter()
            .enumerate()
            .map(|(i, (id, label, kind, rrf, via))| Hit {
                id,
                label,
                kind,
                rank: (i + 1) as u32,
                rrf,
                via,
                p_relevant: None,
            })
            .collect();

        self.apply_usage_rerank(&mut hits, opts).await;
        let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
        self.pg_record_usage(&ids, CH_RECALL);
        Ok(hits)
    }

    async fn apply_usage_rerank(&self, hits: &mut [Hit], opts: &RecallOpts) {
        let Some(w) = opts.usage_weight.filter(|w| *w > 0.0) else {
            return;
        };
        if hits.is_empty() {
            return;
        }
        let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
        let usage = self.pg_usage_for(&ids).await;
        for h in hits.iter_mut() {
            if let Some((cnt, _age)) = usage.get(&h.id) {
                let boost = 1.0 + w * ((*cnt as f32).ln_1p() / 5.0);
                h.rrf *= boost;
            }
        }
        hits.sort_by(|a, b| b.rrf.total_cmp(&a.rrf).then_with(|| a.id.cmp(&b.id)));
        for (i, h) in hits.iter_mut().enumerate() {
            h.rank = (i + 1) as u32;
        }
    }

    // ── Bi-Temporal Multi-Hop Expansion ──────────────────────────────────────

    pub(crate) async fn pg_expand(
        &self,
        namespace: &str,
        opts: &ExpandOpts,
        decay: &Decay,
    ) -> Result<Subgraph> {
        if opts.seeds.is_empty() {
            return Ok(Subgraph {
                nodes: Vec::new(),
                edges: Vec::new(),
            });
        }
        let as_of = normalize_optional_timestamp(opts.as_of.as_deref())?;
        let layers_opt = norm_layers_opt(opts.layers.as_deref());
        if let Some(ref ls) = layers_opt {
            if ls.is_empty() {
                return Ok(Subgraph {
                    nodes: Vec::new(),
                    edges: Vec::new(),
                });
            }
        }
        let client = self.client().await?;

        // Load valid seed nodes inside namespace (strictly excluding soft-deleted nodes)
        let seed_rows = client
            .query(
                "SELECT id, label, kind, layer FROM node
                 WHERE namespace = $1 AND id = ANY($2) AND deleted_at IS NULL
                   AND ($3::text[] IS NULL OR layer = ANY($3))",
                &[&namespace, &opts.seeds, &layers_opt],
            )
            .await
            .map_err(pg_err)?;

        let mut depth_map: HashMap<String, u32> = HashMap::new();
        let mut node_meta: HashMap<String, (String, String, String)> = HashMap::new();
        let mut queue: VecDeque<(String, u32)> = VecDeque::new();
        for r in seed_rows {
            let id: String = r.get(0);
            node_meta.insert(id.clone(), (r.get(1), r.get(2), r.get(3)));
            if depth_map.insert(id.clone(), 0).is_none() {
                queue.push_back((id, 0));
            }
        }
        if depth_map.is_empty() {
            return Ok(Subgraph {
                nodes: Vec::new(),
                edges: Vec::new(),
            });
        }

        // Load eligible edges in namespace (status + as_of/now + layers + via)
        let mut allowed_statuses = vec!["confirmed".to_string()];
        let allow_tentative = !opts.strict_confirmed && opts.min_tentative_p.is_some();
        if opts.include_proposed || allow_tentative {
            allowed_statuses.push("proposed".to_string());
        }
        if as_of.is_some() {
            allowed_statuses.push("superseded".to_string());
        }
        let time_check: Option<String> = match (&as_of, opts.include_expired) {
            (Some(ts), _) => Some(ts.clone()),
            (None, false) => Some(now_utc_iso()),
            (None, true) => None,
        };
        let via_opt: Option<&[String]> = opts
            .via
            .as_deref()
            .filter(|v| !v.is_empty());

        let raw_edges = client
            .query(
                "SELECT e.id, e.src, e.dst, e.rel_id, e.weight, e.judge_p, e.status,
                        e.created_at, e.valid_from, e.valid_until, e.layer,
                        ns.label, ns.kind, ns.layer,
                        nd.label, nd.kind, nd.layer
                 FROM edge_resolved e
                 JOIN node ns ON ns.id = e.src AND ns.deleted_at IS NULL
                 JOIN node nd ON nd.id = e.dst AND nd.deleted_at IS NULL
                 WHERE e.namespace = $1
                   AND e.status = ANY($2)
                   AND ($3::text IS NULL OR ((e.valid_from IS NULL OR e.valid_from <= $3) AND (e.valid_until IS NULL OR e.valid_until > $3)))
                   AND ($4::text[] IS NULL OR (e.layer = ANY($4) AND ns.layer = ANY($4) AND nd.layer = ANY($4)))",
                &[&namespace, &allowed_statuses, &time_check, &layers_opt],
            )
            .await
            .map_err(pg_err)?;

        // Inverse map if follow_inverses is enabled
        let mut inv_map: HashMap<String, Vec<String>> = HashMap::new();
        if opts.follow_inverses {
            let irows = client
                .query(
                    "SELECT rel, inverse FROM relation_inverse_both",
                    &[],
                )
                .await
                .map_err(pg_err)?;
            for ir in irows {
                inv_map
                    .entry(ir.get(0))
                    .or_default()
                    .push(ir.get(1));
            }
        }

        // Build adjacency lists for BFS up to hops
        struct EdgeInfo {
            id: String,
            src: String,
            dst: String,
            rel_id: String,
            weight: f64,
            judge_p: Option<f64>,
            status: String,
            created_at: String,
            valid_from: Option<String>,
            valid_until: Option<String>,
            layer: String,
        }

        let mut all_edges: Vec<EdgeInfo> = Vec::new();
        let mut adj: HashMap<String, Vec<String>> = HashMap::new();

        for r in raw_edges {
            let status: String = r.get(6);
            let judge_p: Option<f64> = r.get(5);
            if status == "proposed" && !opts.include_proposed {
                if allow_tentative {
                    if let Some(min_p) = opts.min_tentative_p {
                        if judge_p.map(|p| (p as f32) + 1e-6 < min_p).unwrap_or(true) {
                            continue;
                        }
                    }
                } else {
                    continue;
                }
            }
            let src: String = r.get(1);
            let dst: String = r.get(2);
            let rel_id: String = r.get(3);

            let forward_via_ok = via_opt
                .map(|v| v.iter().any(|x| x == &rel_id))
                .unwrap_or(true);
            let inv_via_ok = via_opt
                .map(|v| {
                    inv_map
                        .get(&rel_id)
                        .map(|invs| invs.iter().any(|inv| v.iter().any(|x| x == inv)))
                        .unwrap_or(false)
                })
                .unwrap_or(true);

            node_meta
                .entry(src.clone())
                .or_insert_with(|| (r.get(11), r.get(12), r.get(13)));
            node_meta
                .entry(dst.clone())
                .or_insert_with(|| (r.get(14), r.get(15), r.get(16)));

            if forward_via_ok {
                adj.entry(src.clone()).or_default().push(dst.clone());
                if opts.bidirectional {
                    adj.entry(dst.clone()).or_default().push(src.clone());
                }
            }
            if opts.follow_inverses && inv_via_ok {
                adj.entry(dst.clone()).or_default().push(src.clone());
            }

            if forward_via_ok || (opts.follow_inverses && inv_via_ok) {
                all_edges.push(EdgeInfo {
                    id: r.get(0),
                    src,
                    dst,
                    rel_id,
                    weight: r.get(4),
                    judge_p,
                    status,
                    created_at: r.get(7),
                    valid_from: r.get(8),
                    valid_until: r.get(9),
                    layer: r.get(10),
                });
            }
        }

        let max_hops = opts.hops as u32;
        while let Some((cur, d)) = queue.pop_front() {
            if d >= max_hops {
                continue;
            }
            if let Some(neighbors) = adj.get(&cur) {
                for nxt in neighbors {
                    if !depth_map.contains_key(nxt) {
                        depth_map.insert(nxt.clone(), d + 1);
                        queue.push_back((nxt.clone(), d + 1));
                    }
                }
            }
        }

        let mut nodes: Vec<SubgraphNode> = depth_map
            .iter()
            .filter_map(|(id, &depth)| {
                node_meta.get(id).map(|(label, kind, layer)| SubgraphNode {
                    id: id.clone(),
                    label: label.clone(),
                    kind: kind.clone(),
                    depth,
                    layer: layer.clone(),
                })
            })
            .collect();
        nodes.sort_by(|a, b| a.depth.cmp(&b.depth).then_with(|| a.id.cmp(&b.id)));

        let kept_ids: HashSet<&str> = depth_map.keys().map(String::as_str).collect();
        let kept_edges: Vec<&EdgeInfo> = all_edges
            .iter()
            .filter(|e| kept_ids.contains(e.src.as_str()) && kept_ids.contains(e.dst.as_str()))
            .collect();
        let eids: Vec<String> = kept_edges.iter().map(|e| e.id.clone()).collect();
        let src_counts = self.pg_edge_source_counts(namespace, &eids).await?;

        let mut edges: Vec<SubgraphEdge> = kept_edges
            .into_iter()
            .map(|e| {
                let score = decay_score(&e.status, e.judge_p, e.weight, &e.created_at, decay);
                SubgraphEdge {
                    id: e.id.clone(),
                    src: e.src.clone(),
                    dst: e.dst.clone(),
                    rel_id: e.rel_id.clone(),
                    weight: e.weight,
                    judge_p: e.judge_p,
                    status: e.status.clone(),
                    score,
                    source_count: src_counts.get(&e.id).copied().unwrap_or(0),
                    valid_from: e.valid_from.clone(),
                    valid_until: e.valid_until.clone(),
                    layer: e.layer.clone(),
                }
            })
            .collect();
        edges.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));

        let visited_nodes: Vec<String> = nodes.iter().map(|n| n.id.clone()).collect();
        let visited_edges: Vec<String> = edges.iter().map(|e| e.id.clone()).collect();
        self.pg_record_usage(&visited_nodes, CH_TRAVERSAL);
        self.pg_record_edge_usage(&visited_edges, CH_EDGE_TRAVERSAL);

        Ok(Subgraph { nodes, edges })
    }

    pub(crate) async fn pg_ppr_rank(
        &self,
        namespace: &str,
        opts: &PprOpts,
        decay: &Decay,
    ) -> Result<PprResult> {
        let expand_opts = ExpandOpts {
            seeds: opts.seeds.clone(),
            hops: 4,
            via: None,
            follow_inverses: true,
            bidirectional: opts.bidirectional,
            include_proposed: opts.include_proposed,
            min_tentative_p: opts.min_tentative_p,
            strict_confirmed: opts.strict_confirmed,
            as_of: opts.as_of.clone(),
            include_expired: false,
            layers: opts.layers.clone(),
        };
        let subgraph = self.pg_expand(namespace, &expand_opts, decay).await?;
        if subgraph.nodes.is_empty() {
            return Ok(PprResult::default());
        }
        let node_ids: Vec<String> = subgraph.nodes.iter().map(|n| n.id.clone()).collect();
        let mentions = self.pg_mentions_for_nodes(&node_ids).await?;
        let mut source_counts: HashMap<String, usize> = HashMap::new();
        for (nid, ms) in mentions {
            let distinct: HashSet<&str> = ms.iter().map(|m| m.source_id.as_str()).collect();
            source_counts.insert(nid, distinct.len());
        }
        let ppr_edges: Vec<(String, String, f64)> = subgraph
            .edges
            .iter()
            .map(|e| (e.src.clone(), e.dst.clone(), e.score.max(0.05)))
            .collect();
        let ranked = run_ppr(&opts.seeds, &ppr_edges, &source_counts, opts);
        let seed_set: HashSet<&str> = opts.seeds.iter().map(String::as_str).collect();
        let by_id: HashMap<&str, &SubgraphNode> = subgraph
            .nodes
            .iter()
            .map(|n| (n.id.as_str(), n))
            .collect();
        let mut hits: Vec<PprHit> = ranked
            .into_iter()
            .filter_map(|(id, score, specificity)| {
                let n = by_id.get(id.as_str())?;
                Some(PprHit {
                    is_seed: seed_set.contains(id.as_str()),
                    id,
                    label: n.label.clone(),
                    kind: n.kind.clone(),
                    score,
                    specificity,
                })
            })
            .collect();
        hits.truncate(opts.top_k.max(1));
        Ok(PprResult { hits, subgraph })
    }

    // ── Symbolic & Tag-Aware SQL Checks ──────────────────────────────────────

    pub(crate) async fn pg_shared_targets_as_of(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<SharedTargetGroup>> {
        let at = normalize_optional_timestamp(as_of)?;
        let rel_norm = rel_label.map(normalize_label);
        let client = self.client().await?;
        let statuses = if at.is_some() {
            vec!["confirmed".to_string(), "superseded".to_string()]
        } else {
            vec!["confirmed".to_string()]
        };
        let rows = client
            .query(
                "SELECT e.dst, nd.label, r.label, e.src, ns.label
                 FROM edge_resolved e
                 JOIN node ns ON ns.id = e.src AND ns.deleted_at IS NULL
                 JOIN node nd ON nd.id = e.dst AND nd.deleted_at IS NULL
                 JOIN node r  ON r.id  = e.rel_id
                 WHERE e.namespace = $1 AND e.status = ANY($2)
                   AND ($3::text IS NULL OR ((e.valid_from IS NULL OR e.valid_from <= $3) AND (e.valid_until IS NULL OR e.valid_until > $3)))",
                &[&namespace, &statuses, &at],
            )
            .await
            .map_err(pg_err)?;

        let mut grouped: BTreeMap<(String, String, String), Vec<(String, String)>> = BTreeMap::new();
        for r in rows {
            let dst_id: String = r.get(0);
            let dst_lbl: String = r.get(1);
            let r_lbl: String = r.get(2);
            let src_id: String = r.get(3);
            let src_lbl: String = r.get(4);
            if let Some(ref want) = rel_norm {
                if normalize_label(&r_lbl) != *want {
                    continue;
                }
            }
            let entry = grouped
                .entry((dst_id, dst_lbl, normalize_label(&r_lbl)))
                .or_default();
            if !entry.iter().any(|(id, _)| id == &src_id) {
                entry.push((src_id, src_lbl));
            }
        }

        let mut out: Vec<SharedTargetGroup> = grouped
            .into_iter()
            .filter(|(_, srcs)| srcs.len() >= 2)
            .map(|((target_id, target_label, relation), mut sources)| {
                sources.sort_by(|a, b| a.1.cmp(&b.1));
                SharedTargetGroup {
                    target_id,
                    target_label,
                    relation,
                    sources,
                }
            })
            .collect();
        out.sort_by(|a, b| {
            b.sources
                .len()
                .cmp(&a.sources.len())
                .then_with(|| a.target_label.cmp(&b.target_label))
        });
        Ok(out)
    }

    pub(crate) async fn pg_relation_counts_as_of(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<RelationCount>> {
        let at = normalize_optional_timestamp(as_of)?;
        let rel_norm = rel_label.map(normalize_label);
        let client = self.client().await?;
        let statuses = if at.is_some() {
            vec!["confirmed".to_string(), "superseded".to_string()]
        } else {
            vec!["confirmed".to_string()]
        };
        let rows = client
            .query(
                "SELECT r.label, e.src, e.dst
                 FROM edge_resolved e
                 JOIN node ns ON ns.id = e.src AND ns.deleted_at IS NULL
                 JOIN node nd ON nd.id = e.dst AND nd.deleted_at IS NULL
                 JOIN node r  ON r.id  = e.rel_id
                 WHERE e.namespace = $1 AND e.status = ANY($2)
                   AND ($3::text IS NULL OR ((e.valid_from IS NULL OR e.valid_from <= $3) AND (e.valid_until IS NULL OR e.valid_until > $3)))",
                &[&namespace, &statuses, &at],
            )
            .await
            .map_err(pg_err)?;

        let mut agg: BTreeMap<String, (usize, HashSet<String>, HashSet<String>)> = BTreeMap::new();
        for r in rows {
            let key = normalize_label(&r.get::<_, String>(0));
            if let Some(ref want) = rel_norm {
                if &key != want {
                    continue;
                }
            }
            let entry = agg.entry(key).or_default();
            entry.0 += 1;
            entry.1.insert(r.get(1));
            entry.2.insert(r.get(2));
        }

        let mut out: Vec<RelationCount> = agg
            .into_iter()
            .map(|(relation, (edge_count, srcs, dsts))| RelationCount {
                relation,
                edge_count,
                distinct_sources: srcs.len(),
                distinct_targets: dsts.len(),
            })
            .collect();
        out.sort_by(|a, b| {
            b.edge_count
                .cmp(&a.edge_count)
                .then_with(|| a.relation.cmp(&b.relation))
        });
        Ok(out)
    }

    pub(crate) async fn pg_find_exact_label_matches(
        &self,
        namespace: &str,
        text: &str,
        limit: usize,
    ) -> Result<Vec<(String, String)>> {
        let lower_text = text.to_lowercase();
        if lower_text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT id, label FROM node
                 WHERE namespace = $1
                   AND kind NOT IN ('relation', 'label', 'summary')
                   AND deleted_at IS NULL
                 ORDER BY LENGTH(label) DESC",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;

        let mut matches = Vec::new();
        for r in rows {
            let id: String = r.get(0);
            let label: String = r.get(1);
            let ll = label.trim().to_lowercase();
            if ll.len() >= 2 && lower_text.contains(&ll) {
                matches.push((id, label));
                if matches.len() >= limit {
                    break;
                }
            }
        }
        Ok(matches)
    }

    pub(crate) async fn pg_entity_pair_connectivity(
        &self,
        namespace: &str,
        node_ids: &[String],
    ) -> Result<EntityConnectivity> {
        if node_ids.len() < 2 {
            return Ok(EntityConnectivity::default());
        }
        let client = self.client().await?;
        let edge_rows = client
            .query(
                "SELECT ns.label, r.label, nd.label
                 FROM edge_resolved e
                 JOIN node ns ON ns.id = e.src AND ns.deleted_at IS NULL
                 JOIN node nd ON nd.id = e.dst AND nd.deleted_at IS NULL
                 JOIN node r  ON r.id  = e.rel_id
                 WHERE e.namespace = $1 AND e.status = 'confirmed'
                   AND e.src = ANY($2) AND e.dst = ANY($2)",
                &[&namespace, &node_ids],
            )
            .await
            .map_err(pg_err)?;
        let direct_confirmed_edges: Vec<String> = edge_rows
            .into_iter()
            .map(|r| {
                format!(
                    "{} --[{}]--> {}",
                    r.get::<_, String>(0),
                    r.get::<_, String>(1),
                    r.get::<_, String>(2)
                )
            })
            .collect();

        let shared_rows = client
            .query(
                "SELECT s.uri
                 FROM mention m
                 JOIN source s ON s.id = m.source_id
                 WHERE m.node_id = ANY($1)
                 GROUP BY s.uri
                 HAVING COUNT(DISTINCT m.node_id) >= 2
                 ORDER BY s.uri ASC",
                &[&node_ids],
            )
            .await
            .map_err(pg_err)?;
        let shared_source_uris: Vec<String> = shared_rows.into_iter().map(|r| r.get(0)).collect();

        Ok(EntityConnectivity {
            direct_confirmed_edges,
            shared_source_uris,
        })
    }

    pub(crate) async fn pg_nodes_missing_relation_as_of(
        &self,
        namespace: &str,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>> {
        let at = normalize_optional_timestamp(as_of)?;
        let rel_norm = normalize_label(rel_label);
        let client = self.client().await?;
        let statuses = if at.is_some() {
            vec!["confirmed".to_string(), "superseded".to_string()]
        } else {
            vec!["confirmed".to_string()]
        };

        let candidates = self.pg_list_nodes_by_kind(namespace, kind, 50_000).await?;
        let edge_rows = client
            .query(
                "SELECT e.src, e.dst, r.label
                 FROM edge_resolved e
                 JOIN node r ON r.id = e.rel_id
                 WHERE e.namespace = $1 AND e.status = ANY($2)
                   AND ($3::text IS NULL OR ((e.valid_from IS NULL OR e.valid_from <= $3) AND (e.valid_until IS NULL OR e.valid_until > $3)))",
                &[&namespace, &statuses, &at],
            )
            .await
            .map_err(pg_err)?;

        let mut covered: HashSet<String> = HashSet::new();
        for r in edge_rows {
            if normalize_label(&r.get::<_, String>(2)) == rel_norm {
                if outgoing {
                    covered.insert(r.get(0));
                } else {
                    covered.insert(r.get(1));
                }
            }
        }
        Ok(candidates
            .into_iter()
            .filter(|n| {
                n.id.as_deref()
                    .map(|id| !covered.contains(id))
                    .unwrap_or(false)
            })
            .collect())
    }

    async fn tag_member_orientations(
        &self,
        namespace: &str,
        label_id: &str,
    ) -> Result<HashMap<String, String>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT node_id, orientation FROM node_label WHERE namespace = $1 AND label_id = $2",
                &[&namespace, &label_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.into_iter().map(|r| (r.get(0), r.get(1))).collect())
    }

    pub(crate) async fn pg_shared_targets_for_tag_as_of(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<SharedTargetGroup>> {
        let members = self.tag_member_orientations(namespace, label_id).await?;
        if members.is_empty() {
            return Ok(Vec::new());
        }
        let rel_ids: Vec<String> = members.keys().cloned().collect();
        let at = normalize_optional_timestamp(as_of)?;
        let statuses = if at.is_some() {
            vec!["confirmed".to_string(), "superseded".to_string()]
        } else {
            vec!["confirmed".to_string()]
        };
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT e.src, ns.label, e.dst, nd.label, e.rel_id
                 FROM edge_resolved e
                 JOIN node ns ON ns.id = e.src AND ns.deleted_at IS NULL
                 JOIN node nd ON nd.id = e.dst AND nd.deleted_at IS NULL
                 WHERE e.namespace = $1 AND e.status = ANY($2) AND e.rel_id = ANY($3)
                   AND ($4::text IS NULL OR ((e.valid_from IS NULL OR e.valid_from <= $4) AND (e.valid_until IS NULL OR e.valid_until > $4)))",
                &[&namespace, &statuses, &rel_ids, &at],
            )
            .await
            .map_err(pg_err)?;

        let mut grouped: BTreeMap<(String, String), Vec<(String, String)>> = BTreeMap::new();
        for r in rows {
            let src_id: String = r.get(0);
            let src_lbl: String = r.get(1);
            let dst_id: String = r.get(2);
            let dst_lbl: String = r.get(3);
            let rel_id: String = r.get(4);
            let orient = members.get(&rel_id).map(String::as_str).unwrap_or("forward");
            let flipped = (orient == "flipped") ^ query_flipped;
            let (s_id, s_lbl, t_id, t_lbl) = if flipped {
                (dst_id, dst_lbl, src_id, src_lbl)
            } else {
                (src_id, src_lbl, dst_id, dst_lbl)
            };
            let entry = grouped.entry((t_id, t_lbl)).or_default();
            if !entry.iter().any(|(id, _)| id == &s_id) {
                entry.push((s_id, s_lbl));
            }
        }

        let mut out: Vec<SharedTargetGroup> = grouped
            .into_iter()
            .filter(|(_, srcs)| srcs.len() >= 2)
            .map(|((target_id, target_label), mut sources)| {
                sources.sort_by(|a, b| a.1.cmp(&b.1));
                SharedTargetGroup {
                    target_id,
                    target_label,
                    relation: label_name.to_string(),
                    sources,
                }
            })
            .collect();
        out.sort_by_key(|a| std::cmp::Reverse(a.sources.len()));
        Ok(out)
    }

    pub(crate) async fn pg_relation_counts_for_tag_as_of(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<(Option<RelationCount>, Vec<RelationCount>)> {
        let members = self.tag_member_orientations(namespace, label_id).await?;
        if members.is_empty() {
            return Ok((None, Vec::new()));
        }
        let rel_ids: Vec<String> = members.keys().cloned().collect();
        let at = normalize_optional_timestamp(as_of)?;
        let statuses = if at.is_some() {
            vec!["confirmed".to_string(), "superseded".to_string()]
        } else {
            vec!["confirmed".to_string()]
        };
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT e.src, e.dst, e.rel_id, r.label
                 FROM edge_resolved e
                 JOIN node ns ON ns.id = e.src AND ns.deleted_at IS NULL
                 JOIN node nd ON nd.id = e.dst AND nd.deleted_at IS NULL
                 JOIN node r  ON r.id  = e.rel_id
                 WHERE e.namespace = $1 AND e.status = ANY($2) AND e.rel_id = ANY($3)
                   AND ($4::text IS NULL OR ((e.valid_from IS NULL OR e.valid_from <= $4) AND (e.valid_until IS NULL OR e.valid_until > $4)))",
                &[&namespace, &statuses, &rel_ids, &at],
            )
            .await
            .map_err(pg_err)?;

        let mut total_edges = 0usize;
        let mut total_srcs: HashSet<String> = HashSet::new();
        let mut total_dsts: HashSet<String> = HashSet::new();
        let mut per_rel: BTreeMap<String, (usize, HashSet<String>, HashSet<String>)> =
            BTreeMap::new();

        for r in rows {
            let src_id: String = r.get(0);
            let dst_id: String = r.get(1);
            let rel_id: String = r.get(2);
            let r_lbl = normalize_label(&r.get::<_, String>(3));
            let orient = members.get(&rel_id).map(String::as_str).unwrap_or("forward");
            let flipped = (orient == "flipped") ^ query_flipped;
            let (s, d) = if flipped {
                (dst_id, src_id)
            } else {
                (src_id, dst_id)
            };
            total_edges += 1;
            total_srcs.insert(s.clone());
            total_dsts.insert(d.clone());
            let e = per_rel.entry(r_lbl).or_default();
            e.0 += 1;
            e.1.insert(s);
            e.2.insert(d);
        }

        let agg = if total_edges > 0 {
            Some(RelationCount {
                relation: label_name.to_string(),
                edge_count: total_edges,
                distinct_sources: total_srcs.len(),
                distinct_targets: total_dsts.len(),
            })
        } else {
            None
        };
        let mut breakdown: Vec<RelationCount> = per_rel
            .into_iter()
            .map(|(relation, (edge_count, s, d))| RelationCount {
                relation,
                edge_count,
                distinct_sources: s.len(),
                distinct_targets: d.len(),
            })
            .collect();
        breakdown.sort_by_key(|a| std::cmp::Reverse(a.edge_count));
        Ok((agg, breakdown))
    }

    pub(crate) async fn pg_nodes_missing_relation_for_tag_as_of(
        &self,
        namespace: &str,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>> {
        let members = self.tag_member_orientations(namespace, label_id).await?;
        let candidates = self.pg_list_nodes_by_kind(namespace, kind, 50_000).await?;
        if members.is_empty() {
            return Ok(candidates);
        }
        let rel_ids: Vec<String> = members.keys().cloned().collect();
        let at = normalize_optional_timestamp(as_of)?;
        let statuses = if at.is_some() {
            vec!["confirmed".to_string(), "superseded".to_string()]
        } else {
            vec!["confirmed".to_string()]
        };
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT e.src, e.dst, e.rel_id
                 FROM edge_resolved e
                 WHERE e.namespace = $1 AND e.status = ANY($2) AND e.rel_id = ANY($3)
                   AND ($4::text IS NULL OR ((e.valid_from IS NULL OR e.valid_from <= $4) AND (e.valid_until IS NULL OR e.valid_until > $4)))",
                &[&namespace, &statuses, &rel_ids, &at],
            )
            .await
            .map_err(pg_err)?;

        let mut covered: HashSet<String> = HashSet::new();
        for r in rows {
            let src: String = r.get(0);
            let dst: String = r.get(1);
            let rel_id: String = r.get(2);
            let orient = members.get(&rel_id).map(String::as_str).unwrap_or("forward");
            let flipped = (orient == "flipped") ^ query_flipped;
            let (eff_src, eff_dst) = if flipped { (dst, src) } else { (src, dst) };
            if outgoing {
                covered.insert(eff_src);
            } else {
                covered.insert(eff_dst);
            }
        }
        Ok(candidates
            .into_iter()
            .filter(|n| {
                n.id.as_deref()
                    .map(|id| !covered.contains(id))
                    .unwrap_or(false)
            })
            .collect())
    }
}
