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
    matches_prop_filters, normalize_layer_name, EntityConnectivity, Hit, HitSource, Node,
    RecallMode, RecallOpts, RelationCount, SharedTargetGroup,
};
use crate::search::text::fts_query;
use crate::search::RRF_K;
use crate::temporal::{is_valid_at, normalize_optional_timestamp, normalize_timestamp, now_utc_iso};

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

    async fn pg_bitemporal_filter_hits(
        client: &tokio_postgres::Client,
        namespace: &str,
        raw_hits: Vec<Hit>,
        opts: &RecallOpts,
        as_of_norm: Option<&str>,
        known_at_norm: Option<&str>,
    ) -> Result<Vec<Hit>> {
        let layers_opt = norm_layers_opt(opts.layers.as_deref());
        let mut out: Vec<Hit> = Vec::with_capacity(opts.limit);
        let mut seen: HashSet<String> = HashSet::new();
        for h in raw_hits {
            let cid: String = if let Some(t_tx) = known_at_norm {
                client
                    .query_opt(
                        "SELECT canonical_id FROM node_alias WHERE alias_id = $1 AND created_at <= $2",
                        &[&h.id, &t_tx],
                    )
                    .await
                    .map_err(pg_err)?
                    .map(|r| r.get(0))
                    .unwrap_or_else(|| h.id.clone())
            } else {
                h.id.clone()
            };
            if !seen.insert(cid.clone()) {
                continue;
            }
            let Some(node) = Self::pg_get_node_at_norm(
                client,
                namespace,
                &cid,
                as_of_norm,
                known_at_norm,
                false,
            )
            .await?
            else {
                continue;
            };
            if let Some(k) = &opts.kind {
                if !node.kind.eq_ignore_ascii_case(k) {
                    continue;
                }
            } else if matches!(node.kind.as_str(), "relation" | "label" | "summary") {
                continue;
            }
            if let Some(ref ls) = layers_opt {
                if !ls.iter().any(|l| l == &node.layer) {
                    continue;
                }
            }
            let rank = (out.len() + 1) as u32;
            out.push(Hit {
                id: cid,
                label: node.label,
                kind: node.kind,
                rank,
                rrf: h.rrf,
                via: h.via,
                p_relevant: None,
            });
            if out.len() >= opts.limit {
                break;
            }
        }
        Ok(out)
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
        let as_of_norm = normalize_optional_timestamp(opts.as_of.as_deref())?;
        let known_at_norm = normalize_optional_timestamp(opts.known_at.as_deref())?;
        let is_bitemporal = as_of_norm.is_some() || known_at_norm.is_some();

        let client = self.client().await?;
        let lim = if is_bitemporal {
            (opts.limit.saturating_mul(5)).clamp(50, 500) as i64
        } else {
            opts.limit.clamp(1, 500) as i64
        };
        let kind_opt = if is_bitemporal { None } else { opts.kind.as_deref() };
        let layers_opt = norm_layers_opt(opts.layers.as_deref());
        if let Some(ref ls) = layers_opt {
            if ls.is_empty() {
                return Ok(Vec::new());
            }
        }
        let sql_layers = if is_bitemporal { None } else { layers_opt.clone() };

        let rows = if known_at_norm.is_some() {
            client
                .query(
                    "WITH q AS (SELECT to_tsquery('simple', $1) AS tsq)
                     SELECT n.id, n.label, n.kind,
                            ROW_NUMBER() OVER (ORDER BY ts_rank_cd(n.search_tsv, q.tsq) DESC, n.id ASC) AS rk
                     FROM node n
                     CROSS JOIN q
                     WHERE n.namespace = $2 AND n.deleted_at IS NULL AND n.search_tsv @@ q.tsq
                     ORDER BY rk ASC
                     LIMIT $3",
                    &[&tsq, &namespace, &lim],
                )
                .await
                .map_err(pg_err)?
        } else {
            client
                .query(
                    "WITH q AS (SELECT to_tsquery('simple', $1) AS tsq),
                          ranked AS (
                            SELECT COALESCE(na.canonical_id, n.id) AS cid,
                                   MAX(ts_rank_cd(n.search_tsv, q.tsq)) AS best_rank
                            FROM node n
                            LEFT JOIN node_alias na ON na.alias_id = n.id
                            JOIN node cn ON cn.id = COALESCE(na.canonical_id, n.id)
                            CROSS JOIN q
                            WHERE n.namespace = $2
                              AND n.deleted_at IS NULL
                              AND cn.deleted_at IS NULL
                              AND n.search_tsv @@ q.tsq
                              AND (($3::text IS NULL AND cn.kind NOT IN ('relation', 'label', 'summary')) OR LOWER(cn.kind) = LOWER($3))
                              AND ($4::text[] IS NULL OR cn.layer = ANY($4))
                            GROUP BY cid
                          )
                     SELECT cn.id, cn.label, cn.kind,
                            ROW_NUMBER() OVER (ORDER BY r.best_rank DESC, cn.id ASC) AS rk
                     FROM ranked r
                     JOIN node cn ON cn.id = r.cid
                     ORDER BY rk ASC
                     LIMIT $5",
                    &[&tsq, &namespace, &kind_opt, &sql_layers, &lim],
                )
                .await
                .map_err(pg_err)?
        };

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

        if is_bitemporal {
            if let Some(t_tx) = known_at_norm.as_deref() {
                let q_tokens: Vec<String> = query
                    .split(|c: char| !c.is_alphanumeric())
                    .map(|t| t.trim().to_ascii_lowercase())
                    .filter(|t| t.len() >= 2)
                    .collect();
                if !q_tokens.is_empty() {
                    let existing: HashSet<String> = hits.iter().map(|h| h.id.clone()).collect();
                    let extra_rows = client
                        .query(
                            "SELECT id FROM node
                             WHERE namespace = $1 AND created_at <= $2
                               AND (deleted_at IS NOT NULL OR updated_at > $2)",
                            &[&namespace, &t_tx],
                        )
                        .await
                        .map_err(pg_err)?;
                    for er in extra_rows {
                        let eid: String = er.get(0);
                        if existing.contains(&eid) {
                            continue;
                        }
                        if let Some(node) = Self::pg_get_node_at_norm(
                            &client,
                            namespace,
                            &eid,
                            as_of_norm.as_deref(),
                            Some(t_tx),
                            false,
                        )
                        .await?
                        {
                            let hay = format!("{} {}", node.label, node.body).to_ascii_lowercase();
                            if q_tokens.iter().any(|tok| hay.contains(tok)) {
                                let rank = (hits.len() + 1) as u32;
                                hits.push(Hit {
                                    id: eid,
                                    label: node.label,
                                    kind: node.kind,
                                    rank,
                                    rrf: 1.0 / (RRF_K + rank as f32),
                                    via: HitSource::Text,
                                    p_relevant: None,
                                });
                            }
                        }
                    }
                }
            }
            hits = Self::pg_bitemporal_filter_hits(
                &client,
                namespace,
                hits,
                opts,
                as_of_norm.as_deref(),
                known_at_norm.as_deref(),
            )
            .await?;
        }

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
        let as_of_norm = normalize_optional_timestamp(opts.as_of.as_deref())?;
        let known_at_norm = normalize_optional_timestamp(opts.known_at.as_deref())?;
        let is_bitemporal = as_of_norm.is_some() || known_at_norm.is_some();
        let client = self.client().await?;
        let lim = if is_bitemporal {
            (opts.limit.saturating_mul(5)).clamp(50, 500) as i64
        } else {
            opts.limit.clamp(1, 500) as i64
        };
        let kind_opt = opts.kind.as_deref();
        let layers_opt = norm_layers_opt(opts.layers.as_deref());
        if let Some(ref ls) = layers_opt {
            if ls.is_empty() {
                return Ok(Vec::new());
            }
        }
        let qv = Vector::from(query_vec.to_vec());

        // Vector arm (grouped by canonical node BEFORE LIMIT, requiring active canonical node)
        let vec_rows = client
            .query(
                "WITH vec_raw AS (
                   SELECT COALESCE(na.canonical_id, n.id) AS cid,
                          MIN(v.embedding <=> $1) AS best_dist
                   FROM node_vec v
                   JOIN node n ON n.id = v.node_id
                   LEFT JOIN node_alias na ON na.alias_id = n.id
                   JOIN node cn ON cn.id = COALESCE(na.canonical_id, n.id)
                   WHERE n.namespace = $2
                     AND n.deleted_at IS NULL
                     AND cn.deleted_at IS NULL
                     AND (($3::text IS NULL AND cn.kind NOT IN ('relation', 'label', 'summary')) OR LOWER(cn.kind) = LOWER($3))
                     AND ($4::text[] IS NULL OR cn.layer = ANY($4))
                   GROUP BY cid
                 )
                 SELECT cn.id, cn.label, cn.kind,
                        ROW_NUMBER() OVER (ORDER BY vr.best_dist ASC, cn.id ASC) AS rk
                 FROM vec_raw vr
                 JOIN node cn ON cn.id = vr.cid
                 ORDER BY rk ASC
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

        // Text arm (when Hybrid, grouped by canonical node BEFORE LIMIT)
        if matches!(opts.mode, RecallMode::Hybrid) {
            let tsq = pg_or_tsquery(query);
            if !tsq.is_empty() {
                let text_rows = client
                    .query(
                        "WITH q AS (SELECT to_tsquery('simple', $1) AS tsq),
                              text_raw AS (
                                SELECT COALESCE(na.canonical_id, n.id) AS cid,
                                       MAX(ts_rank_cd(n.search_tsv, q.tsq)) AS best_rank
                                FROM node n
                                LEFT JOIN node_alias na ON na.alias_id = n.id
                                JOIN node cn ON cn.id = COALESCE(na.canonical_id, n.id)
                                CROSS JOIN q
                                WHERE n.namespace = $2
                                  AND n.deleted_at IS NULL
                                  AND cn.deleted_at IS NULL
                                  AND n.search_tsv @@ q.tsq
                                  AND (($3::text IS NULL AND cn.kind NOT IN ('relation', 'label', 'summary')) OR LOWER(cn.kind) = LOWER($3))
                                  AND ($4::text[] IS NULL OR cn.layer = ANY($4))
                                GROUP BY cid
                              )
                         SELECT cn.id, cn.label, cn.kind,
                                ROW_NUMBER() OVER (ORDER BY tr.best_rank DESC, cn.id ASC) AS rk
                         FROM text_raw tr
                         JOIN node cn ON cn.id = tr.cid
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

        if is_bitemporal {
            hits = Self::pg_bitemporal_filter_hits(
                &client,
                namespace,
                hits,
                opts,
                as_of_norm.as_deref(),
                known_at_norm.as_deref(),
            )
            .await?;
        }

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
        if let Some(raw_ka) = opts.known_at.as_deref() {
            let t_tx = normalize_timestamp(raw_ka)?;
            return self.pg_expand_bitemporal(namespace, opts, decay, &t_tx).await;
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

        let time_check: Option<String> = match (&as_of, opts.include_expired) {
            (Some(ts), _) => Some(ts.clone()),
            (None, false) => Some(now_utc_iso()),
            (None, true) => None,
        };

        // Resolve any aliased seed IDs to canonical IDs and load active, valid seed nodes
        let seed_rows = client
            .query(
                "SELECT DISTINCT cn.id, cn.label, cn.kind, cn.layer
                 FROM node n
                 LEFT JOIN node_alias na ON na.alias_id = n.id
                 JOIN node cn ON cn.id = COALESCE(na.canonical_id, n.id)
                 WHERE n.namespace = $1 AND n.id = ANY($2)
                   AND n.deleted_at IS NULL AND cn.deleted_at IS NULL
                   AND ($3::text[] IS NULL OR cn.layer = ANY($3))
                   AND ($4::text IS NULL OR ((cn.valid_from IS NULL OR cn.valid_from <= $4) AND (cn.valid_until IS NULL OR cn.valid_until > $4)))",
                &[&namespace, &opts.seeds, &layers_opt, &time_check],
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
        if opts.include_proposed {
            allowed_statuses.push("tentative".to_string());
            allowed_statuses.push("proposed".to_string());
        } else if allow_tentative {
            allowed_statuses.push("tentative".to_string());
        }
        if as_of.is_some() {
            allowed_statuses.push("superseded".to_string());
        }
        let via_opt: Option<&[String]> = opts
            .via
            .as_deref()
            .filter(|v| !v.is_empty());

        let mut edge_clauses: Vec<String> = vec![
            "e.namespace = $1".to_string(),
            "e.status = ANY($2)".to_string(),
            "(e.src <> e.dst OR e.raw_src = e.raw_dst)".to_string(),
            "($3::text IS NULL OR (
                (e.valid_from IS NULL OR e.valid_from <= $3) AND (e.valid_until IS NULL OR e.valid_until > $3)
                AND (ns.valid_from IS NULL OR ns.valid_from <= $3) AND (ns.valid_until IS NULL OR ns.valid_until > $3)
                AND (nd.valid_from IS NULL OR nd.valid_from <= $3) AND (nd.valid_until IS NULL OR nd.valid_until > $3)
             ))".to_string(),
            "($4::text[] IS NULL OR (e.layer = ANY($4) AND ns.layer = ANY($4) AND nd.layer = ANY($4)))".to_string(),
        ];
        let mut edge_params: Vec<super::nodes::PgParam> = vec![
            super::nodes::PgParam::Text(namespace.to_string()),
            super::nodes::PgParam::TextVec(allowed_statuses),
            super::nodes::PgParam::OptText(time_check),
            super::nodes::PgParam::OptTextVec(layers_opt.clone()),
        ];
        super::nodes::append_pg_prop_filters(
            "e.props",
            &opts.edge_props,
            &mut edge_clauses,
            &mut edge_params,
        )?;
        let edge_sql = format!(
            "SELECT e.id, e.src, e.dst, e.rel_id, e.weight, e.judge_p, e.status,
                    e.created_at, e.valid_from, e.valid_until, e.layer,
                    ns.label, ns.kind, ns.layer,
                    nd.label, nd.kind, nd.layer,
                    e.props
             FROM edge_resolved e
             JOIN node ns ON ns.id = e.src AND ns.deleted_at IS NULL
             JOIN node nd ON nd.id = e.dst AND nd.deleted_at IS NULL
             WHERE {}",
            edge_clauses.join(" AND ")
        );
        let edge_refs: Vec<&(dyn tokio_postgres::types::ToSql + Sync)> = edge_params
            .iter()
            .map(super::nodes::PgParam::as_tosql)
            .collect();
        let raw_edges = client.query(&edge_sql, &edge_refs).await.map_err(pg_err)?;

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
            props: Option<serde_json::Value>,
        }

        let mut all_edges: Vec<EdgeInfo> = Vec::new();
        let mut adj: HashMap<String, Vec<String>> = HashMap::new();

        for r in raw_edges {
            let status: String = r.get(6);
            let judge_p: Option<f64> = r.get(5);
            if (status == "tentative" || status == "proposed") && !opts.include_proposed {
                if status == "tentative" && allow_tentative {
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
                    props: r.get(17),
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
                    props: e.props.clone(),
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

    async fn pg_expand_bitemporal(
        &self,
        namespace: &str,
        opts: &ExpandOpts,
        decay: &Decay,
        t_tx: &str,
    ) -> Result<Subgraph> {
        let as_of_norm = normalize_optional_timestamp(opts.as_of.as_deref())?;
        let is_point_in_time = as_of_norm.is_some();
        let valid_cutoff: Option<&str> = match (&as_of_norm, opts.include_expired) {
            (Some(ts), _) => Some(ts.as_str()),
            (None, false) => Some(t_tx),
            (None, true) => None,
        };
        let layers_opt = norm_layers_opt(opts.layers.as_deref());
        if let Some(ref ls) = layers_opt {
            if ls.is_empty() {
                return Ok(Subgraph::default());
            }
        }
        let min_p_val: Option<f64> = if opts.include_proposed || opts.strict_confirmed {
            None
        } else {
            opts.min_tentative_p.map(|p| p as f64)
        };
        let client = self.client().await?;
        let mut node_cache: HashMap<String, Option<Node>> = HashMap::new();

        let mut seed_ids: Vec<String> = Vec::new();
        let mut seen_seed: HashSet<String> = HashSet::new();
        for s in &opts.seeds {
            let cid: String = client
                .query_opt(
                    "SELECT canonical_id FROM node_alias WHERE alias_id = $1 AND created_at <= $2",
                    &[s, &t_tx],
                )
                .await
                .map_err(pg_err)?
                .map(|r| r.get(0))
                .unwrap_or_else(|| s.clone());
            if !node_cache.contains_key(&cid) {
                let n = Self::pg_get_node_at_norm(
                    &client,
                    namespace,
                    &cid,
                    valid_cutoff,
                    Some(t_tx),
                    false,
                )
                .await?;
                node_cache.insert(cid.clone(), n);
            }
            if let Some(Some(n)) = node_cache.get(&cid) {
                if layers_opt
                    .as_ref()
                    .is_none_or(|ls| ls.iter().any(|l| l == &n.layer))
                    && seen_seed.insert(cid.clone())
                {
                    seed_ids.push(cid);
                }
            }
        }
        if seed_ids.is_empty() {
            return Ok(Subgraph::default());
        }

        let via_set: Option<HashSet<String>> = opts
            .via
            .as_ref()
            .filter(|v| !v.is_empty())
            .map(|v| v.iter().cloned().collect());

        let inverses: HashMap<String, Vec<String>> = if opts.follow_inverses {
            let mut inv_map: HashMap<String, Vec<String>> = HashMap::new();
            let rows = client
                .query(
                    "SELECT ri.rel_a, ri.rel_b FROM relation_inverse ri
                     JOIN node n ON n.id = ri.rel_a
                     WHERE n.namespace = $1 AND ri.created_at <= $2",
                    &[&namespace, &t_tx],
                )
                .await
                .map_err(pg_err)?;
            for r in rows {
                let a: String = r.get(0);
                let b: String = r.get(1);
                inv_map.entry(a.clone()).or_default().push(b.clone());
                inv_map.entry(b).or_default().push(a);
            }
            inv_map
        } else {
            HashMap::new()
        };

        let status_ok = |st: &str, jp: Option<f64>| -> bool {
            if opts.include_proposed {
                matches!(st, "confirmed" | "tentative" | "proposed")
                    || (is_point_in_time && st == "superseded")
            } else if let Some(mp) = min_p_val {
                st == "confirmed"
                    || (is_point_in_time && st == "superseded")
                    || (st == "tentative" && jp.is_some_and(|p| p >= mp))
            } else {
                st == "confirmed" || (is_point_in_time && st == "superseded")
            }
        };

        let raw_edges = super::edges::pg_reconstruct_edges_at(&client, namespace, t_tx).await?;
        let mut eligible = Vec::new();
        for e in raw_edges {
            if !status_ok(&e.status, e.judge_p) {
                continue;
            }
            if let Some(vc) = valid_cutoff {
                if !is_valid_at(e.valid_from.as_deref(), e.valid_until.as_deref(), vc) {
                    continue;
                }
            }
            if let Some(ref ls) = layers_opt {
                if !ls.iter().any(|l| l == &e.layer) {
                    continue;
                }
            }
            if !matches_prop_filters(e.props.as_ref(), &opts.edge_props)? {
                continue;
            }
            for nid in [&e.src, &e.dst] {
                if !node_cache.contains_key(nid) {
                    let n = Self::pg_get_node_at_norm(
                        &client,
                        namespace,
                        nid,
                        valid_cutoff,
                        Some(t_tx),
                        false,
                    )
                    .await?;
                    node_cache.insert(nid.clone(), n);
                }
            }
            let Some(Some(sn)) = node_cache.get(&e.src) else { continue };
            let Some(Some(dn)) = node_cache.get(&e.dst) else { continue };
            if let Some(ref ls) = layers_opt {
                if !ls.iter().any(|l| l == &sn.layer) || !ls.iter().any(|l| l == &dn.layer) {
                    continue;
                }
            }
            eligible.push(e);
        }

        let mut adj: HashMap<String, Vec<String>> = HashMap::new();
        for e in &eligible {
            let fwd_ok = via_set.as_ref().is_none_or(|vs| vs.contains(&e.rel_id));
            if fwd_ok {
                adj.entry(e.src.clone()).or_default().push(e.dst.clone());
                if opts.bidirectional {
                    adj.entry(e.dst.clone()).or_default().push(e.src.clone());
                }
            }
            if opts.follow_inverses {
                if let Some(invs) = inverses.get(&e.rel_id) {
                    if via_set
                        .as_ref()
                        .is_none_or(|vs| invs.iter().any(|inv| vs.contains(inv)))
                    {
                        adj.entry(e.dst.clone()).or_default().push(e.src.clone());
                    }
                }
            }
        }

        let mut depth_map: HashMap<String, u32> = HashMap::new();
        let mut queue: VecDeque<(String, u32)> = VecDeque::new();
        for sid in &seed_ids {
            depth_map.insert(sid.clone(), 0);
            queue.push_back((sid.clone(), 0));
        }
        while let Some((cur, d)) = queue.pop_front() {
            if d >= opts.hops as u32 {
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

        let mut reached: Vec<(String, u32)> = depth_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        reached.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let nodes: Vec<SubgraphNode> = reached
            .iter()
            .filter_map(|(id, depth)| {
                let n = node_cache.get(id).and_then(|o| o.as_ref())?;
                Some(SubgraphNode {
                    id: id.clone(),
                    label: n.label.clone(),
                    kind: n.kind.clone(),
                    depth: *depth,
                    layer: n.layer.clone(),
                })
            })
            .collect();

        let mut edges: Vec<SubgraphEdge> = eligible
            .into_iter()
            .filter(|e| depth_map.contains_key(&e.src) && depth_map.contains_key(&e.dst))
            .map(|e| {
                let score = decay_score(&e.status, e.judge_p, e.weight, &e.created_at, decay);
                SubgraphEdge {
                    id: e.id,
                    src: e.src,
                    dst: e.dst,
                    rel_id: e.rel_id,
                    weight: e.weight,
                    judge_p: e.judge_p,
                    status: e.status,
                    score,
                    source_count: e.source_count,
                    valid_from: e.valid_from,
                    valid_until: e.valid_until,
                    layer: e.layer,
                    props: e.props,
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
            known_at: opts.known_at.clone(),
            include_expired: false,
            layers: opts.layers.clone(),
            edge_props: Vec::new(),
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
                "SELECT DISTINCT e.dst, nd.label, r.label, e.src, ns.label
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
                "SELECT DISTINCT LOWER(BTRIM(r.label)), e.src, e.dst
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
