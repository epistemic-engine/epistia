//! Hybrid / lexical / vector recall, graph expansion, PPR, and bi-temporal search paths.

use rusqlite::{Connection, OptionalExtension};

use crate::error::{Error, Result};
use crate::graph::{self, Decay, ExpandOpts, Subgraph, SubgraphEdge, SubgraphNode};
use crate::model::{
    matches_prop_filters, normalize_layer_name, validate_prop_path, EdgeFilter, EdgeStatus, Hit,
    HitSource, Node, NodeFilter, NodeOrder, RecallMode, RecallOpts, ResolvedEdgeRow, DEFAULT_LAYER,
};
use crate::search::{self, hybrid, text};

use super::{
    cosine_from_blob, hit_row, json_scalar_to_sql, node_vec_exists, normalize_label,
    parse_props_col, ReconstructedEdge, SqliteStore, CH_EDGE_TRAVERSAL, CH_RECALL, CH_TAG,
    CH_TRAVERSAL,
};

impl SqliteStore {
    // -- search ---------------------------------------------------------------

    /// Text-only arm (no embedder needed, D18). Hybrid/semantic modes need a
    /// query vector — use `recall_vectorized`.
    pub fn recall(&self, namespace: &str, query: &str, opts: &RecallOpts) -> Result<Vec<Hit>> {
        match opts.mode {
            RecallMode::TextOnly => self.recall_text(namespace, query, opts),
            _ => Err(Error::NoEmbedder),
        }
    }

    /// Post-filter and reconstruct recall candidates at `(opts.as_of, opts.known_at)` (Correction #6).
    /// Resolves `node_alias` links with `created_at <= t_tx`, reconstructs node state via `node_version`,
    /// excludes nodes created after `t_tx` or soft-deleted at `t_tx`, and checks `[valid_from, valid_until)` at `as_of`.
    fn bitemporal_filter_hits_conn(
        conn: &Connection,
        namespace: &str,
        raw_hits: Vec<Hit>,
        opts: &RecallOpts,
        as_of_norm: Option<&str>,
        known_at_norm: Option<&str>,
    ) -> Result<Vec<Hit>> {
        let layer_list: Vec<String> = opts
            .layers
            .as_ref()
            .map(|ls| ls.iter().map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default();
        let mut out: Vec<Hit> = Vec::with_capacity(opts.limit);
        let mut seen = std::collections::HashSet::new();
        for h in raw_hits {
            // Re-resolve canonical id as of `known_at` (if set) so future aliases do not apply.
            let cid: String = if let Some(t_tx) = known_at_norm {
                conn.query_row(
                    "SELECT COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = ?1 AND created_at <= ?2), ?1)",
                    rusqlite::params![&h.id, t_tx],
                    |r| r.get(0),
                )
                .unwrap_or_else(|_| h.id.clone())
            } else {
                h.id.clone()
            };
            if !seen.insert(cid.clone()) {
                continue;
            }
            let Some(node) = Self::get_node_at_norm(conn, namespace, &cid, as_of_norm, known_at_norm, false)? else {
                continue;
            };
            if let Some(k) = &opts.kind {
                if node.kind != *k {
                    continue;
                }
            } else if matches!(node.kind.as_str(), "relation" | "label" | "summary") {
                continue;
            }
            if !layer_list.is_empty() && !layer_list.iter().any(|l| l == &node.layer) {
                continue;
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

    pub fn recall_text(&self, namespace: &str, query: &str, opts: &RecallOpts) -> Result<Vec<Hit>> {
        let match_expr = text::fts_query(query);
        if match_expr.is_empty() {
            return Ok(Vec::new());
        }
        let as_of_norm = crate::temporal::normalize_optional_timestamp(opts.as_of.as_deref())?;
        let known_at_norm =
            crate::temporal::normalize_optional_timestamp(opts.known_at.as_deref())?;
        let is_bitemporal = as_of_norm.is_some() || known_at_norm.is_some();

        let conn = self.conn();
        // Namespace and optional layer filter run BEFORE ranking/limit (v0.11).
        let mut next_param = 4usize;
        let kind_clause = if is_bitemporal {
            String::new()
        } else if opts.kind.is_some() {
            let kp = next_param;
            next_param += 1;
            format!("AND cn.kind = ?{kp}")
        } else {
            "AND cn.kind NOT IN ('relation', 'label', 'summary')".to_string()
        };
        let layer_list: Vec<String> = opts
            .layers
            .as_ref()
            .map(|ls| ls.iter().map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default();
        let layer_clause = if !is_bitemporal && !layer_list.is_empty() {
            let ph = graph::placeholders_from(layer_list.len(), next_param);
            format!("AND cn.layer IN ({ph})")
        } else {
            String::new()
        };
        let sql = if known_at_norm.is_some() {
            // Under `known_at`, do NOT collapse aliases in SQL (an alias may have been created after `known_at`).
            "WITH fts_raw AS MATERIALIZED (
               SELECT n.id AS cid, bm25(node_fts) AS score
               FROM node_fts f
               JOIN node n ON n.rowid = f.rowid
               WHERE node_fts MATCH ?1 AND n.namespace = ?2 AND n.deleted_at IS NULL
             )
             SELECT n.id, n.label, n.kind
             FROM fts_raw r
             JOIN node n ON n.id = r.cid
             ORDER BY r.score ASC, n.id ASC
             LIMIT ?3"
                .to_string()
        } else {
            format!(
                "WITH fts_raw AS MATERIALIZED (
                   SELECT COALESCE(na.canonical_id, n.id) AS cid, bm25(node_fts) AS score
                   FROM node_fts f
                   JOIN node n ON n.rowid = f.rowid
                   LEFT JOIN node_alias na ON na.alias_id = n.id
                   JOIN node cn ON cn.id = COALESCE(na.canonical_id, n.id)
                   WHERE node_fts MATCH ?1 AND n.namespace = ?2 AND n.deleted_at IS NULL AND cn.deleted_at IS NULL {kind_clause} {layer_clause}
                 ),
                 ranked AS (
                   SELECT cid, MIN(score) AS best_score
                   FROM fts_raw
                   GROUP BY cid
                 )
                 SELECT cn.id, cn.label, cn.kind
                 FROM ranked r
                 JOIN node cn ON cn.id = r.cid
                 ORDER BY r.best_score ASC, cn.id ASC
                 LIMIT ?3"
            )
        };
        let lim = if is_bitemporal {
            (opts.limit.saturating_mul(5)).clamp(50, 500) as i64
        } else {
            opts.limit as i64
        };
        let mut params: Vec<&dyn rusqlite::ToSql> = vec![&match_expr, &namespace, &lim];
        if !is_bitemporal {
            if let Some(kind) = &opts.kind {
                params.push(kind);
            }
            for l in &layer_list {
                params.push(l);
            }
        }
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params.as_slice(), hit_row)?;
        let mut hits = Vec::new();
        for (i, row) in rows.enumerate() {
            let (id, label, kind) = row?;
            let rank = (i + 1) as u32;
            hits.push(Hit {
                id, label, kind, rank,
                rrf: 1.0 / (search::RRF_K + rank as f32),
                via: HitSource::Text,
                p_relevant: None,
            });
        }
        drop(stmt);

        if is_bitemporal {
            // Under `known_at`, also rescue nodes that were active at `t_tx` (created_at <= t_tx)
            // and later soft-deleted or edited so their historical label/body matches the query terms
            // in ONE batched SQL query (zero N+1 roundtrips).
            if let Some(t_tx) = known_at_norm.as_deref() {
                let q_tokens: Vec<String> = query
                    .split(|c: char| !c.is_alphanumeric())
                    .map(|t| t.trim().to_ascii_lowercase())
                    .filter(|t| t.len() >= 2)
                    .collect();
                if !q_tokens.is_empty() {
                    let existing_ids: std::collections::HashSet<String> =
                        hits.iter().map(|h| h.id.clone()).collect();
                    let mut hstmt = conn.prepare(
                        "SELECT n.id,
                                COALESCE(nv.kind, n.kind) AS kind,
                                COALESCE(nv.label, n.label) AS label,
                                COALESCE(nv.body, n.body) AS body,
                                CASE WHEN n.updated_at <= ?2 THEN n.deleted_at ELSE nv.deleted_at END AS del_at,
                                CASE WHEN n.updated_at <= ?2 THEN n.valid_from ELSE nv.valid_from END AS vf,
                                CASE WHEN n.updated_at <= ?2 THEN n.valid_until ELSE nv.valid_until END AS vu
                         FROM node n
                         LEFT JOIN node_version nv
                           ON n.updated_at > ?2
                          AND nv.id = COALESCE(
                                (SELECT v1.id FROM node_version v1
                                 WHERE v1.node_id = n.id AND v1.namespace = ?1 AND v1.tx_from <= ?2 AND v1.tx_until > ?2
                                 ORDER BY v1.version_num DESC LIMIT 1),
                                (SELECT v2.id FROM node_version v2
                                 WHERE v2.node_id = n.id AND v2.namespace = ?1
                                 ORDER BY v2.version_num ASC LIMIT 1)
                              )
                         WHERE n.namespace = ?1 AND n.created_at <= ?2
                           AND (n.deleted_at IS NOT NULL OR n.updated_at > ?2)",
                    )?;
                    let hist_rows = hstmt.query_map(rusqlite::params![namespace, t_tx], |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?,
                            r.get::<_, Option<String>>(4)?,
                            r.get::<_, Option<String>>(5)?,
                            r.get::<_, Option<String>>(6)?,
                        ))
                    })?;
                    for hrow in hist_rows {
                        let (eid, kind, label, body, del_at, vf, vu) = hrow?;
                        if existing_ids.contains(&eid) || del_at.is_some() {
                            continue;
                        }
                        if let Some(t_valid) = as_of_norm.as_deref() {
                            if !crate::temporal::is_valid_at(vf.as_deref(), vu.as_deref(), t_valid) {
                                continue;
                            }
                        }
                        let hay = format!("{label} {body}").to_ascii_lowercase();
                        if q_tokens.iter().any(|tok| hay.contains(tok)) {
                            let rank = (hits.len() + 1) as u32;
                            hits.push(Hit {
                                id: eid,
                                label,
                                kind,
                                rank,
                                rrf: 1.0 / (search::RRF_K + rank as f32),
                                via: HitSource::Text,
                                p_relevant: None,
                            });
                        }
                    }
                }
            }
            hits = Self::bitemporal_filter_hits_conn(
                &conn,
                namespace,
                hits,
                opts,
                as_of_norm.as_deref(),
                known_at_norm.as_deref(),
            )?;
        }

        drop(conn);
        let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
        self.record_usage(&ids, CH_RECALL);
        if opts.kind.as_deref() == Some("label") {
            self.record_usage(&ids, CH_TAG);
        }
        if let Some(w) = opts.usage_weight {
            self.apply_usage_weight(&mut hits, w);
        }
        Ok(hits)
    }

    /// Fused (hybrid) or vector-only recall. The query vector comes from the
    /// embedder; supports optional `opts.layers` filtering before final limit.
    pub fn recall_vectorized(
        &self,
        namespace: &str,
        query: &str,
        query_vec: &[f32],
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        if matches!(opts.mode, RecallMode::TextOnly) {
            return self.recall_text(namespace, query, opts);
        }
        let as_of_norm = crate::temporal::normalize_optional_timestamp(opts.as_of.as_deref())?;
        let known_at_norm =
            crate::temporal::normalize_optional_timestamp(opts.known_at.as_deref())?;
        let is_bitemporal = as_of_norm.is_some() || known_at_norm.is_some();
        let match_expr = text::fts_query(query);
        let vec_json = serde_json::to_string(query_vec)
            .map_err(|e| Error::Embed(format!("query vector serialization: {e}")))?;
        let layer_list: Vec<String> = opts
            .layers
            .as_ref()
            .map(|ls| ls.iter().map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default();
        let sql_owned: String;
        let sql: &str = if layer_list.is_empty() {
            match opts.mode {
                RecallMode::Hybrid => hybrid::HYBRID,
                RecallMode::SemanticOnly => hybrid::SEMANTIC,
                RecallMode::TextOnly => unreachable!(),
            }
        } else {
            let lph = graph::placeholders_from(layer_list.len(), 6);
            sql_owned = match opts.mode {
                RecallMode::Hybrid => format!(
                    "WITH fts_raw AS MATERIALIZED (
                       SELECT COALESCE(na.canonical_id, n.id) AS cid, bm25(node_fts) AS score
                       FROM node_fts f
                       JOIN node n ON n.rowid = f.rowid
                       LEFT JOIN node_alias na ON na.alias_id = n.id
                       JOIN node cn ON cn.id = COALESCE(na.canonical_id, n.id)
                       WHERE node_fts MATCH ?1 AND n.namespace = ?3 AND n.deleted_at IS NULL AND cn.deleted_at IS NULL AND cn.layer IN ({lph})
                         AND ((?5 IS NULL AND cn.kind NOT IN ('relation', 'label', 'summary')) OR cn.kind = ?5)
                     ),
                     text_raw AS (
                       SELECT cid, MIN(score) AS best_score
                       FROM fts_raw
                       GROUP BY cid
                     ),
                     text_hits AS (
                       SELECT cid, ROW_NUMBER() OVER (ORDER BY best_score ASC, cid ASC) AS rk
                       FROM text_raw
                       ORDER BY best_score ASC, cid ASC
                       LIMIT 100
                     ),
                     vec_raw AS (
                       SELECT COALESCE(na.canonical_id, n.id) AS cid, MIN(v.distance) AS best_dist
                       FROM (
                         SELECT rowid, distance
                         FROM node_vec
                         WHERE embedding MATCH ?2 AND k = 100 AND namespace = ?3
                       ) v
                       JOIN node n ON n.rowid = v.rowid
                       LEFT JOIN node_alias na ON na.alias_id = n.id
                       JOIN node cn ON cn.id = COALESCE(na.canonical_id, n.id)
                       WHERE n.namespace = ?3 AND n.deleted_at IS NULL AND cn.deleted_at IS NULL AND cn.layer IN ({lph})
                         AND ((?5 IS NULL AND cn.kind NOT IN ('relation', 'label', 'summary')) OR cn.kind = ?5)
                       GROUP BY cid
                     ),
                     vec_hits AS (
                       SELECT cid, ROW_NUMBER() OVER (ORDER BY best_dist ASC, cid ASC) AS rk
                       FROM vec_raw
                       ORDER BY best_dist ASC, cid ASC
                       LIMIT 100
                     ),
                     fused AS (
                       SELECT cn.id, cn.label, cn.kind,
                              COALESCE(1.0/(60 + t.rk), 0) + COALESCE(1.0/(60 + v.rk), 0) AS rrf,
                              (t.cid IS NOT NULL) AS via_text, (v.cid IS NOT NULL) AS via_vec
                       FROM node cn
                       LEFT JOIN text_hits t ON t.cid = cn.id
                       LEFT JOIN vec_hits  v ON v.cid = cn.id
                       WHERE cn.namespace = ?3 AND cn.deleted_at IS NULL AND cn.layer IN ({lph}) AND (t.cid IS NOT NULL OR v.cid IS NOT NULL)
                         AND ((?5 IS NULL AND cn.kind NOT IN ('relation', 'label', 'summary')) OR cn.kind = ?5)
                     )
                     SELECT * FROM fused ORDER BY rrf DESC LIMIT ?4"
                ),
                RecallMode::SemanticOnly => format!(
                    "WITH vec_raw AS (
                       SELECT COALESCE(na.canonical_id, n.id) AS cid, MIN(v.distance) AS best_dist
                       FROM (
                         SELECT rowid, distance
                         FROM node_vec
                         WHERE embedding MATCH ?2 AND k = 100 AND namespace = ?3
                       ) v
                       JOIN node n ON n.rowid = v.rowid
                       LEFT JOIN node_alias na ON na.alias_id = n.id
                       JOIN node cn ON cn.id = COALESCE(na.canonical_id, n.id)
                       WHERE n.namespace = ?3 AND n.deleted_at IS NULL AND cn.deleted_at IS NULL AND cn.layer IN ({lph})
                         AND ((?5 IS NULL AND cn.kind NOT IN ('relation', 'label', 'summary')) OR cn.kind = ?5)
                       GROUP BY cid
                     ),
                     vec_hits AS (
                       SELECT cid, ROW_NUMBER() OVER (ORDER BY best_dist ASC, cid ASC) AS rk
                       FROM vec_raw
                       ORDER BY best_dist ASC, cid ASC
                       LIMIT 100
                     )
                     SELECT cn.id, cn.label, cn.kind, 1.0/(60 + v.rk) AS rrf, 0 AS via_text, 1 AS via_vec
                     FROM node cn
                     JOIN vec_hits v ON v.cid = cn.id
                     WHERE cn.namespace = ?3 AND cn.deleted_at IS NULL AND cn.layer IN ({lph})
                       AND ((?5 IS NULL AND cn.kind NOT IN ('relation', 'label', 'summary')) OR cn.kind = ?5)
                     ORDER BY rrf DESC LIMIT ?4"
                ),
                RecallMode::TextOnly => unreachable!(),
            };
            &sql_owned
        };
        let conn = self.conn();
        let mut stmt = conn.prepare(sql)?;
        let lim = if is_bitemporal {
            (opts.limit.saturating_mul(5)).clamp(50, 500) as i64
        } else {
            opts.limit as i64
        };
        let mut params: Vec<&dyn rusqlite::ToSql> =
            vec![&match_expr, &vec_json, &namespace, &lim, &opts.kind];
        for l in &layer_list {
            params.push(l);
        }
        let rows = stmt.query_map(
            params.as_slice(),
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, f64>(3)?,
                    r.get::<_, bool>(4)?,
                    r.get::<_, bool>(5)?,
                ))
            },
        )?;
        let mut hits = Vec::new();
        for (i, row) in rows.enumerate() {
            let (id, label, kind, rrf, via_text, via_vec) = row?;
            hits.push(Hit {
                id, label, kind,
                rank: (i + 1) as u32,
                rrf: rrf as f32,
                via: match (via_text, via_vec) {
                    (true, true) => HitSource::Both,
                    (true, false) => HitSource::Text,
                    _ => HitSource::Semantic,
                },
                p_relevant: None, // judge-sourced only (D38), Phase 4
            });
        }
        drop(stmt);
        if is_bitemporal {
            hits = Self::bitemporal_filter_hits_conn(
                &conn,
                namespace,
                hits,
                opts,
                as_of_norm.as_deref(),
                known_at_norm.as_deref(),
            )?;
        }
        drop(conn);
        let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
        self.record_usage(&ids, CH_RECALL);
        if opts.kind.as_deref() == Some("label") {
            self.record_usage(&ids, CH_TAG);
        }
        if let Some(w) = opts.usage_weight {
            self.apply_usage_weight(&mut hits, w);
        }
        Ok(hits)
    }

    // -- traversal --------------------------------------------------------------

    pub fn expand(&self, namespace: &str, opts: &ExpandOpts, decay: &Decay) -> Result<Subgraph> {
        if opts.seeds.is_empty() {
            return Ok(Subgraph::default());
        }
        if let Some(raw_ka) = opts.known_at.as_deref() {
            let t_tx = crate::temporal::normalize_timestamp(raw_ka)?;
            return self.expand_bitemporal(namespace, opts, decay, &t_tx);
        }
        let conn = self.conn();
        // Resolve any aliased seed IDs through `node_alias` to their canonical IDs so
        // callers passing either an alias ID or canonical ID walk the exact same subgraph.
        let mut resolved_seeds: Vec<String> = Vec::with_capacity(opts.seeds.len());
        let mut seen_seed = std::collections::HashSet::new();
        for s in &opts.seeds {
            let cid: String = conn
                .query_row(
                    "SELECT COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = ?1), ?1)",
                    [s],
                    |r| r.get(0),
                )
                .unwrap_or_else(|_| s.clone());
            if seen_seed.insert(cid.clone()) {
                resolved_seeds.push(cid);
            }
        }
        // Tag-aware `via`: if any `via` item matches a `kind='label'` tag (by id or
        // normalized label), expand it to its assigned relation node ids from `node_label`.
        let effective_opts = {
            let mut cloned = opts.clone();
            cloned.seeds = resolved_seeds;
            if let Some(via) = &opts.via {
                let mut expanded_via: Vec<String> = Vec::with_capacity(via.len());
                let mut seen_via = std::collections::HashSet::new();
                for item in via {
                    let norm = normalize_label(item);
                    let tag_id: Option<String> = conn
                        .query_row(
                            "SELECT id FROM node
                             WHERE namespace = ?1 AND kind = 'label'
                               AND (id = ?2 OR lower(trim(label)) = ?3)
                             LIMIT 1",
                            rusqlite::params![namespace, item, norm],
                            |r| r.get(0),
                        )
                        .optional()?;
                    if let Some(lid) = tag_id {
                        let mut st = conn.prepare(
                            "SELECT node_id FROM node_label WHERE namespace = ?1 AND label_id = ?2",
                        )?;
                        let rels: Vec<String> = st
                            .query_map(rusqlite::params![namespace, lid], |r| r.get(0))?
                            .collect::<std::result::Result<_, _>>()?;
                        if rels.is_empty() {
                            if seen_via.insert(item.clone()) {
                                expanded_via.push(item.clone());
                            }
                        } else {
                            for r in rels {
                                if seen_via.insert(r.clone()) {
                                    expanded_via.push(r);
                                }
                            }
                        }
                    } else if seen_via.insert(item.clone()) {
                        expanded_via.push(item.clone());
                    }
                }
                cloned.via = Some(expanded_via);
            }
            cloned
        };
        let is_point_in_time = effective_opts.as_of.is_some();
        let (sql, _last, has_ts, has_min_p, walk_prop_vals) = graph::walk_sql(&effective_opts)?;
        let walk_prop_sql: Vec<rusqlite::types::Value> = walk_prop_vals
            .iter()
            .map(json_scalar_to_sql)
            .collect::<Result<Vec<_>>>()?;
        let cutoff_ts: Option<String> = if has_ts {
            match &effective_opts.as_of {
                Some(raw) => Some(crate::temporal::normalize_timestamp(raw)?),
                None => Some(crate::temporal::now_utc_iso()),
            }
        } else {
            None
        };
        let min_p_val: Option<f64> = if has_min_p {
            effective_opts.min_tentative_p.map(|p| p as f64)
        } else {
            None
        };
        let layer_list: Vec<String> = effective_opts
            .layers
            .as_ref()
            .map(|ls| ls.iter().map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default();
        let hops = effective_opts.hops as i64;
        let mut refs: Vec<&dyn rusqlite::ToSql> = Vec::new();
        refs.push(&namespace);
        for s in &effective_opts.seeds {
            refs.push(s);
        }
        if let Some(via) = &effective_opts.via {
            for r in via {
                refs.push(r);
            }
        }
        refs.push(&hops);
        if let Some(ts) = &cutoff_ts {
            refs.push(ts);
        }
        if let Some(mp) = &min_p_val {
            refs.push(mp);
        }
        for l in &layer_list {
            refs.push(l);
        }
        for pv in &walk_prop_sql {
            refs.push(pv);
        }
        let mut stmt = conn.prepare(&sql)?;
        let reached: Vec<(String, u32)> = stmt
            .query_map(refs.as_slice(), |r| Ok((r.get(0)?, r.get::<_, i64>(1)? as u32)))?
            .collect::<std::result::Result<_, _>>()?;
        drop(stmt);
        drop(conn);
        let reached_ids: Vec<String> = reached.iter().map(|(id, _)| id.clone()).collect();
        self.record_usage(&reached_ids, CH_TRAVERSAL);
        if reached.is_empty() {
            return Ok(Subgraph::default());
        }
        let conn = self.conn();
        // labels/kinds/layers for the reached set
        let ids: Vec<String> = reached.iter().map(|(id, _)| id.clone()).collect();
        let ph = graph::placeholders_from(ids.len(), 1);
        let meta_sql = format!("SELECT id, label, kind, layer FROM node WHERE id IN ({ph})");
        let id_refs: Vec<&dyn rusqlite::ToSql> = ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let mut meta_stmt = conn.prepare(&meta_sql)?;
        let mut info = std::collections::HashMap::new();
        for row in meta_stmt.query_map(id_refs.as_slice(), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        })? {
            let (id, label, kind, layer) = row?;
            info.insert(id, (label, kind, layer));
        }
        let nodes = reached
            .into_iter()
            .map(|(id, depth)| {
                let (label, kind, layer) = info
                    .get(&id)
                    .cloned()
                    .unwrap_or_else(|| (String::new(), String::new(), DEFAULT_LAYER.to_string()));
                SubgraphNode { id, label, kind, depth, layer }
            })
            .collect();

        // edges inside the reached set, bi-temporally filtered and certainty/decay-scored.
        let (edge_sql, edge_prop_vals) = graph::edges_sql(
            ids.len(),
            is_point_in_time,
            effective_opts.include_proposed,
            has_ts,
            has_min_p,
            layer_list.len(),
            &effective_opts.edge_props,
        )?;
        let edge_prop_sql: Vec<rusqlite::types::Value> = edge_prop_vals
            .iter()
            .map(json_scalar_to_sql)
            .collect::<Result<Vec<_>>>()?;
        let mut edge_refs: Vec<&dyn rusqlite::ToSql> =
            ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        if let Some(ts) = &cutoff_ts {
            edge_refs.push(ts);
        }
        if let Some(mp) = &min_p_val {
            edge_refs.push(mp);
        }
        for l in &layer_list {
            edge_refs.push(l);
        }
        for pv in &edge_prop_sql {
            edge_refs.push(pv);
        }
        let mut edge_stmt = conn.prepare(&edge_sql)?;
        let mut edges: Vec<SubgraphEdge> = edge_stmt
            .query_map(edge_refs.as_slice(), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, f64>(4)?,
                    r.get::<_, Option<f64>>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, f64>(7)?,
                    r.get::<_, Option<String>>(8)?,
                    r.get::<_, Option<String>>(9)?,
                    r.get::<_, i64>(10)?,
                    r.get::<_, String>(11)?,
                    r.get::<_, Option<String>>(12)?,
                ))
            })?
            .map(|row| {
                let (id, src, dst, rel_id, weight, judge_p, status, age_days, valid_from, valid_until, source_count, layer, props_raw) = row?;
                let score = decay.score_for_status(&status, weight, judge_p, age_days.max(0.0));
                Ok(SubgraphEdge {
                    id,
                    src,
                    dst,
                    rel_id,
                    weight,
                    judge_p,
                    status,
                    score,
                    source_count: source_count.max(0) as usize,
                    valid_from,
                    valid_until,
                    layer,
                    props: parse_props_col(props_raw),
                })
            })
            .collect::<std::result::Result<_, rusqlite::Error>>()?;
        edges.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        drop(edge_stmt);
        drop(meta_stmt);
        drop(conn);
        let edge_ids: Vec<String> = edges.iter().map(|e| e.id.clone()).collect();
        self.record_edge_usage(&edge_ids, CH_EDGE_TRAVERSAL);
        Ok(Subgraph { nodes, edges })
    }

    /// Bi-temporal `expand` at transaction time `t_tx` (Schema v10):
    /// reconstructs nodes via `node_version`, edges via `edge_history`, and alias links created `<= t_tx`.
    fn expand_bitemporal(
        &self,
        namespace: &str,
        opts: &ExpandOpts,
        decay: &Decay,
        t_tx: &str,
    ) -> Result<Subgraph> {
        use std::collections::{HashMap, HashSet, VecDeque};

        let as_of_norm = crate::temporal::normalize_optional_timestamp(opts.as_of.as_deref())?;
        let is_point_in_time = as_of_norm.is_some();
        let valid_cutoff: Option<&str> = match (&as_of_norm, opts.include_expired) {
            (Some(ts), _) => Some(ts.as_str()),
            (None, false) => Some(t_tx),
            (None, true) => None,
        };
        let layer_list: Vec<String> = opts
            .layers
            .as_ref()
            .map(|ls| {
                ls.iter()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let min_p_val: Option<f64> = if opts.include_proposed || opts.strict_confirmed {
            None
        } else {
            opts.min_tentative_p.map(|p| p as f64)
        };

        let conn = self.conn();
        let mut node_cache: HashMap<String, Option<Node>> = HashMap::new();
        let mut load_node = |id: &str| -> Result<Option<Node>> {
            if let Some(cached) = node_cache.get(id) {
                return Ok(cached.clone());
            }
            let n = Self::get_node_at_norm(
                &conn,
                namespace,
                id,
                valid_cutoff,
                Some(t_tx),
                false,
            )?;
            node_cache.insert(id.to_string(), n.clone());
            Ok(n)
        };

        // Resolve seeds using only `node_alias` links existing at `t_tx`.
        let mut seed_ids: Vec<String> = Vec::new();
        let mut seen_seed: HashSet<String> = HashSet::new();
        for s in &opts.seeds {
            let cid: String = conn
                .query_row(
                    "SELECT COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = ?1 AND created_at <= ?2), ?1)",
                    rusqlite::params![s, t_tx],
                    |r| r.get(0),
                )
                .unwrap_or_else(|_| s.clone());
            if let Some(n) = load_node(&cid)? {
                if (layer_list.is_empty() || layer_list.iter().any(|l| l == &n.layer))
                    && seen_seed.insert(cid.clone())
                {
                    seed_ids.push(cid);
                }
            }
        }
        if seed_ids.is_empty() {
            return Ok(Subgraph::default());
        }

        // Expand `via` tags identically to active `expand`.
        let via_set: Option<HashSet<String>> = if let Some(via) = &opts.via {
            let mut set = HashSet::new();
            for item in via {
                let norm = normalize_label(item);
                let tag_id: Option<String> = conn
                    .query_row(
                        "SELECT id FROM node WHERE namespace = ?1 AND kind = 'label' AND (id = ?2 OR lower(trim(label)) = ?3) LIMIT 1",
                        rusqlite::params![namespace, item, norm],
                        |r| r.get(0),
                    )
                    .optional()?;
                if let Some(lid) = tag_id {
                    let mut st = conn.prepare(
                        "SELECT node_id FROM node_label WHERE namespace = ?1 AND label_id = ?2 AND created_at <= ?3",
                    )?;
                    let rels: Vec<String> = st
                        .query_map(rusqlite::params![namespace, lid, t_tx], |r| r.get(0))?
                        .collect::<std::result::Result<_, _>>()?;
                    if rels.is_empty() {
                        set.insert(item.clone());
                    } else {
                        set.extend(rels);
                    }
                } else {
                    set.insert(item.clone());
                }
            }
            Some(set)
        } else {
            None
        };

        let inverses: HashMap<String, Vec<String>> = if opts.follow_inverses {
            let mut inv_map: HashMap<String, Vec<String>> = HashMap::new();
            let mut st = conn.prepare(
                "SELECT ri.rel_a, ri.rel_b FROM relation_inverse ri
                 JOIN node n ON n.id = ri.rel_a
                 WHERE n.namespace = ?1 AND ri.created_at <= ?2",
            )?;
            for row in st.query_map(rusqlite::params![namespace, t_tx], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })? {
                let (a, b) = row?;
                inv_map.entry(a.clone()).or_default().push(b.clone());
                inv_map.entry(b).or_default().push(a);
            }
            inv_map
        } else {
            HashMap::new()
        };

        let raw_edges = Self::reconstruct_edges_at_conn(&conn, namespace, t_tx)?;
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

        let mut eligible: Vec<ReconstructedEdge> = Vec::new();
        for e in raw_edges {
            if !status_ok(&e.status, e.judge_p) {
                continue;
            }
            if let Some(vc) = valid_cutoff {
                if !crate::temporal::is_valid_at(e.valid_from.as_deref(), e.valid_until.as_deref(), vc) {
                    continue;
                }
            }
            if !layer_list.is_empty() && !layer_list.iter().any(|l| l == &e.layer) {
                continue;
            }
            if !matches_prop_filters(e.props.as_ref(), &opts.edge_props)? {
                continue;
            }
            let Some(sn) = load_node(&e.src)? else { continue };
            let Some(dn) = load_node(&e.dst)? else { continue };
            if !layer_list.is_empty()
                && (!layer_list.iter().any(|l| l == &sn.layer)
                    || !layer_list.iter().any(|l| l == &dn.layer))
            {
                continue;
            }
            eligible.push(e);
        }

        // Build adjacency list for BFS walk.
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
                let score = decay.score_for_status(&e.status, e.weight, e.judge_p, e.age_days);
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
        edges.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        drop(conn);
        let reached_ids: Vec<String> = nodes.iter().map(|n| n.id.clone()).collect();
        let edge_ids: Vec<String> = edges.iter().map(|e| e.id.clone()).collect();
        self.record_usage(&reached_ids, CH_TRAVERSAL);
        self.record_edge_usage(&edge_ids, CH_EDGE_TRAVERSAL);
        Ok(Subgraph { nodes, edges })
    }

    fn ppr_rank_bitemporal(
        &self,
        namespace: &str,
        opts: &graph::PprOpts,
        decay: &Decay,
        t_tx: &str,
    ) -> Result<graph::PprResult> {
        use std::collections::{HashMap, HashSet};

        let as_of_norm = crate::temporal::normalize_optional_timestamp(opts.as_of.as_deref())?;
        let is_point_in_time = as_of_norm.is_some();
        let valid_cutoff = as_of_norm.as_deref().unwrap_or(t_tx);
        let layer_list: Vec<String> = opts
            .layers
            .as_ref()
            .map(|ls| {
                ls.iter()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let min_p_val: Option<f64> = if opts.include_proposed || opts.strict_confirmed {
            None
        } else {
            opts.min_tentative_p.map(|p| p as f64)
        };

        let conn = self.conn();
        let mut node_cache: HashMap<String, Option<Node>> = HashMap::new();
        let mut load_node = |id: &str| -> Result<Option<Node>> {
            if let Some(cached) = node_cache.get(id) {
                return Ok(cached.clone());
            }
            let n = Self::get_node_at_norm(
                &conn,
                namespace,
                id,
                Some(valid_cutoff),
                Some(t_tx),
                false,
            )?;
            node_cache.insert(id.to_string(), n.clone());
            Ok(n)
        };

        let mut valid_seeds: Vec<String> = Vec::new();
        let mut seen_seed: HashSet<String> = HashSet::new();
        for s in &opts.seeds {
            let cid: String = conn
                .query_row(
                    "SELECT COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = ?1 AND created_at <= ?2), ?1)",
                    rusqlite::params![s, t_tx],
                    |r| r.get(0),
                )
                .unwrap_or_else(|_| s.clone());
            if let Some(n) = load_node(&cid)? {
                if (layer_list.is_empty() || layer_list.iter().any(|l| l == &n.layer))
                    && seen_seed.insert(cid.clone())
                {
                    valid_seeds.push(cid);
                }
            }
        }
        if valid_seeds.is_empty() {
            return Ok(graph::PprResult::default());
        }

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

        let raw_edges = Self::reconstruct_edges_at_conn(&conn, namespace, t_tx)?;
        let mut eligible: Vec<ReconstructedEdge> = Vec::new();
        let mut ppr_edges: Vec<(String, String, f64)> = Vec::new();
        for e in raw_edges {
            if !status_ok(&e.status, e.judge_p) {
                continue;
            }
            if !crate::temporal::is_valid_at(
                e.valid_from.as_deref(),
                e.valid_until.as_deref(),
                valid_cutoff,
            ) {
                continue;
            }
            if !layer_list.is_empty() && !layer_list.iter().any(|l| l == &e.layer) {
                continue;
            }
            let Some(sn) = load_node(&e.src)? else { continue };
            let Some(dn) = load_node(&e.dst)? else { continue };
            if !layer_list.is_empty()
                && (!layer_list.iter().any(|l| l == &sn.layer)
                    || !layer_list.iter().any(|l| l == &dn.layer))
            {
                continue;
            }
            let eff_w =
                crate::corroboration::edge_confidence_weight(&e.status, e.judge_p, e.weight);
            ppr_edges.push((e.src.clone(), e.dst.clone(), eff_w));
            eligible.push(e);
        }

        let mut source_counts: HashMap<String, usize> = HashMap::new();
        {
            let mut st = conn.prepare(
                "SELECT COALESCE(na.canonical_id, m.node_id) AS cid, COUNT(DISTINCT m.source_id)
                 FROM mention m
                 JOIN node n ON n.id = m.node_id
                 LEFT JOIN node_alias na ON na.alias_id = m.node_id AND na.created_at <= ?2
                 WHERE n.namespace = ?1 AND n.created_at <= ?2
                 GROUP BY cid",
            )?;
            for row in st.query_map(rusqlite::params![namespace, t_tx], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
            })? {
                let (id, cnt) = row?;
                source_counts.insert(id, cnt);
            }
        }

        let ranked = graph::run_ppr(&valid_seeds, &ppr_edges, &source_counts, opts);
        let seed_set: HashSet<&str> = valid_seeds.iter().map(String::as_str).collect();
        let top_ids: HashSet<String> = ranked.iter().map(|(id, _, _)| id.clone()).collect();
        let mut hits: Vec<graph::PprHit> = Vec::with_capacity(ranked.len());
        let mut nodes: Vec<SubgraphNode> = Vec::with_capacity(ranked.len());
        for (id, score, specificity) in &ranked {
            let Some(n) = load_node(id)? else { continue };
            let is_seed = seed_set.contains(id.as_str());
            hits.push(graph::PprHit {
                id: id.clone(),
                label: n.label.clone(),
                kind: n.kind.clone(),
                score: *score,
                specificity: *specificity,
                is_seed,
            });
            nodes.push(SubgraphNode {
                id: id.clone(),
                label: n.label,
                kind: n.kind,
                depth: if is_seed { 0 } else { 1 },
                layer: n.layer,
            });
        }
        let mut edges: Vec<SubgraphEdge> = eligible
            .into_iter()
            .filter(|e| top_ids.contains(&e.src) && top_ids.contains(&e.dst))
            .map(|e| {
                let score = decay.score_for_status(&e.status, e.weight, e.judge_p, e.age_days);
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
        edges.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        drop(conn);
        let hit_ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
        let edge_ids: Vec<String> = edges.iter().map(|e| e.id.clone()).collect();
        self.record_usage(&hit_ids, CH_TRAVERSAL);
        self.record_edge_usage(&edge_ids, CH_EDGE_TRAVERSAL);
        Ok(graph::PprResult {
            hits,
            subgraph: Subgraph { nodes, edges },
        })
    }

    pub(super) fn query_nodes_bitemporal(
        &self,
        namespace: &str,
        filter: &NodeFilter,
        t_tx: &str,
    ) -> Result<Vec<Node>> {
        use std::collections::HashSet;

        let as_of_norm = crate::temporal::normalize_optional_timestamp(filter.as_of.as_deref())?;
        let conn = self.conn();

        let alias_set: HashSet<String> = if !filter.include_aliases {
            let mut st = conn.prepare(
                "SELECT na.alias_id FROM node_alias na
                 JOIN node n ON n.id = na.alias_id
                 WHERE n.namespace = ?1 AND na.created_at <= ?2",
            )?;
            let out: HashSet<String> = st
                .query_map(rusqlite::params![namespace, t_tx], |r| r.get(0))?
                .collect::<std::result::Result<_, _>>()?;
            out
        } else {
            HashSet::new()
        };

        // Precompute kind & layer filters.
        let has_explicit_kinds = filter.kind.is_some() || filter.kinds.is_some();
        let mut norm_kinds: Vec<String> = Vec::new();
        if let Some(k) = &filter.kind {
            let nk = normalize_label(k);
            if !nk.is_empty() && !norm_kinds.contains(&nk) {
                norm_kinds.push(nk);
            }
        }
        if let Some(ks) = &filter.kinds {
            for k in ks {
                let nk = normalize_label(k);
                if !nk.is_empty() && !norm_kinds.contains(&nk) {
                    norm_kinds.push(nk);
                }
            }
        }
        if has_explicit_kinds && norm_kinds.is_empty() {
            return Ok(Vec::new());
        }
        let norm_layers: Option<Vec<String>> = match &filter.layers {
            Some(ls) => {
                if ls.is_empty() {
                    return Ok(Vec::new());
                }
                let mut v = Vec::with_capacity(ls.len());
                for l in ls {
                    v.push(normalize_layer_name(l)?);
                }
                Some(v)
            }
            None => None,
        };

        let mut st = conn.prepare(
            "SELECT id, created_at, updated_at FROM node WHERE namespace = ?1 AND created_at <= ?2",
        )?;
        let raw_ids: Vec<(String, String, String)> = st
            .query_map(rusqlite::params![namespace, t_tx], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?
            .collect::<std::result::Result<_, _>>()?;
        drop(st);

        let mut matched: Vec<(Node, String, String)> = Vec::new();
        for (id, created_at, updated_at) in raw_ids {
            if !filter.include_aliases && alias_set.contains(&id) {
                continue;
            }
            let Some(node) = Self::get_node_at_norm(
                &conn,
                namespace,
                &id,
                as_of_norm.as_deref(),
                Some(t_tx),
                true,
            )?
            else {
                continue;
            };
            if filter.only_deleted {
                if node.deleted_at.is_none() {
                    continue;
                }
            } else if !filter.include_deleted && node.deleted_at.is_some() {
                continue;
            }
            if has_explicit_kinds {
                let nk = normalize_label(&node.kind);
                if !norm_kinds.iter().any(|k| k == &nk) {
                    continue;
                }
            } else if !filter.include_metanodes
                && matches!(node.kind.as_str(), "relation" | "label" | "summary")
            {
                continue;
            }
            if let Some(ls) = &norm_layers {
                if !ls.iter().any(|l| l == &node.layer) {
                    continue;
                }
            }
            if let Some(pref) = filter.slug_prefix.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                if !node.slug.as_deref().is_some_and(|s| s.starts_with(pref)) {
                    continue;
                }
            }
            if !matches_prop_filters(node.props.as_ref(), &filter.props)? {
                continue;
            }
            matched.push((node, created_at, updated_at));
        }

        let prop_sort_val = |n: &Node, path: &str| -> Result<Option<String>> {
            let jp = validate_prop_path(path)?;
            let Some(mut cur) = n.props.as_ref() else {
                return Ok(None);
            };
            let rest = jp.strip_prefix("$.").unwrap_or(&jp);
            for seg in rest.split('.') {
                let key = seg.trim_matches('"');
                match cur.get(key) {
                    Some(next) => cur = next,
                    None => return Ok(None),
                }
            }
            Ok(match cur {
                serde_json::Value::Null => None,
                serde_json::Value::String(s) => Some(s.clone()),
                other => Some(other.to_string()),
            })
        };

        match &filter.order_by {
            NodeOrder::LabelAsc => matched.sort_by(|a, b| a.0.label.cmp(&b.0.label).then_with(|| a.0.id.cmp(&b.0.id))),
            NodeOrder::CreatedDesc => matched.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.id.cmp(&a.0.id))),
            NodeOrder::UpdatedDesc => matched.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.0.id.cmp(&a.0.id))),
            NodeOrder::PropAsc(p) => {
                let _ = validate_prop_path(p)?;
                matched.sort_by(|a, b| {
                    let va = prop_sort_val(&a.0, p).ok().flatten();
                    let vb = prop_sort_val(&b.0, p).ok().flatten();
                    va.is_none()
                        .cmp(&vb.is_none())
                        .then_with(|| va.cmp(&vb))
                        .then_with(|| a.0.label.cmp(&b.0.label))
                });
            }
            NodeOrder::PropDesc(p) => {
                let _ = validate_prop_path(p)?;
                matched.sort_by(|a, b| {
                    let va = prop_sort_val(&a.0, p).ok().flatten();
                    let vb = prop_sort_val(&b.0, p).ok().flatten();
                    va.is_none()
                        .cmp(&vb.is_none())
                        .then_with(|| vb.cmp(&va))
                        .then_with(|| a.0.label.cmp(&b.0.label))
                });
            }
        }

        let lim = filter.limit.clamp(1, 50_000);
        Ok(matched
            .into_iter()
            .skip(filter.offset)
            .take(lim)
            .map(|(n, _, _)| n)
            .collect())
    }

    pub(super) fn query_edges_bitemporal(
        &self,
        namespace: &str,
        filter: &EdgeFilter,
        t_tx: &str,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        use std::collections::HashMap;

        let as_of_norm = crate::temporal::normalize_optional_timestamp(filter.as_of.as_deref())?;
        let statuses: Vec<EdgeStatus> = match &filter.statuses {
            Some(st) => st.clone(),
            None => {
                if as_of_norm.is_some() {
                    vec![EdgeStatus::Confirmed, EdgeStatus::Superseded]
                } else {
                    vec![EdgeStatus::Confirmed]
                }
            }
        };
        if statuses.is_empty() {
            return Ok(Vec::new());
        }
        let norm_layers: Option<Vec<String>> = match &filter.layers {
            Some(ls) => {
                if ls.is_empty() {
                    return Ok(Vec::new());
                }
                let mut v = Vec::with_capacity(ls.len());
                for l in ls {
                    v.push(normalize_layer_name(l)?);
                }
                Some(v)
            }
            None => None,
        };
        let norm_rel_label = filter.rel_label.as_deref().map(normalize_label);

        let conn = self.conn();
        let mut node_cache: HashMap<String, Option<Node>> = HashMap::new();
        let mut load_node = |id: &str| -> Result<Option<Node>> {
            if let Some(cached) = node_cache.get(id) {
                return Ok(cached.clone());
            }
            let n = Self::get_node_at_norm(
                &conn,
                namespace,
                id,
                as_of_norm.as_deref(),
                Some(t_tx),
                false,
            )?;
            node_cache.insert(id.to_string(), n.clone());
            Ok(n)
        };

        let raw_edges = Self::reconstruct_edges_at_conn(&conn, namespace, t_tx)?;
        let mut rows: Vec<ResolvedEdgeRow> = Vec::new();
        for e in raw_edges {
            if !statuses.iter().any(|st| st.as_str() == e.status) {
                continue;
            }
            if let Some(src) = &filter.src {
                if &e.src != src {
                    continue;
                }
            }
            if let Some(dst) = &filter.dst {
                if &e.dst != dst {
                    continue;
                }
            }
            if let Some(rid) = &filter.rel_id {
                if &e.rel_id != rid {
                    continue;
                }
            }
            if let Some(ls) = &norm_layers {
                if !ls.iter().any(|l| l == &e.layer) {
                    continue;
                }
            }
            if let Some(tv) = as_of_norm.as_deref() {
                if !crate::temporal::is_valid_at(e.valid_from.as_deref(), e.valid_until.as_deref(), tv) {
                    continue;
                }
            }
            if !matches_prop_filters(e.props.as_ref(), &filter.props)? {
                continue;
            }
            let Some(sn) = load_node(&e.src)? else { continue };
            let Some(dn) = load_node(&e.dst)? else { continue };
            let Some(rn) = load_node(&e.rel_id)? else { continue };
            if let Some(rl) = &norm_rel_label {
                if normalize_label(&rn.label) != *rl {
                    continue;
                }
            }
            rows.push(ResolvedEdgeRow {
                id: e.id,
                src: e.src,
                dst: e.dst,
                src_label: sn.label,
                src_kind: sn.kind,
                src_body: sn.body,
                dst_label: dn.label,
                dst_kind: dn.kind,
                dst_body: dn.body,
                rel_id: e.rel_id,
                rel_label: rn.label,
                rel_body: rn.body,
                weight: e.weight,
                judge_p: e.judge_p,
                status: e.status,
                created_at: e.created_at,
                evidence: e.evidence,
                valid_from: e.valid_from,
                valid_until: e.valid_until,
                layer: e.layer,
                props: e.props,
            });
        }

        let status_rank = |s: &str| match s {
            "confirmed" => 0,
            "tentative" => 1,
            "proposed" => 2,
            _ => 3,
        };
        rows.sort_by(|a, b| {
            status_rank(&a.status)
                .cmp(&status_rank(&b.status))
                .then_with(|| {
                    b.judge_p
                        .unwrap_or(-1.0)
                        .total_cmp(&a.judge_p.unwrap_or(-1.0))
                })
                .then_with(|| b.created_at.cmp(&a.created_at))
                .then_with(|| a.id.cmp(&b.id))
        });

        Ok(rows
            .into_iter()
            .skip(filter.offset)
            .take(filter.limit)
            .collect())
    }

    /// HippoRAG-inspired Personalized PageRank (PPR) with local Node Specificity
    /// over `namespace`'s confirmed (or confirmed+proposed) edges.
    /// Runs completely in-memory in Rust (< 2 ms for ~1,000 nodes), returning the
    /// top-k ranked nodes and their induced decay-scored subgraph.
    pub fn ppr_rank(
        &self,
        namespace: &str,
        opts: &graph::PprOpts,
        decay: &Decay,
    ) -> Result<graph::PprResult> {
        if opts.seeds.is_empty() {
            return Ok(graph::PprResult::default());
        }
        if let Some(raw_ka) = opts.known_at.as_deref() {
            let t_tx = crate::temporal::normalize_timestamp(raw_ka)?;
            return self.ppr_rank_bitemporal(namespace, opts, decay, &t_tx);
        }
        let conn = self.conn();

        let is_point_in_time = opts.as_of.is_some();
        let cutoff_ts = match &opts.as_of {
            Some(raw) => crate::temporal::normalize_timestamp(raw)?,
            None => crate::temporal::now_utc_iso(),
        };

        // Scope seeds defensively to `namespace` (v0.14), validity at `cutoff_ts`, and optional `opts.layers`.
        let layer_list: Vec<String> = opts
            .layers
            .as_ref()
            .map(|ls| ls.iter().map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default();
        let seed_ph = graph::placeholders_from(opts.seeds.len(), 3);
        let seed_layer_clause = if !layer_list.is_empty() {
            let lph = graph::placeholders_from(layer_list.len(), 3 + opts.seeds.len());
            format!(" AND cn.layer IN ({lph})")
        } else {
            String::new()
        };
        let seed_sql = format!(
            "SELECT DISTINCT cn.id
             FROM node n
             LEFT JOIN node_alias na ON na.alias_id = n.id
             JOIN node cn ON cn.id = COALESCE(na.canonical_id, n.id)
             WHERE n.namespace = ?1 AND n.deleted_at IS NULL AND cn.deleted_at IS NULL
               AND (cn.valid_from IS NULL OR cn.valid_from <= ?2)
               AND (cn.valid_until IS NULL OR cn.valid_until > ?2)
               AND n.id IN ({seed_ph}){seed_layer_clause}"
        );
        let mut seed_params: Vec<&dyn rusqlite::ToSql> =
            Vec::with_capacity(opts.seeds.len() + layer_list.len() + 2);
        seed_params.push(&namespace);
        seed_params.push(&cutoff_ts);
        for s in &opts.seeds {
            seed_params.push(s);
        }
        for l in &layer_list {
            seed_params.push(l);
        }
        let valid_seeds: Vec<String> = {
            let mut stmt = conn.prepare(&seed_sql)?;
            let out: Vec<String> = stmt
                .query_map(seed_params.as_slice(), |r| r.get::<_, String>(0))?
                .collect::<std::result::Result<_, _>>()?;
            out
        };
        if valid_seeds.is_empty() {
            return Ok(graph::PprResult::default());
        }

        // Load bi-temporally valid edges in namespace for PPR power iteration,
        // applying quadratic certainty damping (`p²`) to tentative/proposed edges
        // and optional layer filtering on edges + both endpoints.
        let ppr_min_p: Option<f64> = if opts.include_proposed || opts.strict_confirmed {
            None
        } else {
            opts.min_tentative_p.map(|p| p as f64)
        };
        let mut next_p = 3usize;
        let min_p_idx = ppr_min_p.map(|_| {
            let i = next_p;
            next_p += 1;
            i
        });
        let status_clause = graph::status_filter_sql(
            "e",
            is_point_in_time,
            opts.include_proposed,
            min_p_idx,
        );
        let edge_layer_clause = if !layer_list.is_empty() {
            let lph = graph::placeholders_from(layer_list.len(), next_p);
            format!(" AND e.layer IN ({lph}) AND ns_src.layer IN ({lph}) AND ns_dst.layer IN ({lph})")
        } else {
            String::new()
        };
        let edge_sql = format!(
            "SELECT e.src, e.dst, e.status, e.weight, e.judge_p
             FROM edge_resolved e
             JOIN node ns_src ON ns_src.id = e.src
             JOIN node ns_dst ON ns_dst.id = e.dst
             WHERE e.namespace = ?1
               AND ns_src.deleted_at IS NULL
               AND ns_dst.deleted_at IS NULL
               AND (ns_src.valid_from IS NULL OR ns_src.valid_from <= ?2)
               AND (ns_src.valid_until IS NULL OR ns_src.valid_until > ?2)
               AND (ns_dst.valid_from IS NULL OR ns_dst.valid_from <= ?2)
               AND (ns_dst.valid_until IS NULL OR ns_dst.valid_until > ?2)
               AND {status_clause}
               AND (e.valid_from IS NULL OR e.valid_from <= ?2)
               AND (e.valid_until IS NULL OR e.valid_until > ?2){edge_layer_clause}"
        );
        let raw_edges: Vec<(String, String, f64)> = {
            let mut stmt = conn.prepare(&edge_sql)?;
            let mut params: Vec<&dyn rusqlite::ToSql> = vec![&namespace, &cutoff_ts];
            if let Some(mp) = &ppr_min_p {
                params.push(mp);
            }
            for l in &layer_list {
                params.push(l);
            }
            let out: Vec<_> = stmt
                .query_map(params.as_slice(), |r| {
                    let src: String = r.get(0)?;
                    let dst: String = r.get(1)?;
                    let status: String = r.get(2)?;
                    let weight: f64 = r.get(3)?;
                    let judge_p: Option<f64> = r.get(4)?;
                    let eff_w = crate::corroboration::edge_confidence_weight(&status, judge_p, weight);
                    Ok((src, dst, eff_w))
                })?
                .collect::<std::result::Result<_, _>>()?;
            out
        };

        // Distinct-source mention count per node for local Node Specificity s_i = 1 / max(1, |P_i|).
        let mut source_counts = std::collections::HashMap::new();
        {
            let mut stmt = conn.prepare(
                "SELECT m.node_id, COUNT(DISTINCT m.source_id)
                 FROM mention m
                 JOIN node n ON n.id = m.node_id
                 WHERE n.namespace = ?1
                 GROUP BY m.node_id",
            )?;
            for row in stmt.query_map([namespace], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
            })? {
                let (nid, cnt) = row?;
                source_counts.insert(nid, cnt);
            }
        }

        let ranked = graph::run_ppr(&valid_seeds, &raw_edges, &source_counts, opts);
        if ranked.is_empty() {
            return Ok(graph::PprResult::default());
        }

        let ids: Vec<String> = ranked.iter().map(|(id, _, _)| id.clone()).collect();
        let ph = graph::placeholders_from(ids.len(), 1);
        let id_refs: Vec<&dyn rusqlite::ToSql> = ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let mut info = std::collections::HashMap::new();
        {
            let meta_sql = format!("SELECT id, label, kind, layer FROM node WHERE id IN ({ph})");
            let mut meta_stmt = conn.prepare(&meta_sql)?;
            for row in meta_stmt.query_map(id_refs.as_slice(), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })? {
                let (id, label, kind, layer) = row?;
                info.insert(id, (label, kind, layer));
            }
        }

        let seed_set: std::collections::HashSet<&str> =
            valid_seeds.iter().map(String::as_str).collect();
        let mut hits = Vec::with_capacity(ranked.len());
        let mut sub_nodes = Vec::with_capacity(ranked.len());
        for (id, score, specificity) in ranked {
            let (label, kind, layer) = info
                .get(&id)
                .cloned()
                .unwrap_or_else(|| (String::new(), String::new(), DEFAULT_LAYER.to_string()));
            let is_seed = seed_set.contains(id.as_str());
            sub_nodes.push(SubgraphNode {
                id: id.clone(),
                label: label.clone(),
                kind: kind.clone(),
                depth: if is_seed { 0 } else { 1 },
                layer,
            });
            hits.push(graph::PprHit {
                id,
                label,
                kind,
                score,
                specificity,
                is_seed,
            });
        }

        let mut edges: Vec<SubgraphEdge> = {
            let (esql, _) = graph::edges_sql(
                ids.len(),
                is_point_in_time,
                opts.include_proposed,
                true,
                ppr_min_p.is_some(),
                layer_list.len(),
                &[],
            )?;
            let mut erefs: Vec<&dyn rusqlite::ToSql> =
                ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            erefs.push(&cutoff_ts);
            if let Some(mp) = &ppr_min_p {
                erefs.push(mp);
            }
            for l in &layer_list {
                erefs.push(l);
            }
            let mut estmt = conn.prepare(&esql)?;
            let out: Vec<SubgraphEdge> = estmt
                .query_map(erefs.as_slice(), |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, f64>(4)?,
                        r.get::<_, Option<f64>>(5)?,
                        r.get::<_, String>(6)?,
                        r.get::<_, f64>(7)?,
                        r.get::<_, Option<String>>(8)?,
                        r.get::<_, Option<String>>(9)?,
                        r.get::<_, i64>(10)?,
                        r.get::<_, String>(11)?,
                        r.get::<_, Option<String>>(12)?,
                    ))
                })?
                .map(|row| {
                    let (id, src, dst, rel_id, weight, judge_p, status, age_days, valid_from, valid_until, source_count, layer, props_raw) = row?;
                    let score = decay.score_for_status(&status, weight, judge_p, age_days.max(0.0));
                    Ok(SubgraphEdge {
                        id,
                        src,
                        dst,
                        rel_id,
                        weight,
                        judge_p,
                        status,
                        score,
                        source_count: source_count.max(0) as usize,
                        valid_from,
                        valid_until,
                        layer,
                        props: parse_props_col(props_raw),
                    })
                })
                .collect::<std::result::Result<_, rusqlite::Error>>()?;
            out
        };
        edges.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        drop(conn);

        self.record_usage(&ids, CH_TRAVERSAL);
        let edge_ids: Vec<String> = edges.iter().map(|e| e.id.clone()).collect();
        self.record_edge_usage(&edge_ids, CH_EDGE_TRAVERSAL);

        Ok(graph::PprResult {
            hits,
            subgraph: Subgraph { nodes: sub_nodes, edges },
        })
    }

    /// Find nearest content nodes (`kind NOT IN ('relation', 'label')`) in `namespace`
    /// by exact Rust cosine similarity over `node_vec` KNN candidates.
    /// Returns `(id, label, kind, cosine_similarity)` sorted descending.
    /// Returns empty when `node_vec` has not been initialized yet.
    pub fn nearest_content_nodes(
        &self,
        namespace: &str,
        query_vec: &[f32],
        limit: usize,
        min_cosine: f32,
    ) -> Result<Vec<(String, String, String, f32)>> {
        if query_vec.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn();
        if !node_vec_exists(&conn) {
            return Ok(Vec::new());
        }
        let vec_json = serde_json::to_string(query_vec)
            .map_err(|e| Error::Embed(format!("query vector serialization: {e}")))?;
        let k = (limit * 4).clamp(12, 64) as i64;
        let mut stmt = conn.prepare(
            "WITH vec_hits AS (
               SELECT rowid, embedding, distance
               FROM node_vec
               WHERE embedding MATCH ?1 AND k = ?2 AND namespace = ?3
             )
             SELECT n.id, n.label, n.kind, v.embedding
             FROM node n
             JOIN vec_hits v ON v.rowid = n.rowid
             WHERE n.namespace = ?3
               AND n.deleted_at IS NULL
               AND NOT EXISTS (SELECT 1 FROM node_alias na WHERE na.alias_id = n.id)
               AND n.kind NOT IN ('relation', 'label', 'summary')
             ORDER BY v.distance ASC",
        )?;
        let mut out: Vec<(String, String, String, f32)> = Vec::new();
        for row in stmt.query_map(rusqlite::params![vec_json, k, namespace], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Vec<u8>>(3)?,
            ))
        })? {
            let (id, label, kind, blob) = row?;
            if let Some(cos) = cosine_from_blob(query_vec, &blob) {
                if cos >= min_cosine {
                    out.push((id, label, kind, cos));
                }
            }
        }
        out.sort_by(|a, b| b.3.total_cmp(&a.3));
        out.truncate(limit);
        Ok(out)
    }

}
