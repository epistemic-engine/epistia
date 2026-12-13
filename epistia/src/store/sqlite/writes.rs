//! Node, edge, source, mention, corroboration, alias, and bi-temporal write paths.

use rusqlite::{Connection, OptionalExtension};
use uuid::Uuid;

use crate::error::{Error, Result};
use crate::graph;
use crate::model::{
    normalize_layer_name, validate_props_object, BatchOp, BatchReport, Edge, EdgeEvidenceInput,
    EdgeEvidenceRow, EdgeHistoryRow, EdgeRow, EdgeStatus, EdgeUpdate, ExistingEdgeMatch, Node,
    NodeAliasRow, NodeUpdate, NodeVersion, PropsPatch, RestoreOutcome, SlugPatch, SourceSpan,
    ValidTimePatch, DEFAULT_LAYER,
};

use super::read_models::edge_row;
use super::{
    ceil_char_boundary, check_layer_writable, floor_char_boundary, node_from_row, node_vec_exists,
    normalize_label, parse_props_col, serialize_props_opt, ReconstructedEdge, SqliteStore,
};

impl SqliteStore {
    // -- writes -------------------------------------------------------------

    pub fn add_node(&self, namespace: &str, node: Node) -> Result<String> {
        let mut ids = self.add_nodes_with_vectors(namespace, vec![(node, None)])?;
        Ok(ids.remove(0))
    }

    /// Insert a batch of nodes together with their optional embeddings in a
    /// single SQLite transaction. Either every node and its `node_vec` row land
    /// together, or nothing is written.
    pub fn add_nodes_with_vectors(
        &self,
        namespace: &str,
        items: Vec<(Node, Option<Vec<f32>>)>,
    ) -> Result<Vec<String>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut prepared = Vec::with_capacity(items.len());
        let mut any_vec = false;
        let mut touched_layers = std::collections::HashSet::new();
        for (mut node, emb) in items {
            let layer = if node.layer.trim().is_empty() {
                DEFAULT_LAYER.to_string()
            } else {
                normalize_layer_name(&node.layer)?
            };
            touched_layers.insert(layer.clone());
            node.layer = layer;
            node.valid_from =
                crate::temporal::normalize_optional_timestamp(node.valid_from.as_deref())?;
            node.valid_until =
                crate::temporal::normalize_optional_timestamp(node.valid_until.as_deref())?;
            crate::temporal::validate_validity_interval(
                node.valid_from.as_deref(),
                node.valid_until.as_deref(),
            )?;
            let props_json = serialize_props_opt(&node.props)?;
            let vec_json = match emb {
                Some(v) => {
                    any_vec = true;
                    Some(
                        serde_json::to_string(&v)
                            .map_err(|e| Error::Embed(format!("vector serialization: {e}")))?,
                    )
                }
                None => None,
            };
            prepared.push((node, props_json, vec_json));
        }

        let mut conn = self.conn();
        if any_vec && !node_vec_exists(&conn) {
            return Err(Error::NoEmbedder);
        }
        for l in &touched_layers {
            check_layer_writable(&conn, namespace, l)?;
        }

        let tx = conn.transaction()?;
        let mut ids = Vec::with_capacity(prepared.len());
        for (node, props_json, vec_json) in prepared {
            let id = node.id.unwrap_or_else(|| Uuid::now_v7().to_string());
            tx.execute(
                "INSERT INTO node(id, namespace, kind, label, slug, body, confidence, source_id, layer, props, valid_from, valid_until)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                rusqlite::params![
                    id, namespace, node.kind, node.label, node.slug,
                    node.body, node.confidence, node.source_id, node.layer, props_json,
                    node.valid_from, node.valid_until
                ],
            )?;
            if let Some(json) = vec_json {
                let rowid = tx.last_insert_rowid();
                tx.execute("DELETE FROM node_vec WHERE rowid = ?1", [rowid])?;
                tx.execute(
                    "INSERT INTO node_vec(rowid, embedding, namespace, kind) VALUES (?1, ?2, ?3, ?4)",
                    rusqlite::params![rowid, json, namespace, node.kind],
                )?;
            }
            ids.push(id);
        }
        tx.commit()?;
        Ok(ids)
    }

    /// Record a document source (idempotent by payload sha256). Returns source id.
    pub fn add_source(&self, uri: &str, mime: Option<&str>, payload: &str) -> Result<String> {
        let sha = crate::judge::systemone::sha256_hex(payload);
        let conn = self.conn();
        if let Some(existing) = conn
            .query_row("SELECT id FROM source WHERE sha256 = ?1", [&sha], |r| r.get::<_, String>(0))
            .optional()?
        {
            return Ok(existing);
        }
        let id = Uuid::now_v7().to_string();
        conn.execute(
            "INSERT INTO source(id, uri, mime, sha256, payload) VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![id, uri, mime, sha, payload],
        )?;
        Ok(id)
    }

    /// Check whether an identical payload (`sha256`) has already been ingested
    /// into `namespace` (i.e. has a `source` row linked to at least one node in
    /// `namespace` via `mention` or `node.source_id`). Returns the existing `source_id`.
    pub fn find_source_in_namespace(&self, namespace: &str, payload: &str) -> Result<Option<String>> {
        let sha = crate::judge::systemone::sha256_hex(payload);
        self.conn()
            .query_row(
                "SELECT s.id FROM source s
                 WHERE s.sha256 = ?1
                   AND (
                     EXISTS (
                       SELECT 1 FROM mention m
                       JOIN node n ON n.id = m.node_id
                       WHERE m.source_id = s.id AND n.namespace = ?2
                     )
                     OR EXISTS (
                       SELECT 1 FROM node n
                       WHERE n.source_id = s.id AND n.namespace = ?2
                     )
                   )
                 LIMIT 1",
                rusqlite::params![sha, namespace],
                |r| r.get(0),
            )
            .optional()
            .map_err(Into::into)
    }

    /// Find the most recent `(source_id, sha256, payload)` ingested under `uri` in `namespace`.
    pub fn find_latest_source_by_uri(
        &self,
        namespace: &str,
        uri: &str,
    ) -> Result<Option<(String, String, String)>> {
        self.conn()
            .query_row(
                "SELECT s.id, COALESCE(s.sha256, ''), COALESCE(s.payload, '')
                 FROM source s
                 WHERE s.uri = ?1
                   AND (
                     EXISTS (
                       SELECT 1 FROM edge_evidence ee
                       JOIN edge e ON e.id = ee.edge_id
                       WHERE ee.source_id = s.id AND e.namespace = ?2
                     )
                     OR EXISTS (
                       SELECT 1 FROM mention m
                       JOIN node n ON n.id = m.node_id
                       WHERE m.source_id = s.id AND n.namespace = ?2
                     )
                     OR EXISTS (
                       SELECT 1 FROM node n
                       WHERE n.source_id = s.id AND n.namespace = ?2
                     )
                   )
                 ORDER BY s.ingested_at DESC, s.id DESC
                 LIMIT 1",
                rusqlite::params![uri, namespace],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .map_err(Into::into)
    }

    /// Carry forward `edge_evidence` rows for unchanged document sections from `old_source_id`
    /// to `new_source_id` within `(namespace, layer)` so subsequent updates stay traceable.
    pub fn migrate_unchanged_source_evidence(
        &self,
        namespace: &str,
        old_source_id: &str,
        new_source_id: &str,
        layer: &str,
        unchanged_sections: &[String],
    ) -> Result<usize> {
        if unchanged_sections.is_empty() || old_source_id == new_source_id {
            return Ok(0);
        }
        let norm_layer = normalize_layer_name(layer)?;
        let mut conn = self.conn();
        check_layer_writable(&conn, namespace, &norm_layer)?;
        let tx = conn.transaction()?;

        let ph = graph::placeholders_from(unchanged_sections.len(), 5);
        let ins_sql = format!(
            "INSERT OR IGNORE INTO edge_evidence(edge_id, source_id, section, quote, note, judge_p, decision_id, created_at, judged_at)
             SELECT ee.edge_id, ?1, ee.section, ee.quote, ee.note, ee.judge_p, ee.decision_id, ee.created_at, ee.judged_at
             FROM edge_evidence ee
             JOIN edge e ON e.id = ee.edge_id
             WHERE ee.source_id = ?2
               AND e.namespace = ?3
               AND e.layer = ?4
               AND ee.section IN ({ph})"
        );
        let mut params: Vec<&dyn rusqlite::ToSql> =
            vec![&new_source_id, &old_source_id, &namespace, &norm_layer];
        for s in unchanged_sections {
            params.push(s);
        }
        let moved = tx.execute(&ins_sql, params.as_slice())?;

        let del_sql = format!(
            "DELETE FROM edge_evidence
             WHERE source_id = ?1
               AND section IN ({})
               AND edge_id IN (SELECT id FROM edge WHERE namespace = ?2 AND layer = ?3)",
            graph::placeholders_from(unchanged_sections.len(), 4)
        );
        let mut del_params: Vec<&dyn rusqlite::ToSql> =
            vec![&old_source_id, &namespace, &norm_layer];
        for s in unchanged_sections {
            del_params.push(s);
        }
        tx.execute(&del_sql, del_params.as_slice())?;

        tx.commit()?;
        Ok(moved)
    }

    /// Invalidate `edge_evidence` from `old_source_id` in `(namespace, layer)` (optionally
    /// scoped to `sections`): edges backed by other sources have `judge_p` recomputed;
    /// edges whose sole source was `old_source_id` are closed bi-temporally (`superseded`
    /// + `valid_until = effective_at`). Returns `(evidence_removed, edges_superseded, edges_recomputed)`.
    #[allow(clippy::too_many_arguments)]
    pub fn invalidate_source_evidence(
        &self,
        namespace: &str,
        old_source_id: &str,
        layer: &str,
        sections: Option<&[String]>,
        effective_at: &str,
        new_source_id: &str,
        alpha: f32,
        margin: f32,
    ) -> Result<(usize, usize, usize)> {
        let norm_layer = normalize_layer_name(layer)?;
        let norm_ts = crate::temporal::normalize_timestamp(effective_at)?;

        // 1. Find all edges in (namespace, layer) backed by `old_source_id` in target sections.
        let affected_edges: Vec<String> = {
            let conn = self.conn();
            check_layer_writable(&conn, namespace, &norm_layer)?;
            match sections {
                Some([]) => return Ok((0, 0, 0)),
                Some(sec_list) => {
                    let ph = graph::placeholders_from(sec_list.len(), 4);
                    let sql = format!(
                        "SELECT DISTINCT ee.edge_id
                         FROM edge_evidence ee
                         JOIN edge e ON e.id = ee.edge_id
                         WHERE ee.source_id = ?1
                           AND e.namespace = ?2
                           AND e.layer = ?3
                           AND (ee.section IS NULL OR ee.section IN ({ph}))"
                    );
                    let mut params: Vec<&dyn rusqlite::ToSql> =
                        vec![&old_source_id, &namespace, &norm_layer];
                    for s in sec_list {
                        params.push(s);
                    }
                    let mut stmt = conn.prepare(&sql)?;
                    let out: Vec<String> = stmt
                        .query_map(params.as_slice(), |r| r.get(0))?
                        .collect::<std::result::Result<_, _>>()?;
                    out
                }
                None => {
                    let mut stmt = conn.prepare(
                        "SELECT DISTINCT ee.edge_id
                         FROM edge_evidence ee
                         JOIN edge e ON e.id = ee.edge_id
                         WHERE ee.source_id = ?1
                           AND e.namespace = ?2
                           AND e.layer = ?3",
                    )?;
                    let out: Vec<String> = stmt
                        .query_map(rusqlite::params![old_source_id, namespace, &norm_layer], |r| {
                            r.get(0)
                        })?
                        .collect::<std::result::Result<_, _>>()?;
                    out
                }
            }
        };

        if affected_edges.is_empty() {
            return Ok((0, 0, 0));
        }

        // 2. Remove stale `edge_evidence` rows for `old_source_id` and either supersede
        //    sole-source edges or queue remaining corroborated edges for recomputation.
        let mut evidence_removed = 0usize;
        let mut edges_superseded = 0usize;
        let mut to_recompute: Vec<String> = Vec::new();
        {
            let mut conn = self.conn();
            let tx = conn.transaction()?;
            for eid in &affected_edges {
                let removed = tx.execute(
                    "DELETE FROM edge_evidence WHERE edge_id = ?1 AND source_id = ?2",
                    rusqlite::params![eid, old_source_id],
                )?;
                evidence_removed += removed;
                let remaining: i64 = tx.query_row(
                    "SELECT COUNT(*) FROM edge_evidence WHERE edge_id = ?1",
                    [eid],
                    |r| r.get(0),
                )?;
                if remaining == 0 {
                    let cur_status: Option<String> = tx
                        .query_row(
                            "SELECT status FROM edge WHERE id = ?1 AND namespace = ?2",
                            rusqlite::params![eid, namespace],
                            |r| r.get(0),
                        )
                        .optional()?;
                    if matches!(
                        cur_status.as_deref(),
                        Some("confirmed" | "tentative" | "proposed")
                    ) {
                        let new_ts = Self::archive_edge_history_conn(&tx, namespace, eid)?
                            .unwrap_or_else(crate::temporal::now_utc_iso);
                        let updated = tx.execute(
                            "UPDATE edge
                             SET status = 'superseded',
                                 superseded_at = ?6,
                                 valid_until = COALESCE(valid_until, ?3),
                                 evidence = json_set(
                                   COALESCE(evidence, '{}'),
                                   '$.superseded',
                                   json_object(
                                     'reason', 'source updated',
                                     'old_source_id', ?4,
                                     'new_source_id', ?5,
                                     'at', ?6
                                   )
                                 )
                             WHERE id = ?1 AND namespace = ?2 AND status IN ('confirmed', 'tentative', 'proposed')",
                            rusqlite::params![eid, namespace, &norm_ts, old_source_id, new_source_id, &new_ts],
                        )?;
                        edges_superseded += updated;
                    }
                } else {
                    to_recompute.push(eid.clone());
                }
            }
            tx.commit()?;
        }

        // 3. Recompute log-odds corroboration for multi-source edges that still have live evidence.
        let mut edges_recomputed = 0usize;
        for eid in &to_recompute {
            if self
                .recompute_edge_corroboration(namespace, eid, alpha, margin)?
                .is_some()
            {
                edges_recomputed += 1;
            }
        }

        Ok((evidence_removed, edges_superseded, edges_recomputed))
    }

    /// Check whether an active (`confirmed` or `proposed`) edge with normalized
    /// relation label `rel_label` already exists from `src` to `dst` in `namespace`.
    pub fn has_active_edge(
        &self,
        namespace: &str,
        src: &str,
        rel_label: &str,
        dst: &str,
    ) -> Result<bool> {
        let norm_rel = normalize_label(rel_label);
        if norm_rel.is_empty() {
            return Ok(false);
        }
        let found: Option<i64> = self
            .conn()
            .query_row(
                "SELECT 1 FROM edge_resolved e
                 JOIN node r ON r.id = e.rel_id
                 WHERE e.namespace = ?1
                   AND e.src = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = ?2), ?2)
                   AND e.dst = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = ?3), ?3)
                   AND e.status IN ('confirmed', 'tentative', 'proposed')
                   AND lower(trim(r.label)) = ?4
                 LIMIT 1",
                rusqlite::params![namespace, src, dst, norm_rel],
                |r| r.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    /// Look up an existing (`confirmed`, `proposed`, or `rejected`) edge matching
    /// `(src, normalized rel_label, dst)` in `namespace` for multi-source corroboration.
    /// Matches both the canonical relation label and any registered `relation_alias`
    /// label pointing to `e.rel_id`, ignoring separator differences (` `, `-`, `_`).
    /// Prefers `confirmed` > `proposed` > `rejected`, then highest `judge_p`.
    pub fn find_edge_by_endpoints_and_rel(
        &self,
        namespace: &str,
        src: &str,
        rel_label: &str,
        dst: &str,
    ) -> Result<Option<ExistingEdgeMatch>> {
        let norm_rel = normalize_label(rel_label).replace(['-', ' '], "_");
        if norm_rel.is_empty() {
            return Ok(None);
        }
        let found = self
            .conn()
            .query_row(
                "SELECT e.id, e.rel_id, e.status, e.judge_p,
                        CASE WHEN json_extract(e.evidence, '$.human_review') IS NOT NULL THEN 1 ELSE 0 END
                 FROM edge_resolved e
                 JOIN node r ON r.id = e.rel_id
                 WHERE e.namespace = ?1
                   AND e.src = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = ?2), ?2)
                   AND e.dst = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = ?3), ?3)
                   AND e.status IN ('confirmed', 'tentative', 'proposed', 'rejected')
                   AND (
                     replace(replace(lower(trim(r.label)), '-', '_'), ' ', '_') = ?4
                     OR EXISTS (
                       SELECT 1 FROM relation_alias ra
                       JOIN node an ON an.id = ra.alias_id
                       WHERE ra.canonical_id = e.rel_id
                         AND an.namespace = ?1
                         AND replace(replace(lower(trim(an.label)), '-', '_'), ' ', '_') = ?4
                     )
                   )
                 ORDER BY CASE e.status
                            WHEN 'confirmed' THEN 0
                            WHEN 'tentative' THEN 1
                            WHEN 'proposed' THEN 2
                            ELSE 3
                          END,
                          COALESCE(e.judge_p, -1.0) DESC,
                          e.created_at DESC
                 LIMIT 1",
                rusqlite::params![namespace, src, dst, norm_rel],
                |r| {
                    Ok(ExistingEdgeMatch {
                        id: r.get(0)?,
                        rel_id: r.get(1)?,
                        status: r.get(2)?,
                        judge_p: r.get(3)?,
                        has_human_review: r.get::<_, i64>(4)? != 0,
                    })
                },
            )
            .optional()?;
        Ok(found)
    }

    /// Batch lookup `source_id -> (uri, payload)` for quote verification & provenance.
    pub fn sources_by_ids(
        &self,
        source_ids: &[String],
    ) -> Result<std::collections::HashMap<String, (String, String)>> {
        let mut out = std::collections::HashMap::new();
        if source_ids.is_empty() {
            return Ok(out);
        }
        let mut uniq: Vec<&str> = source_ids.iter().map(|s| s.as_str()).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let ph = (1..=uniq.len())
            .map(|i| format!("?{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!("SELECT id, uri, payload FROM source WHERE id IN ({ph})");
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let params = rusqlite::params_from_iter(uniq.iter());
        let mut rows = stmt.query(params)?;
        while let Some(r) = rows.next()? {
            let id: String = r.get(0)?;
            let uri: String = r.get(1)?;
            let payload: String = r.get(2)?;
            out.insert(id, (uri, payload));
        }
        Ok(out)
    }

    /// Insert or refresh a per-source corroborating evidence row for an edge.
    /// Returns `true` if the `(edge_id, source_id)` row is newly inserted or had
    /// its verbatim quote upgraded (meaning it needs P1 entailment scoring).
    pub fn upsert_edge_evidence(
        &self,
        namespace: &str,
        ev: EdgeEvidenceInput,
    ) -> Result<bool> {
        let conn = self.conn();
        let exists: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM edge WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![ev.edge_id, namespace],
                |r| r.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(Error::Other(format!(
                "upsert_edge_evidence: edge {} not found in namespace {namespace}",
                ev.edge_id
            )));
        }

        let norm_opt = |o: Option<String>| -> Option<String> {
            o.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
        };
        let section = norm_opt(ev.section);
        let quote = norm_opt(ev.quote);
        let note = norm_opt(ev.note);

        #[allow(clippy::type_complexity)]
        let existing: Option<(Option<String>, Option<String>, Option<String>, Option<f64>)> = conn
            .query_row(
                "SELECT section, quote, note, judge_p FROM edge_evidence
                 WHERE edge_id = ?1 AND source_id = ?2",
                rusqlite::params![ev.edge_id, ev.source_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;

        match existing {
            None => {
                conn.execute(
                    "INSERT INTO edge_evidence(edge_id, source_id, section, quote, note)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    rusqlite::params![ev.edge_id, ev.source_id, section, quote, note],
                )?;
                Ok(true)
            }
            Some((old_sec, old_quote, old_note, old_p)) => {
                // Anti-echo-chamber: same source_id only triggers re-judging if a
                // richer/longer quote arrives where none existed (or substantially upgraded).
                let quote_upgraded = match (&old_quote, &quote) {
                    (None, Some(_)) => true,
                    (Some(oq), Some(nq)) => nq != oq && nq.len() > oq.len(),
                    _ => false,
                };
                let new_sec = section.or(old_sec);
                let new_note = note.or(old_note);
                if quote_upgraded {
                    conn.execute(
                        "UPDATE edge_evidence
                         SET section = ?3, quote = ?4, note = ?5,
                             judge_p = NULL, decision_id = NULL, judged_at = NULL
                         WHERE edge_id = ?1 AND source_id = ?2",
                        rusqlite::params![ev.edge_id, ev.source_id, new_sec, quote, new_note],
                    )?;
                    // Only signal re-judging/corroboration if this source was already judged before;
                    // same-document repeats before P1 runs simply upgrade the stored quote.
                    Ok(old_p.is_some())
                } else {
                    conn.execute(
                        "UPDATE edge_evidence
                         SET section = ?3, note = ?4
                         WHERE edge_id = ?1 AND source_id = ?2",
                        rusqlite::params![ev.edge_id, ev.source_id, new_sec, new_note],
                    )?;
                    Ok(false)
                }
            }
        }
    }

    /// Fetch all per-source corroborating evidence rows for `edge_ids` in `namespace`.
    pub fn edge_evidence_for_edges(
        &self,
        namespace: &str,
        edge_ids: &[String],
    ) -> Result<std::collections::HashMap<String, Vec<EdgeEvidenceRow>>> {
        let mut out: std::collections::HashMap<String, Vec<EdgeEvidenceRow>> =
            std::collections::HashMap::new();
        if edge_ids.is_empty() {
            return Ok(out);
        }
        let mut uniq: Vec<&str> = edge_ids.iter().map(|s| s.as_str()).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let ph = (2..=(uniq.len() + 1))
            .map(|i| format!("?{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT ev.edge_id, ev.source_id, s.uri, ev.section, ev.quote, ev.note,
                    ev.judge_p, ev.decision_id, ev.created_at, ev.judged_at
             FROM edge_evidence ev
             JOIN edge e ON e.id = ev.edge_id
             LEFT JOIN source s ON s.id = ev.source_id
             WHERE e.namespace = ?1 AND ev.edge_id IN ({ph})
             ORDER BY COALESCE(ev.judge_p, -1.0) DESC, ev.created_at ASC"
        );
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let mut vals: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(uniq.len() + 1);
        vals.push(&namespace);
        for id in &uniq {
            vals.push(id);
        }
        let mut rows = stmt.query(vals.as_slice())?;
        while let Some(r) = rows.next()? {
            let row = EdgeEvidenceRow {
                edge_id: r.get(0)?,
                source_id: r.get(1)?,
                source_uri: r.get(2)?,
                section: r.get(3)?,
                quote: r.get(4)?,
                note: r.get(5)?,
                judge_p: r.get(6)?,
                decision_id: r.get(7)?,
                created_at: r.get(8)?,
                judged_at: r.get(9)?,
            };
            out.entry(row.edge_id.clone()).or_default().push(row);
        }
        Ok(out)
    }

    /// Distinct corroborating source count per edge (`edge_evidence`).
    pub fn edge_source_counts(
        &self,
        namespace: &str,
        edge_ids: &[String],
    ) -> Result<std::collections::HashMap<String, usize>> {
        let mut out = std::collections::HashMap::new();
        if edge_ids.is_empty() {
            return Ok(out);
        }
        let mut uniq: Vec<&str> = edge_ids.iter().map(|s| s.as_str()).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let ph = (2..=(uniq.len() + 1))
            .map(|i| format!("?{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT ev.edge_id, count(DISTINCT ev.source_id)
             FROM edge_evidence ev
             JOIN edge e ON e.id = ev.edge_id
             WHERE e.namespace = ?1 AND ev.edge_id IN ({ph})
             GROUP BY ev.edge_id"
        );
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let mut vals: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(uniq.len() + 1);
        vals.push(&namespace);
        for id in &uniq {
            vals.push(id);
        }
        let mut rows = stmt.query(vals.as_slice())?;
        while let Some(r) = rows.next()? {
            let id: String = r.get(0)?;
            let cnt: i64 = r.get(1)?;
            out.insert(id, cnt.max(0) as usize);
        }
        Ok(out)
    }

    /// Record Kev's P1 entailment probability for a single `(edge_id, source_id)` evidence row.
    pub fn record_edge_evidence_judgement(
        &self,
        namespace: &str,
        edge_id: &str,
        source_id: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        self.conn().execute(
            "UPDATE edge_evidence
             SET judge_p = ?4,
                 decision_id = ?5,
                 judged_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
             WHERE edge_id = ?1 AND source_id = ?2
               AND EXISTS (SELECT 1 FROM edge WHERE id = ?1 AND namespace = ?3)",
            rusqlite::params![edge_id, source_id, namespace, judge_p, decision_id],
        )?;
        Ok(())
    }

    /// Recompute `edge.judge_p` (and `edge.status`, unless manually reviewed or superseded)
    /// from all judged `edge_evidence` rows using damped log-odds (`alpha`, `margin`).
    pub fn recompute_edge_corroboration(
        &self,
        namespace: &str,
        edge_id: &str,
        alpha: f32,
        margin: f32,
    ) -> Result<Option<(f32, EdgeStatus)>> {
        let conn = self.conn();
        let meta: Option<(String, Option<String>, Option<f64>)> = conn
            .query_row(
                "SELECT status, evidence, judge_p FROM edge WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![edge_id, namespace],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let Some((current_status, evidence_json, current_judge_p)) = meta else {
            return Ok(None);
        };

        let mut stmt = conn.prepare(
            "SELECT judge_p FROM edge_evidence WHERE edge_id = ?1 AND judge_p IS NOT NULL",
        )?;
        let scores: Vec<f32> = stmt
            .query_map(rusqlite::params![edge_id], |r| r.get::<_, f64>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?
            .into_iter()
            .map(|p| p as f32)
            .collect();
        drop(stmt);

        let has_human_review = evidence_json
            .as_deref()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            .and_then(|v| v.get("human_review").cloned())
            .is_some();

        let Some(effective_p) = crate::corroboration::combine_corroboration_p(&scores, alpha)
        else {
            // Only revert to unjudged `proposed` if this edge previously held a judge score
            // (never downgrade 0-LLM deterministic confirmed edges with `judge_p IS NULL`).
            if current_judge_p.is_some() && !has_human_review && current_status != "superseded" {
                Self::archive_edge_history_conn(&conn, namespace, edge_id)?;
                conn.execute(
                    "UPDATE edge SET judge_p = NULL, judged_at = NULL, status = 'proposed' WHERE id = ?1 AND namespace = ?2",
                    rusqlite::params![edge_id, namespace],
                )?;
            }
            return Ok(None);
        };

        let new_ts = Self::archive_edge_history_conn(&conn, namespace, edge_id)?
            .unwrap_or_else(crate::temporal::now_utc_iso);
        let final_status = if has_human_review || current_status == "superseded" {
            // Preserve explicit human curation or supersession; still refresh judge_p for transparency.
            conn.execute(
                "UPDATE edge SET judge_p = ?3, judged_at = ?4 WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![edge_id, namespace, effective_p, new_ts],
            )?;
            match current_status.as_str() {
                "confirmed" => EdgeStatus::Confirmed,
                "tentative" => EdgeStatus::Tentative,
                "rejected" => EdgeStatus::Rejected,
                "superseded" => EdgeStatus::Superseded,
                _ => EdgeStatus::Proposed,
            }
        } else {
            let st = crate::corroboration::classify_edge_status(effective_p, margin);
            conn.execute(
                "UPDATE edge SET judge_p = ?3, status = ?4, judged_at = ?5 WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![edge_id, namespace, effective_p, st.as_str(), new_ts],
            )?;
            st
        };

        Ok(Some((effective_p, final_status)))
    }

    /// Link a node to its exact character span in a stored `source` (provenance, I7).
    /// Idempotent for identical `(node_id, source_id, char_start, char_end)`.
    pub fn add_mention(&self, node_id: &str, source_id: &str, char_start: i64, char_end: i64) -> Result<String> {
        let conn = self.conn();
        if let Some(existing) = conn
            .query_row(
                "SELECT id FROM mention WHERE node_id = ?1 AND source_id = ?2 AND char_start = ?3 AND char_end = ?4",
                rusqlite::params![node_id, source_id, char_start, char_end],
                |r| r.get::<_, String>(0),
            )
            .optional()?
        {
            return Ok(existing);
        }
        let id = Uuid::now_v7().to_string();
        conn.execute(
            "INSERT INTO mention(id, node_id, source_id, char_start, char_end) VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![id, node_id, source_id, char_start, char_end],
        )?;
        Ok(id)
    }

    /// Look up an existing `relation` node in `namespace`.
    /// When `body` is `Some(b)` (non-empty after trim), requires both normalized
    /// `label` and normalized `body` to match so distinct relation semantics
    /// never silently collide. When `body` is `None`, matches normalized `label`
    /// so callers that omit `rel_body` reuse the existing relation type.
    pub fn find_relation_node(
        &self,
        namespace: &str,
        label: &str,
        body: Option<&str>,
    ) -> Result<Option<String>> {
        let norm_label = normalize_label(label);
        if norm_label.is_empty() {
            return Ok(None);
        }
        let norm_body = body.map(normalize_label).filter(|b| !b.is_empty());
        match norm_body {
            Some(nb) => self
                .conn()
                .query_row(
                    "SELECT id FROM node
                     WHERE namespace = ?1
                       AND deleted_at IS NULL
                       AND kind = 'relation'
                       AND lower(trim(label)) = ?2
                       AND lower(trim(body)) = ?3
                     ORDER BY created_at
                     LIMIT 1",
                    rusqlite::params![namespace, norm_label, nb],
                    |r| r.get(0),
                )
                .optional()
                .map_err(Into::into),
            None => self
                .conn()
                .query_row(
                    "SELECT id FROM node
                     WHERE namespace = ?1
                       AND deleted_at IS NULL
                       AND kind = 'relation'
                       AND lower(trim(label)) = ?2
                     ORDER BY created_at
                     LIMIT 1",
                    rusqlite::params![namespace, norm_label],
                    |r| r.get(0),
                )
                .optional()
                .map_err(Into::into),
        }
    }

    /// Look up an existing content node (`kind` not `relation`/`label`) by
    /// case-insensitive trimmed label within `namespace`. Used by ingestion to
    /// reuse cross-document entities and attach extra `mention` rows instead of
    /// forking duplicate nodes.
    pub fn find_content_node_by_label(
        &self,
        namespace: &str,
        label: &str,
        preferred_kind: Option<&str>,
    ) -> Result<Option<String>> {
        let norm = normalize_label(label);
        if norm.is_empty() {
            return Ok(None);
        }
        let pref = preferred_kind.unwrap_or("");
        self.conn()
            .query_row(
                "SELECT id FROM node
                 WHERE namespace = ?1
                   AND deleted_at IS NULL
                   AND NOT EXISTS (SELECT 1 FROM node_alias na WHERE na.alias_id = node.id)
                   AND kind NOT IN ('relation', 'label', 'summary')
                   AND lower(trim(label)) = ?2
                 ORDER BY CASE WHEN kind = ?3 THEN 0 ELSE 1 END, created_at
                 LIMIT 1",
                rusqlite::params![namespace, norm, pref],
                |r| r.get(0),
            )
            .optional()
            .map_err(Into::into)
    }

    /// Extract merged surrounding source-text windows (`±margin_chars`) for all
    /// `mention` spans attached to `node_ids` in `namespace` (Ingestion I11).
    pub fn source_spans_for_nodes(
        &self,
        namespace: &str,
        node_ids: &[String],
        margin_chars: usize,
    ) -> Result<Vec<SourceSpan>> {
        if node_ids.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn();
        let ph = graph::placeholders_from(node_ids.len(), 2);
        let sql = format!(
            "SELECT DISTINCT s.id, s.uri, s.payload, m.char_start, m.char_end
             FROM mention m
             LEFT JOIN node_alias na ON na.alias_id = m.node_id
             JOIN source s ON s.id = m.source_id
             JOIN node n ON n.id = m.node_id
             WHERE n.namespace = ?1
               AND (m.node_id IN ({ph}) OR na.canonical_id IN ({ph}))
               AND s.payload IS NOT NULL
               AND m.char_start IS NOT NULL AND m.char_end IS NOT NULL
             ORDER BY s.id, m.char_start"
        );
        let mut refs: Vec<&dyn rusqlite::ToSql> = vec![&namespace];
        for id in node_ids {
            refs.push(id);
        }
        let mut stmt = conn.prepare(&sql)?;
        let raw: Vec<(String, String, String, usize, usize)> = stmt
            .query_map(refs.as_slice(), |r| {
                let s: i64 = r.get(3)?;
                let e: i64 = r.get(4)?;
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    s.max(0) as usize,
                    e.max(0) as usize,
                ))
            })?
            .collect::<std::result::Result<_, _>>()?;

        // Expand each span by margin_chars (clamped to valid UTF-8 char boundaries)
        // and merge overlapping/adjacent windows from the same source.
        #[allow(clippy::type_complexity)]
        let mut by_source: std::collections::BTreeMap<String, (String, String, Vec<(usize, usize)>)> =
            std::collections::BTreeMap::new();
        for (sid, uri, payload, start, end) in raw {
            let len = payload.len();
            if len == 0 {
                continue;
            }
            let lo = floor_char_boundary(&payload, start.min(len).saturating_sub(margin_chars));
            let hi = ceil_char_boundary(&payload, end.min(len).saturating_add(margin_chars).min(len));
            if lo >= hi {
                continue;
            }
            let entry = by_source.entry(sid).or_insert_with(|| (uri, payload, Vec::new()));
            entry.2.push((lo, hi));
        }

        let mut spans = Vec::new();
        for (source_id, (uri, payload, mut ranges)) in by_source {
            ranges.sort_by_key(|r| r.0);
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for (lo, hi) in ranges {
                if let Some(last) = merged.last_mut() {
                    if lo <= last.1 {
                        last.1 = last.1.max(hi);
                        continue;
                    }
                }
                merged.push((lo, hi));
            }
            for (lo, hi) in merged {
                spans.push(SourceSpan {
                    source_id: source_id.clone(),
                    uri: uri.clone(),
                    char_start: lo,
                    char_end: hi,
                    text: payload[lo..hi].to_string(),
                });
            }
        }
        Ok(spans)
    }

    pub fn get_node(&self, namespace: &str, id: &str) -> Result<Option<Node>> {
        self.conn()
            .query_row(
                "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until
                 FROM node WHERE id = ?1 AND namespace = ?2",
                [id, namespace],
                node_from_row,
            )
            .optional()
            .map_err(Into::into)
    }

    /// Direct active node lookup by `(namespace, slug)` (excludes soft-deleted rows; Schema v9).
    pub fn get_node_by_slug(&self, namespace: &str, slug: &str) -> Result<Option<Node>> {
        self.conn()
            .query_row(
                "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until
                 FROM node
                 WHERE namespace = ?1 AND slug = ?2 AND deleted_at IS NULL",
                [namespace, slug],
                node_from_row,
            )
            .optional()
            .map_err(Into::into)
    }

    /// Reconstruct a node's state at normalized `(as_of, known_at)` on an existing connection.
    /// Returns `None` if the node did not exist at `known_at`, was soft-deleted at `known_at`
    /// (unless `include_deleted` is true), or is outside `[valid_from, valid_until)` at `as_of`.
    pub(super) fn get_node_at_norm(
        conn: &Connection,
        namespace: &str,
        id: &str,
        as_of: Option<&str>,
        known_at: Option<&str>,
        include_deleted: bool,
    ) -> Result<Option<Node>> {
        let head_opt: Option<(Node, String, String)> = conn
            .query_row(
                "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until, created_at, updated_at
                 FROM node WHERE id = ?1 AND namespace = ?2",
                [id, namespace],
                |r| Ok((node_from_row(r)?, r.get::<_, String>(12)?, r.get::<_, String>(13)?)),
            )
            .optional()?;
        let Some((head_node, created_at, updated_at)) = head_opt else {
            return Ok(None);
        };

        let resolved = if let Some(t_tx) = known_at {
            if created_at.as_str() > t_tx {
                return Ok(None);
            }
            if updated_at.as_str() <= t_tx {
                head_node
            } else {
                let hist: Option<Node> = conn
                    .query_row(
                        "SELECT node_id, kind, label, slug, body, ?3, source_id, layer, props, deleted_at, valid_from, valid_until
                         FROM node_version
                         WHERE node_id = ?1 AND namespace = ?2 AND tx_from <= ?4 AND tx_until > ?4
                         ORDER BY version_num DESC LIMIT 1",
                        rusqlite::params![id, namespace, head_node.confidence, t_tx],
                        node_from_row,
                    )
                    .optional()?;
                if let Some(h) = hist {
                    h
                } else {
                    let earliest: Option<Node> = conn
                        .query_row(
                            "SELECT node_id, kind, label, slug, body, ?3, source_id, layer, props, deleted_at, valid_from, valid_until
                             FROM node_version
                             WHERE node_id = ?1 AND namespace = ?2
                             ORDER BY version_num ASC LIMIT 1",
                            rusqlite::params![id, namespace, head_node.confidence],
                            node_from_row,
                        )
                        .optional()?;
                    earliest.unwrap_or(head_node)
                }
            }
        } else {
            head_node
        };

        if !include_deleted && resolved.deleted_at.is_some() {
            return Ok(None);
        }
        if let Some(t_valid) = as_of {
            if !crate::temporal::is_valid_at(
                resolved.valid_from.as_deref(),
                resolved.valid_until.as_deref(),
                t_valid,
            ) {
                return Ok(None);
            }
        }
        Ok(Some(resolved))
    }

    /// Bi-temporal point-in-time node lookup (`as_of` valid time × `known_at` system time; Schema v10).
    pub fn get_node_at(
        &self,
        namespace: &str,
        id: &str,
        as_of: Option<&str>,
        known_at: Option<&str>,
    ) -> Result<Option<Node>> {
        let norm_as_of = crate::temporal::normalize_optional_timestamp(as_of)?;
        let norm_known_at = crate::temporal::normalize_optional_timestamp(known_at)?;
        let conn = self.conn();
        Self::get_node_at_norm(
            &conn,
            namespace,
            id,
            norm_as_of.as_deref(),
            norm_known_at.as_deref(),
            false,
        )
    }

    /// Complete append-only transaction-time revision history for a node (`node_version` + current `node` head).
    pub fn node_history(&self, namespace: &str, id: &str) -> Result<Vec<NodeVersion>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, node_id, namespace, version_num, kind, label, slug, body, layer,
                    props, valid_from, valid_until, source_id, deleted_at, tx_from, tx_until
             FROM node_version
             WHERE node_id = ?1 AND namespace = ?2
             ORDER BY version_num ASC",
        )?;
        let mut out: Vec<NodeVersion> = stmt
            .query_map(rusqlite::params![id, namespace], |r| {
                Ok(NodeVersion {
                    id: r.get(0)?,
                    node_id: r.get(1)?,
                    namespace: r.get(2)?,
                    version_num: r.get(3)?,
                    kind: r.get(4)?,
                    label: r.get(5)?,
                    slug: r.get(6)?,
                    body: r.get(7)?,
                    layer: r.get(8)?,
                    props: parse_props_col(r.get(9)?),
                    valid_from: r.get(10)?,
                    valid_until: r.get(11)?,
                    source_id: r.get(12)?,
                    deleted_at: r.get(13)?,
                    tx_from: r.get(14)?,
                    tx_until: Some(r.get::<_, String>(15)?),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        drop(stmt);

        let head: Option<(Node, String)> = conn
            .query_row(
                "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until, updated_at
                 FROM node WHERE id = ?1 AND namespace = ?2",
                [id, namespace],
                |r| Ok((node_from_row(r)?, r.get::<_, String>(12)?)),
            )
            .optional()?;
        if let Some((n, updated_at)) = head {
            let next_ver = out.last().map(|v| v.version_num + 1).unwrap_or(1);
            out.push(NodeVersion {
                id: format!("head:{}", id),
                node_id: id.to_string(),
                namespace: namespace.to_string(),
                version_num: next_ver,
                kind: n.kind,
                label: n.label,
                slug: n.slug,
                body: n.body,
                layer: n.layer,
                props: n.props,
                valid_from: n.valid_from,
                valid_until: n.valid_until,
                source_id: n.source_id,
                deleted_at: n.deleted_at,
                tx_from: updated_at,
                tx_until: None,
            });
        }
        Ok(out)
    }

    /// Complete append-only transaction-time revision history for an edge (`edge_history` + current `edge` head).
    pub fn edge_history(&self, namespace: &str, edge_id: &str) -> Result<Vec<EdgeHistoryRow>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, edge_id, namespace, version_num, weight, judge_p, status, evidence,
                    valid_from, valid_until, layer, props, judged_at, superseded_at, tx_from, tx_until
             FROM edge_history
             WHERE edge_id = ?1 AND namespace = ?2
             ORDER BY version_num ASC",
        )?;
        let mut out: Vec<EdgeHistoryRow> = stmt
            .query_map(rusqlite::params![edge_id, namespace], |r| {
                Ok(EdgeHistoryRow {
                    id: r.get(0)?,
                    edge_id: r.get(1)?,
                    namespace: r.get(2)?,
                    version_num: r.get(3)?,
                    weight: r.get(4)?,
                    judge_p: r.get(5)?,
                    status: r.get(6)?,
                    evidence: r.get(7)?,
                    valid_from: r.get(8)?,
                    valid_until: r.get(9)?,
                    layer: r.get(10)?,
                    props: parse_props_col(r.get(11)?),
                    judged_at: r.get(12)?,
                    superseded_at: r.get(13)?,
                    tx_from: r.get(14)?,
                    tx_until: Some(r.get::<_, String>(15)?),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        drop(stmt);

        type HeadEdge = (
            f64,
            Option<f64>,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
            String,
        );
        let head: Option<HeadEdge> = conn
            .query_row(
                "SELECT weight, judge_p, status, evidence, valid_from, valid_until, layer, props, judged_at, superseded_at, created_at
                 FROM edge WHERE id = ?1 AND namespace = ?2",
                [edge_id, namespace],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                        r.get(8)?,
                        r.get(9)?,
                        r.get(10)?,
                    ))
                },
            )
            .optional()?;
        if let Some((
            weight,
            judge_p,
            status,
            evidence,
            valid_from,
            valid_until,
            layer,
            props_raw,
            judged_at,
            superseded_at,
            created_at,
        )) = head
        {
            let next_ver = out.last().map(|v| v.version_num + 1).unwrap_or(1);
            let tx_from = out
                .last()
                .and_then(|v| v.tx_until.clone())
                .unwrap_or(created_at);
            out.push(EdgeHistoryRow {
                id: format!("head:{}", edge_id),
                edge_id: edge_id.to_string(),
                namespace: namespace.to_string(),
                version_num: next_ver,
                weight,
                judge_p,
                status,
                evidence,
                valid_from,
                valid_until,
                layer,
                props: parse_props_col(props_raw),
                judged_at,
                superseded_at,
                tx_from,
                tx_until: None,
            });
        }
        Ok(out)
    }

    /// Reconstruct all edges in `namespace` as known at normalized transaction time `t_tx`,
    /// applying ONLY alias links (`node_alias`, `relation_alias`) with `created_at <= t_tx`,
    /// overlaying `edge_history` rows (`tx_from <= t_tx < tx_until`), and falling back to
    /// `judged_at`/`superseded_at` columns for migrated pre-v10 edges.
    pub(super) fn reconstruct_edges_at_conn(
        conn: &Connection,
        namespace: &str,
        t_tx: &str,
    ) -> Result<Vec<ReconstructedEdge>> {
        let mut stmt = conn.prepare(
            "SELECT e.id,
                    COALESCE(sa.canonical_id, e.src) AS src,
                    COALESCE(da.canonical_id, e.dst) AS dst,
                    COALESCE(ra.canonical_id, e.rel_id) AS rel_id,
                    COALESCE(eh.weight, e.weight) AS weight,
                    CASE WHEN eh.id IS NOT NULL THEN eh.judge_p
                         WHEN e.judged_at IS NOT NULL AND e.judged_at > ?2 THEN NULL
                         ELSE e.judge_p END AS judge_p,
                    CASE WHEN eh.id IS NOT NULL THEN eh.status
                         WHEN e.judged_at IS NOT NULL AND e.judged_at > ?2 THEN 'proposed'
                         WHEN e.status = 'superseded' AND e.superseded_at IS NOT NULL AND e.superseded_at > ?2 THEN 'confirmed'
                         ELSE e.status END AS status,
                    CASE WHEN eh.id IS NOT NULL THEN eh.evidence ELSE e.evidence END AS evidence,
                    CASE WHEN eh.id IS NOT NULL THEN eh.valid_from ELSE e.valid_from END AS valid_from,
                    CASE WHEN eh.id IS NOT NULL THEN eh.valid_until ELSE e.valid_until END AS valid_until,
                    COALESCE(eh.layer, e.layer) AS layer,
                    CASE WHEN eh.id IS NOT NULL THEN eh.props ELSE e.props END AS props,
                    e.created_at,
                    e.src AS raw_src,
                    e.dst AS raw_dst,
                    (SELECT COUNT(*) FROM edge_evidence ee WHERE ee.edge_id = e.id AND ee.created_at <= ?2) AS src_cnt,
                    (julianday(?2) - julianday(e.created_at)) AS age_days
             FROM edge e
             LEFT JOIN node_alias sa ON sa.alias_id = e.src AND sa.created_at <= ?2
             LEFT JOIN node_alias da ON da.alias_id = e.dst AND da.created_at <= ?2
             LEFT JOIN relation_alias ra ON ra.alias_id = e.rel_id AND ra.created_at <= ?2
             LEFT JOIN edge_history eh ON eh.edge_id = e.id AND eh.tx_from <= ?2 AND eh.tx_until > ?2
             WHERE e.namespace = ?1 AND e.created_at <= ?2",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![namespace, t_tx], |r| {
                let src: String = r.get(1)?;
                let dst: String = r.get(2)?;
                let raw_src: String = r.get(13)?;
                let raw_dst: String = r.get(14)?;
                Ok(ReconstructedEdge {
                    id: r.get(0)?,
                    src,
                    dst,
                    rel_id: r.get(3)?,
                    weight: r.get(4)?,
                    judge_p: r.get(5)?,
                    status: r.get(6)?,
                    evidence: r.get(7)?,
                    valid_from: r.get(8)?,
                    valid_until: r.get(9)?,
                    layer: r.get(10)?,
                    props: parse_props_col(r.get(11)?),
                    created_at: r.get(12)?,
                    alias_induced_self_loop: raw_src != raw_dst,
                    source_count: r.get::<_, i64>(15)?.max(0) as usize,
                    age_days: r.get::<_, f64>(16).unwrap_or(0.0).max(0.0),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows
            .into_iter()
            .filter(|e| !(e.src == e.dst && e.alias_induced_self_loop))
            .collect())
    }

    /// Field-level update. Returns whether the node existed. FTS is kept in
    /// sync by trigger; re-embedding is the caller's (facade's) job.
    pub fn update_node(&self, namespace: &str, id: &str, u: &NodeUpdate) -> Result<bool> {
        self.update_node_with_vector(namespace, id, u, None)
    }

    /// Append-only snapshot of a node's current head row into `node_version` before mutating it.
    /// Returns the strictly monotonic timestamp (`> old.updated_at`) to write as the new `node.updated_at`.
    fn archive_node_version_conn(
        conn: &Connection,
        namespace: &str,
        id: &str,
    ) -> Result<Option<String>> {
        type OldNodeRow = (
            String,
            String,
            Option<String>,
            String,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
            String,
        );
        let old: Option<OldNodeRow> = conn
            .query_row(
                "SELECT kind, label, slug, body, layer, props, valid_from, valid_until, source_id, deleted_at, updated_at
                 FROM node WHERE id = ?1 AND namespace = ?2",
                [id, namespace],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                        r.get(8)?,
                        r.get(9)?,
                        r.get(10)?,
                    ))
                },
            )
            .optional()?;
        let Some((
            kind,
            label,
            slug,
            body,
            layer,
            props,
            valid_from,
            valid_until,
            source_id,
            deleted_at,
            old_updated_at,
        )) = old
        else {
            return Ok(None);
        };
        let next_ver: i64 = conn.query_row(
            "SELECT COALESCE(MAX(version_num), 0) + 1 FROM node_version WHERE node_id = ?1",
            [id],
            |r| r.get(0),
        )?;
        let new_ts = crate::temporal::next_monotonic_utc(&old_updated_at);
        let ver_id = Uuid::now_v7().to_string();
        conn.execute(
            "INSERT INTO node_version(
               id, node_id, namespace, version_num, kind, label, slug, body, layer,
               props, valid_from, valid_until, source_id, deleted_at, tx_from, tx_until
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            rusqlite::params![
                ver_id,
                id,
                namespace,
                next_ver,
                kind,
                label,
                slug,
                body,
                layer,
                props,
                valid_from,
                valid_until,
                source_id,
                deleted_at,
                old_updated_at,
                new_ts,
            ],
        )?;
        Ok(Some(new_ts))
    }

    /// Append-only snapshot of an edge's current head row into `edge_history` before mutating it.
    /// Returns the strictly monotonic timestamp (`> prev_tx_from`) for the new revision start.
    pub(super) fn archive_edge_history_conn(
        conn: &Connection,
        namespace: &str,
        edge_id: &str,
    ) -> Result<Option<String>> {
        type OldEdgeRow = (
            f64,
            Option<f64>,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
            String,
        );
        let old: Option<OldEdgeRow> = conn
            .query_row(
                "SELECT weight, judge_p, status, evidence, valid_from, valid_until, layer, props, judged_at, superseded_at, created_at
                 FROM edge WHERE id = ?1 AND namespace = ?2",
                [edge_id, namespace],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                        r.get(8)?,
                        r.get(9)?,
                        r.get(10)?,
                    ))
                },
            )
            .optional()?;
        let Some((
            weight,
            judge_p,
            status,
            evidence,
            valid_from,
            valid_until,
            layer,
            props,
            judged_at,
            superseded_at,
            created_at,
        )) = old
        else {
            return Ok(None);
        };
        let (next_ver, last_until): (i64, Option<String>) = conn.query_row(
            "SELECT COALESCE(MAX(version_num), 0) + 1, MAX(tx_until) FROM edge_history WHERE edge_id = ?1",
            [edge_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let tx_from = last_until.unwrap_or(created_at);
        let new_ts = crate::temporal::next_monotonic_utc(&tx_from);
        let hist_id = Uuid::now_v7().to_string();
        conn.execute(
            "INSERT INTO edge_history(
               id, edge_id, namespace, version_num, weight, judge_p, status, evidence,
               valid_from, valid_until, layer, props, judged_at, superseded_at, tx_from, tx_until
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            rusqlite::params![
                hist_id,
                edge_id,
                namespace,
                next_ver,
                weight,
                judge_p,
                status,
                evidence,
                valid_from,
                valid_until,
                layer,
                props,
                judged_at,
                superseded_at,
                tx_from,
                new_ts,
            ],
        )?;
        Ok(Some(new_ts))
    }

    fn update_node_in_tx(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        id: &str,
        u: &NodeUpdate,
        vec_json: Option<&str>,
    ) -> Result<bool> {
        struct ExistingNodeMeta {
            layer: String,
            deleted_at: Option<String>,
            valid_from: Option<String>,
            valid_until: Option<String>,
        }
        let existing_meta = tx
            .query_row(
                "SELECT layer, deleted_at, valid_from, valid_until FROM node WHERE id = ?1 AND namespace = ?2",
                [id, namespace],
                |r| {
                    Ok(ExistingNodeMeta {
                        layer: r.get(0)?,
                        deleted_at: r.get(1)?,
                        valid_from: r.get(2)?,
                        valid_until: r.get(3)?,
                    })
                },
            )
            .optional()?;
        let Some(ExistingNodeMeta {
            layer: node_layer,
            deleted_at,
            valid_from: cur_vf,
            valid_until: cur_vu,
        }) = existing_meta
        else {
            return Ok(false);
        };
        check_layer_writable(tx, namespace, &node_layer)?;

        let mut sets = Vec::new();
        let mut params: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();
        if let Some(v) = &u.label {
            sets.push(format!("label = ?{}", params.len() + 1));
            params.push(Box::new(v.clone()));
        }
        if let Some(v) = &u.body {
            sets.push(format!("body = ?{}", params.len() + 1));
            params.push(Box::new(v.clone()));
        }
        if let Some(v) = &u.kind {
            sets.push(format!("kind = ?{}", params.len() + 1));
            params.push(Box::new(v.clone()));
        }
        match &u.slug {
            SlugPatch::Keep => {}
            SlugPatch::Set(v) => {
                sets.push(format!("slug = ?{}", params.len() + 1));
                params.push(Box::new(v.clone()));
            }
            SlugPatch::Clear => {
                sets.push("slug = NULL".to_string());
            }
        }
        if let Some(patch) = &u.props {
            match patch {
                PropsPatch::Replace(Some(v)) => {
                    validate_props_object(v)?;
                    let json_str = serde_json::to_string(v)
                        .map_err(|e| Error::Other(format!("props serialization: {e}")))?;
                    sets.push(format!("props = ?{}", params.len() + 1));
                    params.push(Box::new(json_str));
                }
                PropsPatch::Replace(None) => {
                    sets.push("props = NULL".to_string());
                }
                PropsPatch::Merge(v) => {
                    validate_props_object(v)?;
                    let json_str = serde_json::to_string(v)
                        .map_err(|e| Error::Other(format!("props serialization: {e}")))?;
                    sets.push(format!(
                        "props = json_patch(COALESCE(props, '{{}}'), ?{})",
                        params.len() + 1
                    ));
                    params.push(Box::new(json_str));
                }
            }
        }

        let new_vf = match &u.valid_from {
            ValidTimePatch::Keep => cur_vf,
            ValidTimePatch::Set(raw) => Some(crate::temporal::normalize_timestamp(raw)?),
            ValidTimePatch::Clear => None,
        };
        let new_vu = match &u.valid_until {
            ValidTimePatch::Keep => cur_vu,
            ValidTimePatch::Set(raw) => Some(crate::temporal::normalize_timestamp(raw)?),
            ValidTimePatch::Clear => None,
        };
        crate::temporal::validate_validity_interval(new_vf.as_deref(), new_vu.as_deref())?;
        match &u.valid_from {
            ValidTimePatch::Keep => {}
            ValidTimePatch::Set(_) => {
                sets.push(format!("valid_from = ?{}", params.len() + 1));
                params.push(Box::new(new_vf.clone()));
            }
            ValidTimePatch::Clear => {
                sets.push("valid_from = NULL".to_string());
            }
        }
        match &u.valid_until {
            ValidTimePatch::Keep => {}
            ValidTimePatch::Set(_) => {
                sets.push(format!("valid_until = ?{}", params.len() + 1));
                params.push(Box::new(new_vu.clone()));
            }
            ValidTimePatch::Clear => {
                sets.push("valid_until = NULL".to_string());
            }
        }

        let existed = if sets.is_empty() {
            true
        } else {
            let new_ts = Self::archive_node_version_conn(tx, namespace, id)?
                .unwrap_or_else(crate::temporal::now_utc_iso);
            sets.push(format!("updated_at = ?{}", params.len() + 1));
            params.push(Box::new(new_ts));
            let sql = format!(
                "UPDATE node SET {} WHERE id = ?{} AND namespace = ?{}",
                sets.join(", "),
                params.len() + 1,
                params.len() + 2
            );
            params.push(Box::new(id.to_string()));
            params.push(Box::new(namespace.to_string()));
            let refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|p| p.as_ref()).collect();
            tx.execute(&sql, refs.as_slice())? > 0
        };

        if !existed {
            return Ok(false);
        }

        if deleted_at.is_none() {
            if let Some(json) = vec_json {
                let (rowid, kind): (i64, String) = tx.query_row(
                    "SELECT rowid, kind FROM node WHERE id = ?1 AND namespace = ?2",
                    [id, namespace],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )?;
                tx.execute("DELETE FROM node_vec WHERE rowid = ?1", [rowid])?;
                tx.execute(
                    "INSERT INTO node_vec(rowid, embedding, namespace, kind) VALUES (?1, ?2, ?3, ?4)",
                    rusqlite::params![rowid, json, namespace, kind],
                )?;
            } else if let Some(new_kind) = &u.kind {
                if node_vec_exists(tx) {
                    let rowid: i64 = tx.query_row(
                        "SELECT rowid FROM node WHERE id = ?1 AND namespace = ?2",
                        [id, namespace],
                        |r| r.get(0),
                    )?;
                    tx.execute(
                        "UPDATE node_vec SET kind = ?1 WHERE rowid = ?2",
                        rusqlite::params![new_kind, rowid],
                    )?;
                }
            }
        }
        Ok(true)
    }

    fn create_node_in_tx(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        mut node: Node,
        vec_json: Option<&str>,
    ) -> Result<String> {
        let layer = if node.layer.trim().is_empty() {
            DEFAULT_LAYER.to_string()
        } else {
            normalize_layer_name(&node.layer)?
        };
        check_layer_writable(tx, namespace, &layer)?;
        node.layer = layer;
        node.valid_from =
            crate::temporal::normalize_optional_timestamp(node.valid_from.as_deref())?;
        node.valid_until =
            crate::temporal::normalize_optional_timestamp(node.valid_until.as_deref())?;
        crate::temporal::validate_validity_interval(
            node.valid_from.as_deref(),
            node.valid_until.as_deref(),
        )?;
        let props_json = serialize_props_opt(&node.props)?;
        let id = node.id.unwrap_or_else(|| Uuid::now_v7().to_string());
        tx.execute(
            "INSERT INTO node(id, namespace, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            rusqlite::params![
                id,
                namespace,
                node.kind,
                node.label,
                node.slug,
                node.body,
                node.confidence,
                node.source_id,
                node.layer,
                props_json,
                node.deleted_at,
                node.valid_from,
                node.valid_until
            ],
        )?;
        if node.deleted_at.is_none() {
            if let Some(json) = vec_json {
                let rowid = tx.last_insert_rowid();
                tx.execute("DELETE FROM node_vec WHERE rowid = ?1", [rowid])?;
                tx.execute(
                    "INSERT INTO node_vec(rowid, embedding, namespace, kind) VALUES (?1, ?2, ?3, ?4)",
                    rusqlite::params![rowid, json, namespace, node.kind],
                )?;
            }
        }
        Ok(id)
    }

    fn soft_delete_node_in_tx(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        id: &str,
        has_vec: bool,
    ) -> Result<Option<bool>> {
        let row: Option<(i64, String, Option<String>)> = tx
            .query_row(
                "SELECT rowid, layer, deleted_at FROM node WHERE id = ?1 AND namespace = ?2",
                [id, namespace],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let Some((rowid, layer, deleted_at)) = row else {
            return Ok(None);
        };
        check_layer_writable(tx, namespace, &layer)?;
        if deleted_at.is_some() {
            return Ok(Some(false));
        }
        let now = Self::archive_node_version_conn(tx, namespace, id)?
            .unwrap_or_else(crate::temporal::now_utc_iso);
        // Remove any `node_alias` links touching `id` so `node_alias` never points
        // to/from a soft-deleted node (keeps remaining aliases visible and Undo/Redo clean).
        tx.execute(
            "DELETE FROM node_alias WHERE alias_id = ?1 OR canonical_id = ?1",
            [id],
        )?;
        tx.execute(
            "UPDATE node SET deleted_at = ?3, updated_at = ?3 WHERE rowid = ?1 AND namespace = ?2",
            rusqlite::params![rowid, namespace, now],
        )?;
        if has_vec {
            tx.execute("DELETE FROM node_vec WHERE rowid = ?1", [rowid])?;
        }
        Ok(Some(true))
    }

    fn restore_node_in_tx(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        id: &str,
    ) -> Result<Option<RestoreOutcome>> {
        let row: Option<(i64, String, Option<String>, Option<String>)> = tx
            .query_row(
                "SELECT rowid, layer, slug, deleted_at FROM node WHERE id = ?1 AND namespace = ?2",
                [id, namespace],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        let Some((rowid, layer, slug, deleted_at)) = row else {
            return Ok(None);
        };
        check_layer_writable(tx, namespace, &layer)?;
        if deleted_at.is_none() {
            return Ok(Some(RestoreOutcome {
                restored: false,
                already_active: true,
                cleared_conflicting_slug: None,
                slug,
                note: None,
            }));
        }

        let mut cleared_conflicting_slug = None;
        let mut final_slug = slug.clone();
        let mut note = None;

        if let Some(ref s) = slug {
            let conflict: bool = tx
                .query_row(
                    "SELECT 1 FROM node
                     WHERE namespace = ?1 AND slug = ?2 AND deleted_at IS NULL AND id <> ?3
                     LIMIT 1",
                    rusqlite::params![namespace, s, id],
                    |_| Ok(true),
                )
                .optional()?
                .unwrap_or(false);
            if conflict {
                cleared_conflicting_slug = Some(s.clone());
                final_slug = None;
                note = Some(format!(
                    "Restored node {id}, but cleared conflicting slug '{s}' because another active node already uses it"
                ));
            }
        }

        let now = Self::archive_node_version_conn(tx, namespace, id)?
            .unwrap_or_else(crate::temporal::now_utc_iso);
        if cleared_conflicting_slug.is_some() {
            tx.execute(
                "UPDATE node SET deleted_at = NULL, slug = NULL, updated_at = ?3
                 WHERE rowid = ?1 AND namespace = ?2",
                rusqlite::params![rowid, namespace, now],
            )?;
        } else {
            tx.execute(
                "UPDATE node SET deleted_at = NULL, updated_at = ?3
                 WHERE rowid = ?1 AND namespace = ?2",
                rusqlite::params![rowid, namespace, now],
            )?;
        }

        Ok(Some(RestoreOutcome {
            restored: true,
            already_active: false,
            cleared_conflicting_slug,
            slug: final_slug,
            note,
        }))
    }

    fn add_edge_in_tx(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        edge: Edge,
    ) -> Result<String> {
        let id = edge.id.unwrap_or_else(|| Uuid::now_v7().to_string());
        let layer = if edge.layer.trim().is_empty() {
            DEFAULT_LAYER.to_string()
        } else {
            normalize_layer_name(&edge.layer)?
        };
        let valid_from = crate::temporal::normalize_optional_timestamp(edge.valid_from.as_deref())?;
        let valid_until =
            crate::temporal::normalize_optional_timestamp(edge.valid_until.as_deref())?;
        if let (Some(vf), Some(vu)) = (&valid_from, &valid_until) {
            if vf >= vu {
                return Err(Error::Other(format!(
                    "edge valid_from ({vf}) must be strictly earlier than valid_until ({vu})"
                )));
            }
        }
        let props_json = serialize_props_opt(&edge.props)?;
        check_layer_writable(tx, namespace, &layer)?;
        let superseded_at = if edge.status == EdgeStatus::Superseded {
            Some(crate::temporal::now_utc_iso())
        } else {
            None
        };
        tx.execute(
            "INSERT INTO edge(id, namespace, src, dst, rel_id, weight, status, evidence, valid_from, valid_until, layer, props, superseded_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            rusqlite::params![
                id,
                namespace,
                edge.src,
                edge.dst,
                edge.rel_id,
                edge.weight,
                edge.status.as_str(),
                edge.evidence,
                valid_from,
                valid_until,
                layer,
                props_json,
                superseded_at
            ],
        )?;
        Ok(id)
    }

    fn update_edge_in_tx(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        edge_id: &str,
        u: &EdgeUpdate,
    ) -> Result<bool> {
        let existing: Option<(Option<String>, Option<String>, String)> = tx
            .query_row(
                "SELECT valid_from, valid_until, layer FROM edge WHERE id = ?1 AND namespace = ?2",
                [edge_id, namespace],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let Some((cur_vf, cur_vu, cur_layer)) = existing else {
            return Ok(false);
        };
        check_layer_writable(tx, namespace, &cur_layer)?;

        let mut sets: Vec<String> = Vec::new();
        let mut params: Vec<rusqlite::types::Value> = vec![
            rusqlite::types::Value::Text(edge_id.to_string()),
            rusqlite::types::Value::Text(namespace.to_string()),
        ];
        let mut push_param = |v: rusqlite::types::Value| -> String {
            params.push(v);
            format!("?{}", params.len())
        };

        let mut set_judged_now = false;
        let mut clear_judged = false;
        let mut set_superseded_now = false;
        let mut clear_superseded = false;

        if let Some(st) = u.status {
            let ph = push_param(rusqlite::types::Value::Text(st.as_str().to_string()));
            sets.push(format!("status = {ph}"));
            if st == EdgeStatus::Superseded {
                set_superseded_now = true;
            } else {
                clear_superseded = true;
            }
        }
        if let Some(w) = u.weight {
            let ph = push_param(rusqlite::types::Value::Real(w));
            sets.push(format!("weight = {ph}"));
        }
        if let Some(jp_opt) = u.judge_p {
            let ph = push_param(match jp_opt {
                Some(p) => {
                    set_judged_now = true;
                    rusqlite::types::Value::Real(p)
                }
                None => {
                    clear_judged = true;
                    rusqlite::types::Value::Null
                }
            });
            sets.push(format!("judge_p = {ph}"));
        }
        if let Some(ev_opt) = &u.evidence {
            let ph = push_param(match ev_opt {
                Some(ev) => rusqlite::types::Value::Text(ev.clone()),
                None => rusqlite::types::Value::Null,
            });
            sets.push(format!("evidence = {ph}"));
        }

        let new_vf = match &u.valid_from {
            Some(opt) => crate::temporal::normalize_optional_timestamp(opt.as_deref())?,
            None => cur_vf,
        };
        let new_vu = match &u.valid_until {
            Some(opt) => crate::temporal::normalize_optional_timestamp(opt.as_deref())?,
            None => cur_vu,
        };
        if let (Some(vf), Some(vu)) = (&new_vf, &new_vu) {
            if vf >= vu {
                return Err(Error::Other(format!(
                    "edge valid_from ({vf}) must be strictly earlier than valid_until ({vu})"
                )));
            }
        }
        if u.valid_from.is_some() {
            let ph = push_param(match &new_vf {
                Some(s) => rusqlite::types::Value::Text(s.clone()),
                None => rusqlite::types::Value::Null,
            });
            sets.push(format!("valid_from = {ph}"));
        }
        if u.valid_until.is_some() {
            let ph = push_param(match &new_vu {
                Some(s) => rusqlite::types::Value::Text(s.clone()),
                None => rusqlite::types::Value::Null,
            });
            sets.push(format!("valid_until = {ph}"));
        }
        if let Some(lay) = &u.layer {
            let norm = if lay.trim().is_empty() {
                DEFAULT_LAYER.to_string()
            } else {
                normalize_layer_name(lay)?
            };
            check_layer_writable(tx, namespace, &norm)?;
            let ph = push_param(rusqlite::types::Value::Text(norm));
            sets.push(format!("layer = {ph}"));
        }
        if let Some(patch) = &u.props {
            match patch {
                PropsPatch::Replace(opt) => {
                    let s = serialize_props_opt(opt)?;
                    let ph = push_param(match s {
                        Some(json_str) => rusqlite::types::Value::Text(json_str),
                        None => rusqlite::types::Value::Null,
                    });
                    sets.push(format!("props = {ph}"));
                }
                PropsPatch::Merge(val) => {
                    validate_props_object(val)?;
                    let patch_str = serde_json::to_string(val)
                        .map_err(|e| Error::Other(format!("props serialization: {e}")))?;
                    let ph = push_param(rusqlite::types::Value::Text(patch_str));
                    sets.push(format!("props = json_patch(COALESCE(props, '{{}}'), {ph})"));
                }
            }
        }

        if sets.is_empty() {
            return Ok(true);
        }
        let new_ts = Self::archive_edge_history_conn(tx, namespace, edge_id)?
            .unwrap_or_else(crate::temporal::now_utc_iso);
        if set_judged_now {
            let ph = push_param(rusqlite::types::Value::Text(new_ts.clone()));
            sets.push(format!("judged_at = {ph}"));
        } else if clear_judged {
            sets.push("judged_at = NULL".to_string());
        }
        if set_superseded_now {
            let ph = push_param(rusqlite::types::Value::Text(new_ts));
            sets.push(format!("superseded_at = {ph}"));
        } else if clear_superseded {
            sets.push("superseded_at = NULL".to_string());
        }
        let sql = format!(
            "UPDATE edge SET {} WHERE id = ?1 AND namespace = ?2",
            sets.join(", ")
        );
        let refs: Vec<&dyn rusqlite::ToSql> =
            params.iter().map(|p| p as &dyn rusqlite::ToSql).collect();
        tx.execute(&sql, refs.as_slice())?;
        Ok(true)
    }

    /// Field-level edge update (including RFC 7396 merge patch on `edge.props`).
    pub fn update_edge(&self, namespace: &str, edge_id: &str, u: &EdgeUpdate) -> Result<bool> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let ok = Self::update_edge_in_tx(&tx, namespace, edge_id, u)?;
        tx.commit()?;
        Ok(ok)
    }

    fn alias_node_in_tx(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        alias_id: &str,
        canonical_id: &str,
        source_id: Option<&str>,
        judge_p: Option<f64>,
        decision_id: Option<&str>,
    ) -> Result<()> {
        if alias_id == canonical_id {
            return Err(Error::Other(
                "node_alias: alias_id and canonical_id must differ".into(),
            ));
        }
        let load = |id: &str| -> Result<(String, String, Option<String>)> {
            tx.query_row(
                "SELECT namespace, kind, deleted_at FROM node WHERE id = ?1",
                [id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?
            .ok_or_else(|| Error::Other(format!("node_alias: node {id} not found")))
        };
        let (a_ns, a_kind, a_del) = load(alias_id)?;
        let (c_ns, c_kind, c_del) = load(canonical_id)?;
        if a_ns != namespace || c_ns != namespace {
            return Err(Error::Other(
                "node_alias cannot cross namespaces".into(),
            ));
        }
        if a_kind == "relation" || c_kind == "relation" {
            return Err(Error::Other(
                "node_alias cannot link kind='relation' nodes (use relation_alias)".into(),
            ));
        }
        if a_del.is_some() || c_del.is_some() {
            return Err(Error::Other(
                "node_alias cannot link soft-deleted nodes".into(),
            ));
        }
        let canon_is_alias: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM node_alias WHERE alias_id = ?1)",
            [canonical_id],
            |r| r.get::<_, i64>(0),
        )? != 0;
        if canon_is_alias {
            return Err(Error::Other(format!(
                "node_alias 1-hop invariant: canonical_id {canonical_id} is itself already an alias"
            )));
        }
        // Atomically flatten any existing `X -> alias_id` links to `X -> canonical_id`
        // before inserting `alias_id -> canonical_id` so depth stays strictly 1.
        tx.execute(
            "UPDATE node_alias SET canonical_id = ?2 WHERE canonical_id = ?1",
            rusqlite::params![alias_id, canonical_id],
        )?;
        tx.execute(
            "INSERT INTO node_alias(alias_id, canonical_id, source_id, judge_p, decision_id)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(alias_id) DO UPDATE SET
               canonical_id = excluded.canonical_id,
               source_id = excluded.source_id,
               judge_p = excluded.judge_p,
               decision_id = excluded.decision_id",
            rusqlite::params![alias_id, canonical_id, source_id, judge_p, decision_id],
        )?;
        Ok(())
    }

    fn unalias_node_in_tx(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        alias_id: &str,
    ) -> Result<bool> {
        let n = tx.execute(
            "DELETE FROM node_alias
             WHERE alias_id = ?1
               AND EXISTS (SELECT 1 FROM node WHERE id = ?1 AND namespace = ?2)",
            rusqlite::params![alias_id, namespace],
        )?;
        Ok(n > 0)
    }

    pub fn alias_node(
        &self,
        namespace: &str,
        alias_id: &str,
        canonical_id: &str,
        source_id: Option<&str>,
        judge_p: Option<f64>,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        Self::alias_node_in_tx(&tx, namespace, alias_id, canonical_id, source_id, judge_p, decision_id)?;
        tx.commit()?;
        Ok(())
    }

    pub fn unalias_node(&self, namespace: &str, alias_id: &str) -> Result<bool> {
        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let ok = Self::unalias_node_in_tx(&tx, namespace, alias_id)?;
        tx.commit()?;
        Ok(ok)
    }

    pub fn list_node_aliases(
        &self,
        namespace: &str,
        canonical_id: Option<&str>,
    ) -> Result<Vec<NodeAliasRow>> {
        let conn = self.conn();
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<NodeAliasRow> {
            Ok(NodeAliasRow {
                alias_id: r.get(0)?,
                canonical_id: r.get(1)?,
                alias_label: r.get(2)?,
                canonical_label: r.get(3)?,
                source_id: r.get(4)?,
                judge_p: r.get(5)?,
                decision_id: r.get(6)?,
                created_at: r.get(7)?,
            })
        };
        if let Some(cid) = canonical_id {
            let mut stmt = conn.prepare(
                "SELECT na.alias_id, na.canonical_id, a.label, c.label,
                        na.source_id, na.judge_p, na.decision_id, na.created_at
                 FROM node_alias na
                 JOIN node a ON a.id = na.alias_id
                 JOIN node c ON c.id = na.canonical_id
                 WHERE a.namespace = ?1 AND na.canonical_id = ?2
                 ORDER BY na.created_at ASC, na.alias_id ASC",
            )?;
            let rows = stmt
                .query_map(rusqlite::params![namespace, cid], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(rows)
        } else {
            let mut stmt = conn.prepare(
                "SELECT na.alias_id, na.canonical_id, a.label, c.label,
                        na.source_id, na.judge_p, na.decision_id, na.created_at
                 FROM node_alias na
                 JOIN node a ON a.id = na.alias_id
                 JOIN node c ON c.id = na.canonical_id
                 WHERE a.namespace = ?1
                 ORDER BY na.created_at ASC, na.alias_id ASC",
            )?;
            let rows = stmt
                .query_map([namespace], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(rows)
        }
    }

    pub fn resolve_canonical_node_id(&self, namespace: &str, id: &str) -> Result<String> {
        let conn = self.conn();
        let canon: Option<String> = conn
            .query_row(
                "SELECT na.canonical_id
                 FROM node_alias na
                 JOIN node a ON a.id = na.alias_id
                 WHERE a.namespace = ?1 AND na.alias_id = ?2",
                rusqlite::params![namespace, id],
                |r| r.get(0),
            )
            .optional()?;
        Ok(canon.unwrap_or_else(|| id.to_string()))
    }

    fn set_edge_status_in_tx(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        edge_id: &str,
        status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<bool> {
        let Some(new_ts) = Self::archive_edge_history_conn(tx, namespace, edge_id)? else {
            return Ok(false);
        };
        let superseded_at: Option<&str> = if status == EdgeStatus::Superseded {
            Some(new_ts.as_str())
        } else {
            None
        };
        let n = if let Some(r) = reason {
            tx.execute(
                "UPDATE edge SET status = ?3, superseded_at = ?5,
                 evidence = json_set(COALESCE(evidence, '{}'), '$.human_review',
                            json_object('status', ?3, 'reason', ?4, 'at', ?6))
                 WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![edge_id, namespace, status.as_str(), r, superseded_at, new_ts],
            )?
        } else {
            tx.execute(
                "UPDATE edge SET status = ?3, superseded_at = ?4 WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![edge_id, namespace, status.as_str(), superseded_at],
            )?
        };
        Ok(n > 0)
    }

    /// Field-level update and optional `node_vec` refresh inside a single
    /// SQLite transaction. Returns whether the node existed.
    pub fn update_node_with_vector(
        &self,
        namespace: &str,
        id: &str,
        u: &NodeUpdate,
        embedding: Option<&[f32]>,
    ) -> Result<bool> {
        let vec_json = match embedding {
            Some(v) => Some(
                serde_json::to_string(v)
                    .map_err(|e| Error::Embed(format!("vector serialization: {e}")))?,
            ),
            None => None,
        };
        let mut conn = self.conn();
        if vec_json.is_some() && !node_vec_exists(&conn) {
            return Err(Error::NoEmbedder);
        }
        let tx = conn.transaction()?;
        let existed = Self::update_node_in_tx(&tx, namespace, id, u, vec_json.as_deref())?;
        if !existed {
            return Ok(false);
        }
        tx.commit()?;
        Ok(true)
    }

    /// Soft-delete an active node (`deleted_at = now`), removing it from `node_fts` (via trigger)
    /// and `node_vec` while keeping its row and original slug for Undo/Restore.
    pub fn soft_delete_node(&self, namespace: &str, id: &str) -> Result<bool> {
        let mut conn = self.conn();
        let has_vec = node_vec_exists(&conn);
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let changed = Self::soft_delete_node_in_tx(&tx, namespace, id, has_vec)?
            .unwrap_or(false);
        tx.commit()?;
        Ok(changed)
    }

    /// Restore a soft-deleted node (`deleted_at = NULL`), automatically clearing any conflicting
    /// slug if another active node now holds it in `namespace`.
    pub fn restore_node(&self, namespace: &str, id: &str) -> Result<RestoreOutcome> {
        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let outcome = Self::restore_node_in_tx(&tx, namespace, id)?.unwrap_or(RestoreOutcome {
            restored: false,
            already_active: false,
            cleared_conflicting_slug: None,
            slug: None,
            note: None,
        });
        tx.commit()?;
        Ok(outcome)
    }

    /// Execute multiple graph mutations atomically in one `BEGIN IMMEDIATE ... COMMIT` transaction.
    /// Any error rolls back every prior operation in the batch cleanly.
    pub fn apply_batch(&self, namespace: &str, ops: Vec<BatchOp>) -> Result<BatchReport> {
        if ops.is_empty() {
            return Ok(BatchReport::default());
        }
        let any_vec = ops.iter().any(|op| match op {
            BatchOp::CreateNode { embedding, .. } | BatchOp::UpdateNode { embedding, .. } => {
                embedding.is_some()
            }
            _ => false,
        });
        let mut conn = self.conn();
        let has_vec = node_vec_exists(&conn);
        if any_vec && !has_vec {
            return Err(Error::NoEmbedder);
        }

        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let mut report = BatchReport::default();
        for op in ops {
            match op {
                BatchOp::CreateNode { node, embedding } => {
                    let vec_json = match embedding {
                        Some(v) => Some(
                            serde_json::to_string(&v)
                                .map_err(|e| Error::Embed(format!("vector serialization: {e}")))?,
                        ),
                        None => None,
                    };
                    let id = Self::create_node_in_tx(&tx, namespace, node, vec_json.as_deref())?;
                    report.created_node_ids.push(id);
                }
                BatchOp::UpdateNode {
                    id,
                    update,
                    embedding,
                } => {
                    let vec_json = match embedding {
                        Some(v) => Some(
                            serde_json::to_string(&v)
                                .map_err(|e| Error::Embed(format!("vector serialization: {e}")))?,
                        ),
                        None => None,
                    };
                    let existed =
                        Self::update_node_in_tx(&tx, namespace, &id, &update, vec_json.as_deref())?;
                    if !existed {
                        return Err(Error::Other(format!(
                            "apply_batch: UpdateNode target {id} not found in namespace {namespace}"
                        )));
                    }
                    report.updated_node_ids.push(id);
                }
                BatchOp::SoftDeleteNode { id } => {
                    match Self::soft_delete_node_in_tx(&tx, namespace, &id, has_vec)? {
                        Some(_) => report.soft_deleted_node_ids.push(id),
                        None => {
                            return Err(Error::Other(format!(
                                "apply_batch: SoftDeleteNode target {id} not found in namespace {namespace}"
                            )));
                        }
                    }
                }
                BatchOp::RestoreNode { id } => {
                    match Self::restore_node_in_tx(&tx, namespace, &id)? {
                        Some(outcome) => {
                            report.restored_node_ids.push(id);
                            if let Some(n) = outcome.note {
                                report.notes.push(n);
                            }
                        }
                        None => {
                            return Err(Error::Other(format!(
                                "apply_batch: RestoreNode target {id} not found in namespace {namespace}"
                            )));
                        }
                    }
                }
                BatchOp::AddEdge { edge } => {
                    let eid = Self::add_edge_in_tx(&tx, namespace, edge)?;
                    report.added_edge_ids.push(eid);
                }
                BatchOp::SetEdgeStatus {
                    edge_id,
                    status,
                    reason,
                } => {
                    let ok = Self::set_edge_status_in_tx(
                        &tx,
                        namespace,
                        &edge_id,
                        status,
                        reason.as_deref(),
                    )?;
                    if !ok {
                        return Err(Error::Other(format!(
                            "apply_batch: SetEdgeStatus target {edge_id} not found in namespace {namespace}"
                        )));
                    }
                    report.updated_edge_ids.push(edge_id);
                }
                BatchOp::UpdateEdge { edge_id, update } => {
                    let ok = Self::update_edge_in_tx(&tx, namespace, &edge_id, &update)?;
                    if !ok {
                        return Err(Error::Other(format!(
                            "apply_batch: UpdateEdge target {edge_id} not found in namespace {namespace}"
                        )));
                    }
                    report.updated_edge_ids.push(edge_id);
                }
                BatchOp::AliasNode {
                    alias_id,
                    canonical_id,
                    source_id,
                    judge_p,
                    decision_id,
                } => {
                    Self::alias_node_in_tx(
                        &tx,
                        namespace,
                        &alias_id,
                        &canonical_id,
                        source_id.as_deref(),
                        judge_p,
                        decision_id.as_deref(),
                    )?;
                    report.updated_node_ids.push(alias_id);
                }
                BatchOp::UnaliasNode { alias_id } => {
                    if Self::unalias_node_in_tx(&tx, namespace, &alias_id)? {
                        report.updated_node_ids.push(alias_id);
                    }
                }
            }
        }
        tx.commit()?;
        Ok(report)
    }

    /// Raw edges incident to any node in `node_ids` or matching `extra_edge_ids` (all statuses,
    /// including edges on soft-deleted nodes; used for Undo/Redo state capture).
    pub fn edges_for_nodes_raw(
        &self,
        namespace: &str,
        node_ids: &[String],
        extra_edge_ids: &[String],
    ) -> Result<Vec<EdgeRow>> {
        if node_ids.is_empty() && extra_edge_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut clauses: Vec<String> = Vec::new();
        let mut params: Vec<Box<dyn rusqlite::ToSql>> = vec![Box::new(namespace.to_string())];
        if !node_ids.is_empty() {
            let start = params.len() + 1;
            let ph = graph::placeholders_from(node_ids.len(), start);
            for id in node_ids {
                params.push(Box::new(id.clone()));
            }
            clauses.push(format!("(src IN ({ph}) OR dst IN ({ph}))"));
        }
        if !extra_edge_ids.is_empty() {
            let start = params.len() + 1;
            let ph = graph::placeholders_from(extra_edge_ids.len(), start);
            for id in extra_edge_ids {
                params.push(Box::new(id.clone()));
            }
            clauses.push(format!("id IN ({ph})"));
        }
        let sql = format!(
            "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer, props
             FROM edge
             WHERE namespace = ?1 AND ({})
             ORDER BY created_at ASC, id ASC",
            clauses.join(" OR ")
        );
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|p| p.as_ref()).collect();
        let rows = stmt
            .query_map(refs.as_slice(), edge_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn add_edge(&self, namespace: &str, edge: Edge) -> Result<String> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let id = Self::add_edge_in_tx(&tx, namespace, edge)?;
        tx.commit()?;
        Ok(id)
    }

    /// Edges are never deleted (status only); nodes may be. Vec0 cleanup is
    /// core-owned because `node_vec` may not exist yet (degraded mode, D18).
    pub fn delete_node(&self, namespace: &str, id: &str) -> Result<()> {
        let mut conn = self.conn();
        let has_vec = node_vec_exists(&conn);
        let tx = conn.transaction()?;
        let row: Option<(i64, String)> = tx
            .query_row(
                "SELECT rowid, layer FROM node WHERE id = ?1 AND namespace = ?2",
                [id, namespace],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((rowid, layer)) = row else { return Ok(()) };
        check_layer_writable(&tx, namespace, &layer)?;
        // Clean up edges incident to this node (src/dst) and their dependent rows;
        // intentionally does NOT delete edges where this node is `rel_id` so active
        // relation vocabulary nodes remain FK-protected.
        let incident_edges: Vec<String> = {
            let mut stmt = tx.prepare(
                "SELECT id FROM edge WHERE namespace = ?1 AND (src = ?2 OR dst = ?2)",
            )?;
            let out: Vec<_> = stmt
                .query_map(rusqlite::params![namespace, id], |r| r.get::<_, String>(0))?
                .collect::<std::result::Result<_, _>>()?;
            out
        };
        for eid in &incident_edges {
            tx.execute(
                "DELETE FROM contradiction WHERE edge_a = ?1 OR edge_b = ?1",
                [eid],
            )?;
            tx.execute("DELETE FROM edge_history WHERE edge_id = ?1", [eid])?;
            tx.execute("DELETE FROM edge_evidence WHERE edge_id = ?1", [eid])?;
            tx.execute("DELETE FROM edge_usage WHERE edge_id = ?1", [eid])?;
            tx.execute("DELETE FROM edge WHERE id = ?1", [eid])?;
        }
        tx.execute("DELETE FROM node_version WHERE node_id = ?1", [id])?;
        tx.execute("DELETE FROM mention WHERE node_id = ?1", [id])?;
        tx.execute("DELETE FROM node_usage WHERE node_id = ?1", [id])?;
        tx.execute("DELETE FROM node WHERE rowid = ?1", [rowid])?;
        if has_vec {
            tx.execute("DELETE FROM node_vec WHERE rowid = ?1", [rowid])?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Core-owned vec0 upsert (insert after embed, refresh after update).
    /// DELETE + INSERT in one transaction: vec0 fixes the dimension at table
    /// creation, and the row must carry the node's namespace/kind metadata.
    pub fn upsert_vector(&self, namespace: &str, id: &str, embedding: &[f32]) -> Result<()> {
        let mut conn = self.conn();
        let row: Option<(i64, String)> = conn
            .query_row(
                "SELECT rowid, kind FROM node WHERE id = ?1 AND namespace = ?2",
                [id, namespace],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((rowid, kind)) = row else {
            return Err(Error::Other(format!("upsert_vector: node {id} not found")));
        };
        if !node_vec_exists(&conn) {
            return Err(Error::NoEmbedder);
        }
        let json = serde_json::to_string(embedding)
            .map_err(|e| Error::Embed(format!("vector serialization: {e}")))?;
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM node_vec WHERE rowid = ?1", [rowid])?;
        tx.execute(
            "INSERT INTO node_vec(rowid, embedding, namespace, kind) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![rowid, json, namespace, kind],
        )?;
        tx.commit()?;
        Ok(())
    }

}
