//! Embedder/meta guards, reasoning reads/writes, deterministic symbolic SQL primitives, and relation tags.

use rusqlite::OptionalExtension;
use uuid::Uuid;

use crate::error::{Error, Result};
use crate::graph;
use crate::model::{
    normalize_layer_name, validate_prop_path, CommunityEdge, Decision, EdgeRow, EdgeStatus, Node,
    NodeFilter, NodeOrder,
};

use super::super::meta;
use super::migrate::ensure_node_vec;
use super::read_models::edge_row;
use super::{
    build_node_filter_where, cosine_from_blob, find_word_boundary_span, node_from_row,
    node_vec_exists, normalize_label, SqliteStore,
};

impl SqliteStore {
    // -- embedder configuration + D17 guards ---------------------------------

    /// Record the embedder and lazily create `node_vec` at its dimension.
    /// A different model/dimension than the store already holds is an error,
    /// never a silent mix (D17).
    pub fn set_embedder(&self, model: &str, dim: usize) -> Result<()> {
        let conn = self.conn();
        let stored_model = meta::get(&conn, "embedding_model")?;
        let stored_dim = meta::get(&conn, "embedding_dim")?;
        match (stored_model, stored_dim) {
            (Some(m), Some(d)) => {
                if m != model || d != dim.to_string() {
                    return Err(Error::EmbedderMismatch {
                        stored_model: m, stored_dim: d,
                        model: model.to_string(), dim,
                    });
                }
            }
            (None, None) => {
                meta::set(&conn, "embedding_model", model)?;
                meta::set(&conn, "embedding_dim", &dim.to_string())?;
            }
            _ => return Err(Error::Schema("partial embedder meta (model/dim disagree)".into())),
        }
        ensure_node_vec(&conn, dim)
    }

    pub fn node_vec_exists(&self) -> bool {
        node_vec_exists(&self.conn())
    }

    // -- judge capability persistence in `meta` --------------------------------

    /// Cached judge capabilities for `model` from `meta`, avoiding repeated
    /// ~3–4 min startup discovery probes across process restarts.
    pub fn judge_caps(&self, model: &str) -> Result<Option<crate::judge::JudgeCaps>> {
        let key = format!("judge_caps:{model}");
        let raw = meta::get(&self.conn(), &key)?;
        match raw {
            Some(s) => match serde_json::from_str(&s) {
                Ok(c) => Ok(Some(c)),
                Err(_) => Ok(None), // corrupted/old cache → re-discover cleanly
            },
            None => Ok(None),
        }
    }

    /// Persist discovered judge capabilities for `model` in `meta`.
    pub fn set_judge_caps(&self, model: &str, caps: &crate::judge::JudgeCaps) -> Result<()> {
        let key = format!("judge_caps:{model}");
        let json = serde_json::to_string(caps)
            .map_err(|e| Error::Other(format!("judge_caps serialize: {e}")))?;
        meta::set(&self.conn(), &key, &json)
    }

    /// Drop cached judge capabilities for `model` to force fresh discovery.
    pub fn clear_judge_caps(&self, model: &str) -> Result<()> {
        let key = format!("judge_caps:{model}");
        self.conn().execute("DELETE FROM meta WHERE key = ?1", [&key])?;
        Ok(())
    }

    // -- decision log (D8) ----------------------------------------------------

    pub fn log_decision(&self, d: &Decision) -> Result<()> {
        self.conn().execute(
            "INSERT INTO decision(id, namespace, qtype, state_sha256, model, request, response)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![d.id, d.namespace, d.qtype, d.state_sha256, d.model, d.request, d.response],
        )?;
        Ok(())
    }

    // -- reasoning reads/writes (Phase 4) -------------------------------------

    pub fn get_edge(&self, namespace: &str, id: &str) -> Result<Option<EdgeRow>> {
        self.conn()
            .query_row(
                "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer, props
                 FROM edge WHERE id = ?1 AND namespace = ?2",
                [id, namespace],
                edge_row,
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn proposed_edges(&self, namespace: &str) -> Result<Vec<EdgeRow>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer, props
             FROM edge WHERE namespace = ?1 AND status = 'proposed' ORDER BY created_at",
        )?;
        let rows = stmt.query_map([namespace], edge_row)?.collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Non-rejected alias-resolved edges between two nodes (stored direction only;
    /// traversal handles inverses). Resolves both `node_alias` and `relation_alias`.
    pub fn edges_between(&self, namespace: &str, src: &str, dst: &str) -> Result<Vec<EdgeRow>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer, props
             FROM edge_resolved
             WHERE namespace = ?1
               AND src = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = ?2), ?2)
               AND dst = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = ?3), ?3)
               AND status <> 'rejected'",
        )?;
        let rows = stmt.query_map(rusqlite::params![namespace, src, dst], edge_row)?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// P1 outcome: always record judge_p; status transitions are the
    /// caller's policy (reason.rs applies the D39-consistent rule).
    pub fn set_edge_judgement(&self, namespace: &str, id: &str, judge_p: f32, status: &str) -> Result<()> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let Some(new_ts) = Self::archive_edge_history_conn(&tx, namespace, id)? else {
            return Ok(());
        };
        tx.execute(
            "UPDATE edge SET judge_p = ?3, status = ?4, judged_at = ?5 WHERE id = ?1 AND namespace = ?2",
            rusqlite::params![id, namespace, judge_p, status, new_ts],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Human review decision (the D39 caller, View V3): status only, judge_p
    /// untouched; the decision is stamped into evidence as human_review.
    pub fn set_edge_status(&self, namespace: &str, id: &str, status: &str) -> Result<bool> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let Some(new_ts) = Self::archive_edge_history_conn(&tx, namespace, id)? else {
            return Ok(false);
        };
        let superseded_at: Option<&str> = if status == "superseded" {
            Some(new_ts.as_str())
        } else {
            None
        };
        let n = tx.execute(
            "UPDATE edge SET status = ?3, superseded_at = ?4,
             evidence = json_set(COALESCE(evidence, '{}'), '$.human_review',
                        json_object('status', ?3, 'at', ?5))
             WHERE id = ?1 AND namespace = ?2",
            rusqlite::params![id, namespace, status, superseded_at, new_ts],
        )?;
        tx.commit()?;
        Ok(n > 0)
    }

    /// Explicit edge review with an optional reason stamped into `evidence.human_review`.
    pub fn review_edge(
        &self,
        namespace: &str,
        id: &str,
        status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<bool> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let Some(new_ts) = Self::archive_edge_history_conn(&tx, namespace, id)? else {
            return Ok(false);
        };
        let superseded_at: Option<&str> = if status == EdgeStatus::Superseded {
            Some(new_ts.as_str())
        } else {
            None
        };
        let n = tx.execute(
            "UPDATE edge SET status = ?3, superseded_at = ?5,
             evidence = json_set(COALESCE(evidence, '{}'), '$.human_review',
                        json_object('status', ?3, 'reason', ?4, 'at', ?6))
             WHERE id = ?1 AND namespace = ?2",
            rusqlite::params![id, namespace, status.as_str(), reason, superseded_at, new_ts],
        )?;
        tx.commit()?;
        Ok(n > 0)
    }

    /// Mark `old_edge_id` as `superseded` by `new_edge_id`, confirm `new_edge_id`,
    /// stamp bidirectional audit metadata in `evidence`, and mark any open
    /// contradiction between the pair as resolved. Nothing is deleted.
    pub fn supersede_edge(
        &self,
        namespace: &str,
        old_edge_id: &str,
        new_edge_id: &str,
        reason: Option<&str>,
    ) -> Result<()> {
        if old_edge_id == new_edge_id {
            return Err(Error::Other("cannot supersede an edge with itself".into()));
        }
        if self.get_edge(namespace, old_edge_id)?.is_none() {
            return Err(Error::Other(format!("old_edge_id {old_edge_id} not found in namespace {namespace}")));
        }
        if self.get_edge(namespace, new_edge_id)?.is_none() {
            return Err(Error::Other(format!("new_edge_id {new_edge_id} not found in namespace {namespace}")));
        }
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        // Close `old_edge.valid_until` automatically if still open, aligning with
        // `new_edge.valid_from` (when set) or `now` so point-in-time queries see a seamless transition.
        let new_valid_from: Option<String> = tx
            .query_row(
                "SELECT valid_from FROM edge WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![new_edge_id, namespace],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        let ts_old = Self::archive_edge_history_conn(&tx, namespace, old_edge_id)?
            .unwrap_or_else(crate::temporal::now_utc_iso);
        let ts_new = Self::archive_edge_history_conn(&tx, namespace, new_edge_id)?
            .unwrap_or_else(crate::temporal::now_utc_iso);
        tx.execute(
            "UPDATE edge SET status = 'superseded',
             superseded_at = ?6,
             valid_until = COALESCE(valid_until, ?5, ?6),
             evidence = json_set(COALESCE(evidence, '{}'), '$.superseded',
                        json_object('by', ?3, 'reason', ?4, 'at', ?6))
             WHERE id = ?1 AND namespace = ?2",
            rusqlite::params![old_edge_id, namespace, new_edge_id, reason, new_valid_from, ts_old],
        )?;
        tx.execute(
            "UPDATE edge SET status = 'confirmed',
             superseded_at = NULL,
             evidence = json_set(COALESCE(evidence, '{}'), '$.supersedes',
                        json_object('edge_id', ?3, 'reason', ?4, 'at', ?5))
             WHERE id = ?1 AND namespace = ?2",
            rusqlite::params![new_edge_id, namespace, old_edge_id, reason, ts_new],
        )?;
        let (ea, eb) = if old_edge_id < new_edge_id {
            (old_edge_id, new_edge_id)
        } else {
            (new_edge_id, old_edge_id)
        };
        tx.execute(
            "UPDATE contradiction SET resolved = 1 WHERE edge_a = ?1 AND edge_b = ?2",
            rusqlite::params![ea, eb],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Resolve an open contradiction row without deleting either edge.
    /// - When `winner_edge_id` is `Some(w)`: confirms `w`, transitions the losing
    ///   edge to `loser_status` (`Superseded` or `Rejected`), stamps `evidence`,
    ///   and marks `contradiction.resolved = 1`.
    /// - When `winner_edge_id` is `None` (`keep_both`): keeps both edges' statuses,
    ///   stamps dismissal metadata into `evidence`, and marks `resolved = 1`.
    pub fn resolve_contradiction(
        &self,
        namespace: &str,
        contradiction_id: &str,
        winner_edge_id: Option<&str>,
        loser_status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<(String, String)> {
        let pair: Option<(String, String)> = self
            .conn()
            .query_row(
                "SELECT c.edge_a, c.edge_b
                 FROM contradiction c
                 JOIN edge ea ON ea.id = c.edge_a
                 JOIN edge eb ON eb.id = c.edge_b
                 WHERE c.id = ?1 AND ea.namespace = ?2 AND eb.namespace = ?2",
                rusqlite::params![contradiction_id, namespace],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((edge_a, edge_b)) = pair else {
            return Err(Error::Other(format!(
                "contradiction {contradiction_id} not found in namespace {namespace}"
            )));
        };

        let conn = self.conn();
        if let Some(winner) = winner_edge_id {
            let loser = if winner == edge_a {
                edge_b.as_str()
            } else if winner == edge_b {
                edge_a.as_str()
            } else {
                return Err(Error::Other(format!(
                    "winner_edge_id {winner} is not part of contradiction {contradiction_id} ({edge_a}, {edge_b})"
                )));
            };
            let ts_win = Self::archive_edge_history_conn(&conn, namespace, winner)?
                .unwrap_or_else(crate::temporal::now_utc_iso);
            conn.execute(
                "UPDATE edge SET status = 'confirmed', superseded_at = NULL,
                 evidence = json_set(COALESCE(evidence, '{}'), '$.resolution',
                            json_object('contradiction_id', ?3, 'outcome', 'kept', 'replaced', ?4, 'reason', ?5, 'at', ?6))
                 WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![winner, namespace, contradiction_id, loser, reason, ts_win],
            )?;
            let ev_path = if loser_status == EdgeStatus::Superseded {
                "$.superseded"
            } else {
                "$.resolution"
            };
            let winner_valid_from: Option<String> = conn
                .query_row(
                    "SELECT valid_from FROM edge WHERE id = ?1 AND namespace = ?2",
                    rusqlite::params![winner, namespace],
                    |r| r.get(0),
                )
                .optional()?
                .flatten();
            let ts_lose = Self::archive_edge_history_conn(&conn, namespace, loser)?
                .unwrap_or_else(crate::temporal::now_utc_iso);
            let superseded_at: Option<&str> = if loser_status == EdgeStatus::Superseded {
                Some(ts_lose.as_str())
            } else {
                None
            };
            let valid_until_sql = if loser_status == EdgeStatus::Superseded {
                "valid_until = COALESCE(valid_until, ?7, ?8),"
            } else {
                ""
            };
            conn.execute(
                &format!(
                    "UPDATE edge SET status = ?3, superseded_at = ?9,
                     {valid_until_sql}
                     evidence = json_set(COALESCE(evidence, '{{}}'), '{ev_path}',
                                json_object('by', ?4, 'contradiction_id', ?5, 'outcome', ?3, 'reason', ?6, 'at', ?8))
                     WHERE id = ?1 AND namespace = ?2"
                ),
                rusqlite::params![loser, namespace, loser_status.as_str(), winner, contradiction_id, reason, winner_valid_from, ts_lose, superseded_at],
            )?;
        } else {
            for eid in [&edge_a, &edge_b] {
                conn.execute(
                    "UPDATE edge SET
                     evidence = json_set(COALESCE(evidence, '{}'), '$.contradiction_dismissed',
                                json_object('contradiction_id', ?3, 'reason', ?4, 'at', strftime('%Y-%m-%dT%H:%M:%fZ','now')))
                     WHERE id = ?1 AND namespace = ?2",
                    rusqlite::params![eid, namespace, contradiction_id, reason],
                )?;
            }
        }
        conn.execute(
            "UPDATE contradiction SET resolved = 1 WHERE id = ?1",
            [contradiction_id],
        )?;
        Ok((edge_a, edge_b))
    }

    // -- deterministic symbolic graph primitives (full-graph, 0 LLM) -----------

    fn temporal_edge_filter(as_of: Option<&str>) -> Result<(&'static str, String)> {
        match as_of.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => Ok((
                "e.status IN ('confirmed', 'superseded')",
                crate::temporal::normalize_timestamp(raw)?,
            )),
            None => Ok(("e.status = 'confirmed'", crate::temporal::now_utc_iso())),
        }
    }

    /// Find all targets shared by ≥ 2 distinct confirmed sources under the same
    /// normalized relation label (at `now`).
    pub fn shared_targets(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
    ) -> Result<Vec<crate::model::SharedTargetGroup>> {
        self.shared_targets_as_of(namespace, rel_label, None)
    }

    /// Bi-temporal `shared_targets` at `as_of` (`None` = currently active edges at `now`).
    pub fn shared_targets_as_of(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<crate::model::SharedTargetGroup>> {
        let (status_sql, cutoff) = Self::temporal_edge_filter(as_of)?;
        let conn = self.conn();
        let norm_rel = rel_label.map(normalize_label).filter(|s| !s.is_empty());
        let rows: Vec<(String, String, String, String, String)> = match norm_rel {
            Some(rl) => {
                let sql = format!(
                    "SELECT DISTINCT e.dst, d.label, lower(trim(r.label)), e.src, s.label
                     FROM edge_resolved e
                     JOIN node s ON s.id = e.src
                     JOIN node d ON d.id = e.dst
                     JOIN node r ON r.id = e.rel_id
                     WHERE e.namespace = ?1
                       AND s.deleted_at IS NULL AND d.deleted_at IS NULL AND r.deleted_at IS NULL
                       AND {status_sql}
                       AND (e.valid_from IS NULL OR e.valid_from <= ?3)
                       AND (e.valid_until IS NULL OR e.valid_until > ?3)
                       AND lower(trim(r.label)) = ?2
                     ORDER BY d.label, s.label"
                );
                let mut stmt = conn.prepare(&sql)?;
                let out: Vec<_> = stmt
                    .query_map(rusqlite::params![namespace, rl, &cutoff], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
                    })?
                    .collect::<std::result::Result<_, _>>()?;
                out
            }
            None => {
                let sql = format!(
                    "SELECT DISTINCT e.dst, d.label, lower(trim(r.label)), e.src, s.label
                     FROM edge_resolved e
                     JOIN node s ON s.id = e.src
                     JOIN node d ON d.id = e.dst
                     JOIN node r ON r.id = e.rel_id
                     WHERE e.namespace = ?1
                       AND s.deleted_at IS NULL AND d.deleted_at IS NULL AND r.deleted_at IS NULL
                       AND {status_sql}
                       AND (e.valid_from IS NULL OR e.valid_from <= ?2)
                       AND (e.valid_until IS NULL OR e.valid_until > ?2)
                     ORDER BY lower(trim(r.label)), d.label, s.label"
                );
                let mut stmt = conn.prepare(&sql)?;
                let out: Vec<_> = stmt
                    .query_map(rusqlite::params![namespace, &cutoff], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
                    })?
                    .collect::<std::result::Result<_, _>>()?;
                out
            }
        };

        #[allow(clippy::type_complexity)]
        let mut grouped: std::collections::BTreeMap<(String, String), (String, Vec<(String, String)>)> =
            std::collections::BTreeMap::new();
        for (dst_id, dst_label, rel, src_id, src_label) in rows {
            let entry = grouped
                .entry((rel, dst_id))
                .or_insert_with(|| (dst_label, Vec::new()));
            if !entry.1.iter().any(|(id, _)| id == &src_id) {
                entry.1.push((src_id, src_label));
            }
        }
        Ok(grouped
            .into_iter()
            .filter(|(_, (_, srcs))| srcs.len() >= 2)
            .map(|((relation, target_id), (target_label, sources))| crate::model::SharedTargetGroup {
                target_id,
                target_label,
                relation,
                sources,
            })
            .collect())
    }

    /// Count confirmed edges (plus distinct sources and targets) grouped by
    /// normalized relation label across the entire namespace (at `now`).
    pub fn relation_counts(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
    ) -> Result<Vec<crate::model::RelationCount>> {
        self.relation_counts_as_of(namespace, rel_label, None)
    }

    /// Bi-temporal `relation_counts` at `as_of` (`None` = currently active edges at `now`).
    pub fn relation_counts_as_of(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<crate::model::RelationCount>> {
        let (status_sql, cutoff) = Self::temporal_edge_filter(as_of)?;
        let conn = self.conn();
        let norm_rel = rel_label.map(normalize_label).filter(|s| !s.is_empty());
        let rows: Vec<crate::model::RelationCount> = match norm_rel {
            Some(rl) => {
                let sql = format!(
                    "SELECT rel,
                            COUNT(*) AS cnt,
                            COUNT(DISTINCT src) AS srcs,
                            COUNT(DISTINCT dst) AS dsts
                     FROM (
                       SELECT DISTINCT e.src, e.dst, lower(trim(r.label)) AS rel
                       FROM edge_resolved e
                       JOIN node s ON s.id = e.src
                       JOIN node d ON d.id = e.dst
                       JOIN node r ON r.id = e.rel_id
                       WHERE e.namespace = ?1
                         AND s.deleted_at IS NULL AND d.deleted_at IS NULL AND r.deleted_at IS NULL
                         AND {status_sql}
                         AND (e.valid_from IS NULL OR e.valid_from <= ?3)
                         AND (e.valid_until IS NULL OR e.valid_until > ?3)
                         AND lower(trim(r.label)) = ?2
                     )
                     GROUP BY rel
                     ORDER BY cnt DESC, rel"
                );
                let mut stmt = conn.prepare(&sql)?;
                let out: Vec<_> = stmt
                    .query_map(rusqlite::params![namespace, rl, &cutoff], |r| {
                        Ok(crate::model::RelationCount {
                            relation: r.get(0)?,
                            edge_count: r.get::<_, i64>(1)? as usize,
                            distinct_sources: r.get::<_, i64>(2)? as usize,
                            distinct_targets: r.get::<_, i64>(3)? as usize,
                        })
                    })?
                    .collect::<std::result::Result<_, _>>()?;
                out
            }
            None => {
                let sql = format!(
                    "SELECT rel,
                            COUNT(*) AS cnt,
                            COUNT(DISTINCT src) AS srcs,
                            COUNT(DISTINCT dst) AS dsts
                     FROM (
                       SELECT DISTINCT e.src, e.dst, lower(trim(r.label)) AS rel
                       FROM edge_resolved e
                       JOIN node s ON s.id = e.src
                       JOIN node d ON d.id = e.dst
                       JOIN node r ON r.id = e.rel_id
                       WHERE e.namespace = ?1
                         AND s.deleted_at IS NULL AND d.deleted_at IS NULL AND r.deleted_at IS NULL
                         AND {status_sql}
                         AND (e.valid_from IS NULL OR e.valid_from <= ?2)
                         AND (e.valid_until IS NULL OR e.valid_until > ?2)
                     )
                     GROUP BY rel
                     ORDER BY cnt DESC, rel"
                );
                let mut stmt = conn.prepare(&sql)?;
                let out: Vec<_> = stmt
                    .query_map(rusqlite::params![namespace, &cutoff], |r| {
                        Ok(crate::model::RelationCount {
                            relation: r.get(0)?,
                            edge_count: r.get::<_, i64>(1)? as usize,
                            distinct_sources: r.get::<_, i64>(2)? as usize,
                            distinct_targets: r.get::<_, i64>(3)? as usize,
                        })
                    })?
                    .collect::<std::result::Result<_, _>>()?;
                out
            }
        };
        Ok(rows)
    }

    /// List content nodes (`kind` not `relation`/`label`) in `namespace`,
    /// optionally filtered by `kind`, ordered deterministically by label.
    pub fn list_nodes_by_kind(
        &self,
        namespace: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Node>> {
        let conn = self.conn();
        let lim = limit.clamp(1, 500) as i64;
        let kind_f = kind.map(normalize_label).filter(|s| !s.is_empty());
        let rows: Vec<Node> = match kind_f {
            Some(k) => {
                let mut stmt = conn.prepare(
                    "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until
                     FROM node
                     WHERE namespace = ?1
                       AND deleted_at IS NULL
                       AND kind NOT IN ('relation', 'label')
                       AND lower(trim(kind)) = ?2
                     ORDER BY label
                     LIMIT ?3",
                )?;
                let out: Vec<_> = stmt
                    .query_map(rusqlite::params![namespace, k, lim], node_from_row)?
                    .collect::<std::result::Result<_, _>>()?;
                out
            }
            None => {
                let mut stmt = conn.prepare(
                    "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until
                     FROM node
                     WHERE namespace = ?1
                       AND deleted_at IS NULL
                       AND kind NOT IN ('relation', 'label')
                     ORDER BY label
                     LIMIT ?2",
                )?;
                let out: Vec<_> = stmt
                    .query_map(rusqlite::params![namespace, lim], node_from_row)?
                    .collect::<std::result::Result<_, _>>()?;
                out
            }
        };
        Ok(rows)
    }

    /// List nodes belonging to a specific `layer` (optionally filtered by `kind`).
    pub fn list_nodes_in_layer(
        &self,
        namespace: &str,
        layer: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Node>> {
        let norm_layer = normalize_layer_name(layer)?;
        let conn = self.conn();
        let lim = limit.clamp(1, 1000) as i64;
        let kind_f = kind.map(normalize_label).filter(|s| !s.is_empty());
        let rows: Vec<Node> = match kind_f {
            Some(k) => {
                let mut stmt = conn.prepare(
                    "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until
                     FROM node
                     WHERE namespace = ?1
                       AND deleted_at IS NULL
                       AND layer = ?2
                       AND lower(trim(kind)) = ?3
                     ORDER BY label ASC, id ASC
                     LIMIT ?4",
                )?;
                let out: Vec<_> = stmt
                    .query_map(rusqlite::params![namespace, norm_layer, k, lim], node_from_row)?
                    .collect::<std::result::Result<_, _>>()?;
                out
            }
            None => {
                let mut stmt = conn.prepare(
                    "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until
                     FROM node
                     WHERE namespace = ?1
                       AND deleted_at IS NULL
                       AND layer = ?2
                       AND kind NOT IN ('relation', 'label')
                     ORDER BY label ASC, id ASC
                     LIMIT ?3",
                )?;
                let out: Vec<_> = stmt
                    .query_map(rusqlite::params![namespace, norm_layer, lim], node_from_row)?
                    .collect::<std::result::Result<_, _>>()?;
                out
            }
        };
        Ok(rows)
    }

    /// Structured, paginated node query supporting `kind`/`kinds`, `layers`, `slug_prefix`,
    /// `as_of`, `known_at`, and parameterized `node.props` predicates (Schema v8/v10).
    pub fn query_nodes(&self, namespace: &str, filter: &NodeFilter) -> Result<Vec<Node>> {
        if let Some(raw_ka) = filter.known_at.as_deref() {
            let t_tx = crate::temporal::normalize_timestamp(raw_ka)?;
            return self.query_nodes_bitemporal(namespace, filter, &t_tx);
        }
        use rusqlite::types::Value as SqlVal;

        let (where_sql, mut params) = build_node_filter_where(namespace, filter)?;

        let order_sql = match &filter.order_by {
            NodeOrder::LabelAsc => "label ASC, id ASC".to_string(),
            NodeOrder::CreatedDesc => "created_at DESC, id DESC".to_string(),
            NodeOrder::UpdatedDesc => "updated_at DESC, id DESC".to_string(),
            NodeOrder::PropAsc(path) => {
                let jp = validate_prop_path(path)?;
                params.push(SqlVal::Text(jp));
                let p = params.len();
                format!(
                    "json_extract(props, ?{p}) IS NULL ASC, json_extract(props, ?{p}) ASC, label ASC, id ASC"
                )
            }
            NodeOrder::PropDesc(path) => {
                let jp = validate_prop_path(path)?;
                params.push(SqlVal::Text(jp));
                let p = params.len();
                format!(
                    "json_extract(props, ?{p}) IS NULL ASC, json_extract(props, ?{p}) DESC, label ASC, id ASC"
                )
            }
        };

        let lim = filter.limit.clamp(1, 50_000) as i64;
        let off = filter.offset as i64;
        params.push(SqlVal::Integer(lim));
        let lim_p = params.len();
        params.push(SqlVal::Integer(off));
        let off_p = params.len();

        let sql = format!(
            "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until
             FROM node
             WHERE {where_sql}
             ORDER BY {order_sql}
             LIMIT ?{lim_p} OFFSET ?{off_p}"
        );
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let refs: Vec<&dyn rusqlite::ToSql> =
            params.iter().map(|v| v as &dyn rusqlite::ToSql).collect();
        let rows = stmt
            .query_map(refs.as_slice(), node_from_row)?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Exact row count matching a [`NodeFilter`] (ignoring `limit`/`offset`/`order_by`).
    pub fn count_nodes(&self, namespace: &str, filter: &NodeFilter) -> Result<usize> {
        if let Some(raw_ka) = filter.known_at.as_deref() {
            let t_tx = crate::temporal::normalize_timestamp(raw_ka)?;
            let mut full = filter.clone();
            full.limit = usize::MAX;
            full.offset = 0;
            return Ok(self.query_nodes_bitemporal(namespace, &full, &t_tx)?.len());
        }
        let (where_sql, params) = build_node_filter_where(namespace, filter)?;
        let sql = format!("SELECT COUNT(*) FROM node WHERE {where_sql}");
        let conn = self.conn();
        let refs: Vec<&dyn rusqlite::ToSql> =
            params.iter().map(|v| v as &dyn rusqlite::ToSql).collect();
        let count: i64 = conn.query_row(&sql, refs.as_slice(), |r| r.get(0))?;
        Ok(count.max(0) as usize)
    }

    /// Load active content edges (excluding relation/label/tag/summary meta-nodes)
    /// for pure-Rust Louvain community detection, optionally scoped to `layers`.
    pub fn community_graph_edges(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
        include_tentative: bool,
    ) -> Result<Vec<CommunityEdge>> {
        let layer_list: Vec<String> = match layers {
            Some(ls) => ls
                .iter()
                .map(|l| normalize_layer_name(l))
                .collect::<Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        let now = crate::temporal::now_utc_iso();
        let status_clause = if include_tentative {
            format!(
                "(e.status = 'confirmed' OR (e.status = 'tentative' AND e.judge_p IS NOT NULL AND e.judge_p >= {}))",
                crate::corroboration::DEFAULT_MIN_TENTATIVE_P
            )
        } else {
            "e.status = 'confirmed'".to_string()
        };
        let layer_clause = if !layer_list.is_empty() {
            let ph = graph::placeholders_from(layer_list.len(), 3);
            format!(" AND e.layer IN ({ph}) AND s.layer IN ({ph}) AND d.layer IN ({ph})")
        } else {
            String::new()
        };
        let sql = format!(
            "SELECT e.id, e.src, e.dst, r.label, e.weight, e.judge_p, e.status,
                    COALESCE((SELECT COUNT(DISTINCT ee.source_id) FROM edge_evidence ee WHERE ee.edge_id = e.id), 1) AS source_count
             FROM edge_resolved e
             JOIN node s ON s.id = e.src
             JOIN node d ON d.id = e.dst
             JOIN node r ON r.id = e.rel_id
             WHERE e.namespace = ?1
               AND {status_clause}
               AND (e.valid_from IS NULL OR e.valid_from <= ?2)
               AND (e.valid_until IS NULL OR e.valid_until > ?2)
               AND s.deleted_at IS NULL
               AND d.deleted_at IS NULL
               AND r.deleted_at IS NULL
               AND s.kind NOT IN ('relation', 'label', 'relation_tag', 'summary')
               AND d.kind NOT IN ('relation', 'label', 'relation_tag', 'summary')
               AND e.src <> e.dst{layer_clause}
             ORDER BY e.id ASC"
        );
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let mut params: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(2 + layer_list.len());
        params.push(&namespace);
        params.push(&now);
        for l in &layer_list {
            params.push(l);
        }
        let rows = stmt
            .query_map(params.as_slice(), |r| {
                Ok(CommunityEdge {
                    id: r.get(0)?,
                    src: r.get(1)?,
                    dst: r.get(2)?,
                    rel_label: r.get(3)?,
                    weight: r.get::<_, f64>(4)? as f32,
                    judge_p: r.get::<_, Option<f64>>(5)?.map(|v| v as f32),
                    status: r.get(6)?,
                    source_count: (r.get::<_, i64>(7)?.max(1)) as usize,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Deterministically find content nodes in `namespace` whose label (len >= 3)
    /// appears on word boundaries inside `text` (case-insensitive), dropping shorter
    /// matches strictly subsumed inside a longer match and ordering by earliest
    /// appearance in `text` (so index 0 is the claim's grammatical subject).
    pub fn find_exact_label_matches(
        &self,
        namespace: &str,
        text: &str,
        limit: usize,
    ) -> Result<Vec<(String, String)>> {
        let hay = text.to_lowercase();
        if hay.trim().is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, label
             FROM node
             WHERE namespace = ?1
               AND deleted_at IS NULL
               AND kind NOT IN ('relation', 'label')
               AND length(trim(label)) >= 3",
        )?;
        let mut raw: Vec<(usize, usize, String, String)> = Vec::new();
        for row in stmt.query_map([namespace], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })? {
            let (id, label) = row?;
            let needle = label.trim().to_lowercase();
            if needle.len() >= 3 {
                if let Some((start, end)) = find_word_boundary_span(&hay, &needle) {
                    raw.push((start, end, id, label));
                }
            }
        }
        // Keep longest non-subsumed spans (e.g. "Personalized PageRank" drops "PageRank").
        raw.sort_by(|a, b| (b.1 - b.0).cmp(&(a.1 - a.0)).then_with(|| a.0.cmp(&b.0)));
        let mut kept: Vec<(usize, usize, String, String)> = Vec::new();
        for cand in raw {
            let subsumed = kept.iter().any(|k| cand.0 >= k.0 && cand.1 <= k.1);
            if !subsumed {
                kept.push(cand);
            }
        }
        // Sort by earliest position in the query so the subject comes first.
        kept.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| (b.1 - b.0).cmp(&(a.1 - a.0))));
        kept.truncate(limit);
        Ok(kept.into_iter().map(|(_, _, id, label)| (id, label)).collect())
    }

    /// Deterministically check whether a set of matched nodes share any confirmed
    /// direct edges or any common source document in `namespace`.
    pub fn entity_pair_connectivity(
        &self,
        namespace: &str,
        node_ids: &[String],
    ) -> Result<crate::model::EntityConnectivity> {
        let mut out = crate::model::EntityConnectivity::default();
        if node_ids.len() < 2 {
            return Ok(out);
        }
        let conn = self.conn();
        let ph = (2..=node_ids.len() + 1)
            .map(|i| format!("?{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let mut params: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(node_ids.len() + 1);
        params.push(&namespace);
        for id in node_ids {
            params.push(id);
        }

        let edge_sql = format!(
            "SELECT DISTINCT s.label, r.label, d.label
             FROM edge_resolved e
             JOIN node s ON s.id = e.src
             JOIN node r ON r.id = e.rel_id
             JOIN node d ON d.id = e.dst
             WHERE e.namespace = ?1
               AND e.status = 'confirmed'
               AND e.src IN ({ph})
               AND e.dst IN ({ph})
               AND e.src != e.dst
             ORDER BY s.label, r.label, d.label"
        );
        let mut estmt = conn.prepare(&edge_sql)?;
        for row in estmt.query_map(params.as_slice(), |r| {
            Ok(format!(
                "{} --[{}]--> {}",
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?
            ))
        })? {
            out.direct_confirmed_edges.push(row?);
        }

        let src_sql = format!(
            "SELECT s.uri
             FROM mention m
             JOIN node n ON n.id = m.node_id
             JOIN source s ON s.id = m.source_id
             WHERE m.node_id IN ({ph})
               AND n.namespace = ?1
             GROUP BY s.id, s.uri
             HAVING COUNT(DISTINCT m.node_id) >= 2
             ORDER BY s.uri"
        );
        let mut sstmt = conn.prepare(&src_sql)?;
        for row in sstmt.query_map(params.as_slice(), |r| r.get::<_, String>(0))? {
            out.shared_source_uris.push(row?);
        }
        Ok(out)
    }

    /// Find all content nodes (optionally of `kind`) in `namespace` that lack
    /// any confirmed outgoing (or incoming when `outgoing = false`) edge with
    /// normalized relation label `rel_label` (at `now`).
    pub fn nodes_missing_relation(
        &self,
        namespace: &str,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
    ) -> Result<Vec<Node>> {
        self.nodes_missing_relation_as_of(namespace, kind, rel_label, outgoing, None)
    }

    /// Bi-temporal `nodes_missing_relation` at `as_of` (`None` = currently active edges at `now`).
    pub fn nodes_missing_relation_as_of(
        &self,
        namespace: &str,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>> {
        let norm_rel = normalize_label(rel_label);
        if norm_rel.is_empty() {
            return Ok(Vec::new());
        }
        let (status_sql, cutoff) = Self::temporal_edge_filter(as_of)?;
        let conn = self.conn();
        let col = if outgoing { "e.src" } else { "e.dst" };
        let kind_f = kind.map(normalize_label).filter(|s| !s.is_empty());
        let sql = format!(
            "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.valid_from, n.valid_until
             FROM node n
             WHERE n.namespace = ?1
               AND n.deleted_at IS NULL
               AND n.kind NOT IN ('relation', 'label')
               AND NOT EXISTS (
                   SELECT 1 FROM edge_resolved e
                   JOIN node r ON r.id = e.rel_id
                   WHERE e.namespace = ?1
                     AND {status_sql}
                     AND (e.valid_from IS NULL OR e.valid_from <= ?3)
                     AND (e.valid_until IS NULL OR e.valid_until > ?3)
                     AND {col} = n.id
                     AND lower(trim(r.label)) = ?2
               )
             ORDER BY n.label"
        );
        let mut stmt = conn.prepare(&sql)?;
        let mut rows: Vec<Node> = stmt
            .query_map(rusqlite::params![namespace, norm_rel, &cutoff], node_from_row)?
            .collect::<std::result::Result<_, _>>()?;
        if let Some(k) = kind_f {
            rows.retain(|n| crate::model::kind_matches_filter(&n.kind, &k));
        }
        Ok(rows)
    }

    /// Compact namespace schema summary: `(distinct_content_kinds, distinct_confirmed_relation_labels)`.
    pub fn namespace_schema_summary(&self, namespace: &str) -> Result<(Vec<String>, Vec<String>)> {
        let conn = self.conn();
        let mut ks = conn.prepare(
            "SELECT DISTINCT kind FROM node
             WHERE namespace = ?1 AND kind NOT IN ('relation', 'label')
             ORDER BY kind",
        )?;
        let kinds: Vec<String> = ks
            .query_map([namespace], |r| r.get(0))?
            .collect::<std::result::Result<_, _>>()?;
        let mut rs = conn.prepare(
            "SELECT DISTINCT lower(trim(r.label)) FROM edge_resolved e
             JOIN node r ON r.id = e.rel_id
             WHERE e.namespace = ?1 AND e.status = 'confirmed'
             ORDER BY 1",
        )?;
        let rels: Vec<String> = rs
            .query_map([namespace], |r| r.get(0))?
            .collect::<std::result::Result<_, _>>()?;
        Ok((kinds, rels))
    }

    // -- relation tags, clustering helpers, & tag-aware SQL (schema v4) -------

    /// Top relation labels in `namespace` ordered by active (proposed/confirmed) edge count DESC.
    pub fn top_relation_labels(&self, namespace: &str, limit: usize) -> Result<Vec<(String, usize)>> {
        let conn = self.conn();
        let lim = limit.clamp(1, 200) as i64;
        let mut stmt = conn.prepare(
            "SELECT lower(trim(r.label)) AS lbl, COUNT(*) AS cnt
             FROM edge_resolved e
             JOIN node r ON r.id = e.rel_id
             WHERE e.namespace = ?1 AND e.status IN ('confirmed', 'tentative', 'proposed')
             GROUP BY lbl
             ORDER BY cnt DESC, lbl ASC
             LIMIT ?2",
        )?;
        let rows: Vec<(String, usize)> = stmt
            .query_map(rusqlite::params![namespace, lim], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
            })?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Return the `body` of the most-used existing relation node matching `rel_label` (case-insensitive).
    pub fn find_relation_body_by_label(&self, namespace: &str, rel_label: &str) -> Result<Option<String>> {
        let norm = normalize_label(rel_label);
        if norm.is_empty() {
            return Ok(None);
        }
        let conn = self.conn();
        let body: Option<String> = conn
            .query_row(
                "SELECT n.body
                 FROM node n
                 LEFT JOIN edge e ON e.rel_id = n.id AND e.namespace = n.namespace AND e.status != 'rejected'
                 WHERE n.namespace = ?1
                   AND n.kind = 'relation'
                   AND lower(trim(n.label)) = ?2
                   AND length(trim(n.body)) > 0
                 GROUP BY n.id
                 ORDER BY COUNT(e.id) DESC, n.created_at ASC
                 LIMIT 1",
                rusqlite::params![namespace, norm],
                |r| r.get(0),
            )
            .optional()?;
        Ok(body)
    }

    /// Find an existing `kind='relation'` node in `namespace` with the SAME normalized
    /// `rel_label` whose stored `node_vec` embedding has cosine similarity `>= min_cosine`
    /// to `query_vec`. Prevents minting dozens of duplicate relation nodes for trivial LLM
    /// rephrasings of `rel_body` while preserving genuine homonyms.
    pub fn find_similar_relation_same_label(
        &self,
        namespace: &str,
        rel_label: &str,
        query_vec: &[f32],
        min_cosine: f32,
    ) -> Result<Option<(String, f32)>> {
        let norm = normalize_label(rel_label);
        if norm.is_empty() || query_vec.is_empty() {
            return Ok(None);
        }
        let conn = self.conn();
        if !node_vec_exists(&conn) {
            return Ok(None);
        }
        let mut stmt = conn.prepare(
            "SELECT n.id, v.embedding
             FROM node n
             JOIN node_vec v ON v.rowid = n.rowid
             WHERE n.namespace = ?1
               AND n.kind = 'relation'
               AND lower(trim(n.label)) = ?2",
        )?;
        let mut best: Option<(String, f32)> = None;
        for row in stmt.query_map(rusqlite::params![namespace, norm], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
        })? {
            let (id, blob) = row?;
            if let Some(sim) = cosine_from_blob(query_vec, &blob) {
                if sim >= min_cosine && best.as_ref().is_none_or(|(_, b)| sim > *b) {
                    best = Some((id, sim));
                }
            }
        }
        Ok(best)
    }

    /// List all `kind='label'` relation tags in `namespace` along with metadata & assigned counts.
    pub fn list_relation_tags(&self, namespace: &str) -> Result<Vec<crate::model::RelationTag>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT n.id, n.label, n.body,
                    COALESCE(m.directional, 1),
                    COALESCE(m.threshold, ?2),
                    COALESCE(m.source, 'manual'),
                    m.last_checked_at,
                    (SELECT COUNT(*) FROM node_label nl WHERE nl.namespace = n.namespace AND nl.label_id = n.id)
             FROM node n
             LEFT JOIN label_meta m ON m.label_id = n.id
             WHERE n.namespace = ?1 AND n.kind = 'label'
             ORDER BY n.label ASC",
        )?;
        let rows = stmt
            .query_map(
                rusqlite::params![namespace, crate::model::DEFAULT_TAG_THRESHOLD as f64],
                |r| {
                    Ok(crate::model::RelationTag {
                        id: r.get(0)?,
                        label: r.get(1)?,
                        body: r.get(2)?,
                        directional: r.get::<_, i64>(3)? != 0,
                        threshold: r.get::<_, f64>(4)? as f32,
                        source: r.get(5)?,
                        last_checked_at: r.get(6)?,
                        assigned_count: r.get::<_, i64>(7)? as usize,
                    })
                },
            )?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Look up a `kind='label'` tag by exact case-insensitive label in `namespace`.
    pub fn find_tag_by_label(
        &self,
        namespace: &str,
        label: &str,
    ) -> Result<Option<crate::model::RelationTag>> {
        let norm = normalize_label(label);
        if norm.is_empty() {
            return Ok(None);
        }
        let conn = self.conn();
        conn.query_row(
            "SELECT n.id, n.label, n.body,
                    COALESCE(m.directional, 1),
                    COALESCE(m.threshold, ?3),
                    COALESCE(m.source, 'manual'),
                    m.last_checked_at,
                    (SELECT COUNT(*) FROM node_label nl WHERE nl.namespace = n.namespace AND nl.label_id = n.id)
             FROM node n
             LEFT JOIN label_meta m ON m.label_id = n.id
             WHERE n.namespace = ?1 AND n.kind = 'label' AND lower(trim(n.label)) = ?2
             LIMIT 1",
            rusqlite::params![namespace, norm, crate::model::DEFAULT_TAG_THRESHOLD as f64],
            |r| {
                Ok(crate::model::RelationTag {
                    id: r.get(0)?,
                    label: r.get(1)?,
                    body: r.get(2)?,
                    directional: r.get::<_, i64>(3)? != 0,
                    threshold: r.get::<_, f64>(4)? as f32,
                    source: r.get(5)?,
                    last_checked_at: r.get(6)?,
                    assigned_count: r.get::<_, i64>(7)? as usize,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    pub fn upsert_label_meta(
        &self,
        namespace: &str,
        label_id: &str,
        directional: bool,
        threshold: f32,
        source: &str,
        last_checked_at: Option<&str>,
    ) -> Result<()> {
        self.conn().execute(
            "INSERT INTO label_meta(label_id, namespace, directional, threshold, source, last_checked_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(label_id) DO UPDATE SET
               directional = excluded.directional,
               threshold = excluded.threshold,
               source = excluded.source,
               last_checked_at = COALESCE(excluded.last_checked_at, label_meta.last_checked_at),
               updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')",
            rusqlite::params![
                label_id,
                namespace,
                directional as i64,
                threshold as f64,
                source,
                last_checked_at
            ],
        )?;
        Ok(())
    }

    pub fn update_label_watermark(
        &self,
        namespace: &str,
        label_id: &str,
        last_checked_at: &str,
    ) -> Result<()> {
        let updated = self.conn().execute(
            "UPDATE label_meta
             SET last_checked_at = ?3, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
             WHERE label_id = ?1 AND namespace = ?2",
            rusqlite::params![label_id, namespace, last_checked_at],
        )?;
        if updated == 0 {
            self.upsert_label_meta(
                namespace,
                label_id,
                true,
                crate::model::DEFAULT_TAG_THRESHOLD,
                "manual",
                Some(last_checked_at),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_node_label(
        &self,
        namespace: &str,
        node_id: &str,
        label_id: &str,
        orientation: &str,
        p: f32,
        source: &str,
        decision_id: Option<&str>,
    ) -> Result<()> {
        self.conn().execute(
            "INSERT INTO node_label(node_id, label_id, namespace, orientation, p, source, decision_id)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(node_id, label_id) DO UPDATE SET
               orientation = excluded.orientation,
               p = excluded.p,
               source = excluded.source,
               decision_id = COALESCE(excluded.decision_id, node_label.decision_id)",
            rusqlite::params![node_id, label_id, namespace, orientation, p as f64, source, decision_id],
        )?;
        Ok(())
    }

    pub fn tag_assignments_for_label(
        &self,
        namespace: &str,
        label_id: &str,
    ) -> Result<Vec<crate::model::TaggedRelationMember>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT nl.node_id, r.label, nl.orientation, nl.p
             FROM node_label nl
             JOIN node r ON r.id = nl.node_id
             WHERE nl.namespace = ?1 AND nl.label_id = ?2
             ORDER BY nl.p DESC, r.label ASC",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![namespace, label_id], |r| {
                Ok(crate::model::TaggedRelationMember {
                    rel_id: r.get(0)?,
                    rel_label: r.get(1)?,
                    orientation: r.get(2)?,
                    p: r.get::<_, f64>(3)? as f32,
                })
            })?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Relation nodes in `namespace` with `(Node, created_at, active_edge_count)`,
    /// optionally filtered to those created strictly after `after_created_at` (for incremental watermark scans).
    pub fn relation_nodes_with_edges(
        &self,
        namespace: &str,
        after_created_at: Option<&str>,
    ) -> Result<Vec<(Node, String, usize)>> {
        let conn = self.conn();
        let sql = if after_created_at.is_some() {
            "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.valid_from, n.valid_until, n.created_at,
                    (SELECT COUNT(*) FROM edge e WHERE e.namespace = n.namespace AND e.rel_id = n.id AND e.status != 'rejected')
             FROM node n
             WHERE n.namespace = ?1 AND n.deleted_at IS NULL AND n.kind = 'relation' AND n.created_at > ?2
             ORDER BY n.created_at ASC, n.id ASC"
        } else {
            "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.valid_from, n.valid_until, n.created_at,
                    (SELECT COUNT(*) FROM edge e WHERE e.namespace = n.namespace AND e.rel_id = n.id AND e.status != 'rejected')
             FROM node n
             WHERE n.namespace = ?1 AND n.deleted_at IS NULL AND n.kind = 'relation'
             ORDER BY n.created_at ASC, n.id ASC"
        };
        let mut stmt = conn.prepare(sql)?;
        let mapper = |r: &rusqlite::Row<'_>| {
            Ok((
                node_from_row(r)?,
                r.get::<_, String>(12)?,
                r.get::<_, i64>(13)? as usize,
            ))
        };
        let out = if let Some(ts) = after_created_at {
            stmt.query_map(rusqlite::params![namespace, ts], mapper)?
                .collect::<std::result::Result<_, _>>()?
        } else {
            stmt.query_map([namespace], mapper)?
                .collect::<std::result::Result<_, _>>()?
        };
        Ok(out)
    }

    pub fn latest_relation_created_at(&self, namespace: &str) -> Result<Option<String>> {
        let conn = self.conn();
        conn.query_row(
            "SELECT MAX(created_at) FROM node WHERE namespace = ?1 AND kind = 'relation'",
            [namespace],
            |r| r.get::<_, Option<String>>(0),
        )
        .map_err(Into::into)
    }

    /// Return `(id, label, body, edge_count, embedding)` for relation nodes in `namespace`
    /// that have a stored vector in `node_vec`, optionally excluding already-tagged relations.
    #[allow(clippy::type_complexity)]
    pub fn relation_vectors(
        &self,
        namespace: &str,
        only_untagged: bool,
    ) -> Result<Vec<(String, String, String, usize, Vec<f32>)>> {
        let conn = self.conn();
        if !node_vec_exists(&conn) {
            return Ok(Vec::new());
        }
        let extra = if only_untagged {
            "AND NOT EXISTS (SELECT 1 FROM node_label nl WHERE nl.namespace = n.namespace AND nl.node_id = n.id)"
        } else {
            ""
        };
        let sql = format!(
            "SELECT n.id, n.label, n.body,
                    (SELECT COUNT(*) FROM edge e WHERE e.namespace = n.namespace AND e.rel_id = n.id AND e.status != 'rejected'),
                    v.embedding
             FROM node n
             JOIN node_vec v ON v.rowid = n.rowid
             WHERE n.namespace = ?1 AND n.kind = 'relation' {extra}
             ORDER BY n.created_at ASC"
        );
        let mut stmt = conn.prepare(&sql)?;
        let mut out = Vec::new();
        for row in stmt.query_map([namespace], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)? as usize,
                r.get::<_, Vec<u8>>(4)?,
            ))
        })? {
            let (id, label, body, cnt, blob) = row?;
            let vec: Vec<f32> = blob
                .as_chunks::<4>().0.iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            out.push((id, label, body, cnt, vec));
        }
        Ok(out)
    }

    /// Find an existing `kind='relation'` node in `namespace` matching `label` (case-insensitive).
    pub fn find_relation_by_label(
        &self,
        namespace: &str,
        label: &str,
    ) -> Result<Option<String>> {
        let norm = normalize_label(label);
        let conn = self.conn();
        conn.query_row(
            "SELECT id FROM node
             WHERE namespace = ?1 AND kind = 'relation' AND lower(trim(label)) = ?2
             ORDER BY created_at ASC, id ASC
             LIMIT 1",
            rusqlite::params![namespace, norm],
            |r| r.get::<_, String>(0),
        )
        .optional()
        .map_err(Into::into)
    }

    /// Return `(id, label, body, optional_embedding)` for all non-aliased `topic`-role content nodes
    /// (`topic`, `entity`, `concept`, `event`) in `namespace`. Works whether or not `node_vec` exists.
    #[allow(clippy::type_complexity)]
    pub fn topic_nodes_with_optional_vectors(
        &self,
        namespace: &str,
    ) -> Result<Vec<(String, String, String, Option<Vec<f32>>)>> {
        let conn = self.conn();
        let has_vec = node_vec_exists(&conn);
        let sql = if has_vec {
            "SELECT n.id, n.label, n.body, v.embedding
             FROM node n
             LEFT JOIN node_vec v ON v.rowid = n.rowid
             WHERE n.namespace = ?1
               AND n.deleted_at IS NULL
               AND lower(trim(n.kind)) IN ('topic', 'entity', 'concept', 'event')
             ORDER BY n.created_at ASC, n.id ASC"
        } else {
            "SELECT n.id, n.label, n.body, NULL
             FROM node n
             WHERE n.namespace = ?1
               AND n.deleted_at IS NULL
               AND lower(trim(n.kind)) IN ('topic', 'entity', 'concept', 'event')
             ORDER BY n.created_at ASC, n.id ASC"
        };
        let mut stmt = conn.prepare(sql)?;
        let mut out = Vec::new();
        for row in stmt.query_map([namespace], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<Vec<u8>>>(3)?,
            ))
        })? {
            let (id, label, body, blob_opt) = row?;
            let vec_opt = blob_opt.map(|blob| {
                blob.as_chunks::<4>().0.iter()
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            });
            out.push((id, label, body, vec_opt));
        }
        Ok(out)
    }

    /// Return unordered `(min(a, b), max(a, b))` node-id pairs that already have a non-rejected
    /// `variant_of` or `alias_of` edge in `namespace`.
    pub fn existing_variant_alias_pairs(
        &self,
        namespace: &str,
    ) -> Result<std::collections::HashSet<(String, String)>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT e.src, e.dst
             FROM edge_resolved e
             JOIN node r ON r.id = e.rel_id
             WHERE e.namespace = ?1
               AND e.status != 'rejected'
               AND lower(trim(r.label)) IN ('variant_of', 'alias_of')",
        )?;
        let mut out = std::collections::HashSet::new();
        for row in stmt.query_map([namespace], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })? {
            let (a, b) = row?;
            let pair = if a <= b { (a, b) } else { (b, a) };
            out.insert(pair);
        }
        Ok(out)
    }

    /// Tag-aware `shared_targets` at `now`.
    pub fn shared_targets_for_tag(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
    ) -> Result<Vec<crate::model::SharedTargetGroup>> {
        self.shared_targets_for_tag_as_of(namespace, label_id, label_name, query_flipped, None)
    }

    /// Bi-temporal tag-aware `shared_targets`: groups edges valid at `as_of` (`None` = `now`)
    /// across all relations assigned to `label_id`, respecting `flipped` and `query_flipped`.
    pub fn shared_targets_for_tag_as_of(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<crate::model::SharedTargetGroup>> {
        let (status_sql, cutoff) = Self::temporal_edge_filter(as_of)?;
        let conn = self.conn();
        let sql = format!(
            "SELECT e.src, s.label, e.dst, d.label, nl.orientation
             FROM edge_resolved e
             JOIN node_label nl ON nl.node_id = e.rel_id AND nl.namespace = e.namespace
             JOIN node s ON s.id = e.src
             JOIN node d ON d.id = e.dst
             WHERE e.namespace = ?1
               AND {status_sql}
               AND (e.valid_from IS NULL OR e.valid_from <= ?3)
               AND (e.valid_until IS NULL OR e.valid_until > ?3)
               AND nl.label_id = ?2
             ORDER BY d.label, s.label"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows: Vec<(String, String, String, String, String)> = stmt
            .query_map(rusqlite::params![namespace, label_id, &cutoff], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })?
            .collect::<std::result::Result<_, _>>()?;

        let mut grouped: std::collections::BTreeMap<String, (String, Vec<(String, String)>)> =
            std::collections::BTreeMap::new();
        for (src_id, src_label, dst_id, dst_label, orientation) in rows {
            let effective_flipped = if orientation == "categorical" {
                false
            } else {
                (orientation == "flipped") ^ query_flipped
            };
            let (eff_src_id, eff_src_label, eff_dst_id, eff_dst_label) = if effective_flipped {
                (dst_id, dst_label, src_id, src_label)
            } else {
                (src_id, src_label, dst_id, dst_label)
            };
            let entry = grouped
                .entry(eff_dst_id)
                .or_insert_with(|| (eff_dst_label, Vec::new()));
            if !entry.1.iter().any(|(id, _)| id == &eff_src_id) {
                entry.1.push((eff_src_id, eff_src_label));
            }
        }
        let rel_display = if query_flipped {
            format!("~{label_name}")
        } else {
            label_name.to_string()
        };
        Ok(grouped
            .into_iter()
            .filter(|(_, (_, srcs))| srcs.len() >= 2)
            .map(|(target_id, (target_label, sources))| crate::model::SharedTargetGroup {
                target_id,
                target_label,
                relation: rel_display.clone(),
                sources,
            })
            .collect())
    }

    /// Tag-aware `relation_counts` at `now`.
    pub fn relation_counts_for_tag(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
    ) -> Result<(Option<crate::model::RelationCount>, Vec<crate::model::RelationCount>)> {
        self.relation_counts_for_tag_as_of(namespace, label_id, label_name, query_flipped, None)
    }

    /// Bi-temporal tag-aware `relation_counts` at `as_of` (`None` = `now`).
    pub fn relation_counts_for_tag_as_of(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<(Option<crate::model::RelationCount>, Vec<crate::model::RelationCount>)> {
        let (status_sql, cutoff) = Self::temporal_edge_filter(as_of)?;
        let conn = self.conn();
        let sql = format!(
            "SELECT lower(trim(r.label)), e.src, e.dst, nl.orientation
             FROM edge_resolved e
             JOIN node_label nl ON nl.node_id = e.rel_id AND nl.namespace = e.namespace
             JOIN node r ON r.id = e.rel_id
             WHERE e.namespace = ?1
               AND {status_sql}
               AND (e.valid_from IS NULL OR e.valid_from <= ?3)
               AND (e.valid_until IS NULL OR e.valid_until > ?3)
               AND nl.label_id = ?2"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows: Vec<(String, String, String, String)> = stmt
            .query_map(rusqlite::params![namespace, label_id, &cutoff], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })?
            .collect::<std::result::Result<_, _>>()?;

        if rows.is_empty() {
            return Ok((None, Vec::new()));
        }

        let mut total_edges = 0usize;
        let mut total_srcs = std::collections::HashSet::new();
        let mut total_dsts = std::collections::HashSet::new();
        let mut by_rel: std::collections::BTreeMap<
            String,
            (usize, std::collections::HashSet<String>, std::collections::HashSet<String>),
        > = std::collections::BTreeMap::new();

        for (rel_lbl, src, dst, orientation) in rows {
            let effective_flipped = if orientation == "categorical" {
                false
            } else {
                (orientation == "flipped") ^ query_flipped
            };
            let (eff_src, eff_dst) = if effective_flipped { (dst, src) } else { (src, dst) };
            total_edges += 1;
            total_srcs.insert(eff_src.clone());
            total_dsts.insert(eff_dst.clone());
            let entry = by_rel.entry(rel_lbl).or_default();
            entry.0 += 1;
            entry.1.insert(eff_src);
            entry.2.insert(eff_dst);
        }

        let aggregate = crate::model::RelationCount {
            relation: if query_flipped {
                format!("~{label_name}")
            } else {
                label_name.to_string()
            },
            edge_count: total_edges,
            distinct_sources: total_srcs.len(),
            distinct_targets: total_dsts.len(),
        };
        let mut breakdown: Vec<crate::model::RelationCount> = by_rel
            .into_iter()
            .map(|(relation, (edge_count, srcs, dsts))| crate::model::RelationCount {
                relation,
                edge_count,
                distinct_sources: srcs.len(),
                distinct_targets: dsts.len(),
            })
            .collect();
        breakdown.sort_by(|a, b| b.edge_count.cmp(&a.edge_count).then_with(|| a.relation.cmp(&b.relation)));
        Ok((Some(aggregate), breakdown))
    }

    /// Tag-aware `nodes_missing_relation` at `now`.
    pub fn nodes_missing_relation_for_tag(
        &self,
        namespace: &str,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
    ) -> Result<Vec<Node>> {
        self.nodes_missing_relation_for_tag_as_of(
            namespace,
            kind,
            label_id,
            outgoing,
            query_flipped,
            None,
        )
    }

    /// Bi-temporal tag-aware `nodes_missing_relation` at `as_of` (`None` = `now`).
    pub fn nodes_missing_relation_for_tag_as_of(
        &self,
        namespace: &str,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>> {
        let (status_sql, cutoff) = Self::temporal_edge_filter(as_of)?;
        let conn = self.conn();
        let kind_f = kind.map(normalize_label).filter(|s| !s.is_empty());
        // Collect all node IDs that DO satisfy the tagged relation in the requested direction.
        let sql = format!(
            "SELECT e.src, e.dst, nl.orientation
             FROM edge_resolved e
             JOIN node_label nl ON nl.node_id = e.rel_id AND nl.namespace = e.namespace
             WHERE e.namespace = ?1
               AND {status_sql}
               AND (e.valid_from IS NULL OR e.valid_from <= ?3)
               AND (e.valid_until IS NULL OR e.valid_until > ?3)
               AND nl.label_id = ?2"
        );
        let mut estmt = conn.prepare(&sql)?;
        let mut satisfied = std::collections::HashSet::new();
        for row in estmt.query_map(rusqlite::params![namespace, label_id, &cutoff], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })? {
            let (src, dst, orientation) = row?;
            if orientation == "categorical" {
                satisfied.insert(src);
                satisfied.insert(dst);
            } else {
                let eff_outgoing = outgoing ^ (orientation == "flipped") ^ query_flipped;
                if eff_outgoing {
                    satisfied.insert(src);
                } else {
                    satisfied.insert(dst);
                }
            }
        }
        drop(estmt);

        let mut nstmt = conn.prepare(
            "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until
             FROM node
             WHERE namespace = ?1
               AND deleted_at IS NULL
               AND kind NOT IN ('relation', 'label')
             ORDER BY label",
        )?;
        let mut rows: Vec<Node> = nstmt
            .query_map([namespace], node_from_row)?
            .collect::<std::result::Result<_, _>>()?;
        rows.retain(|n| n.id.as_deref().is_none_or(|id| !satisfied.contains(id)));
        if let Some(k) = kind_f {
            rows.retain(|n| crate::model::kind_matches_filter(&n.kind, &k));
        }
        Ok(rows)
    }

    /// Inverse partners of a relation (D24) — used as a merge guard: a
    /// relation must never canonicalize into its own inverse (Q10 worst case).
    pub fn inverse_ids(&self, namespace: &str, rel_id: &str) -> Result<Vec<String>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT i.inverse FROM relation_inverse_both i JOIN node n ON n.id = i.inverse
             WHERE i.rel = ?1 AND n.namespace = ?2",
        )?;
        let rows = stmt.query_map(rusqlite::params![rel_id, namespace], |r| r.get(0))?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Reversible merges (D21): removing an alias un-merges; edges were never
    /// rewritten, so edge_resolved falls back to the alias node immediately.
    pub fn remove_alias(&self, namespace: &str, alias_id: &str) -> Result<bool> {
        if self.get_node(namespace, alias_id)?.is_none() {
            return Ok(false);
        }
        let n = self.conn().execute("DELETE FROM relation_alias WHERE alias_id = ?1", [alias_id])?;
        Ok(n > 0)
    }

    pub fn nodes_by_ids(&self, namespace: &str, ids: &[String]) -> Result<Vec<Node>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn();
        let ph = graph::placeholders_from(ids.len(), 2);
        let sql = format!(
            "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until
             FROM node WHERE namespace = ?1 AND id IN ({ph})"
        );
        let mut refs: Vec<&dyn rusqlite::ToSql> = vec![&namespace];
        for id in ids {
            refs.push(id);
        }
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt
            .query_map(refs.as_slice(), node_from_row)?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    pub fn relation_nodes(&self, namespace: &str) -> Result<Vec<Node>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until
             FROM node WHERE namespace = ?1 AND deleted_at IS NULL AND kind = 'relation' ORDER BY created_at",
        )?;
        let rows = stmt
            .query_map([namespace], node_from_row)?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    pub fn aliased_relation_ids(&self, namespace: &str) -> Result<Vec<String>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT a.alias_id FROM relation_alias a JOIN node n ON n.id = a.alias_id WHERE n.namespace = ?1",
        )?;
        let rows = stmt.query_map([namespace], |r| r.get(0))?.collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Merges are aliases, never edge rewrites (D21): both nodes stay.
    pub fn add_alias(&self, alias_id: &str, canonical_id: &str, judge_p: f32, decision_id: Option<&str>) -> Result<()> {
        self.conn().execute(
            "INSERT INTO relation_alias(alias_id, canonical_id, judge_p, decision_id) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![alias_id, canonical_id, judge_p, decision_id],
        )?;
        Ok(())
    }

    /// Inverses are recorded, never merged (D24); canonical order enforced.
    pub fn add_inverse(&self, rel_a: &str, rel_b: &str, judge_p: f32, decision_id: Option<&str>) -> Result<()> {
        let (lo, hi) = if rel_a < rel_b { (rel_a, rel_b) } else { (rel_b, rel_a) };
        self.conn().execute(
            "INSERT OR IGNORE INTO relation_inverse(id, rel_a, rel_b, judge_p, decision_id) VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![Uuid::now_v7().to_string(), lo, hi, judge_p, decision_id],
        )?;
        Ok(())
    }

    /// P4: a yes writes a contradiction row and deletes nothing (§5).
    /// Returns the row id (existing one if the pair was already recorded).
    pub fn add_contradiction(&self, edge_a: &str, edge_b: &str, judge_p: f32, decision_id: Option<&str>) -> Result<String> {
        let (lo, hi) = if edge_a < edge_b { (edge_a, edge_b) } else { (edge_b, edge_a) };
        let conn = self.conn();
        let existing: Option<String> = conn
            .query_row(
                "SELECT id FROM contradiction WHERE edge_a = ?1 AND edge_b = ?2",
                [lo, hi],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(id) = existing {
            return Ok(id);
        }
        let id = Uuid::now_v7().to_string();
        conn.execute(
            "INSERT INTO contradiction(id, edge_a, edge_b, judge_p, decision_id) VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![id, lo, hi, judge_p, decision_id],
        )?;
        Ok(id)
    }

}
