//! Backend-agnostic read models, query_edges, namespace stats, and overlay layer snapshots.

use rusqlite::OptionalExtension;
use uuid::Uuid;

use crate::error::{Error, Result};
use crate::graph;
use crate::model::{
    normalize_layer_name, ContradictionDetail, ContradictionEdgeSummary, DecisionRecord,
    DecisionSummary, EdgeFilter, EdgeRow, EdgeStatus, GlobalUsageRow, GlobalUsageSummary,
    LayerImportReport, LayerInfo, LayerMeta, LayerSnapshot, NamespaceStats, Node, NodeMention,
    NodeSummary, RelationAliasRow, RelationInverseRow, ResolvedEdgeRow, DEFAULT_LAYER,
};

use super::super::meta;
use super::{
    json_scalar_to_sql, node_from_row, node_vec_exists, normalize_label, parse_props_col,
    serialize_props_opt, SqliteStore,
};

impl SqliteStore {
    // -- backend-agnostic read models (GraphStore Phase 0) --------------------

    /// Distinct namespaces present in the store, sorted lexicographically.
    pub fn namespaces(&self) -> Result<Vec<String>> {
        let conn = self.conn();
        let mut stmt = conn.prepare("SELECT DISTINCT namespace FROM node ORDER BY namespace")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// First namespace inserted into the store (used by `epistia-manage` defaults).
    pub fn primary_namespace(&self) -> Result<Option<String>> {
        let conn = self.conn();
        let ns = conn
            .query_row("SELECT namespace FROM node ORDER BY rowid LIMIT 1", [], |r| r.get(0))
            .optional()?;
        Ok(ns)
    }

    /// All key/value pairs from the `meta` table.
    pub fn meta_all(&self) -> Result<std::collections::BTreeMap<String, String>> {
        let conn = self.conn();
        let mut stmt = conn.prepare("SELECT key, value FROM meta")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        let mut out = std::collections::BTreeMap::new();
        for r in rows {
            let (k, v) = r?;
            out.insert(k, v);
        }
        Ok(out)
    }

    /// Whether an active (non-soft-deleted) node exists in `namespace`.
    pub fn node_exists(&self, namespace: &str, id: &str) -> Result<bool> {
        let conn = self.conn();
        let exists = conn
            .query_row(
                "SELECT 1 FROM node WHERE id = ?1 AND namespace = ?2 AND deleted_at IS NULL",
                [id, namespace],
                |_| Ok(true),
            )
            .optional()?
            .unwrap_or(false);
        Ok(exists)
    }

    /// Lightweight `(id, label, kind, layer)` projection of all active content nodes in `namespace`,
    /// ordered deterministically by `(created_at ASC, id ASC)`.
    pub fn content_nodes_summary(&self, namespace: &str) -> Result<Vec<NodeSummary>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, label, kind, layer
             FROM node
             WHERE namespace = ?1 AND deleted_at IS NULL AND kind NOT IN ('relation', 'label')
             ORDER BY created_at ASC, id ASC",
        )?;
        let rows = stmt.query_map([namespace], |r| {
            Ok(NodeSummary {
                id: r.get(0)?,
                label: r.get(1)?,
                kind: r.get(2)?,
                layer: r.get(3)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Alias-resolved edges in `namespace` matching `statuses` and optional bi-temporal `as_of` cutoff.
    pub fn resolved_edges(
        &self,
        namespace: &str,
        statuses: &[EdgeStatus],
        as_of: Option<&str>,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        if statuses.is_empty() {
            return Ok(Vec::new());
        }
        let status_list = statuses
            .iter()
            .map(|s| format!("'{}'", s.as_str()))
            .collect::<Vec<_>>()
            .join(", ");
        let temporal_sql = if as_of.is_some() {
            " AND (e.valid_from IS NULL OR e.valid_from <= ?2) AND (e.valid_until IS NULL OR e.valid_until > ?2)"
        } else {
            ""
        };
        let sql = format!(
            "SELECT e.id, e.src, e.dst,
                    s.label, s.kind, s.body,
                    d.label, d.kind, d.body,
                    e.rel_id, r.label, r.body,
                    e.weight, e.judge_p, e.status, e.created_at, e.evidence,
                    e.valid_from, e.valid_until, e.layer, e.props
             FROM edge_resolved e
             JOIN node s ON s.id = e.src
             JOIN node d ON d.id = e.dst
             JOIN node r ON r.id = e.rel_id
             WHERE e.namespace = ?1
               AND s.deleted_at IS NULL AND d.deleted_at IS NULL AND r.deleted_at IS NULL
               AND e.status IN ({status_list}){temporal_sql}
             ORDER BY CASE e.status WHEN 'confirmed' THEN 0 WHEN 'tentative' THEN 1 WHEN 'proposed' THEN 2 ELSE 3 END,
                      COALESCE(e.judge_p, -1.0) DESC, e.created_at DESC"
        );
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let mut out = Vec::new();
        if let Some(ts) = as_of {
            for r in stmt.query_map(rusqlite::params![namespace, ts], resolved_edge_row)? {
                out.push(r?);
            }
        } else {
            for r in stmt.query_map([namespace], resolved_edge_row)? {
                out.push(r?);
            }
        }
        Ok(out)
    }

    /// Structured, paginated edge query supporting endpoints, relation, status, layer,
    /// `as_of`, `known_at`, and parameterized `edge.props` predicates (Schema v10).
    pub fn query_edges(
        &self,
        namespace: &str,
        filter: &EdgeFilter,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        if let Some(raw_ka) = filter.known_at.as_deref() {
            let t_tx = crate::temporal::normalize_timestamp(raw_ka)?;
            return self.query_edges_bitemporal(namespace, filter, &t_tx);
        }
        use rusqlite::types::Value as SqlVal;
        let mut clauses: Vec<String> = vec![
            "e.namespace = ?1".to_string(),
            "s.deleted_at IS NULL".to_string(),
            "d.deleted_at IS NULL".to_string(),
            "r.deleted_at IS NULL".to_string(),
        ];
        let mut params: Vec<SqlVal> = vec![SqlVal::Text(namespace.to_string())];
        let push = |params: &mut Vec<SqlVal>, v: SqlVal| -> String {
            params.push(v);
            format!("?{}", params.len())
        };

        let statuses: Vec<EdgeStatus> = match &filter.statuses {
            Some(st) => st.clone(),
            None => {
                if filter.as_of.is_some() {
                    vec![EdgeStatus::Confirmed, EdgeStatus::Superseded]
                } else {
                    vec![EdgeStatus::Confirmed]
                }
            }
        };
        if statuses.is_empty() {
            return Ok(Vec::new());
        }
        let status_list = statuses
            .iter()
            .map(|s| format!("'{}'", s.as_str()))
            .collect::<Vec<_>>()
            .join(", ");
        clauses.push(format!("e.status IN ({status_list})"));

        if let Some(src) = &filter.src {
            let ph = push(&mut params, SqlVal::Text(src.clone()));
            clauses.push(format!("e.src = {ph}"));
        }
        if let Some(dst) = &filter.dst {
            let ph = push(&mut params, SqlVal::Text(dst.clone()));
            clauses.push(format!("e.dst = {ph}"));
        }
        if let Some(rel_id) = &filter.rel_id {
            let ph = push(&mut params, SqlVal::Text(rel_id.clone()));
            clauses.push(format!("e.rel_id = {ph}"));
        }
        if let Some(rel_label) = &filter.rel_label {
            let norm = normalize_label(rel_label);
            let ph = push(&mut params, SqlVal::Text(norm));
            clauses.push(format!("lower(trim(r.label)) = {ph}"));
        }
        if let Some(ls) = &filter.layers {
            if ls.is_empty() {
                return Ok(Vec::new());
            }
            let mut phs = Vec::with_capacity(ls.len());
            for l in ls {
                let nl = normalize_layer_name(l)?;
                phs.push(push(&mut params, SqlVal::Text(nl)));
            }
            clauses.push(format!("e.layer IN ({})", phs.join(", ")));
        }
        if let Some(raw_ts) = &filter.as_of {
            let ts = crate::temporal::normalize_timestamp(raw_ts)?;
            let ph = push(&mut params, SqlVal::Text(ts));
            clauses.push(format!(
                "(e.valid_from IS NULL OR e.valid_from <= {ph}) AND (e.valid_until IS NULL OR e.valid_until > {ph})"
            ));
        }
        let mut next_p = params.len() + 1;
        let (prop_sql, prop_vals) =
            graph::sqlite_prop_filters_sql("e.props", &filter.props, &mut next_p)?;
        for v in &prop_vals {
            params.push(json_scalar_to_sql(v)?);
        }
        let limit_ph = push(&mut params, SqlVal::Integer(filter.limit as i64));
        let offset_ph = push(&mut params, SqlVal::Integer(filter.offset as i64));

        let sql = format!(
            "SELECT e.id, e.src, e.dst,
                    s.label, s.kind, s.body,
                    d.label, d.kind, d.body,
                    e.rel_id, r.label, r.body,
                    e.weight, e.judge_p, e.status, e.created_at, e.evidence,
                    e.valid_from, e.valid_until, e.layer, e.props
             FROM edge_resolved e
             JOIN node s ON s.id = e.src
             JOIN node d ON d.id = e.dst
             JOIN node r ON r.id = e.rel_id
             WHERE {}{prop_sql}
             ORDER BY CASE e.status WHEN 'confirmed' THEN 0 WHEN 'tentative' THEN 1 WHEN 'proposed' THEN 2 ELSE 3 END,
                      COALESCE(e.judge_p, -1.0) DESC, e.created_at DESC, e.id ASC
             LIMIT {limit_ph} OFFSET {offset_ph}",
            clauses.join(" AND ")
        );
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let refs: Vec<&dyn rusqlite::ToSql> =
            params.iter().map(|p| p as &dyn rusqlite::ToSql).collect();
        let rows = stmt
            .query_map(refs.as_slice(), resolved_edge_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// All alias-resolved edges incident to `node_id` (incoming or outgoing), ordered by `created_at`.
    pub fn resolved_edges_for_node(
        &self,
        namespace: &str,
        node_id: &str,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT e.id, e.src, e.dst,
                    s.label, s.kind, s.body,
                    d.label, d.kind, d.body,
                    e.rel_id, r.label, r.body,
                    e.weight, e.judge_p, e.status, e.created_at, e.evidence,
                    e.valid_from, e.valid_until, e.layer, e.props
             FROM edge_resolved e
             JOIN node s ON s.id = e.src
             JOIN node d ON d.id = e.dst
             JOIN node r ON r.id = e.rel_id
             WHERE e.namespace = ?1
               AND s.deleted_at IS NULL AND d.deleted_at IS NULL AND r.deleted_at IS NULL
               AND (e.src = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = ?2), ?2)
                    OR e.dst = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = ?2), ?2))
             ORDER BY e.created_at",
        )?;
        let rows = stmt.query_map([namespace, node_id], resolved_edge_row)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Alias-resolved edges by explicit edge IDs.
    pub fn resolved_edges_by_ids(&self, edge_ids: &[String]) -> Result<Vec<ResolvedEdgeRow>> {
        if edge_ids.is_empty() {
            return Ok(Vec::new());
        }
        let ph = (1..=edge_ids.len())
            .map(|i| format!("?{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT e.id, e.src, e.dst,
                    s.label, s.kind, s.body,
                    d.label, d.kind, d.body,
                    e.rel_id, r.label, r.body,
                    e.weight, e.judge_p, e.status, e.created_at, e.evidence,
                    e.valid_from, e.valid_until, e.layer, e.props
             FROM edge_resolved e
             JOIN node s ON s.id = e.src
             JOIN node d ON d.id = e.dst
             JOIN node r ON r.id = e.rel_id
             WHERE e.id IN ({ph})"
        );
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let refs: Vec<&dyn rusqlite::ToSql> =
            edge_ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let rows = stmt.query_map(refs.as_slice(), resolved_edge_row)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Source mentions grouped by `node_id`.
    pub fn mentions_for_nodes(
        &self,
        ids: &[String],
    ) -> Result<std::collections::HashMap<String, Vec<NodeMention>>> {
        let mut out: std::collections::HashMap<String, Vec<NodeMention>> =
            std::collections::HashMap::new();
        if ids.is_empty() {
            return Ok(out);
        }
        let ph = (1..=ids.len())
            .map(|i| format!("?{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT DISTINCT COALESCE(na.canonical_id, m.node_id) AS canon_id,
                    s.id, s.uri, m.char_start, m.char_end, s.ingested_at
             FROM mention m
             LEFT JOIN node_alias na ON na.alias_id = m.node_id
             JOIN source s ON s.id = m.source_id
             WHERE m.node_id IN ({ph}) OR na.canonical_id IN ({ph})
             ORDER BY s.ingested_at"
        );
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let refs: Vec<&dyn rusqlite::ToSql> =
            ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let rows = stmt.query_map(refs.as_slice(), |r| {
            Ok(NodeMention {
                node_id: r.get(0)?,
                source_id: r.get(1)?,
                uri: r.get(2)?,
                char_start: r.get(3)?,
                char_end: r.get(4)?,
                ingested_at: r.get(5)?,
            })
        })?;
        for r in rows {
            let m = r?;
            out.entry(m.node_id.clone()).or_default().push(m);
        }
        Ok(out)
    }

    /// Relation aliases in `namespace`.
    pub fn relation_aliases(&self, namespace: &str) -> Result<Vec<RelationAliasRow>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT a.alias_id, a.canonical_id, a.judge_p, n.label
             FROM relation_alias a
             JOIN node n ON n.id = a.canonical_id
             WHERE n.namespace = ?1",
        )?;
        let rows = stmt.query_map([namespace], |r| {
            Ok(RelationAliasRow {
                alias_id: r.get(0)?,
                canonical_id: r.get(1)?,
                judge_p: r.get(2)?,
                canonical_label: r.get(3)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Relation inverse pairs in `namespace`.
    pub fn relation_inverses(&self, namespace: &str) -> Result<Vec<RelationInverseRow>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT i.rel_a, i.rel_b, i.judge_p, na.label, nb.label
             FROM relation_inverse i
             JOIN node na ON na.id = i.rel_a
             JOIN node nb ON nb.id = i.rel_b
             WHERE na.namespace = ?1",
        )?;
        let rows = stmt.query_map([namespace], |r| {
            Ok(RelationInverseRow {
                rel_a: r.get(0)?,
                rel_b: r.get(1)?,
                judge_p: r.get(2)?,
                label_a: r.get(3)?,
                label_b: r.get(4)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// All `(rel_a, rel_b)` inverse pairs across all namespaces.
    pub fn all_relation_inverses(&self) -> Result<Vec<(String, String)>> {
        let conn = self.conn();
        let mut stmt = conn.prepare("SELECT rel_a, rel_b FROM relation_inverse")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Recent logged decisions in `namespace` (optionally filtered by `qtype`).
    pub fn decisions_list(
        &self,
        namespace: &str,
        qtype: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DecisionSummary>> {
        let lim = limit.clamp(1, 200) as i64;
        let conn = self.conn();
        let mut out = Vec::new();
        if let Some(q) = qtype {
            let mut stmt = conn.prepare(
                "SELECT id, qtype, model, created_at, state_sha256, request
                 FROM decision
                 WHERE namespace = ?1 AND qtype = ?2
                 ORDER BY created_at DESC LIMIT ?3",
            )?;
            for r in stmt.query_map(rusqlite::params![namespace, q, lim], decision_summary_row)? {
                out.push(r?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id, qtype, model, created_at, state_sha256, request
                 FROM decision
                 WHERE namespace = ?1
                 ORDER BY created_at DESC LIMIT ?2",
            )?;
            for r in stmt.query_map(rusqlite::params![namespace, lim], decision_summary_row)? {
                out.push(r?);
            }
        }
        Ok(out)
    }

    /// Recent decisions whose archived request JSON references `node_id`.
    pub fn decisions_for_node(
        &self,
        namespace: &str,
        node_id: &str,
        limit: usize,
    ) -> Result<Vec<DecisionSummary>> {
        let lim = limit.clamp(1, 200) as i64;
        let pattern = format!("%\"{node_id}\"%");
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, qtype, model, created_at, state_sha256, request
             FROM decision
             WHERE namespace = ?1 AND request LIKE ?2
             ORDER BY created_at DESC LIMIT ?3",
        )?;
        let rows =
            stmt.query_map(rusqlite::params![namespace, pattern, lim], decision_summary_row)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Full archived decision row by id.
    pub fn get_decision(&self, id: &str) -> Result<Option<DecisionRecord>> {
        let conn = self.conn();
        let rec = conn
            .query_row(
                "SELECT id, namespace, qtype, state_sha256, model, created_at, request, response
                 FROM decision WHERE id = ?1",
                [id],
                |r| {
                    Ok(DecisionRecord {
                        id: r.get(0)?,
                        namespace: r.get(1)?,
                        qtype: r.get(2)?,
                        state_sha256: r.get(3)?,
                        model: r.get(4)?,
                        created_at: r.get(5)?,
                        request: r.get(6)?,
                        response: r.get(7)?,
                    })
                },
            )
            .optional()?;
        Ok(rec)
    }

    /// Open (unresolved) contradictions in `namespace`, newest first.
    pub fn open_contradictions(&self, namespace: &str) -> Result<Vec<ContradictionDetail>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT c.id, c.judge_p, c.decision_id, c.resolved, c.created_at,
                    ea.id, sa.label, ra.label, ra.body, da.label, ea.status, ea.judge_p, ea.created_at, ea.evidence,
                    eb.id, sb.label, rb.label, rb.body, db.label, eb.status, eb.judge_p, eb.created_at, eb.evidence
             FROM contradiction c
             JOIN edge_resolved ea ON ea.id = c.edge_a
             JOIN node sa ON sa.id = ea.src JOIN node ra ON ra.id = ea.rel_id JOIN node da ON da.id = ea.dst
             JOIN edge_resolved eb ON eb.id = c.edge_b
             JOIN node sb ON sb.id = eb.src JOIN node rb ON rb.id = eb.rel_id JOIN node db ON db.id = eb.dst
             WHERE ea.namespace = ?1 AND c.resolved = 0
             ORDER BY c.created_at DESC",
        )?;
        let rows = stmt.query_map([namespace], contradiction_detail_row)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Contradictions touching any edge in `edge_ids`.
    pub fn contradictions_for_edges(
        &self,
        edge_ids: &[String],
    ) -> Result<Vec<ContradictionDetail>> {
        if edge_ids.is_empty() {
            return Ok(Vec::new());
        }
        let ph = (1..=edge_ids.len())
            .map(|i| format!("?{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT c.id, c.judge_p, c.decision_id, c.resolved, c.created_at,
                    ea.id, sa.label, ra.label, ra.body, da.label, ea.status, ea.judge_p, ea.created_at, ea.evidence,
                    eb.id, sb.label, rb.label, rb.body, db.label, eb.status, eb.judge_p, eb.created_at, eb.evidence
             FROM contradiction c
             JOIN edge_resolved ea ON ea.id = c.edge_a
             JOIN node sa ON sa.id = ea.src JOIN node ra ON ra.id = ea.rel_id JOIN node da ON da.id = ea.dst
             JOIN edge_resolved eb ON eb.id = c.edge_b
             JOIN node sb ON sb.id = eb.src JOIN node rb ON rb.id = eb.rel_id JOIN node db ON db.id = eb.dst
             WHERE c.edge_a IN ({ph}) OR c.edge_b IN ({ph})"
        );
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let refs: Vec<&dyn rusqlite::ToSql> =
            edge_ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let rows = stmt.query_map(refs.as_slice(), contradiction_detail_row)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Aggregate namespace statistics for Studio stats and maintenance health dashboards.
    pub fn namespace_stats(&self, namespace: &str) -> Result<NamespaceStats> {
        let conn = self.conn();
        let mut out = NamespaceStats::default();
        {
            let mut stmt = conn.prepare(
                "SELECT kind, count(*) FROM node WHERE namespace = ?1 AND deleted_at IS NULL GROUP BY kind",
            )?;
            for r in stmt.query_map([namespace], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))? {
                let (k, n) = r?;
                out.nodes_by_kind.insert(k, n);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT e.status, count(*)
                 FROM edge e
                 JOIN node s ON s.id = e.src
                 JOIN node d ON d.id = e.dst
                 WHERE e.namespace = ?1 AND s.deleted_at IS NULL AND d.deleted_at IS NULL
                 GROUP BY e.status",
            )?;
            for r in stmt.query_map([namespace], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))? {
                let (s, n) = r?;
                out.edges_by_status.insert(s, n);
            }
        }
        let q_i64 = |sql: &str| -> i64 { conn.query_row(sql, [namespace], |r| r.get(0)).unwrap_or(0) };
        let q_global = |sql: &str| -> i64 { conn.query_row(sql, [], |r| r.get(0)).unwrap_or(0) };

        out.content_nodes = q_i64(
            "SELECT count(*) FROM node WHERE namespace = ?1 AND deleted_at IS NULL AND kind NOT IN ('relation', 'label')",
        );
        out.relation_nodes = q_i64(
            "SELECT count(*) FROM node WHERE namespace = ?1 AND deleted_at IS NULL AND kind = 'relation'",
        );
        out.label_tags = q_i64(
            "SELECT count(*) FROM node WHERE namespace = ?1 AND deleted_at IS NULL AND kind = 'label'",
        );
        out.untagged_relations = q_i64(
            "SELECT count(*) FROM node n
             WHERE n.namespace = ?1 AND n.deleted_at IS NULL AND n.kind = 'relation'
               AND NOT EXISTS (SELECT 1 FROM node_label nl WHERE nl.node_id = n.id)",
        );
        out.confirmed_edges = *out.edges_by_status.get("confirmed").unwrap_or(&0);
        out.tentative_edges = *out.edges_by_status.get("tentative").unwrap_or(&0);
        out.proposed_edges = *out.edges_by_status.get("proposed").unwrap_or(&0);
        out.rejected_edges = *out.edges_by_status.get("rejected").unwrap_or(&0);
        out.superseded_edges = *out.edges_by_status.get("superseded").unwrap_or(&0);
        out.unjudged_edges = q_i64(
            "SELECT count(*) FROM edge WHERE namespace = ?1 AND status = 'proposed' AND judge_p IS NULL",
        );
        out.aliases = q_i64(
            "SELECT count(*) FROM relation_alias a JOIN node n ON n.id = a.alias_id WHERE n.namespace = ?1",
        );
        out.inverses = q_i64(
            "SELECT count(*) FROM relation_inverse i JOIN node n ON n.id = i.rel_a WHERE n.namespace = ?1",
        );
        out.total_contradictions = q_global("SELECT count(*) FROM contradiction");
        out.open_contradictions = q_i64(
            "SELECT count(*) FROM contradiction c
             JOIN edge ea ON ea.id = c.edge_a
             WHERE ea.namespace = ?1 AND c.resolved = 0",
        );
        out.variant_links = q_i64(
            "SELECT count(*) FROM edge_resolved e
             JOIN node r ON r.id = e.rel_id
             WHERE e.namespace = ?1 AND e.status = 'confirmed' AND r.label IN ('variant_of', 'alias_of')",
        );
        out.decisions = q_i64("SELECT count(*) FROM decision WHERE namespace = ?1");
        out.sources = q_global("SELECT count(*) FROM source");
        Ok(out)
    }

    /// Nodes of `kind` across all namespaces `(id, label, body)`, ordered by `created_at`.
    pub fn nodes_by_kind_all_namespaces(&self, kind: &str) -> Result<Vec<(String, String, String)>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, label, body FROM node WHERE kind = ?1 AND deleted_at IS NULL ORDER BY created_at",
        )?;
        let rows = stmt.query_map([kind], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?))
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// `(src, dst)` endpoints for every edge whose `rel_id` is in `rel_ids`.
    pub fn edge_endpoints_for_relations(&self, rel_ids: &[String]) -> Result<Vec<(String, String)>> {
        if rel_ids.is_empty() {
            return Ok(Vec::new());
        }
        let ph = (1..=rel_ids.len())
            .map(|i| format!("?{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!("SELECT src, dst FROM edge WHERE rel_id IN ({ph})");
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let refs: Vec<&dyn rusqlite::ToSql> =
            rel_ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let rows = stmt.query_map(refs.as_slice(), |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Embedded relation nodes (`kind = 'relation'`) with their vectors, optionally filtered by namespace.
    pub fn embedded_relations(
        &self,
        namespace: Option<&str>,
    ) -> Result<Vec<(NodeSummary, Vec<f32>)>> {
        if !self.node_vec_exists() {
            return Ok(Vec::new());
        }
        let conn = self.conn();
        let mut out = Vec::new();
        let decode = |blob: &[u8]| -> Vec<f32> {
            blob.as_chunks::<4>().0.iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        };
        if let Some(ns) = namespace {
            let mut stmt = conn.prepare(
                "SELECT n.id, n.label, n.kind, n.layer, v.embedding
                 FROM node n JOIN node_vec v ON v.rowid = n.rowid
                 WHERE n.kind = 'relation' AND n.namespace = ?1 AND n.deleted_at IS NULL",
            )?;
            for r in stmt.query_map([ns], |r| {
                Ok((
                    NodeSummary { id: r.get(0)?, label: r.get(1)?, kind: r.get(2)?, layer: r.get(3)? },
                    r.get::<_, Vec<u8>>(4)?,
                ))
            })? {
                let (m, blob) = r?;
                out.push((m, decode(&blob)));
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT n.id, n.label, n.kind, n.layer, v.embedding
                 FROM node n JOIN node_vec v ON v.rowid = n.rowid
                 WHERE n.kind = 'relation' AND n.deleted_at IS NULL",
            )?;
            for r in stmt.query_map([], |r| {
                Ok((
                    NodeSummary { id: r.get(0)?, label: r.get(1)?, kind: r.get(2)?, layer: r.get(3)? },
                    r.get::<_, Vec<u8>>(4)?,
                ))
            })? {
                let (m, blob) = r?;
                out.push((m, decode(&blob)));
            }
        }
        Ok(out)
    }

    /// Cross-namespace node count and `node_usage` summary (used by `epistia-manage`).
    pub fn global_usage_summary(&self, top_limit: usize) -> Result<GlobalUsageSummary> {
        let conn = self.conn();
        let total_nodes: i64 = conn
            .query_row("SELECT count(*) FROM node", [], |r| r.get(0))
            .unwrap_or(0);
        let usage_total: i64 = conn
            .query_row("SELECT COALESCE(sum(use_count), 0) FROM node_usage", [], |r| r.get(0))
            .unwrap_or(0);
        let usage_max: i64 = conn
            .query_row("SELECT COALESCE(max(use_count), 0) FROM node_usage", [], |r| r.get(0))
            .unwrap_or(0);
        let mut top_nodes = Vec::new();
        if top_limit > 0 {
            if let Ok(mut stmt) = conn.prepare(
                "SELECT u.node_id, n.label, u.use_count, u.recall_hits, u.traversal_visits, u.judge_inclusions
                 FROM node_usage u
                 JOIN node n ON n.id = u.node_id
                 ORDER BY u.use_count DESC
                 LIMIT ?1",
            ) {
                if let Ok(rows) = stmt.query_map([top_limit as i64], |r| {
                    Ok(GlobalUsageRow {
                        id: r.get(0)?,
                        label: r.get(1)?,
                        use_count: r.get(2)?,
                        recall_hits: r.get(3)?,
                        traversal_visits: r.get(4)?,
                        judge_inclusions: r.get(5)?,
                    })
                }) {
                    top_nodes = rows.flatten().collect();
                }
            }
        }
        Ok(GlobalUsageSummary {
            total_nodes,
            usage_total,
            usage_max,
            top_nodes,
        })
    }

    // -- overlay layers (schema v7) -------------------------------------------

    /// Create or update metadata for an overlay layer in `namespace`.
    pub fn upsert_layer(&self, namespace: &str, meta: LayerMeta) -> Result<()> {
        let name = normalize_layer_name(&meta.name)?;
        let label = meta
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let color = meta
            .color
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let description = meta
            .description
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let source_ref = meta
            .source_ref
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        self.conn().execute(
            "INSERT INTO layer_meta(namespace, name, label, color, description, readonly, source_ref, sort_order)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(namespace, name) DO UPDATE SET
               label = COALESCE(excluded.label, layer_meta.label),
               color = COALESCE(excluded.color, layer_meta.color),
               description = COALESCE(excluded.description, layer_meta.description),
               readonly = excluded.readonly,
               source_ref = COALESCE(excluded.source_ref, layer_meta.source_ref),
               sort_order = excluded.sort_order",
            rusqlite::params![
                namespace,
                name,
                label,
                color,
                description,
                meta.readonly as i64,
                source_ref,
                meta.sort_order,
            ],
        )?;
        Ok(())
    }

    /// Check whether `layer` is marked read-only in `layer_meta`.
    pub fn layer_is_readonly(&self, namespace: &str, layer: &str) -> Result<bool> {
        let norm = layer.trim().to_ascii_lowercase();
        let ro: Option<i64> = self
            .conn()
            .query_row(
                "SELECT readonly FROM layer_meta WHERE namespace = ?1 AND name = ?2",
                rusqlite::params![namespace, norm],
                |r| r.get(0),
            )
            .optional()?;
        Ok(ro.unwrap_or(0) != 0)
    }

    /// List all layers in `namespace` (union of `layer_meta` and layers present in
    /// `node`/`edge`) with live content node and edge counts, sorted by `(sort_order, name)`.
    pub fn list_layers(&self, namespace: &str) -> Result<Vec<LayerInfo>> {
        let conn = self.conn();
        let mut meta_map: std::collections::BTreeMap<String, LayerMeta> =
            std::collections::BTreeMap::new();
        {
            let mut stmt = conn.prepare(
                "SELECT name, label, color, description, readonly, source_ref, sort_order
                 FROM layer_meta
                 WHERE namespace = ?1",
            )?;
            for row in stmt.query_map([namespace], |r| {
                Ok(LayerMeta {
                    name: r.get(0)?,
                    label: r.get(1)?,
                    color: r.get(2)?,
                    description: r.get(3)?,
                    readonly: r.get::<_, i64>(4)? != 0,
                    source_ref: r.get(5)?,
                    sort_order: r.get(6)?,
                })
            })? {
                let m = row?;
                meta_map.insert(m.name.clone(), m);
            }
        }

        let mut node_counts: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        {
            let mut stmt = conn.prepare(
                "SELECT layer, COUNT(*)
                 FROM node
                 WHERE namespace = ?1 AND deleted_at IS NULL AND kind NOT IN ('relation', 'label')
                 GROUP BY layer",
            )?;
            for row in stmt.query_map([namespace], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
            })? {
                let (l, c) = row?;
                node_counts.insert(l, c);
            }
        }

        let mut edge_counts: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        {
            let mut stmt = conn.prepare(
                "SELECT layer, COUNT(*)
                 FROM edge
                 WHERE namespace = ?1 AND status <> 'rejected'
                 GROUP BY layer",
            )?;
            for row in stmt.query_map([namespace], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
            })? {
                let (l, c) = row?;
                edge_counts.insert(l, c);
            }
        }

        let mut names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        names.insert(DEFAULT_LAYER.to_string());
        names.extend(meta_map.keys().cloned());
        names.extend(node_counts.keys().cloned());
        names.extend(edge_counts.keys().cloned());

        let mut out: Vec<LayerInfo> = names
            .into_iter()
            .map(|name| {
                let m = meta_map.remove(&name);
                let default_sort = if name == DEFAULT_LAYER { -1000 } else { 0 };
                LayerInfo {
                    label: m
                        .as_ref()
                        .and_then(|x| x.label.clone())
                        .unwrap_or_else(|| name.clone()),
                    color: m.as_ref().and_then(|x| x.color.clone()),
                    description: m.as_ref().and_then(|x| x.description.clone()),
                    readonly: m.as_ref().map(|x| x.readonly).unwrap_or(false),
                    source_ref: m.as_ref().and_then(|x| x.source_ref.clone()),
                    sort_order: m.as_ref().map(|x| x.sort_order).unwrap_or(default_sort),
                    node_count: node_counts.get(&name).copied().unwrap_or(0),
                    edge_count: edge_counts.get(&name).copied().unwrap_or(0),
                    name,
                }
            })
            .collect();
        out.sort_by(|a, b| a.sort_order.cmp(&b.sort_order).then_with(|| a.name.cmp(&b.name)));
        Ok(out)
    }

    /// Delete every edge and node owned by `layer` in `namespace` (plus its
    /// `layer_meta` row). Refuses deleting `"base"`. Returns `(nodes_deleted, edges_deleted)`.
    pub fn delete_layer(&self, namespace: &str, layer: &str) -> Result<(usize, usize)> {
        let norm = normalize_layer_name(layer)?;
        if norm == DEFAULT_LAYER {
            return Err(Error::Other(
                "cannot delete the default 'base' layer".to_string(),
            ));
        }
        let mut conn = self.conn();
        let has_vec = node_vec_exists(&conn);
        let tx = conn.transaction()?;

        // Collect all nodes owned by this layer.
        let owned_nodes: Vec<(i64, String)> = {
            let mut stmt = tx.prepare(
                "SELECT rowid, id FROM node WHERE namespace = ?1 AND layer = ?2",
            )?;
            let out: Vec<_> = stmt
                .query_map(rusqlite::params![namespace, &norm], |r| {
                    Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
                })?
                .collect::<std::result::Result<_, _>>()?;
            out
        };

        // Collect all edges owned by this layer OR referencing any node being deleted.
        let mut edge_ids_to_del: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        {
            let mut stmt = tx.prepare(
                "SELECT id FROM edge WHERE namespace = ?1 AND layer = ?2",
            )?;
            for row in stmt.query_map(rusqlite::params![namespace, &norm], |r| r.get::<_, String>(0))? {
                edge_ids_to_del.insert(row?);
            }
        }
        if !owned_nodes.is_empty() {
            let node_ids: Vec<String> = owned_nodes.iter().map(|(_, id)| id.clone()).collect();
            let ph = graph::placeholders_from(node_ids.len(), 2);
            let sql = format!(
                "SELECT id FROM edge WHERE namespace = ?1 AND (src IN ({ph}) OR dst IN ({ph}) OR rel_id IN ({ph}))"
            );
            let mut refs: Vec<&dyn rusqlite::ToSql> = vec![&namespace];
            for id in &node_ids {
                refs.push(id);
            }
            let mut stmt = tx.prepare(&sql)?;
            for row in stmt.query_map(refs.as_slice(), |r| r.get::<_, String>(0))? {
                edge_ids_to_del.insert(row?);
            }
        }

        // Delete dependent edge rows first, then edges.
        let mut edges_deleted = 0usize;
        for eid in &edge_ids_to_del {
            tx.execute("DELETE FROM edge_evidence WHERE edge_id = ?1", [eid])?;
            tx.execute("DELETE FROM edge_usage WHERE edge_id = ?1", [eid])?;
            tx.execute(
                "DELETE FROM contradiction WHERE edge_a = ?1 OR edge_b = ?1",
                [eid],
            )?;
            edges_deleted += tx.execute("DELETE FROM edge WHERE id = ?1", [eid])?;
        }

        // Delete dependent node rows and vectors, then nodes.
        let mut nodes_deleted = 0usize;
        for (rowid, nid) in &owned_nodes {
            tx.execute("DELETE FROM mention WHERE node_id = ?1", [nid])?;
            tx.execute("DELETE FROM node_usage WHERE node_id = ?1", [nid])?;
            tx.execute(
                "DELETE FROM node_label WHERE node_id = ?1 OR label_id = ?1",
                [nid],
            )?;
            tx.execute("DELETE FROM label_meta WHERE label_id = ?1", [nid])?;
            tx.execute(
                "DELETE FROM relation_alias WHERE alias_id = ?1 OR canonical_id = ?1",
                [nid],
            )?;
            tx.execute(
                "DELETE FROM relation_inverse WHERE rel_a = ?1 OR rel_b = ?1",
                [nid],
            )?;
            if has_vec {
                tx.execute("DELETE FROM node_vec WHERE rowid = ?1", [rowid])?;
            }
            nodes_deleted += tx.execute("DELETE FROM node WHERE rowid = ?1", [rowid])?;
        }

        tx.execute(
            "DELETE FROM layer_meta WHERE namespace = ?1 AND name = ?2",
            rusqlite::params![namespace, &norm],
        )?;

        tx.commit()?;
        Ok((nodes_deleted, edges_deleted))
    }

    /// Export a portable snapshot of nodes (with optional embeddings), edges,
    /// sources, and mentions from `namespace` (optionally filtered to `layers`).
    pub fn export_layer_snapshot(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
    ) -> Result<LayerSnapshot> {
        let conn = self.conn();
        let has_vec = node_vec_exists(&conn);
        let layer_list: Vec<String> = layers
            .map(|ls| {
                ls.iter()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        // 1. Export nodes (and optional embeddings). If `layers` is set, include
        //    nodes in those layers PLUS any relation nodes referenced by exported edges.
        let node_layer_clause = if !layer_list.is_empty() {
            let ph = graph::placeholders_from(layer_list.len(), 2);
            format!(" AND n.layer IN ({ph})")
        } else {
            String::new()
        };
        let node_sql = if has_vec {
            format!(
                "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.valid_from, n.valid_until, v.embedding
                 FROM node n
                 LEFT JOIN node_vec v ON v.rowid = n.rowid
                 WHERE n.namespace = ?1 AND n.deleted_at IS NULL{node_layer_clause}
                 ORDER BY n.created_at ASC, n.id ASC"
            )
        } else {
            format!(
                "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.valid_from, n.valid_until, NULL
                 FROM node n
                 WHERE n.namespace = ?1 AND n.deleted_at IS NULL{node_layer_clause}
                 ORDER BY n.created_at ASC, n.id ASC"
            )
        };
        let mut node_params: Vec<&dyn rusqlite::ToSql> = vec![&namespace];
        for l in &layer_list {
            node_params.push(l);
        }
        let mut nodes: Vec<(Node, Option<Vec<f32>>)> = Vec::new();
        let mut node_id_set: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut source_id_set: std::collections::HashSet<String> = std::collections::HashSet::new();
        {
            let mut stmt = conn.prepare(&node_sql)?;
            for row in stmt.query_map(node_params.as_slice(), |r| {
                let node = node_from_row(r)?;
                let blob_opt: Option<Vec<u8>> = r.get(12)?;
                Ok((node, blob_opt))
            })? {
                let (node, blob_opt) = row?;
                if let Some(id) = &node.id {
                    node_id_set.insert(id.clone());
                }
                if let Some(sid) = &node.source_id {
                    source_id_set.insert(sid.clone());
                }
                let vec_opt = blob_opt.map(|blob| {
                    blob.as_chunks::<4>().0.iter()
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                });
                nodes.push((node, vec_opt));
            }
        }

        // 2. Export non-rejected edges where both endpoints are in `node_id_set`
        //    (and edge.layer matches `layer_list` if provided).
        let edge_layer_clause = if !layer_list.is_empty() {
            let ph = graph::placeholders_from(layer_list.len(), 2);
            format!(" AND layer IN ({ph})")
        } else {
            String::new()
        };
        let edge_sql = format!(
            "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer, props
             FROM edge
             WHERE namespace = ?1 AND status <> 'rejected'{edge_layer_clause}
             ORDER BY created_at ASC, id ASC"
        );
        let mut edge_params: Vec<&dyn rusqlite::ToSql> = vec![&namespace];
        for l in &layer_list {
            edge_params.push(l);
        }
        let mut edges: Vec<EdgeRow> = Vec::new();
        let mut missing_rel_ids: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        {
            let mut stmt = conn.prepare(&edge_sql)?;
            for row in stmt.query_map(edge_params.as_slice(), edge_row)? {
                let e = row?;
                if node_id_set.contains(&e.src) && node_id_set.contains(&e.dst) {
                    if !node_id_set.contains(&e.rel_id) {
                        missing_rel_ids.insert(e.rel_id.clone());
                    }
                    edges.push(e);
                }
            }
        }

        // Include any relation nodes referenced by exported edges that lived in another layer (e.g. 'base').
        if !missing_rel_ids.is_empty() {
            let rel_list: Vec<String> = missing_rel_ids.into_iter().collect();
            let ph = graph::placeholders_from(rel_list.len(), 2);
            let rsql = if has_vec {
                format!(
                    "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.valid_from, n.valid_until, v.embedding
                     FROM node n
                     LEFT JOIN node_vec v ON v.rowid = n.rowid
                     WHERE n.namespace = ?1 AND n.deleted_at IS NULL AND n.id IN ({ph})"
                )
            } else {
                format!(
                    "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.valid_from, n.valid_until, NULL
                     FROM node n
                     WHERE n.namespace = ?1 AND n.deleted_at IS NULL AND n.id IN ({ph})"
                )
            };
            let mut rparams: Vec<&dyn rusqlite::ToSql> = vec![&namespace];
            for id in &rel_list {
                rparams.push(id);
            }
            let mut stmt = conn.prepare(&rsql)?;
            for row in stmt.query_map(rparams.as_slice(), |r| {
                let node = node_from_row(r)?;
                let blob_opt: Option<Vec<u8>> = r.get(12)?;
                Ok((node, blob_opt))
            })? {
                let (node, blob_opt) = row?;
                if let Some(id) = &node.id {
                    node_id_set.insert(id.clone());
                }
                let vec_opt = blob_opt.map(|blob| {
                    blob.as_chunks::<4>().0.iter()
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                });
                nodes.push((node, vec_opt));
            }
        }

        // 3. Export mentions for exported nodes.
        let mut mentions: Vec<(String, String, i64, i64)> = Vec::new();
        if !node_id_set.is_empty() {
            let nids: Vec<String> = node_id_set.iter().cloned().collect();
            let ph = graph::placeholders_from(nids.len(), 1);
            let msql = format!(
                "SELECT node_id, source_id, COALESCE(char_start, 0), COALESCE(char_end, 0)
                 FROM mention
                 WHERE node_id IN ({ph})"
            );
            let mrefs: Vec<&dyn rusqlite::ToSql> =
                nids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let mut stmt = conn.prepare(&msql)?;
            for row in stmt.query_map(mrefs.as_slice(), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            })? {
                let (nid, sid, cs, ce) = row?;
                source_id_set.insert(sid.clone());
                mentions.push((nid, sid, cs, ce));
            }
        }

        // 4. Export referenced sources.
        let mut sources: Vec<(String, String, Option<String>, String)> = Vec::new();
        if !source_id_set.is_empty() {
            let sids: Vec<String> = source_id_set.iter().cloned().collect();
            let ph = graph::placeholders_from(sids.len(), 1);
            let ssql = format!(
                "SELECT id, uri, mime, COALESCE(payload, '') FROM source WHERE id IN ({ph})"
            );
            let srefs: Vec<&dyn rusqlite::ToSql> =
                sids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let mut stmt = conn.prepare(&ssql)?;
            for row in stmt.query_map(srefs.as_slice(), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })? {
                sources.push(row?);
            }
        }

        Ok(LayerSnapshot { sources, nodes, edges, mentions })
    }

    /// Idempotently import/synchronize a `LayerSnapshot` into `target_layer` of
    /// `namespace`, preserving existing UUIDs so cross-layer edges from other
    /// layers stay intact, and updating `layer_meta` (`readonly`, `source_ref`).
    pub fn apply_layer_snapshot(
        &self,
        namespace: &str,
        target_layer: &str,
        snapshot: LayerSnapshot,
        readonly: bool,
        source_ref: Option<&str>,
    ) -> Result<LayerImportReport> {
        let norm_layer = normalize_layer_name(target_layer)?;
        if norm_layer == DEFAULT_LAYER {
            return Err(Error::Other(
                "cannot import an external snapshot directly over the 'base' layer; choose a named target layer"
                    .to_string(),
            ));
        }

        let mut conn = self.conn();
        let has_vec = node_vec_exists(&conn);
        let target_dim: Option<usize> = meta::get(&conn, "embedding_dim")?
            .and_then(|s| s.parse::<usize>().ok());

        let tx = conn.transaction()?;

        // 1. Upsert sources (deduplicating on sha256 so unique constraint never fails).
        let mut source_id_map: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        let mut sources_imported = 0usize;
        for (old_sid, uri, mime, payload) in &snapshot.sources {
            let sha = crate::judge::systemone::sha256_hex(payload);
            let existing: Option<String> = tx
                .query_row(
                    "SELECT id FROM source WHERE sha256 = ?1 OR id = ?2 LIMIT 1",
                    rusqlite::params![&sha, old_sid],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(eid) = existing {
                source_id_map.insert(old_sid.clone(), eid);
            } else {
                tx.execute(
                    "INSERT INTO source(id, uri, mime, sha256, payload) VALUES (?1, ?2, ?3, ?4, ?5)",
                    rusqlite::params![old_sid, uri, mime, sha, payload],
                )?;
                source_id_map.insert(old_sid.clone(), old_sid.clone());
                sources_imported += 1;
            }
        }

        // 2. Upsert nodes into `target_layer`, preserving UUIDs & rowids on update.
        let mut imported_node_ids: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut nodes_upserted = 0usize;
        let mut vectors_copied = 0usize;
        for (node, vec_opt) in &snapshot.nodes {
            let nid = node
                .id
                .clone()
                .unwrap_or_else(|| Uuid::now_v7().to_string());
            let mapped_src = node
                .source_id
                .as_ref()
                .and_then(|sid| source_id_map.get(sid).cloned());

            // Guard against colliding with an existing node in a different namespace
            // or owned by a different layer in this namespace (e.g. a shared relation).
            let existing_owner: Option<(String, String)> = tx
                .query_row(
                    "SELECT namespace, layer FROM node WHERE id = ?1",
                    [&nid],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;

            if let Some((ex_ns, ex_layer)) = existing_owner {
                if ex_ns != namespace {
                    return Err(Error::Other(format!(
                        "import_layer: node id {nid} already exists in another namespace '{ex_ns}'"
                    )));
                }
                if ex_layer != norm_layer {
                    // Node already lives in another layer in this namespace; keep its owner
                    // layer untouched rather than hijacking it.
                    imported_node_ids.insert(nid);
                    continue;
                }
            }

            let props_json = serialize_props_opt(&node.props)?;
            let vf = crate::temporal::normalize_optional_timestamp(node.valid_from.as_deref())?;
            let vu = crate::temporal::normalize_optional_timestamp(node.valid_until.as_deref())?;
            crate::temporal::validate_validity_interval(vf.as_deref(), vu.as_deref())?;
            tx.execute(
                "INSERT INTO node(id, namespace, kind, label, slug, body, confidence, source_id, layer, props, valid_from, valid_until)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
                 ON CONFLICT(id) DO UPDATE SET
                   kind = excluded.kind,
                   label = excluded.label,
                   slug = excluded.slug,
                   body = excluded.body,
                   confidence = excluded.confidence,
                   source_id = excluded.source_id,
                   layer = excluded.layer,
                   props = excluded.props,
                   valid_from = excluded.valid_from,
                   valid_until = excluded.valid_until,
                   updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')",
                rusqlite::params![
                    nid,
                    namespace,
                    node.kind,
                    node.label,
                    node.slug,
                    node.body,
                    node.confidence,
                    mapped_src,
                    norm_layer,
                    props_json,
                    vf,
                    vu,
                ],
            )?;
            imported_node_ids.insert(nid.clone());
            nodes_upserted += 1;

            if has_vec {
                if let (Some(vec), Some(dim)) = (vec_opt, target_dim) {
                    if vec.len() == dim {
                        let rowid: i64 = tx.query_row(
                            "SELECT rowid FROM node WHERE id = ?1",
                            [&nid],
                            |r| r.get(0),
                        )?;
                        let json = serde_json::to_string(vec)
                            .map_err(|e| Error::Embed(format!("vector serialization: {e}")))?;
                        tx.execute("DELETE FROM node_vec WHERE rowid = ?1", [rowid])?;
                        tx.execute(
                            "INSERT INTO node_vec(rowid, embedding, namespace, kind) VALUES (?1, ?2, ?3, ?4)",
                            rusqlite::params![rowid, json, namespace, node.kind],
                        )?;
                        vectors_copied += 1;
                    }
                }
            }
        }

        // 3. Upsert edges into `target_layer`.
        let mut imported_edge_ids: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut edges_upserted = 0usize;
        for edge in &snapshot.edges {
            if !imported_node_ids.contains(&edge.src)
                || !imported_node_ids.contains(&edge.dst)
                || !imported_node_ids.contains(&edge.rel_id)
            {
                continue;
            }
            let existing_edge_ns: Option<String> = tx
                .query_row(
                    "SELECT namespace FROM edge WHERE id = ?1",
                    [&edge.id],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(ex_ns) = existing_edge_ns {
                if ex_ns != namespace {
                    return Err(Error::Other(format!(
                        "import_layer: edge id {} already exists in another namespace '{ex_ns}'",
                        edge.id
                    )));
                }
            }
            let edge_props_json = serialize_props_opt(&edge.props)?;
            tx.execute(
                "INSERT INTO edge(id, namespace, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer, props)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
                 ON CONFLICT(id) DO UPDATE SET
                   src = excluded.src,
                   dst = excluded.dst,
                   rel_id = excluded.rel_id,
                   weight = excluded.weight,
                   judge_p = excluded.judge_p,
                   status = excluded.status,
                   evidence = excluded.evidence,
                   valid_from = excluded.valid_from,
                   valid_until = excluded.valid_until,
                   layer = excluded.layer,
                   props = excluded.props",
                rusqlite::params![
                    edge.id,
                    namespace,
                    edge.src,
                    edge.dst,
                    edge.rel_id,
                    edge.weight,
                    edge.judge_p,
                    edge.status,
                    edge.evidence,
                    edge.valid_from,
                    edge.valid_until,
                    norm_layer,
                    edge_props_json,
                ],
            )?;
            imported_edge_ids.insert(edge.id.clone());
            edges_upserted += 1;
        }

        // 4. Upsert mentions for imported nodes.
        let mut mentions_imported = 0usize;
        for (nid, old_sid, cs, ce) in &snapshot.mentions {
            if !imported_node_ids.contains(nid) {
                continue;
            }
            let Some(sid) = source_id_map.get(old_sid) else {
                continue;
            };
            let exists: Option<String> = tx
                .query_row(
                    "SELECT id FROM mention WHERE node_id = ?1 AND source_id = ?2 AND char_start = ?3 AND char_end = ?4 LIMIT 1",
                    rusqlite::params![nid, sid, cs, ce],
                    |r| r.get(0),
                )
                .optional()?;
            if exists.is_none() {
                tx.execute(
                    "INSERT INTO mention(id, node_id, source_id, char_start, char_end) VALUES (?1, ?2, ?3, ?4, ?5)",
                    rusqlite::params![Uuid::now_v7().to_string(), nid, sid, cs, ce],
                )?;
                mentions_imported += 1;
            }
        }

        // 5. Prune stale edges owned by `target_layer` that are no longer in the snapshot.
        let stale_edges: Vec<String> = {
            let mut stmt = tx.prepare(
                "SELECT id FROM edge WHERE namespace = ?1 AND layer = ?2",
            )?;
            let all: Vec<String> = stmt
                .query_map(rusqlite::params![namespace, &norm_layer], |r| r.get(0))?
                .collect::<std::result::Result<_, _>>()?;
            all.into_iter()
                .filter(|id| !imported_edge_ids.contains(id))
                .collect()
        };
        for eid in &stale_edges {
            tx.execute("DELETE FROM edge_evidence WHERE edge_id = ?1", [eid])?;
            tx.execute("DELETE FROM edge_usage WHERE edge_id = ?1", [eid])?;
            tx.execute(
                "DELETE FROM contradiction WHERE edge_a = ?1 OR edge_b = ?1",
                [eid],
            )?;
            tx.execute("DELETE FROM edge WHERE id = ?1", [eid])?;
        }

        // 6. Prune stale nodes owned by `target_layer` that are no longer in the snapshot.
        //    Existing nodes that remained in the snapshot kept their UUIDs, so cross-layer
        //    edges from other layers pointing to them remain untouched.
        let stale_nodes: Vec<(i64, String)> = {
            let mut stmt = tx.prepare(
                "SELECT rowid, id FROM node WHERE namespace = ?1 AND layer = ?2",
            )?;
            let all: Vec<(i64, String)> = stmt
                .query_map(rusqlite::params![namespace, &norm_layer], |r| {
                    Ok((r.get(0)?, r.get(1)?))
                })?
                .collect::<std::result::Result<_, _>>()?;
            all.into_iter()
                .filter(|(_, id)| !imported_node_ids.contains(id))
                .collect()
        };
        let mut nodes_removed = 0usize;
        for (rowid, nid) in &stale_nodes {
            // Clean any dangling edges referencing this removed node.
            let dangling: Vec<String> = {
                let mut stmt = tx.prepare(
                    "SELECT id FROM edge WHERE namespace = ?1 AND (src = ?2 OR dst = ?2 OR rel_id = ?2)",
                )?;
                let out: Vec<String> = stmt
                    .query_map(rusqlite::params![namespace, nid], |r| r.get(0))?
                    .collect::<std::result::Result<_, _>>()?;
                out
            };
            for eid in &dangling {
                tx.execute("DELETE FROM edge_evidence WHERE edge_id = ?1", [eid])?;
                tx.execute("DELETE FROM edge_usage WHERE edge_id = ?1", [eid])?;
                tx.execute(
                    "DELETE FROM contradiction WHERE edge_a = ?1 OR edge_b = ?1",
                    [eid],
                )?;
                tx.execute("DELETE FROM edge WHERE id = ?1", [eid])?;
            }
            tx.execute("DELETE FROM mention WHERE node_id = ?1", [nid])?;
            tx.execute("DELETE FROM node_usage WHERE node_id = ?1", [nid])?;
            tx.execute(
                "DELETE FROM node_label WHERE node_id = ?1 OR label_id = ?1",
                [nid],
            )?;
            tx.execute("DELETE FROM label_meta WHERE label_id = ?1", [nid])?;
            tx.execute(
                "DELETE FROM relation_alias WHERE alias_id = ?1 OR canonical_id = ?1",
                [nid],
            )?;
            tx.execute(
                "DELETE FROM relation_inverse WHERE rel_a = ?1 OR rel_b = ?1",
                [nid],
            )?;
            if has_vec {
                tx.execute("DELETE FROM node_vec WHERE rowid = ?1", [rowid])?;
            }
            nodes_removed += tx.execute("DELETE FROM node WHERE rowid = ?1", [rowid])?;
        }

        // 7. Stamp `layer_meta` with readonly flag & source_ref.
        let sr = source_ref
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        tx.execute(
            "INSERT INTO layer_meta(namespace, name, label, readonly, source_ref)
             VALUES (?1, ?2, ?2, ?3, ?4)
             ON CONFLICT(namespace, name) DO UPDATE SET
               readonly = excluded.readonly,
               source_ref = COALESCE(excluded.source_ref, layer_meta.source_ref)",
            rusqlite::params![namespace, &norm_layer, readonly as i64, sr],
        )?;

        tx.commit()?;
        Ok(LayerImportReport {
            target_layer: norm_layer,
            nodes_upserted,
            nodes_removed,
            edges_upserted,
            sources_imported,
            mentions_imported,
            vectors_copied,
            readonly,
        })
    }
}

fn resolved_edge_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<ResolvedEdgeRow> {
    Ok(ResolvedEdgeRow {
        id: r.get(0)?,
        src: r.get(1)?,
        dst: r.get(2)?,
        src_label: r.get(3)?,
        src_kind: r.get(4)?,
        src_body: r.get(5)?,
        dst_label: r.get(6)?,
        dst_kind: r.get(7)?,
        dst_body: r.get(8)?,
        rel_id: r.get(9)?,
        rel_label: r.get(10)?,
        rel_body: r.get(11)?,
        weight: r.get(12)?,
        judge_p: r.get(13)?,
        status: r.get(14)?,
        created_at: r.get(15)?,
        evidence: r.get(16)?,
        valid_from: r.get(17)?,
        valid_until: r.get(18)?,
        layer: r.get(19)?,
        props: parse_props_col(r.get(20)?),
    })
}

fn decision_summary_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<DecisionSummary> {
    Ok(DecisionSummary {
        id: r.get(0)?,
        qtype: r.get(1)?,
        model: r.get(2)?,
        created_at: r.get(3)?,
        state_sha256: r.get(4)?,
        request: r.get(5)?,
    })
}

fn contradiction_detail_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<ContradictionDetail> {
    Ok(ContradictionDetail {
        id: r.get(0)?,
        judge_p: r.get(1)?,
        decision_id: r.get(2)?,
        resolved: r.get::<_, i64>(3)? != 0,
        created_at: r.get(4)?,
        edge_a: ContradictionEdgeSummary {
            id: r.get(5)?,
            src_label: r.get(6)?,
            rel_label: r.get(7)?,
            rel_body: r.get(8)?,
            dst_label: r.get(9)?,
            status: r.get(10)?,
            judge_p: r.get(11)?,
            created_at: r.get(12)?,
            evidence: r.get(13)?,
        },
        edge_b: ContradictionEdgeSummary {
            id: r.get(14)?,
            src_label: r.get(15)?,
            rel_label: r.get(16)?,
            rel_body: r.get(17)?,
            dst_label: r.get(18)?,
            status: r.get(19)?,
            judge_p: r.get(20)?,
            created_at: r.get(21)?,
            evidence: r.get(22)?,
        },
    })
}

pub(super) fn edge_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<EdgeRow> {
    Ok(EdgeRow {
        id: r.get(0)?,
        src: r.get(1)?,
        dst: r.get(2)?,
        rel_id: r.get(3)?,
        weight: r.get(4)?,
        judge_p: r.get(5)?,
        status: r.get(6)?,
        evidence: r.get(7)?,
        valid_from: r.get(8)?,
        valid_until: r.get(9)?,
        layer: r.get(10)?,
        props: parse_props_col(r.get(11)?),
    })
}
