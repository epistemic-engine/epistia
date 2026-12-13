//! PostgreSQL edges, sources, mentions, corroboration (`edge_evidence`),
//! contradictions, relation aliases, inverses, and relation tags.

use std::collections::{HashMap, HashSet};

use pgvector::Vector;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::corroboration::{classify_edge_status, combine_corroboration_p};
use crate::error::{Error, Result};
use crate::model::{
    matches_prop_filters, normalize_layer_name, validate_props_object, ContradictionDetail,
    ContradictionEdgeSummary, Edge, EdgeEvidenceInput, EdgeEvidenceRow, EdgeFilter, EdgeHistoryRow,
    EdgeRow, EdgeStatus, EdgeUpdate, ExistingEdgeMatch, Node, NodeMention, NodeSummary, PropsPatch,
    RelationAliasRow, RelationInverseRow, RelationTag, ResolvedEdgeRow, SourceSpan,
    TaggedRelationMember, DEFAULT_LAYER,
};
use crate::temporal::{
    is_valid_at, next_monotonic_utc, normalize_optional_timestamp, normalize_timestamp, now_utc_iso,
};

use super::nodes::{append_pg_prop_filters, PgParam};
use super::{
    edge_from_row, node_from_row, normalize_label, pg_err, resolved_edge_from_row,
    rfc7396_merge_patch, sha256_hex, PostgresStore,
};

const RESOLVED_EDGE_SELECT: &str = "
    SELECT e.id, e.src, e.dst,
           ns.label, ns.kind, ns.body,
           nd.label, nd.kind, nd.body,
           e.rel_id, r.label, r.body,
           e.weight, e.judge_p, e.status, e.created_at, e.evidence,
           e.valid_from, e.valid_until, e.layer, e.props
    FROM edge_resolved e
    JOIN node ns ON ns.id = e.src
    JOIN node nd ON nd.id = e.dst
    JOIN node r  ON r.id  = e.rel_id
";

fn has_human_review_stamp(evidence: Option<&str>) -> bool {
    evidence
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .and_then(|v| v.get("human_review").cloned())
        .is_some()
}

fn clamp_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn clamp_char_boundary_up(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// Append-only snapshot of an edge's current head row into `edge_history` before mutating it.
/// Works on both `tokio_postgres::Client` and `tokio_postgres::Transaction`.
pub(crate) async fn archive_edge_history_pg<C: deadpool_postgres::GenericClient>(
    client: &C,
    namespace: &str,
    edge_id: &str,
) -> Result<Option<String>> {
    let row = client
        .query_opt(
            "SELECT weight, judge_p, status, evidence, valid_from, valid_until, layer, props, judged_at, superseded_at, created_at
             FROM edge WHERE id = $1 AND namespace = $2",
            &[&edge_id, &namespace],
        )
        .await
        .map_err(pg_err)?;
    let Some(r) = row else {
        return Ok(None);
    };
    let weight: f64 = r.get(0);
    let judge_p: Option<f64> = r.get(1);
    let status: String = r.get(2);
    let evidence: Option<String> = r.get(3);
    let valid_from: Option<String> = r.get(4);
    let valid_until: Option<String> = r.get(5);
    let layer: String = r.get(6);
    let props: Option<Value> = r.get(7);
    let judged_at: Option<String> = r.get(8);
    let superseded_at: Option<String> = r.get(9);
    let created_at: String = r.get(10);

    let meta = client
        .query_one(
            "SELECT COALESCE(MAX(version_num), 0) + 1, MAX(tx_until) FROM edge_history WHERE edge_id = $1",
            &[&edge_id],
        )
        .await
        .map_err(pg_err)?;
    let next_ver: i64 = meta.get(0);
    let last_until: Option<String> = meta.get(1);
    let tx_from = last_until.unwrap_or(created_at);
    let new_ts = next_monotonic_utc(&tx_from);
    let hist_id = Uuid::now_v7().to_string();
    client
        .execute(
            "INSERT INTO edge_history(
               id, edge_id, namespace, version_num, weight, judge_p, status, evidence,
               valid_from, valid_until, layer, props, judged_at, superseded_at, tx_from, tx_until
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)",
            &[
                &hist_id,
                &edge_id,
                &namespace,
                &next_ver,
                &weight,
                &judge_p,
                &status,
                &evidence,
                &valid_from,
                &valid_until,
                &layer,
                &props,
                &judged_at,
                &superseded_at,
                &tx_from,
                &new_ts,
            ],
        )
        .await
        .map_err(pg_err)?;
    Ok(Some(new_ts))
}

pub(crate) struct PgReconstructedEdge {
    pub id: String,
    pub src: String,
    pub dst: String,
    pub rel_id: String,
    pub weight: f64,
    pub judge_p: Option<f64>,
    pub status: String,
    pub evidence: Option<String>,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
    pub layer: String,
    pub props: Option<Value>,
    pub created_at: String,
    pub alias_induced_self_loop: bool,
    pub source_count: usize,
}

pub(crate) async fn pg_reconstruct_edges_at(
    client: &tokio_postgres::Client,
    namespace: &str,
    t_tx: &str,
) -> Result<Vec<PgReconstructedEdge>> {
    let rows = client
        .query(
            "SELECT e.id,
                    COALESCE(sa.canonical_id, e.src) AS src,
                    COALESCE(da.canonical_id, e.dst) AS dst,
                    COALESCE(ra.canonical_id, e.rel_id) AS rel_id,
                    COALESCE(eh.weight, e.weight) AS weight,
                    CASE WHEN eh.id IS NOT NULL THEN eh.judge_p
                         WHEN e.judged_at IS NOT NULL AND e.judged_at > $2 THEN NULL
                         ELSE e.judge_p END AS judge_p,
                    CASE WHEN eh.id IS NOT NULL THEN eh.status
                         WHEN e.judged_at IS NOT NULL AND e.judged_at > $2 THEN 'proposed'
                         WHEN e.status = 'superseded' AND e.superseded_at IS NOT NULL AND e.superseded_at > $2 THEN 'confirmed'
                         ELSE e.status END AS status,
                    CASE WHEN eh.id IS NOT NULL THEN eh.evidence ELSE e.evidence END AS evidence,
                    CASE WHEN eh.id IS NOT NULL THEN eh.valid_from ELSE e.valid_from END AS valid_from,
                    CASE WHEN eh.id IS NOT NULL THEN eh.valid_until ELSE e.valid_until END AS valid_until,
                    COALESCE(eh.layer, e.layer) AS layer,
                    CASE WHEN eh.id IS NOT NULL THEN eh.props ELSE e.props END AS props,
                    e.created_at,
                    e.src AS raw_src,
                    e.dst AS raw_dst,
                    (SELECT COUNT(*) FROM edge_evidence ee WHERE ee.edge_id = e.id AND ee.created_at <= $2) AS src_cnt
             FROM edge e
             LEFT JOIN node_alias sa ON sa.alias_id = e.src AND sa.created_at <= $2
             LEFT JOIN node_alias da ON da.alias_id = e.dst AND da.created_at <= $2
             LEFT JOIN relation_alias ra ON ra.alias_id = e.rel_id AND ra.created_at <= $2
             LEFT JOIN edge_history eh ON eh.edge_id = e.id AND eh.tx_from <= $2 AND eh.tx_until > $2
             WHERE e.namespace = $1 AND e.created_at <= $2",
            &[&namespace, &t_tx],
        )
        .await
        .map_err(pg_err)?;
    Ok(rows
        .into_iter()
        .map(|r| {
            let src: String = r.get(1);
            let dst: String = r.get(2);
            let raw_src: String = r.get(13);
            let raw_dst: String = r.get(14);
            PgReconstructedEdge {
                id: r.get(0),
                src,
                dst,
                rel_id: r.get(3),
                weight: r.get(4),
                judge_p: r.get(5),
                status: r.get(6),
                evidence: r.get(7),
                valid_from: r.get(8),
                valid_until: r.get(9),
                layer: r.get(10),
                props: r.get(11),
                created_at: r.get(12),
                alias_induced_self_loop: raw_src != raw_dst,
                source_count: r.get::<_, i64>(15).max(0) as usize,
            }
        })
        .filter(|e| !(e.src == e.dst && e.alias_induced_self_loop))
        .collect())
}

pub(crate) async fn update_edge_tx(
    tx: &deadpool_postgres::Transaction<'_>,
    namespace: &str,
    edge_id: &str,
    u: &EdgeUpdate,
) -> Result<bool> {
    let row = tx
        .query_opt(
            "SELECT status, weight, judge_p, evidence, valid_from, valid_until, layer, props, judged_at, superseded_at
             FROM edge WHERE id = $1 AND namespace = $2",
            &[&edge_id, &namespace],
        )
        .await
        .map_err(pg_err)?;
    let Some(r) = row else {
        return Ok(false);
    };
    let cur_status: String = r.get(0);
    let cur_weight: f64 = r.get(1);
    let cur_judge_p: Option<f64> = r.get(2);
    let cur_evidence: Option<String> = r.get(3);
    let cur_vf: Option<String> = r.get(4);
    let cur_vu: Option<String> = r.get(5);
    let cur_layer: String = r.get(6);
    super::nodes::check_layer_writable_pg(&**tx, namespace, &cur_layer).await?;
    let cur_props: Option<Value> = r.get(7);
    let cur_judged_at: Option<String> = r.get(8);
    let cur_superseded_at: Option<String> = r.get(9);

    let new_status = u
        .status
        .map(|s| s.as_str().to_string())
        .unwrap_or(cur_status);
    let new_weight = u.weight.unwrap_or(cur_weight);
    let new_judge_p = match u.judge_p {
        Some(v) => v,
        None => cur_judge_p,
    };
    let new_evidence = match &u.evidence {
        Some(v) => v.clone(),
        None => cur_evidence,
    };
    let new_vf = match &u.valid_from {
        Some(v) => normalize_optional_timestamp(v.as_deref())?,
        None => cur_vf,
    };
    let new_vu = match &u.valid_until {
        Some(v) => normalize_optional_timestamp(v.as_deref())?,
        None => cur_vu,
    };
    if let (Some(a), Some(b)) = (&new_vf, &new_vu) {
        if a >= b {
            return Err(Error::Other(format!(
                "edge valid_from ({a}) must be strictly earlier than valid_until ({b})"
            )));
        }
    }
    let new_layer = match &u.layer {
        Some(l) if !l.trim().is_empty() => {
            let nl = normalize_layer_name(l)?;
            super::nodes::check_layer_writable_pg(&**tx, namespace, &nl).await?;
            nl
        }
        Some(_) => {
            super::nodes::check_layer_writable_pg(&**tx, namespace, DEFAULT_LAYER).await?;
            DEFAULT_LAYER.to_string()
        }
        None => cur_layer,
    };
    let new_props = match &u.props {
        None => cur_props,
        Some(PropsPatch::Replace(opt)) => {
            if let Some(v) = opt {
                validate_props_object(v)?;
            }
            opt.clone()
        }
        Some(PropsPatch::Merge(patch)) => {
            validate_props_object(patch)?;
            let mut base = cur_props.unwrap_or_else(|| json!({}));
            rfc7396_merge_patch(&mut base, patch.clone());
            Some(base)
        }
    };

    let new_ts = archive_edge_history_pg(tx, namespace, edge_id)
        .await?
        .unwrap_or_else(now_utc_iso);
    let new_judged_at = match u.judge_p {
        Some(Some(_)) => Some(new_ts.clone()),
        Some(None) => None,
        None => cur_judged_at,
    };
    let new_superseded_at = match u.status {
        Some(EdgeStatus::Superseded) => Some(new_ts),
        Some(_) => None,
        None => cur_superseded_at,
    };

    tx.execute(
        "UPDATE edge
         SET status = $1, weight = $2, judge_p = $3, evidence = $4,
             valid_from = $5, valid_until = $6, layer = $7, props = $8,
             judged_at = $9, superseded_at = $10
         WHERE id = $11 AND namespace = $12",
        &[
            &new_status,
            &new_weight,
            &new_judge_p,
            &new_evidence,
            &new_vf,
            &new_vu,
            &new_layer,
            &new_props,
            &new_judged_at,
            &new_superseded_at,
            &edge_id,
            &namespace,
        ],
    )
    .await
    .map_err(pg_err)?;
    Ok(true)
}

impl PostgresStore {
    // ── Sources & Mentions ───────────────────────────────────────────────────

    pub(crate) async fn pg_add_source(
        &self,
        uri: &str,
        mime: Option<&str>,
        payload: &str,
    ) -> Result<String> {
        let client = self.client().await?;
        let digest = sha256_hex(payload);
        if let Some(row) = client
            .query_opt("SELECT id FROM source WHERE sha256 = $1", &[&digest])
            .await
            .map_err(pg_err)?
        {
            return Ok(row.get(0));
        }
        let id = Uuid::now_v7().to_string();
        let now = now_utc_iso();
        client
            .execute(
                "INSERT INTO source(id, uri, mime, sha256, payload, ingested_at)
                 VALUES ($1, $2, $3, $4, $5, $6)
                 ON CONFLICT(sha256) DO NOTHING",
                &[&id, &uri, &mime, &digest, &payload, &now],
            )
            .await
            .map_err(pg_err)?;
        let row = client
            .query_one("SELECT id FROM source WHERE sha256 = $1", &[&digest])
            .await
            .map_err(pg_err)?;
        Ok(row.get(0))
    }

    pub(crate) async fn pg_find_source_in_namespace(
        &self,
        namespace: &str,
        payload: &str,
    ) -> Result<Option<String>> {
        let client = self.client().await?;
        let digest = sha256_hex(payload);
        let row = client
            .query_opt(
                "SELECT s.id FROM source s
                 WHERE s.sha256 = $1
                   AND (
                     EXISTS (SELECT 1 FROM node n WHERE n.namespace = $2 AND n.source_id = s.id AND n.deleted_at IS NULL)
                     OR EXISTS (SELECT 1 FROM mention m JOIN node n ON n.id = m.node_id WHERE n.namespace = $2 AND m.source_id = s.id AND n.deleted_at IS NULL)
                     OR EXISTS (SELECT 1 FROM edge_evidence ee JOIN edge e ON e.id = ee.edge_id WHERE e.namespace = $2 AND ee.source_id = s.id)
                   )
                 LIMIT 1",
                &[&digest, &namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.map(|r| r.get(0)))
    }

    pub(crate) async fn pg_find_latest_source_by_uri(
        &self,
        namespace: &str,
        uri: &str,
    ) -> Result<Option<(String, String, String)>> {
        let client = self.client().await?;
        let row = client
            .query_opt(
                "SELECT s.id, COALESCE(s.sha256, ''), COALESCE(s.payload, '')
                 FROM source s
                 WHERE s.uri = $1
                   AND (
                     EXISTS (SELECT 1 FROM node n WHERE n.namespace = $2 AND n.source_id = s.id)
                     OR EXISTS (SELECT 1 FROM mention m JOIN node n ON n.id = m.node_id WHERE n.namespace = $2 AND m.source_id = s.id)
                     OR EXISTS (SELECT 1 FROM edge_evidence ee JOIN edge e ON e.id = ee.edge_id WHERE e.namespace = $2 AND ee.source_id = s.id)
                   )
                 ORDER BY s.ingested_at DESC, s.id DESC
                 LIMIT 1",
                &[&uri, &namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.map(|r| (r.get(0), r.get(1), r.get(2))))
    }

    pub(crate) async fn pg_migrate_unchanged_source_evidence(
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
        let lay = normalize_layer_name(layer)?;
        let client = self.client().await?;
        super::nodes::check_layer_writable_pg(&**client, namespace, &lay).await?;
        let n = client
            .execute(
                "INSERT INTO edge_evidence(edge_id, source_id, section, quote, note, judge_p, decision_id, created_at, judged_at)
                 SELECT ee.edge_id, $1, ee.section, ee.quote, ee.note, ee.judge_p, ee.decision_id, ee.created_at, ee.judged_at
                 FROM edge_evidence ee
                 JOIN edge e ON e.id = ee.edge_id
                 WHERE e.namespace = $2 AND e.layer = $3
                   AND ee.source_id = $4
                   AND ee.section = ANY($5)
                 ON CONFLICT(edge_id, source_id) DO NOTHING",
                &[
                    &new_source_id,
                    &namespace,
                    &lay,
                    &old_source_id,
                    &unchanged_sections,
                ],
            )
            .await
            .map_err(pg_err)?;
        Ok(n as usize)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn pg_invalidate_source_evidence(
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
        let lay = normalize_layer_name(layer)?;
        let eff = normalize_timestamp(effective_at)?;
        let client = self.client().await?;

        let affected: Vec<String> = if let Some(secs) = sections {
            if secs.is_empty() {
                return Ok((0, 0, 0));
            }
            client
                .query(
                    "SELECT DISTINCT ee.edge_id
                     FROM edge_evidence ee
                     JOIN edge e ON e.id = ee.edge_id
                     WHERE e.namespace = $1 AND e.layer = $2
                       AND ee.source_id = $3 AND ee.section = ANY($4)",
                    &[&namespace, &lay, &old_source_id, &secs],
                )
                .await
                .map_err(pg_err)?
                .into_iter()
                .map(|r| r.get(0))
                .collect()
        } else {
            client
                .query(
                    "SELECT DISTINCT ee.edge_id
                     FROM edge_evidence ee
                     JOIN edge e ON e.id = ee.edge_id
                     WHERE e.namespace = $1 AND e.layer = $2 AND ee.source_id = $3",
                    &[&namespace, &lay, &old_source_id],
                )
                .await
                .map_err(pg_err)?
                .into_iter()
                .map(|r| r.get(0))
                .collect()
        };

        if affected.is_empty() {
            return Ok((0, 0, 0));
        }

        let removed = if let Some(secs) = sections {
            client
                .execute(
                    "DELETE FROM edge_evidence
                     WHERE source_id = $1 AND edge_id = ANY($2) AND section = ANY($3)",
                    &[&old_source_id, &affected, &secs],
                )
                .await
                .map_err(pg_err)? as usize
        } else {
            client
                .execute(
                    "DELETE FROM edge_evidence WHERE source_id = $1 AND edge_id = ANY($2)",
                    &[&old_source_id, &affected],
                )
                .await
                .map_err(pg_err)? as usize
        };

        let mut superseded = 0usize;
        let mut recomputed = 0usize;

        for eid in affected {
            let rem_count: i64 = client
                .query_one(
                    "SELECT COUNT(*) FROM edge_evidence WHERE edge_id = $1",
                    &[&eid],
                )
                .await
                .map_err(pg_err)?
                .get(0);
            if rem_count == 0 {
                let row = client
                    .query_opt(
                        "SELECT status, evidence, valid_until FROM edge WHERE id = $1 AND namespace = $2",
                        &[&eid, &namespace],
                    )
                    .await
                    .map_err(pg_err)?;
                if let Some(r) = row {
                    let st: String = r.get(0);
                    let ev_raw: Option<String> = r.get(1);
                    let vu: Option<String> = r.get(2);
                    if st != "superseded" && !has_human_review_stamp(ev_raw.as_deref()) {
                        let new_ts = archive_edge_history_pg(&client, namespace, &eid)
                            .await?
                            .unwrap_or_else(now_utc_iso);
                        let mut obj = ev_raw
                            .as_deref()
                            .and_then(|s| serde_json::from_str::<Value>(s).ok())
                            .filter(|v| v.is_object())
                            .unwrap_or_else(|| json!({}));
                        obj["superseded"] = json!({
                            "at": new_ts,
                            "replaced_by_source_id": new_source_id,
                            "reason": "source document updated",
                        });
                        let new_vu = vu.unwrap_or_else(|| eff.clone());
                        client
                            .execute(
                                "UPDATE edge SET status = 'superseded', superseded_at = $1, valid_until = $2, evidence = $3
                                 WHERE id = $4 AND namespace = $5",
                                &[&new_ts, &new_vu, &obj.to_string(), &eid, &namespace],
                            )
                            .await
                            .map_err(pg_err)?;
                        superseded += 1;
                    }
                }
            } else if self
                .pg_recompute_edge_corroboration(namespace, &eid, alpha, margin)
                .await?
                .is_some()
            {
                recomputed += 1;
            }
        }

        Ok((removed, superseded, recomputed))
    }

    pub(crate) async fn pg_add_mention(
        &self,
        node_id: &str,
        source_id: &str,
        char_start: i64,
        char_end: i64,
    ) -> Result<String> {
        let client = self.client().await?;
        let id = Uuid::now_v7().to_string();
        client
            .execute(
                "INSERT INTO mention(id, node_id, source_id, char_start, char_end)
                 VALUES ($1, $2, $3, $4, $5)",
                &[&id, &node_id, &source_id, &char_start, &char_end],
            )
            .await
            .map_err(pg_err)?;
        Ok(id)
    }

    pub(crate) async fn pg_source_spans_for_nodes(
        &self,
        namespace: &str,
        node_ids: &[String],
        margin_chars: usize,
    ) -> Result<Vec<SourceSpan>> {
        if node_ids.is_empty() {
            return Ok(Vec::new());
        }
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT DISTINCT m.source_id, s.uri, COALESCE(s.payload, ''),
                        COALESCE(m.char_start, 0), COALESCE(m.char_end, 0)
                 FROM mention m
                 LEFT JOIN node_alias na ON na.alias_id = m.node_id
                 JOIN node n ON n.id = m.node_id
                 JOIN source s ON s.id = m.source_id
                 WHERE n.namespace = $1 AND (m.node_id = ANY($2) OR na.canonical_id = ANY($2))
                 ORDER BY m.source_id, COALESCE(m.char_start, 0)",
                &[&namespace, &node_ids],
            )
            .await
            .map_err(pg_err)?;

        let mut spans = Vec::new();
        for r in rows {
            let source_id: String = r.get(0);
            let uri: String = r.get(1);
            let payload: String = r.get(2);
            if payload.is_empty() {
                continue;
            }
            let cs = (r.get::<_, i64>(3).max(0) as usize).min(payload.len());
            let ce = (r.get::<_, i64>(4).max(0) as usize).min(payload.len());
            let start = clamp_char_boundary(&payload, cs.saturating_sub(margin_chars));
            let end = clamp_char_boundary_up(&payload, ce.saturating_add(margin_chars));
            if end > start {
                spans.push(SourceSpan {
                    source_id,
                    uri,
                    char_start: start,
                    char_end: end,
                    text: payload[start..end].to_string(),
                });
            }
        }
        Ok(spans)
    }

    pub(crate) async fn pg_mentions_for_nodes(
        &self,
        ids: &[String],
    ) -> Result<HashMap<String, Vec<NodeMention>>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT DISTINCT COALESCE(na.canonical_id, m.node_id) AS canon_id,
                        m.source_id, s.uri, m.char_start, m.char_end, s.ingested_at
                 FROM mention m
                 LEFT JOIN node_alias na ON na.alias_id = m.node_id
                 JOIN source s ON s.id = m.source_id
                 WHERE m.node_id = ANY($1) OR na.canonical_id = ANY($1)
                 ORDER BY s.ingested_at DESC, m.char_start ASC",
                &[&ids],
            )
            .await
            .map_err(pg_err)?;
        let mut out: HashMap<String, Vec<NodeMention>> = HashMap::new();
        for r in rows {
            let nid: String = r.get(0);
            out.entry(nid.clone()).or_default().push(NodeMention {
                node_id: nid,
                source_id: r.get(1),
                uri: r.get(2),
                char_start: r.get(3),
                char_end: r.get(4),
                ingested_at: r.get(5),
            });
        }
        Ok(out)
    }

    pub(crate) async fn pg_sources_by_ids(
        &self,
        source_ids: &[String],
    ) -> Result<HashMap<String, (String, String)>> {
        if source_ids.is_empty() {
            return Ok(HashMap::new());
        }
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT id, uri, COALESCE(payload, '') FROM source WHERE id = ANY($1)",
                &[&source_ids],
            )
            .await
            .map_err(pg_err)?;
        let mut out = HashMap::new();
        for r in rows {
            out.insert(r.get(0), (r.get(1), r.get(2)));
        }
        Ok(out)
    }

    // ── Edges & Corroboration ────────────────────────────────────────────────

    pub(crate) async fn pg_add_edge(&self, namespace: &str, edge: Edge) -> Result<String> {
        let layer = normalize_layer_name(&edge.layer)?;
        let vf = normalize_optional_timestamp(edge.valid_from.as_deref())?;
        let vu = normalize_optional_timestamp(edge.valid_until.as_deref())?;
        if let (Some(a), Some(b)) = (&vf, &vu) {
            if a >= b {
                return Err(Error::Other(format!(
                    "invalid edge validity window: valid_from ({a}) must be < valid_until ({b})"
                )));
            }
        }
        if let Some(p) = &edge.props {
            validate_props_object(p)?;
        }
        let id = edge.id.unwrap_or_else(|| Uuid::now_v7().to_string());
        let now = now_utc_iso();
        let status = edge.status.as_str();
        let client = self.client().await?;
        super::nodes::check_layer_writable_pg(&**client, namespace, &layer).await?;
        client
            .execute(
                "INSERT INTO edge(id, namespace, src, dst, rel_id, weight, status, evidence, valid_from, valid_until, layer, props, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)",
                &[
                    &id,
                    &namespace,
                    &edge.src,
                    &edge.dst,
                    &edge.rel_id,
                    &edge.weight,
                    &status,
                    &edge.evidence,
                    &vf,
                    &vu,
                    &layer,
                    &edge.props,
                    &now,
                ],
            )
            .await
            .map_err(pg_err)?;
        Ok(id)
    }

    pub(crate) async fn pg_get_edge(&self, namespace: &str, id: &str) -> Result<Option<EdgeRow>> {
        let client = self.client().await?;
        let row = client
            .query_opt(
                "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer, props
                 FROM edge WHERE id = $1 AND namespace = $2",
                &[&id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.as_ref().map(edge_from_row))
    }

    pub(crate) async fn pg_update_edge(
        &self,
        namespace: &str,
        id: &str,
        u: &EdgeUpdate,
    ) -> Result<bool> {
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let ok = update_edge_tx(&tx, namespace, id, u).await?;
        tx.commit().await.map_err(pg_err)?;
        Ok(ok)
    }

    pub(crate) async fn pg_edge_history(
        &self,
        namespace: &str,
        edge_id: &str,
    ) -> Result<Vec<EdgeHistoryRow>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT id, edge_id, namespace, version_num, weight, judge_p, status, evidence,
                        valid_from, valid_until, layer, props, judged_at, superseded_at, tx_from, tx_until
                 FROM edge_history
                 WHERE edge_id = $1 AND namespace = $2
                 ORDER BY version_num ASC",
                &[&edge_id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        let mut out: Vec<EdgeHistoryRow> = rows
            .into_iter()
            .map(|r| EdgeHistoryRow {
                id: r.get(0),
                edge_id: r.get(1),
                namespace: r.get(2),
                version_num: r.get(3),
                weight: r.get(4),
                judge_p: r.get(5),
                status: r.get(6),
                evidence: r.get(7),
                valid_from: r.get(8),
                valid_until: r.get(9),
                layer: r.get(10),
                props: r.get(11),
                judged_at: r.get(12),
                superseded_at: r.get(13),
                tx_from: r.get(14),
                tx_until: Some(r.get::<_, String>(15)),
            })
            .collect();
        let head = client
            .query_opt(
                "SELECT weight, judge_p, status, evidence, valid_from, valid_until, layer, props, judged_at, superseded_at, created_at
                 FROM edge WHERE id = $1 AND namespace = $2",
                &[&edge_id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        if let Some(r) = head {
            let next_ver = out.last().map(|v| v.version_num + 1).unwrap_or(1);
            let created_at: String = r.get(10);
            let tx_from = out
                .last()
                .and_then(|v| v.tx_until.clone())
                .unwrap_or(created_at);
            out.push(EdgeHistoryRow {
                id: format!("head:{edge_id}"),
                edge_id: edge_id.to_string(),
                namespace: namespace.to_string(),
                version_num: next_ver,
                weight: r.get(0),
                judge_p: r.get(1),
                status: r.get(2),
                evidence: r.get(3),
                valid_from: r.get(4),
                valid_until: r.get(5),
                layer: r.get(6),
                props: r.get(7),
                judged_at: r.get(8),
                superseded_at: r.get(9),
                tx_from,
                tx_until: None,
            });
        }
        Ok(out)
    }

    pub(crate) async fn pg_query_edges(
        &self,
        namespace: &str,
        filter: &EdgeFilter,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        if let Some(raw_ka) = filter.known_at.as_deref() {
            let t_tx = normalize_timestamp(raw_ka)?;
            return self.pg_query_edges_bitemporal(namespace, filter, &t_tx).await;
        }
        let statuses: Vec<String> = match &filter.statuses {
            Some(st) => st.iter().map(|s| s.as_str().to_string()).collect(),
            None => {
                if filter.as_of.is_some() {
                    vec!["confirmed".into(), "superseded".into()]
                } else {
                    vec!["confirmed".into()]
                }
            }
        };
        if statuses.is_empty() {
            return Ok(Vec::new());
        }
        let mut clauses: Vec<String> = vec![
            "e.namespace = $1".to_string(),
            "ns.deleted_at IS NULL".to_string(),
            "nd.deleted_at IS NULL".to_string(),
            "r.deleted_at IS NULL".to_string(),
            "e.status = ANY($2)".to_string(),
        ];
        let mut params: Vec<PgParam> = vec![
            PgParam::Text(namespace.to_string()),
            PgParam::TextVec(statuses),
        ];
        let push = |params: &mut Vec<PgParam>, p: PgParam| -> String {
            params.push(p);
            format!("${}", params.len())
        };

        if let Some(src) = &filter.src {
            let ph = push(&mut params, PgParam::Text(src.clone()));
            clauses.push(format!("e.src = {ph}"));
        }
        if let Some(dst) = &filter.dst {
            let ph = push(&mut params, PgParam::Text(dst.clone()));
            clauses.push(format!("e.dst = {ph}"));
        }
        if let Some(rel_id) = &filter.rel_id {
            let ph = push(&mut params, PgParam::Text(rel_id.clone()));
            clauses.push(format!("e.rel_id = {ph}"));
        }
        if let Some(rel_label) = &filter.rel_label {
            let ph = push(&mut params, PgParam::Text(normalize_label(rel_label)));
            clauses.push(format!("LOWER(BTRIM(r.label)) = {ph}"));
        }
        if let Some(layers) = &filter.layers {
            let norm: Vec<String> = layers
                .iter()
                .map(|l| normalize_layer_name(l))
                .collect::<Result<Vec<_>>>()?;
            if norm.is_empty() {
                return Ok(Vec::new());
            }
            let ph = push(&mut params, PgParam::TextVec(norm));
            clauses.push(format!("e.layer = ANY({ph})"));
        }
        if let Some(raw_ts) = &filter.as_of {
            let ts = normalize_timestamp(raw_ts)?;
            let ph = push(&mut params, PgParam::Text(ts));
            clauses.push(format!(
                "(e.valid_from IS NULL OR e.valid_from <= {ph}) AND (e.valid_until IS NULL OR e.valid_until > {ph})"
            ));
        }
        append_pg_prop_filters("e.props", &filter.props, &mut clauses, &mut params)?;
        let limit_ph = push(&mut params, PgParam::Int(filter.limit as i64));
        let offset_ph = push(&mut params, PgParam::Int(filter.offset as i64));

        let sql = format!(
            "{RESOLVED_EDGE_SELECT}
             WHERE {}
             ORDER BY CASE e.status WHEN 'confirmed' THEN 0 WHEN 'tentative' THEN 1 WHEN 'proposed' THEN 2 ELSE 3 END,
                      COALESCE(e.judge_p, -1.0) DESC, e.created_at DESC, e.id ASC
             LIMIT {limit_ph} OFFSET {offset_ph}",
            clauses.join(" AND ")
        );
        let client = self.client().await?;
        let refs: Vec<&(dyn tokio_postgres::types::ToSql + Sync)> =
            params.iter().map(PgParam::as_tosql).collect();
        let rows = client.query(&sql, &refs).await.map_err(pg_err)?;
        Ok(rows.iter().map(resolved_edge_from_row).collect())
    }

    async fn pg_query_edges_bitemporal(
        &self,
        namespace: &str,
        filter: &EdgeFilter,
        t_tx: &str,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        let as_of_norm = normalize_optional_timestamp(filter.as_of.as_deref())?;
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

        let client = self.client().await?;
        let mut node_cache: HashMap<String, Option<Node>> = HashMap::new();
        let raw_edges = pg_reconstruct_edges_at(&client, namespace, t_tx).await?;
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
                if !is_valid_at(e.valid_from.as_deref(), e.valid_until.as_deref(), tv) {
                    continue;
                }
            }
            if !matches_prop_filters(e.props.as_ref(), &filter.props)? {
                continue;
            }
            for nid in [&e.src, &e.dst, &e.rel_id] {
                if !node_cache.contains_key(nid) {
                    let n = Self::pg_get_node_at_norm(
                        &client,
                        namespace,
                        nid,
                        as_of_norm.as_deref(),
                        Some(t_tx),
                        false,
                    )
                    .await?;
                    node_cache.insert(nid.clone(), n);
                }
            }
            let Some(Some(sn)) = node_cache.get(&e.src) else { continue };
            let Some(Some(dn)) = node_cache.get(&e.dst) else { continue };
            let Some(Some(rn)) = node_cache.get(&e.rel_id) else { continue };
            if let Some(rl) = &norm_rel_label {
                if normalize_label(&rn.label) != *rl {
                    continue;
                }
            }
            rows.push(ResolvedEdgeRow {
                id: e.id,
                src: e.src,
                dst: e.dst,
                src_label: sn.label.clone(),
                src_kind: sn.kind.clone(),
                src_body: sn.body.clone(),
                dst_label: dn.label.clone(),
                dst_kind: dn.kind.clone(),
                dst_body: dn.body.clone(),
                rel_id: e.rel_id,
                rel_label: rn.label.clone(),
                rel_body: rn.body.clone(),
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
                .then_with(|| b.judge_p.unwrap_or(-1.0).total_cmp(&a.judge_p.unwrap_or(-1.0)))
                .then_with(|| b.created_at.cmp(&a.created_at))
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(rows
            .into_iter()
            .skip(filter.offset)
            .take(filter.limit)
            .collect())
    }

    pub(crate) async fn pg_has_active_edge(
        &self,
        namespace: &str,
        src: &str,
        rel_label: &str,
        dst: &str,
    ) -> Result<bool> {
        let client = self.client().await?;
        let norm = normalize_label(rel_label);
        let rows = client
            .query(
                "SELECT r.label FROM edge_resolved e
                 JOIN node r ON r.id = e.rel_id
                 WHERE e.namespace = $1
                   AND e.src = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = $2), $2)
                   AND e.dst = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = $3), $3)
                   AND e.status IN ('confirmed', 'tentative', 'proposed')",
                &[&namespace, &src, &dst],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .any(|r| normalize_label(&r.get::<_, String>(0)) == norm))
    }

    pub(crate) async fn pg_find_edge_by_endpoints_and_rel(
        &self,
        namespace: &str,
        src: &str,
        rel_label: &str,
        dst: &str,
    ) -> Result<Option<ExistingEdgeMatch>> {
        let client = self.client().await?;
        let norm = normalize_label(rel_label);
        let rows = client
            .query(
                "SELECT e.id, e.rel_id, r.label, e.status, e.judge_p, e.evidence
                 FROM edge_resolved e
                 JOIN node r ON r.id = e.rel_id
                 WHERE e.namespace = $1
                   AND e.src = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = $2), $2)
                   AND e.dst = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = $3), $3)
                   AND e.status IN ('confirmed', 'tentative', 'proposed', 'rejected')
                 ORDER BY CASE e.status WHEN 'confirmed' THEN 0 WHEN 'tentative' THEN 1 WHEN 'proposed' THEN 2 ELSE 3 END, e.created_at DESC",
                &[&namespace, &src, &dst],
            )
            .await
            .map_err(pg_err)?;
        for r in rows {
            let lbl: String = r.get(2);
            if normalize_label(&lbl) == norm {
                let ev: Option<String> = r.get(5);
                return Ok(Some(ExistingEdgeMatch {
                    id: r.get(0),
                    rel_id: r.get(1),
                    status: r.get(3),
                    judge_p: r.get(4),
                    has_human_review: has_human_review_stamp(ev.as_deref()),
                }));
            }
        }
        Ok(None)
    }

    pub(crate) async fn pg_upsert_edge_evidence(
        &self,
        namespace: &str,
        ev: EdgeEvidenceInput,
    ) -> Result<bool> {
        let client = self.client().await?;
        let ok: bool = client
            .query_one(
                "SELECT EXISTS(SELECT 1 FROM edge WHERE id = $1 AND namespace = $2)",
                &[&ev.edge_id, &namespace],
            )
            .await
            .map_err(pg_err)?
            .get(0);
        if !ok {
            return Err(Error::Other(format!(
                "edge {} not found in namespace {namespace}",
                ev.edge_id
            )));
        }

        let existing = client
            .query_opt(
                "SELECT quote, judge_p FROM edge_evidence WHERE edge_id = $1 AND source_id = $2",
                &[&ev.edge_id, &ev.source_id],
            )
            .await
            .map_err(pg_err)?;

        let now = now_utc_iso();
        match existing {
            None => {
                client
                    .execute(
                        "INSERT INTO edge_evidence(edge_id, source_id, section, quote, note, created_at)
                         VALUES ($1, $2, $3, $4, $5, $6)",
                        &[
                            &ev.edge_id,
                            &ev.source_id,
                            &ev.section,
                            &ev.quote,
                            &ev.note,
                            &now,
                        ],
                    )
                    .await
                    .map_err(pg_err)?;
                Ok(true)
            }
            Some(r) => {
                let old_quote: Option<String> = r.get(0);
                let old_p: Option<f64> = r.get(1);
                let quote_changed = ev.quote.is_some() && ev.quote != old_quote;
                if quote_changed {
                    client
                        .execute(
                            "UPDATE edge_evidence
                             SET section = COALESCE($1, section), quote = $2, note = COALESCE($3, note),
                                 judge_p = NULL, decision_id = NULL, judged_at = NULL
                             WHERE edge_id = $4 AND source_id = $5",
                            &[
                                &ev.section,
                                &ev.quote,
                                &ev.note,
                                &ev.edge_id,
                                &ev.source_id,
                            ],
                        )
                        .await
                        .map_err(pg_err)?;
                    Ok(true)
                } else {
                    client
                        .execute(
                            "UPDATE edge_evidence
                             SET section = COALESCE($1, section), note = COALESCE($2, note)
                             WHERE edge_id = $3 AND source_id = $4",
                            &[&ev.section, &ev.note, &ev.edge_id, &ev.source_id],
                        )
                        .await
                        .map_err(pg_err)?;
                    Ok(old_p.is_none())
                }
            }
        }
    }

    pub(crate) async fn pg_edge_evidence_for_edges(
        &self,
        namespace: &str,
        edge_ids: &[String],
    ) -> Result<HashMap<String, Vec<EdgeEvidenceRow>>> {
        if edge_ids.is_empty() {
            return Ok(HashMap::new());
        }
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT ee.edge_id, ee.source_id, s.uri, ee.section, ee.quote, ee.note,
                        ee.judge_p, ee.decision_id, ee.created_at, ee.judged_at
                 FROM edge_evidence ee
                 JOIN edge e ON e.id = ee.edge_id
                 LEFT JOIN source s ON s.id = ee.source_id
                 WHERE e.namespace = $1 AND ee.edge_id = ANY($2)
                 ORDER BY ee.created_at ASC",
                &[&namespace, &edge_ids],
            )
            .await
            .map_err(pg_err)?;
        let mut out: HashMap<String, Vec<EdgeEvidenceRow>> = HashMap::new();
        for r in rows {
            let eid: String = r.get(0);
            out.entry(eid.clone()).or_default().push(EdgeEvidenceRow {
                edge_id: eid,
                source_id: r.get(1),
                source_uri: r.get(2),
                section: r.get(3),
                quote: r.get(4),
                note: r.get(5),
                judge_p: r.get(6),
                decision_id: r.get(7),
                created_at: r.get(8),
                judged_at: r.get(9),
            });
        }
        Ok(out)
    }

    pub(crate) async fn pg_edge_source_counts(
        &self,
        namespace: &str,
        edge_ids: &[String],
    ) -> Result<HashMap<String, usize>> {
        if edge_ids.is_empty() {
            return Ok(HashMap::new());
        }
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT ee.edge_id, COUNT(*)
                 FROM edge_evidence ee
                 JOIN edge e ON e.id = ee.edge_id
                 WHERE e.namespace = $1 AND ee.edge_id = ANY($2)
                 GROUP BY ee.edge_id",
                &[&namespace, &edge_ids],
            )
            .await
            .map_err(pg_err)?;
        let mut out = HashMap::new();
        for r in rows {
            out.insert(r.get(0), r.get::<_, i64>(1).max(0) as usize);
        }
        Ok(out)
    }

    pub(crate) async fn pg_record_edge_evidence_judgement(
        &self,
        namespace: &str,
        edge_id: &str,
        source_id: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let client = self.client().await?;
        let now = now_utc_iso();
        let p = judge_p as f64;
        client
            .execute(
                "UPDATE edge_evidence ee
                 SET judge_p = $1, decision_id = $2, judged_at = $3
                 FROM edge e
                 WHERE ee.edge_id = e.id AND e.namespace = $4
                   AND ee.edge_id = $5 AND ee.source_id = $6",
                &[&p, &decision_id, &now, &namespace, &edge_id, &source_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_recompute_edge_corroboration(
        &self,
        namespace: &str,
        edge_id: &str,
        alpha: f32,
        margin: f32,
    ) -> Result<Option<(f32, EdgeStatus)>> {
        let client = self.client().await?;
        let edge_row = client
            .query_opt(
                "SELECT status, evidence, judge_p FROM edge WHERE id = $1 AND namespace = $2",
                &[&edge_id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        let Some(er) = edge_row else {
            return Ok(None);
        };
        let cur_status: String = er.get(0);
        let ev_raw: Option<String> = er.get(1);
        let cur_judge_p: Option<f64> = er.get(2);
        let scores: Vec<f32> = client
            .query(
                "SELECT judge_p FROM edge_evidence
                 WHERE edge_id = $1 AND judge_p IS NOT NULL",
                &[&edge_id],
            )
            .await
            .map_err(pg_err)?
            .into_iter()
            .map(|r| r.get::<_, f64>(0) as f32)
            .collect();
        let protected = cur_status == "superseded" || has_human_review_stamp(ev_raw.as_deref());
        let Some(eff_p) = combine_corroboration_p(&scores, alpha) else {
            if cur_judge_p.is_some() && !protected {
                archive_edge_history_pg(&client, namespace, edge_id).await?;
                client
                    .execute(
                        "UPDATE edge SET judge_p = NULL, judged_at = NULL, status = 'proposed' WHERE id = $1 AND namespace = $2",
                        &[&edge_id, &namespace],
                    )
                    .await
                    .map_err(pg_err)?;
            }
            return Ok(None);
        };
        let new_ts = archive_edge_history_pg(&client, namespace, edge_id)
            .await?
            .unwrap_or_else(now_utc_iso);
        let new_status = if protected {
            match cur_status.as_str() {
                "confirmed" => EdgeStatus::Confirmed,
                "tentative" => EdgeStatus::Tentative,
                "rejected" => EdgeStatus::Rejected,
                "superseded" => EdgeStatus::Superseded,
                _ => EdgeStatus::Proposed,
            }
        } else {
            classify_edge_status(eff_p, margin)
        };
        let p_f64 = eff_p as f64;
        if protected {
            client
                .execute(
                    "UPDATE edge SET judge_p = $1, judged_at = $2 WHERE id = $3 AND namespace = $4",
                    &[&p_f64, &new_ts, &edge_id, &namespace],
                )
                .await
                .map_err(pg_err)?;
        } else {
            let st = new_status.as_str();
            client
                .execute(
                    "UPDATE edge SET judge_p = $1, status = $2, judged_at = $3 WHERE id = $4 AND namespace = $5",
                    &[&p_f64, &st, &new_ts, &edge_id, &namespace],
                )
                .await
                .map_err(pg_err)?;
        }
        Ok(Some((eff_p, new_status)))
    }

    pub(crate) async fn pg_proposed_edges(&self, namespace: &str) -> Result<Vec<EdgeRow>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT e.id, e.src, e.dst, e.rel_id, e.weight, e.judge_p, e.status, e.evidence, e.valid_from, e.valid_until, e.layer, e.props
                 FROM edge e
                 JOIN node ns ON ns.id = e.src AND ns.deleted_at IS NULL
                 JOIN node nd ON nd.id = e.dst AND nd.deleted_at IS NULL
                 WHERE e.namespace = $1 AND e.status = 'proposed'
                 ORDER BY e.created_at ASC",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.iter().map(edge_from_row).collect())
    }

    pub(crate) async fn pg_edges_between(
        &self,
        namespace: &str,
        src: &str,
        dst: &str,
    ) -> Result<Vec<EdgeRow>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer, props
                 FROM edge_resolved
                 WHERE namespace = $1
                   AND status <> 'rejected'
                   AND (
                     (src = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = $2), $2)
                      AND dst = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = $3), $3))
                     OR
                     (src = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = $3), $3)
                      AND dst = COALESCE((SELECT canonical_id FROM node_alias WHERE alias_id = $2), $2))
                   )
                 ORDER BY created_at DESC",
                &[&namespace, &src, &dst],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.iter().map(edge_from_row).collect())
    }

    pub(crate) async fn pg_resolved_edges(
        &self,
        namespace: &str,
        statuses: &[EdgeStatus],
        as_of: Option<&str>,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        if statuses.is_empty() {
            return Ok(Vec::new());
        }
        let status_strs: Vec<String> = statuses.iter().map(|s| s.as_str().to_string()).collect();
        let at_opt = normalize_optional_timestamp(as_of)?;
        let client = self.client().await?;
        let rows = if let Some(at) = at_opt {
            client
                .query(
                    &format!(
                        "{RESOLVED_EDGE_SELECT}
                         WHERE e.namespace = $1 AND e.status = ANY($2)
                           AND ns.deleted_at IS NULL AND nd.deleted_at IS NULL
                           AND (e.valid_from IS NULL OR e.valid_from <= $3)
                           AND (e.valid_until IS NULL OR e.valid_until > $3)
                         ORDER BY e.created_at DESC"
                    ),
                    &[&namespace, &status_strs, &at],
                )
                .await
                .map_err(pg_err)?
        } else {
            client
                .query(
                    &format!(
                        "{RESOLVED_EDGE_SELECT}
                         WHERE e.namespace = $1 AND e.status = ANY($2)
                           AND ns.deleted_at IS NULL AND nd.deleted_at IS NULL
                         ORDER BY e.created_at DESC"
                    ),
                    &[&namespace, &status_strs],
                )
                .await
                .map_err(pg_err)?
        };
        Ok(rows.iter().map(resolved_edge_from_row).collect())
    }

    pub(crate) async fn pg_resolved_edges_for_node(
        &self,
        namespace: &str,
        node_id: &str,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        let client = self.client().await?;
        let rows = client
            .query(
                &format!(
                    "{RESOLVED_EDGE_SELECT}
                     WHERE e.namespace = $1 AND (e.src = $2 OR e.dst = $2)
                       AND ns.deleted_at IS NULL AND nd.deleted_at IS NULL
                     ORDER BY e.created_at DESC"
                ),
                &[&namespace, &node_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.iter().map(resolved_edge_from_row).collect())
    }

    pub(crate) async fn pg_resolved_edges_by_ids(
        &self,
        edge_ids: &[String],
    ) -> Result<Vec<ResolvedEdgeRow>> {
        if edge_ids.is_empty() {
            return Ok(Vec::new());
        }
        let client = self.client().await?;
        let rows = client
            .query(
                &format!("{RESOLVED_EDGE_SELECT} WHERE e.id = ANY($1)"),
                &[&edge_ids],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.iter().map(resolved_edge_from_row).collect())
    }

    pub(crate) async fn pg_edge_endpoints_for_relations(
        &self,
        rel_ids: &[String],
    ) -> Result<Vec<(String, String)>> {
        if rel_ids.is_empty() {
            return Ok(Vec::new());
        }
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT DISTINCT ns.label, nd.label
                 FROM edge_resolved e
                 JOIN node ns ON ns.id = e.src AND ns.deleted_at IS NULL
                 JOIN node nd ON nd.id = e.dst AND nd.deleted_at IS NULL
                 WHERE e.rel_id = ANY($1) AND e.status IN ('confirmed', 'tentative', 'proposed')
                 LIMIT 25",
                &[&rel_ids],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.into_iter().map(|r| (r.get(0), r.get(1))).collect())
    }

    pub(crate) async fn pg_set_edge_judgement(
        &self,
        namespace: &str,
        id: &str,
        judge_p: f32,
        status: &str,
    ) -> Result<()> {
        let client = self.client().await?;
        let Some(new_ts) = archive_edge_history_pg(&client, namespace, id).await? else {
            return Ok(());
        };
        let p = judge_p as f64;
        client
            .execute(
                "UPDATE edge SET judge_p = $1, status = $2, judged_at = $3 WHERE id = $4 AND namespace = $5",
                &[&p, &status, &new_ts, &id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_set_edge_status(
        &self,
        namespace: &str,
        id: &str,
        status: &str,
    ) -> Result<bool> {
        let client = self.client().await?;
        let Some(new_ts) = archive_edge_history_pg(&client, namespace, id).await? else {
            return Ok(false);
        };
        let sup_at: Option<&str> = if status == "superseded" {
            Some(new_ts.as_str())
        } else {
            None
        };
        let n = client
            .execute(
                "UPDATE edge SET status = $1, superseded_at = $2 WHERE id = $3 AND namespace = $4",
                &[&status, &sup_at, &id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(n > 0)
    }

    pub(crate) async fn pg_review_edge(
        &self,
        namespace: &str,
        id: &str,
        status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<bool> {
        let client = self.client().await?;
        let row = client
            .query_opt(
                "SELECT evidence FROM edge WHERE id = $1 AND namespace = $2",
                &[&id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        let Some(r) = row else {
            return Ok(false);
        };
        let new_ts = archive_edge_history_pg(&client, namespace, id)
            .await?
            .unwrap_or_else(now_utc_iso);
        let sup_at: Option<&str> = if status == EdgeStatus::Superseded {
            Some(new_ts.as_str())
        } else {
            None
        };
        let ev_raw: Option<String> = r.get(0);
        let mut obj = ev_raw
            .as_deref()
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .filter(|v| v.is_object())
            .unwrap_or_else(|| json!({}));
        obj["human_review"] = json!({
            "status": status.as_str(),
            "reason": reason,
            "at": new_ts,
        });
        let st = status.as_str();
        let n = client
            .execute(
                "UPDATE edge SET status = $1, superseded_at = $2, evidence = $3 WHERE id = $4 AND namespace = $5",
                &[&st, &sup_at, &obj.to_string(), &id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(n > 0)
    }

    pub(crate) async fn pg_supersede_edge(
        &self,
        namespace: &str,
        old_edge_id: &str,
        new_edge_id: &str,
        reason: Option<&str>,
    ) -> Result<()> {
        let client = self.client().await?;
        let old_row = client
            .query_opt(
                "SELECT evidence, valid_until FROM edge WHERE id = $1 AND namespace = $2",
                &[&old_edge_id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        let Some(or) = old_row else {
            return Err(Error::Other(format!(
                "supersede: edge {old_edge_id} not found in namespace {namespace}"
            )));
        };
        let new_vf: Option<String> = client
            .query_opt(
                "SELECT valid_from FROM edge WHERE id = $1 AND namespace = $2",
                &[&new_edge_id, &namespace],
            )
            .await
            .map_err(pg_err)?
            .ok_or_else(|| {
                Error::Other(format!(
                    "supersede: replacement edge {new_edge_id} not found in namespace {namespace}"
                ))
            })?
            .get(0);

        let ts_old = archive_edge_history_pg(&client, namespace, old_edge_id)
            .await?
            .unwrap_or_else(now_utc_iso);
        let ev_raw: Option<String> = or.get(0);
        let old_vu: Option<String> = or.get(1);
        let closed_at = old_vu.or(new_vf).unwrap_or_else(|| ts_old.clone());
        let mut obj = ev_raw
            .as_deref()
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .filter(|v| v.is_object())
            .unwrap_or_else(|| json!({}));
        obj["superseded"] = json!({
            "by": new_edge_id,
            "reason": reason,
            "at": ts_old,
        });
        client
            .execute(
                "UPDATE edge SET status = 'superseded', superseded_at = $1, valid_until = $2, evidence = $3
                 WHERE id = $4 AND namespace = $5",
                &[&ts_old, &closed_at, &obj.to_string(), &old_edge_id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    // ── Contradictions ───────────────────────────────────────────────────────

    pub(crate) async fn pg_add_contradiction(
        &self,
        edge_a: &str,
        edge_b: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<String> {
        let (a, b) = if edge_a < edge_b {
            (edge_a, edge_b)
        } else {
            (edge_b, edge_a)
        };
        let client = self.client().await?;
        let id = Uuid::now_v7().to_string();
        let now = now_utc_iso();
        let p = judge_p as f64;
        client
            .execute(
                "INSERT INTO contradiction(id, edge_a, edge_b, judge_p, decision_id, resolved, created_at)
                 VALUES ($1, $2, $3, $4, $5, 0, $6)
                 ON CONFLICT(edge_a, edge_b) DO UPDATE SET
                   judge_p = excluded.judge_p,
                   decision_id = COALESCE(excluded.decision_id, contradiction.decision_id)",
                &[&id, &a, &b, &p, &decision_id, &now],
            )
            .await
            .map_err(pg_err)?;
        let row = client
            .query_one(
                "SELECT id FROM contradiction WHERE edge_a = $1 AND edge_b = $2",
                &[&a, &b],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.get(0))
    }

    pub(crate) async fn pg_resolve_contradiction(
        &self,
        namespace: &str,
        contradiction_id: &str,
        winner_edge_id: Option<&str>,
        loser_status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<(String, String)> {
        let client = self.client().await?;
        let row = client
            .query_opt(
                "SELECT c.edge_a, c.edge_b
                 FROM contradiction c
                 JOIN edge ea ON ea.id = c.edge_a
                 WHERE c.id = $1 AND ea.namespace = $2",
                &[&contradiction_id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        let Some(r) = row else {
            return Err(Error::Other(format!(
                "contradiction {contradiction_id} not found in namespace {namespace}"
            )));
        };
        let ea: String = r.get(0);
        let eb: String = r.get(1);

        if let Some(winner) = winner_edge_id {
            let loser = if winner == ea {
                eb.clone()
            } else if winner == eb {
                ea.clone()
            } else {
                return Err(Error::Other(format!(
                    "winner_edge_id {winner} does not belong to contradiction {contradiction_id}"
                )));
            };
            self.pg_review_edge(namespace, winner, EdgeStatus::Confirmed, reason)
                .await?;
            if loser_status == EdgeStatus::Superseded {
                self.pg_supersede_edge(namespace, &loser, winner, reason)
                    .await?;
            } else {
                self.pg_review_edge(namespace, &loser, loser_status, reason)
                    .await?;
            }
        }
        client
            .execute(
                "UPDATE contradiction SET resolved = 1 WHERE id = $1",
                &[&contradiction_id],
            )
            .await
            .map_err(pg_err)?;
        Ok((ea, eb))
    }

    async fn build_contradiction_details(
        &self,
        rows: Vec<tokio_postgres::Row>,
    ) -> Result<Vec<ContradictionDetail>> {
        let mut edge_ids: Vec<String> = Vec::new();
        for r in &rows {
            edge_ids.push(r.get(1));
            edge_ids.push(r.get(2));
        }
        let resolved = self.pg_resolved_edges_by_ids(&edge_ids).await?;
        let by_id: HashMap<String, ResolvedEdgeRow> =
            resolved.into_iter().map(|e| (e.id.clone(), e)).collect();

        let to_summary = |id: &str| -> ContradictionEdgeSummary {
            if let Some(e) = by_id.get(id) {
                ContradictionEdgeSummary {
                    id: e.id.clone(),
                    src_label: e.src_label.clone(),
                    rel_label: e.rel_label.clone(),
                    rel_body: e.rel_body.clone(),
                    dst_label: e.dst_label.clone(),
                    status: e.status.clone(),
                    judge_p: e.judge_p,
                    created_at: e.created_at.clone(),
                    evidence: e.evidence.clone(),
                }
            } else {
                ContradictionEdgeSummary {
                    id: id.to_string(),
                    src_label: String::new(),
                    rel_label: String::new(),
                    rel_body: String::new(),
                    dst_label: String::new(),
                    status: "unknown".into(),
                    judge_p: None,
                    created_at: String::new(),
                    evidence: None,
                }
            }
        };

        Ok(rows
            .into_iter()
            .map(|r| {
                let ea: String = r.get(1);
                let eb: String = r.get(2);
                ContradictionDetail {
                    id: r.get(0),
                    judge_p: r.get(3),
                    decision_id: r.get(4),
                    resolved: r.get::<_, i32>(5) != 0,
                    created_at: r.get(6),
                    edge_a: to_summary(&ea),
                    edge_b: to_summary(&eb),
                }
            })
            .collect())
    }

    pub(crate) async fn pg_open_contradictions(
        &self,
        namespace: &str,
    ) -> Result<Vec<ContradictionDetail>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT c.id, c.edge_a, c.edge_b, c.judge_p, c.decision_id, c.resolved, c.created_at
                 FROM contradiction c
                 JOIN edge ea ON ea.id = c.edge_a
                 WHERE ea.namespace = $1 AND c.resolved = 0
                 ORDER BY c.created_at DESC",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        self.build_contradiction_details(rows).await
    }

    pub(crate) async fn pg_contradictions_for_edges(
        &self,
        edge_ids: &[String],
    ) -> Result<Vec<ContradictionDetail>> {
        if edge_ids.is_empty() {
            return Ok(Vec::new());
        }
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT id, edge_a, edge_b, judge_p, decision_id, resolved, created_at
                 FROM contradiction
                 WHERE resolved = 0 AND (edge_a = ANY($1) OR edge_b = ANY($1))
                 ORDER BY created_at DESC",
                &[&edge_ids],
            )
            .await
            .map_err(pg_err)?;
        self.build_contradiction_details(rows).await
    }

    // ── Relation Tags, Aliases, Inverses & Variants ──────────────────────────

    pub(crate) async fn pg_namespace_schema_summary(
        &self,
        namespace: &str,
    ) -> Result<(Vec<String>, Vec<String>)> {
        let client = self.client().await?;
        let kinds: Vec<String> = client
            .query(
                "SELECT DISTINCT kind FROM node
                 WHERE namespace = $1
                   AND kind NOT IN ('relation', 'label', 'summary')
                   AND deleted_at IS NULL
                 ORDER BY kind ASC",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
            .into_iter()
            .map(|r| r.get(0))
            .collect();
        let rels: Vec<String> = client
            .query(
                "SELECT DISTINCT r.label FROM edge_resolved e
                 JOIN node r ON r.id = e.rel_id
                 WHERE e.namespace = $1 AND e.status IN ('confirmed', 'tentative', 'proposed')
                 ORDER BY r.label ASC",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
            .into_iter()
            .map(|r| r.get(0))
            .collect();
        Ok((kinds, rels))
    }

    pub(crate) async fn pg_top_relation_labels(
        &self,
        namespace: &str,
        limit: usize,
    ) -> Result<Vec<(String, usize)>> {
        let client = self.client().await?;
        let lim = limit.clamp(1, 200) as i64;
        let rows = client
            .query(
                "SELECT r.label, COUNT(*) AS cnt
                 FROM edge_resolved e
                 JOIN node r ON r.id = e.rel_id
                 WHERE e.namespace = $1 AND e.status IN ('confirmed', 'tentative', 'proposed')
                 GROUP BY r.label
                 ORDER BY cnt DESC, r.label ASC
                 LIMIT $2",
                &[&namespace, &lim],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| (r.get(0), r.get::<_, i64>(1).max(0) as usize))
            .collect())
    }

    pub(crate) async fn pg_list_relation_tags(&self, namespace: &str) -> Result<Vec<RelationTag>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT n.id, n.label, n.body,
                        COALESCE(lm.directional, 1),
                        COALESCE(lm.threshold, 0.85),
                        COALESCE(lm.source, 'manual'),
                        lm.last_checked_at,
                        (SELECT COUNT(*) FROM node_label nl WHERE nl.label_id = n.id AND nl.namespace = $1)
                 FROM node n
                 LEFT JOIN label_meta lm ON lm.label_id = n.id
                 WHERE n.namespace = $1 AND n.kind = 'label' AND n.deleted_at IS NULL
                 ORDER BY n.label ASC",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| RelationTag {
                id: r.get(0),
                label: r.get(1),
                body: r.get(2),
                directional: r.get::<_, i32>(3) != 0,
                threshold: r.get::<_, f64>(4) as f32,
                source: r.get(5),
                last_checked_at: r.get(6),
                assigned_count: r.get::<_, i64>(7).max(0) as usize,
            })
            .collect())
    }

    pub(crate) async fn pg_find_tag_by_label(
        &self,
        namespace: &str,
        label: &str,
    ) -> Result<Option<RelationTag>> {
        let norm = normalize_label(label);
        let tags = self.pg_list_relation_tags(namespace).await?;
        Ok(tags.into_iter().find(|t| normalize_label(&t.label) == norm))
    }

    pub(crate) async fn pg_upsert_label_meta(
        &self,
        namespace: &str,
        label_id: &str,
        directional: bool,
        threshold: f32,
        source: &str,
        last_checked_at: Option<&str>,
    ) -> Result<()> {
        let client = self.client().await?;
        let now = now_utc_iso();
        let dir: i32 = if directional { 1 } else { 0 };
        let th = threshold as f64;
        client
            .execute(
                "INSERT INTO label_meta(label_id, namespace, directional, threshold, source, last_checked_at, created_at, updated_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $7)
                 ON CONFLICT(label_id) DO UPDATE SET
                   directional = excluded.directional,
                   threshold = excluded.threshold,
                   source = excluded.source,
                   last_checked_at = COALESCE(excluded.last_checked_at, label_meta.last_checked_at),
                   updated_at = excluded.updated_at",
                &[&label_id, &namespace, &dir, &th, &source, &last_checked_at, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_update_label_watermark(
        &self,
        namespace: &str,
        label_id: &str,
        last_checked_at: &str,
    ) -> Result<()> {
        let client = self.client().await?;
        let now = now_utc_iso();
        client
            .execute(
                "UPDATE label_meta SET last_checked_at = $1, updated_at = $2
                 WHERE label_id = $3 AND namespace = $4",
                &[&last_checked_at, &now, &label_id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn pg_upsert_node_label(
        &self,
        namespace: &str,
        node_id: &str,
        label_id: &str,
        orientation: &str,
        p: f32,
        source: &str,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let client = self.client().await?;
        let now = now_utc_iso();
        let pf = p as f64;
        client
            .execute(
                "INSERT INTO node_label(node_id, label_id, namespace, orientation, p, source, decision_id, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                 ON CONFLICT(node_id, label_id) DO UPDATE SET
                   orientation = excluded.orientation,
                   p = excluded.p,
                   source = excluded.source,
                   decision_id = COALESCE(excluded.decision_id, node_label.decision_id)",
                &[
                    &node_id,
                    &label_id,
                    &namespace,
                    &orientation,
                    &pf,
                    &source,
                    &decision_id,
                    &now,
                ],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_tag_assignments_for_label(
        &self,
        namespace: &str,
        label_id: &str,
    ) -> Result<Vec<TaggedRelationMember>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT nl.node_id, n.label, nl.orientation, nl.p
                 FROM node_label nl
                 JOIN node n ON n.id = nl.node_id
                 WHERE nl.namespace = $1 AND nl.label_id = $2 AND n.deleted_at IS NULL
                 ORDER BY nl.p DESC, n.label ASC",
                &[&namespace, &label_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| TaggedRelationMember {
                rel_id: r.get(0),
                rel_label: r.get(1),
                orientation: r.get(2),
                p: r.get::<_, f64>(3) as f32,
            })
            .collect())
    }

    pub(crate) async fn pg_relation_nodes_with_edges(
        &self,
        namespace: &str,
        after_created_at: Option<&str>,
    ) -> Result<Vec<(Node, String, usize)>> {
        let client = self.client().await?;
        let rows = if let Some(after) = after_created_at {
            client
                .query(
                    "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.valid_from, n.valid_until,
                            n.created_at, COUNT(e.id) AS ec
                     FROM node n
                     JOIN edge e ON e.rel_id = n.id AND e.namespace = n.namespace
                     WHERE n.namespace = $1 AND n.kind = 'relation' AND n.deleted_at IS NULL
                       AND n.created_at > $2
                     GROUP BY n.id
                     ORDER BY ec DESC, n.label ASC",
                    &[&namespace, &after],
                )
                .await
                .map_err(pg_err)?
        } else {
            client
                .query(
                    "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.valid_from, n.valid_until,
                            n.created_at, COUNT(e.id) AS ec
                     FROM node n
                     JOIN edge e ON e.rel_id = n.id AND e.namespace = n.namespace
                     WHERE n.namespace = $1 AND n.kind = 'relation' AND n.deleted_at IS NULL
                     GROUP BY n.id
                     ORDER BY ec DESC, n.label ASC",
                    &[&namespace],
                )
                .await
                .map_err(pg_err)?
        };
        Ok(rows
            .into_iter()
            .map(|r| {
                let n = node_from_row(&r);
                let created_at: String = r.get(12);
                let ec = r.get::<_, i64>(13).max(0) as usize;
                (n, created_at, ec)
            })
            .collect())
    }

    pub(crate) async fn pg_latest_relation_created_at(
        &self,
        namespace: &str,
    ) -> Result<Option<String>> {
        let client = self.client().await?;
        let row = client
            .query_opt(
                "SELECT MAX(created_at) FROM node
                 WHERE namespace = $1 AND kind = 'relation' AND deleted_at IS NULL",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.and_then(|r| r.get(0)))
    }

    pub(crate) async fn pg_relation_vectors(
        &self,
        namespace: &str,
        only_untagged: bool,
    ) -> Result<Vec<(String, String, String, usize, Vec<f32>)>> {
        if !self.has_node_vec_table().await {
            return Ok(Vec::new());
        }
        let client = self.client().await?;
        let untagged = if only_untagged {
            "AND NOT EXISTS (SELECT 1 FROM node_label nl WHERE nl.node_id = n.id AND nl.namespace = n.namespace)"
        } else {
            ""
        };
        let rows = client
            .query(
                &format!(
                    "SELECT n.id, n.label, n.body,
                            (SELECT COUNT(*) FROM edge e WHERE e.rel_id = n.id AND e.namespace = n.namespace) AS ec,
                            v.embedding
                     FROM node n
                     JOIN node_vec v ON v.node_id = n.id
                     WHERE n.namespace = $1 AND n.kind = 'relation' AND n.deleted_at IS NULL {untagged}
                     ORDER BY ec DESC, n.label ASC"
                ),
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let vec: Vector = r.get(4);
                (
                    r.get(0),
                    r.get(1),
                    r.get(2),
                    r.get::<_, i64>(3).max(0) as usize,
                    vec.to_vec(),
                )
            })
            .collect())
    }

    pub(crate) async fn pg_embedded_relations(
        &self,
        namespace: Option<&str>,
    ) -> Result<Vec<(NodeSummary, Vec<f32>)>> {
        if !self.has_node_vec_table().await {
            return Ok(Vec::new());
        }
        let client = self.client().await?;
        let rows = if let Some(ns) = namespace {
            client
                .query(
                    "SELECT n.id, n.label, n.kind, n.layer, v.embedding
                     FROM node n JOIN node_vec v ON v.node_id = n.id
                     WHERE n.namespace = $1 AND n.kind = 'relation' AND n.deleted_at IS NULL",
                    &[&ns],
                )
                .await
                .map_err(pg_err)?
        } else {
            client
                .query(
                    "SELECT n.id, n.label, n.kind, n.layer, v.embedding
                     FROM node n JOIN node_vec v ON v.node_id = n.id
                     WHERE n.kind = 'relation' AND n.deleted_at IS NULL",
                    &[],
                )
                .await
                .map_err(pg_err)?
        };
        Ok(rows
            .into_iter()
            .map(|r| {
                let v: Vector = r.get(4);
                (
                    NodeSummary {
                        id: r.get(0),
                        label: r.get(1),
                        kind: r.get(2),
                        layer: r.get(3),
                    },
                    v.to_vec(),
                )
            })
            .collect())
    }

    pub(crate) async fn pg_existing_variant_alias_pairs(
        &self,
        namespace: &str,
    ) -> Result<HashSet<(String, String)>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT e.src, e.dst
                 FROM edge_resolved e
                 JOIN node r ON r.id = e.rel_id
                 WHERE e.namespace = $1
                   AND LOWER(r.label) IN ('variant_of', 'alias_of')
                   AND e.status IN ('confirmed', 'tentative', 'proposed')",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        let mut set = HashSet::new();
        for r in rows {
            let a: String = r.get(0);
            let b: String = r.get(1);
            set.insert((a.clone(), b.clone()));
            set.insert((b, a));
        }
        Ok(set)
    }

    pub(crate) async fn pg_inverse_ids(
        &self,
        namespace: &str,
        rel_id: &str,
    ) -> Result<Vec<String>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT i.inverse FROM relation_inverse_both i
                 JOIN node n ON n.id = i.inverse
                 WHERE i.rel = $1 AND n.namespace = $2",
                &[&rel_id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.into_iter().map(|r| r.get(0)).collect())
    }

    pub(crate) async fn pg_relation_aliases(
        &self,
        namespace: &str,
    ) -> Result<Vec<RelationAliasRow>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT a.alias_id, a.canonical_id, a.judge_p, nc.label
                 FROM relation_alias a
                 JOIN node na ON na.id = a.alias_id
                 JOIN node nc ON nc.id = a.canonical_id
                 WHERE na.namespace = $1
                 ORDER BY nc.label ASC",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| RelationAliasRow {
                alias_id: r.get(0),
                canonical_id: r.get(1),
                judge_p: r.get(2),
                canonical_label: r.get(3),
            })
            .collect())
    }

    pub(crate) async fn pg_relation_inverses(
        &self,
        namespace: &str,
    ) -> Result<Vec<RelationInverseRow>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT i.rel_a, i.rel_b, i.judge_p, na.label, nb.label
                 FROM relation_inverse i
                 JOIN node na ON na.id = i.rel_a
                 JOIN node nb ON nb.id = i.rel_b
                 WHERE na.namespace = $1
                 ORDER BY na.label ASC",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| RelationInverseRow {
                rel_a: r.get(0),
                rel_b: r.get(1),
                judge_p: r.get(2),
                label_a: r.get(3),
                label_b: r.get(4),
            })
            .collect())
    }

    pub(crate) async fn pg_all_relation_inverses(&self) -> Result<Vec<(String, String)>> {
        let client = self.client().await?;
        let rows = client
            .query("SELECT rel_a, rel_b FROM relation_inverse", &[])
            .await
            .map_err(pg_err)?;
        Ok(rows.into_iter().map(|r| (r.get(0), r.get(1))).collect())
    }

    pub(crate) async fn pg_aliased_relation_ids(&self, namespace: &str) -> Result<Vec<String>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT a.alias_id FROM relation_alias a
                 JOIN node n ON n.id = a.alias_id
                 WHERE n.namespace = $1",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.into_iter().map(|r| r.get(0)).collect())
    }

    pub(crate) async fn pg_add_alias(
        &self,
        alias_id: &str,
        canonical_id: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let client = self.client().await?;
        let now = now_utc_iso();
        let p = judge_p as f64;
        client
            .execute(
                "INSERT INTO relation_alias(alias_id, canonical_id, judge_p, decision_id, created_at)
                 VALUES ($1, $2, $3, $4, $5)
                 ON CONFLICT(alias_id) DO UPDATE SET
                   canonical_id = excluded.canonical_id,
                   judge_p = excluded.judge_p,
                   decision_id = excluded.decision_id",
                &[&alias_id, &canonical_id, &p, &decision_id, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_remove_alias(&self, namespace: &str, alias_id: &str) -> Result<bool> {
        let client = self.client().await?;
        let n = client
            .execute(
                "DELETE FROM relation_alias a
                 USING node n
                 WHERE a.alias_id = n.id AND n.namespace = $1 AND a.alias_id = $2",
                &[&namespace, &alias_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(n > 0)
    }

    pub(crate) async fn pg_add_inverse(
        &self,
        rel_a: &str,
        rel_b: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let (a, b) = if rel_a < rel_b {
            (rel_a, rel_b)
        } else {
            (rel_b, rel_a)
        };
        let client = self.client().await?;
        let id = Uuid::now_v7().to_string();
        let now = now_utc_iso();
        let p = judge_p as f64;
        client
            .execute(
                "INSERT INTO relation_inverse(id, rel_a, rel_b, judge_p, decision_id, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6)
                 ON CONFLICT(rel_a, rel_b) DO UPDATE SET
                   judge_p = excluded.judge_p,
                   decision_id = excluded.decision_id",
                &[&id, &a, &b, &p, &decision_id, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }
}
