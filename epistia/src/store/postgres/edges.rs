//! PostgreSQL edges, sources, mentions, corroboration (`edge_evidence`),
//! contradictions, relation aliases, inverses, and relation tags.

use std::collections::{HashMap, HashSet};

use pgvector::Vector;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::corroboration::{classify_edge_status, combine_corroboration_p};
use crate::error::{Error, Result};
use crate::model::{
    normalize_layer_name, ContradictionDetail, ContradictionEdgeSummary, Edge, EdgeEvidenceInput,
    EdgeEvidenceRow, EdgeRow, EdgeStatus, ExistingEdgeMatch, Node, NodeMention, NodeSummary,
    RelationAliasRow, RelationInverseRow, RelationTag, ResolvedEdgeRow, SourceSpan,
    TaggedRelationMember,
};
use crate::temporal::{normalize_optional_timestamp, normalize_timestamp, now_utc_iso};

use super::{
    edge_from_row, node_from_row, normalize_label, pg_err, resolved_edge_from_row, sha256_hex,
    PostgresStore,
};

const RESOLVED_EDGE_SELECT: &str = "
    SELECT e.id, e.src, e.dst,
           ns.label, ns.kind, ns.body,
           nd.label, nd.kind, nd.body,
           e.rel_id, r.label, r.body,
           e.weight, e.judge_p, e.status, e.created_at, e.evidence,
           e.valid_from, e.valid_until, e.layer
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
                        let mut obj = ev_raw
                            .as_deref()
                            .and_then(|s| serde_json::from_str::<Value>(s).ok())
                            .filter(|v| v.is_object())
                            .unwrap_or_else(|| json!({}));
                        obj["superseded"] = json!({
                            "at": eff,
                            "replaced_by_source_id": new_source_id,
                            "reason": "source document updated",
                        });
                        let new_vu = vu.unwrap_or_else(|| eff.clone());
                        client
                            .execute(
                                "UPDATE edge SET status = 'superseded', valid_until = $1, evidence = $2
                                 WHERE id = $3 AND namespace = $4",
                                &[&new_vu, &obj.to_string(), &eid, &namespace],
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
                "SELECT m.source_id, s.uri, COALESCE(s.payload, ''),
                        COALESCE(m.char_start, 0), COALESCE(m.char_end, 0)
                 FROM mention m
                 JOIN node n ON n.id = m.node_id
                 JOIN source s ON s.id = m.source_id
                 WHERE n.namespace = $1 AND m.node_id = ANY($2)
                 ORDER BY m.source_id, m.char_start",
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
                "SELECT m.node_id, m.source_id, s.uri, m.char_start, m.char_end, s.ingested_at
                 FROM mention m
                 JOIN source s ON s.id = m.source_id
                 WHERE m.node_id = ANY($1)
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
        let id = edge.id.unwrap_or_else(|| Uuid::now_v7().to_string());
        let now = now_utc_iso();
        let status = edge.status.as_str();
        let client = self.client().await?;
        client
            .execute(
                "INSERT INTO edge(id, namespace, src, dst, rel_id, weight, status, evidence, valid_from, valid_until, layer, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)",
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
                "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer
                 FROM edge WHERE id = $1 AND namespace = $2",
                &[&id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.as_ref().map(edge_from_row))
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
                 WHERE e.namespace = $1 AND e.src = $2 AND e.dst = $3
                   AND e.status IN ('confirmed', 'proposed')",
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
                 WHERE e.namespace = $1 AND e.src = $2 AND e.dst = $3
                   AND e.status IN ('confirmed', 'proposed', 'rejected')
                 ORDER BY CASE e.status WHEN 'confirmed' THEN 0 WHEN 'proposed' THEN 1 ELSE 2 END, e.created_at DESC",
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
                "SELECT status, evidence FROM edge WHERE id = $1 AND namespace = $2",
                &[&edge_id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        let Some(er) = edge_row else {
            return Ok(None);
        };
        let cur_status: String = er.get(0);
        let ev_raw: Option<String> = er.get(1);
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
        let Some(eff_p) = combine_corroboration_p(&scores, alpha) else {
            return Ok(None);
        };
        let protected = cur_status == "superseded" || has_human_review_stamp(ev_raw.as_deref());
        let new_status = if protected {
            match cur_status.as_str() {
                "confirmed" => EdgeStatus::Confirmed,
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
                    "UPDATE edge SET judge_p = $1 WHERE id = $2 AND namespace = $3",
                    &[&p_f64, &edge_id, &namespace],
                )
                .await
                .map_err(pg_err)?;
        } else {
            let st = new_status.as_str();
            client
                .execute(
                    "UPDATE edge SET judge_p = $1, status = $2 WHERE id = $3 AND namespace = $4",
                    &[&p_f64, &st, &edge_id, &namespace],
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
                "SELECT e.id, e.src, e.dst, e.rel_id, e.weight, e.judge_p, e.status, e.evidence, e.valid_from, e.valid_until, e.layer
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
                "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer
                 FROM edge
                 WHERE namespace = $1
                   AND ((src = $2 AND dst = $3) OR (src = $3 AND dst = $2))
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
                 WHERE e.rel_id = ANY($1) AND e.status IN ('confirmed', 'proposed')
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
        let p = judge_p as f64;
        client
            .execute(
                "UPDATE edge SET judge_p = $1, status = $2 WHERE id = $3 AND namespace = $4",
                &[&p, &status, &id, &namespace],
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
        let n = client
            .execute(
                "UPDATE edge SET status = $1 WHERE id = $2 AND namespace = $3",
                &[&status, &id, &namespace],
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
        let ev_raw: Option<String> = r.get(0);
        let mut obj = ev_raw
            .as_deref()
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .filter(|v| v.is_object())
            .unwrap_or_else(|| json!({}));
        obj["human_review"] = json!({
            "status": status.as_str(),
            "reason": reason,
            "at": now_utc_iso(),
        });
        let st = status.as_str();
        let n = client
            .execute(
                "UPDATE edge SET status = $1, evidence = $2 WHERE id = $3 AND namespace = $4",
                &[&st, &obj.to_string(), &id, &namespace],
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

        let now = now_utc_iso();
        let ev_raw: Option<String> = or.get(0);
        let old_vu: Option<String> = or.get(1);
        let closed_at = old_vu.or(new_vf).unwrap_or_else(|| now.clone());
        let mut obj = ev_raw
            .as_deref()
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .filter(|v| v.is_object())
            .unwrap_or_else(|| json!({}));
        obj["superseded"] = json!({
            "by": new_edge_id,
            "reason": reason,
            "at": closed_at,
        });
        client
            .execute(
                "UPDATE edge SET status = 'superseded', valid_until = $1, evidence = $2
                 WHERE id = $3 AND namespace = $4",
                &[&closed_at, &obj.to_string(), &old_edge_id, &namespace],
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
                 WHERE e.namespace = $1 AND e.status IN ('confirmed', 'proposed')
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
                 WHERE e.namespace = $1 AND e.status IN ('confirmed', 'proposed')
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
                    "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at,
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
                    "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at,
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
                let created_at: String = r.get(10);
                let ec = r.get::<_, i64>(11).max(0) as usize;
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
                   AND e.status IN ('confirmed', 'proposed')",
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
