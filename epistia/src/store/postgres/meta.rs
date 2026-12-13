//! PostgreSQL overlay layers, decision archive, judge capability cache,
//! buffered usage telemetry, action memory, and namespace statistics.

use std::collections::{BTreeMap, HashMap, HashSet};

use pgvector::Vector;
use uuid::Uuid;

use crate::error::{Error, Result};
use crate::judge::JudgeCaps;
use crate::model::{
    normalize_layer_name, Decision, DecisionRecord, DecisionSummary, EdgeUsage, GlobalUsageRow,
    GlobalUsageSummary, LayerImportReport, LayerInfo, LayerMeta, LayerSnapshot, NamespaceStats,
    NodeUsage, DEFAULT_LAYER,
};
use crate::store::{
    CH_EDGE_JUDGE, CH_EDGE_TRAVERSAL, CH_JUDGE, CH_RECALL, CH_TAG, CH_TRAVERSAL,
};
use crate::temporal::now_utc_iso;

use super::{
    cosine_similarity, edge_from_row, node_from_row, parse_age_days, pg_err, sha256_hex,
    PostgresStore,
};

fn vec_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &f in v {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out
}

fn bytes_to_vec(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

impl PostgresStore {
    // ── Overlay Layers ───────────────────────────────────────────────────────

    pub(crate) async fn pg_upsert_layer(&self, namespace: &str, meta: LayerMeta) -> Result<()> {
        let name = normalize_layer_name(&meta.name)?;
        let readonly: i32 = if meta.readonly { 1 } else { 0 };
        let sort_order = meta.sort_order as i32;
        let now = now_utc_iso();
        let client = self.client().await?;
        client
            .execute(
                "INSERT INTO layer_meta(namespace, name, label, color, description, readonly, source_ref, sort_order, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                 ON CONFLICT(namespace, name) DO UPDATE SET
                   label = COALESCE(excluded.label, layer_meta.label),
                   color = COALESCE(excluded.color, layer_meta.color),
                   description = COALESCE(excluded.description, layer_meta.description),
                   readonly = excluded.readonly,
                   source_ref = COALESCE(excluded.source_ref, layer_meta.source_ref),
                   sort_order = excluded.sort_order",
                &[
                    &namespace,
                    &name,
                    &meta.label,
                    &meta.color,
                    &meta.description,
                    &readonly,
                    &meta.source_ref,
                    &sort_order,
                    &now,
                ],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_list_layers(&self, namespace: &str) -> Result<Vec<LayerInfo>> {
        let client = self.client().await?;
        let meta_rows = client
            .query(
                "SELECT name, label, color, description, readonly, source_ref, sort_order
                 FROM layer_meta WHERE namespace = $1",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;

        let mut map: HashMap<String, LayerInfo> = HashMap::new();
        for r in meta_rows {
            let name: String = r.get(0);
            let label: Option<String> = r.get(1);
            map.insert(
                name.clone(),
                LayerInfo {
                    label: label.unwrap_or_else(|| name.clone()),
                    name,
                    color: r.get(2),
                    description: r.get(3),
                    readonly: r.get::<_, i32>(4) != 0,
                    source_ref: r.get(5),
                    sort_order: r.get::<_, i32>(6) as i64,
                    node_count: 0,
                    edge_count: 0,
                },
            );
        }

        let node_counts = client
            .query(
                "SELECT layer, COUNT(*) FROM node
                 WHERE namespace = $1 AND deleted_at IS NULL
                   AND kind NOT IN ('relation', 'label')
                 GROUP BY layer",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        for r in node_counts {
            let layer: String = r.get(0);
            let cnt = r.get::<_, i64>(1).max(0) as usize;
            let entry = map.entry(layer.clone()).or_insert_with(|| LayerInfo {
                name: layer.clone(),
                label: layer.clone(),
                color: None,
                description: None,
                readonly: false,
                source_ref: None,
                sort_order: if layer == DEFAULT_LAYER { 0 } else { 100 },
                node_count: 0,
                edge_count: 0,
            });
            entry.node_count = cnt;
        }

        let edge_counts = client
            .query(
                "SELECT layer, COUNT(*) FROM edge
                 WHERE namespace = $1 AND status IN ('confirmed', 'tentative', 'proposed')
                 GROUP BY layer",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        for r in edge_counts {
            let layer: String = r.get(0);
            let cnt = r.get::<_, i64>(1).max(0) as usize;
            let entry = map.entry(layer.clone()).or_insert_with(|| LayerInfo {
                name: layer.clone(),
                label: layer.clone(),
                color: None,
                description: None,
                readonly: false,
                source_ref: None,
                sort_order: if layer == DEFAULT_LAYER { 0 } else { 100 },
                node_count: 0,
                edge_count: 0,
            });
            entry.edge_count = cnt;
        }

        if map.is_empty() {
            map.insert(
                DEFAULT_LAYER.to_string(),
                LayerInfo {
                    name: DEFAULT_LAYER.to_string(),
                    label: DEFAULT_LAYER.to_string(),
                    color: None,
                    description: None,
                    readonly: false,
                    source_ref: None,
                    sort_order: 0,
                    node_count: 0,
                    edge_count: 0,
                },
            );
        }

        let mut out: Vec<LayerInfo> = map.into_values().collect();
        out.sort_by(|a, b| a.sort_order.cmp(&b.sort_order).then_with(|| a.name.cmp(&b.name)));
        Ok(out)
    }

    pub(crate) async fn pg_delete_layer(
        &self,
        namespace: &str,
        layer: &str,
    ) -> Result<(usize, usize)> {
        let lay = normalize_layer_name(layer)?;
        if lay == DEFAULT_LAYER {
            return Err(Error::Other("cannot delete the 'base' layer".into()));
        }
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let e_del = tx
            .execute(
                "DELETE FROM edge
                 WHERE namespace = $1
                   AND (layer = $2
                        OR src IN (SELECT id FROM node WHERE namespace = $1 AND layer = $2)
                        OR dst IN (SELECT id FROM node WHERE namespace = $1 AND layer = $2)
                        OR rel_id IN (SELECT id FROM node WHERE namespace = $1 AND layer = $2))",
                &[&namespace, &lay],
            )
            .await
            .map_err(pg_err)? as usize;
        let n_del = tx
            .execute(
                "DELETE FROM node WHERE namespace = $1 AND layer = $2",
                &[&namespace, &lay],
            )
            .await
            .map_err(pg_err)? as usize;
        tx.execute(
            "DELETE FROM layer_meta WHERE namespace = $1 AND name = $2",
            &[&namespace, &lay],
        )
        .await
        .map_err(pg_err)?;
        tx.commit().await.map_err(pg_err)?;
        Ok((n_del, e_del))
    }

    pub(crate) async fn pg_layer_is_readonly(&self, namespace: &str, layer: &str) -> Result<bool> {
        let lay = normalize_layer_name(layer)?;
        let client = self.client().await?;
        let row = client
            .query_opt(
                "SELECT readonly FROM layer_meta WHERE namespace = $1 AND name = $2",
                &[&namespace, &lay],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.map(|r| r.get::<_, i32>(0) != 0).unwrap_or(false))
    }

    pub(crate) async fn pg_export_layer_snapshot(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
    ) -> Result<LayerSnapshot> {
        let client = self.client().await?;
        let norm_layers: Option<Vec<String>> = layers.map(|ls| {
            ls.iter()
                .filter_map(|l| normalize_layer_name(l).ok())
                .collect()
        });
        let has_vec = self.has_node_vec_table().await;

        let node_rows = if has_vec {
            client
                .query(
                    "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.valid_from, n.valid_until, v.embedding
                     FROM node n LEFT JOIN node_vec v ON v.node_id = n.id
                     WHERE n.namespace = $1 AND n.deleted_at IS NULL
                       AND ($2::text[] IS NULL OR n.layer = ANY($2) OR n.kind = 'relation')",
                    &[&namespace, &norm_layers],
                )
                .await
                .map_err(pg_err)?
        } else {
            client
                .query(
                    "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.valid_from, n.valid_until
                     FROM node n
                     WHERE n.namespace = $1 AND n.deleted_at IS NULL
                       AND ($2::text[] IS NULL OR n.layer = ANY($2) OR n.kind = 'relation')",
                    &[&namespace, &norm_layers],
                )
                .await
                .map_err(pg_err)?
        };

        let mut nodes = Vec::new();
        let mut node_ids: Vec<String> = Vec::new();
        let mut source_ids: HashSet<String> = HashSet::new();
        for r in node_rows {
            let n = node_from_row(&r);
            if let Some(ref sid) = n.source_id {
                source_ids.insert(sid.clone());
            }
            if let Some(ref id) = n.id {
                node_ids.push(id.clone());
            }
            let vec_opt: Option<Vec<f32>> = if has_vec {
                r.get::<_, Option<Vector>>(12).map(|v| v.to_vec())
            } else {
                None
            };
            nodes.push((n, vec_opt));
        }

        let edge_rows = client
            .query(
                "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer, props
                 FROM edge
                 WHERE namespace = $1
                   AND ($2::text[] IS NULL OR layer = ANY($2))
                   AND src = ANY($3) AND dst = ANY($3) AND rel_id = ANY($3)",
                &[&namespace, &norm_layers, &node_ids],
            )
            .await
            .map_err(pg_err)?;
        let edges = edge_rows.iter().map(edge_from_row).collect();

        let mention_rows = client
            .query(
                "SELECT node_id, source_id, COALESCE(char_start, 0), COALESCE(char_end, 0)
                 FROM mention WHERE node_id = ANY($1)",
                &[&node_ids],
            )
            .await
            .map_err(pg_err)?;
        let mut mentions = Vec::new();
        for r in mention_rows {
            let sid: String = r.get(1);
            source_ids.insert(sid.clone());
            mentions.push((r.get(0), sid, r.get(2), r.get(3)));
        }

        let sids: Vec<String> = source_ids.into_iter().collect();
        let mut sources = Vec::new();
        if !sids.is_empty() {
            let srows = client
                .query(
                    "SELECT id, uri, mime, COALESCE(payload, '') FROM source WHERE id = ANY($1)",
                    &[&sids],
                )
                .await
                .map_err(pg_err)?;
            for r in srows {
                sources.push((r.get(0), r.get(1), r.get(2), r.get(3)));
            }
        }

        Ok(LayerSnapshot {
            sources,
            nodes,
            edges,
            mentions,
        })
    }

    pub(crate) async fn pg_apply_layer_snapshot(
        &self,
        namespace: &str,
        target_layer: &str,
        snapshot: LayerSnapshot,
        readonly: bool,
        source_ref: Option<&str>,
    ) -> Result<LayerImportReport> {
        let lay = normalize_layer_name(target_layer)?;
        if lay == DEFAULT_LAYER {
            return Err(Error::Other(
                "cannot import an external snapshot directly over the 'base' layer; choose a named target layer"
                    .to_string(),
            ));
        }
        if let Some(dim) = snapshot
            .nodes
            .iter()
            .find_map(|(_, v)| v.as_ref().map(|x| x.len()))
        {
            self.ensure_node_vec(dim).await?;
        }
        let has_vec = self.has_node_vec_table().await;
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let now = now_utc_iso();
        let mut report = LayerImportReport {
            target_layer: lay.clone(),
            readonly,
            ..Default::default()
        };

        let mut source_id_map: HashMap<String, String> = HashMap::new();
        for (old_id, uri, mime, payload) in &snapshot.sources {
            let digest = sha256_hex(payload);
            let existing: Option<String> = tx
                .query_opt(
                    "SELECT id FROM source WHERE sha256 = $1 OR id = $2 LIMIT 1",
                    &[&digest, old_id],
                )
                .await
                .map_err(pg_err)?
                .map(|r| r.get(0));
            if let Some(eid) = existing {
                source_id_map.insert(old_id.clone(), eid);
            } else {
                tx.execute(
                    "INSERT INTO source(id, uri, mime, sha256, payload, ingested_at)
                     VALUES ($1, $2, $3, $4, $5, $6)",
                    &[old_id, uri, mime, &digest, payload, &now],
                )
                .await
                .map_err(pg_err)?;
                source_id_map.insert(old_id.clone(), old_id.clone());
                report.sources_imported += 1;
            }
        }

        let mut incoming_ids: HashSet<String> = HashSet::new();
        for (n, vec_opt) in &snapshot.nodes {
            let id = n.id.clone().unwrap_or_else(|| Uuid::now_v7().to_string());
            let mapped_sid = n
                .source_id
                .as_ref()
                .and_then(|s| source_id_map.get(s).cloned());

            let existing_owner: Option<(String, String)> = tx
                .query_opt("SELECT namespace, layer FROM node WHERE id = $1", &[&id])
                .await
                .map_err(pg_err)?
                .map(|r| (r.get(0), r.get(1)));
            if let Some((ex_ns, ex_layer)) = existing_owner {
                if ex_ns != namespace {
                    return Err(Error::Other(format!(
                        "import_layer: node id {id} already exists in another namespace '{ex_ns}'"
                    )));
                }
                if ex_layer != lay {
                    incoming_ids.insert(id);
                    continue;
                }
            }
            incoming_ids.insert(id.clone());
            let vf = crate::temporal::normalize_optional_timestamp(n.valid_from.as_deref())?;
            let vu = crate::temporal::normalize_optional_timestamp(n.valid_until.as_deref())?;
            crate::temporal::validate_validity_interval(vf.as_deref(), vu.as_deref())?;
            tx.execute(
                "INSERT INTO node(id, namespace, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until, created_at, updated_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, NULL, $11, $12, $13, $13)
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
                   deleted_at = NULL,
                   updated_at = excluded.updated_at",
                &[
                    &id,
                    &namespace,
                    &n.kind,
                    &n.label,
                    &n.slug,
                    &n.body,
                    &n.confidence,
                    &mapped_sid,
                    &lay,
                    &n.props,
                    &vf,
                    &vu,
                    &now,
                ],
            )
            .await
            .map_err(pg_err)?;
            report.nodes_upserted += 1;

            if has_vec {
                if let Some(vec) = vec_opt {
                    let v = Vector::from(vec.clone());
                    tx.execute(
                        "INSERT INTO node_vec(node_id, namespace, kind, embedding)
                         VALUES ($1, $2, $3, $4)
                         ON CONFLICT(node_id) DO UPDATE SET kind = excluded.kind, embedding = excluded.embedding",
                        &[&id, &namespace, &n.kind, &v],
                    )
                    .await
                    .map_err(pg_err)?;
                    report.vectors_copied += 1;
                }
            }
        }

        for e in &snapshot.edges {
            tx.execute(
                "INSERT INTO edge(id, namespace, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer, props, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
                 ON CONFLICT(id) DO UPDATE SET
                   weight = excluded.weight,
                   judge_p = excluded.judge_p,
                   status = excluded.status,
                   evidence = excluded.evidence,
                   valid_from = excluded.valid_from,
                   valid_until = excluded.valid_until,
                   layer = excluded.layer,
                   props = excluded.props",
                &[
                    &e.id,
                    &namespace,
                    &e.src,
                    &e.dst,
                    &e.rel_id,
                    &e.weight,
                    &e.judge_p,
                    &e.status,
                    &e.evidence,
                    &e.valid_from,
                    &e.valid_until,
                    &lay,
                    &e.props,
                    &now,
                ],
            )
            .await
            .map_err(pg_err)?;
            report.edges_upserted += 1;
        }

        for (nid, sid, cs, ce) in &snapshot.mentions {
            if let Some(mapped_sid) = source_id_map.get(sid) {
                let mid = Uuid::now_v7().to_string();
                tx.execute(
                    "INSERT INTO mention(id, node_id, source_id, char_start, char_end)
                     VALUES ($1, $2, $3, $4, $5)",
                    &[&mid, nid, mapped_sid, cs, ce],
                )
                .await
                .map_err(pg_err)?;
                report.mentions_imported += 1;
            }
        }

        // Remove stale nodes in target_layer that were absent from snapshot
        let inc_vec: Vec<String> = incoming_ids.into_iter().collect();
        let stale = tx
            .execute(
                "DELETE FROM node
                 WHERE namespace = $1 AND layer = $2 AND NOT (id = ANY($3))",
                &[&namespace, &lay, &inc_vec],
            )
            .await
            .map_err(pg_err)?;
        report.nodes_removed = stale as usize;

        let ro: i32 = if readonly { 1 } else { 0 };
        tx.execute(
            "INSERT INTO layer_meta(namespace, name, label, readonly, source_ref, sort_order, created_at)
             VALUES ($1, $2, $2, $3, $4, 50, $5)
             ON CONFLICT(namespace, name) DO UPDATE SET
               readonly = excluded.readonly,
               source_ref = COALESCE(excluded.source_ref, layer_meta.source_ref)",
            &[&namespace, &lay, &ro, &source_ref, &now],
        )
        .await
        .map_err(pg_err)?;

        tx.commit().await.map_err(pg_err)?;
        Ok(report)
    }

    // ── Judge Caps & Decision Archive ────────────────────────────────────────

    pub(crate) async fn pg_judge_caps(&self, model: &str) -> Result<Option<JudgeCaps>> {
        let client = self.client().await?;
        let key = format!("judge_caps:{model}");
        let row = client
            .query_opt("SELECT value FROM meta WHERE key = $1", &[&key])
            .await
            .map_err(pg_err)?;
        Ok(row.and_then(|r| serde_json::from_str::<JudgeCaps>(&r.get::<_, String>(0)).ok()))
    }

    pub(crate) async fn pg_set_judge_caps(&self, model: &str, caps: &JudgeCaps) -> Result<()> {
        let client = self.client().await?;
        let key = format!("judge_caps:{model}");
        let val = serde_json::to_string(caps).map_err(|e| Error::Other(e.to_string()))?;
        client
            .execute(
                "INSERT INTO meta(key, value) VALUES ($1, $2)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                &[&key, &val],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_clear_judge_caps(&self, model: &str) -> Result<()> {
        let client = self.client().await?;
        let key = format!("judge_caps:{model}");
        client
            .execute("DELETE FROM meta WHERE key = $1", &[&key])
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_log_decision(&self, d: &Decision) -> Result<()> {
        let client = self.client().await?;
        let now = now_utc_iso();
        client
            .execute(
                "INSERT INTO decision(id, namespace, qtype, state_sha256, model, request, response, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                 ON CONFLICT(id) DO NOTHING",
                &[
                    &d.id,
                    &d.namespace,
                    &d.qtype,
                    &d.state_sha256,
                    &d.model,
                    &d.request,
                    &d.response,
                    &now,
                ],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_decisions_list(
        &self,
        namespace: &str,
        qtype: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DecisionSummary>> {
        let client = self.client().await?;
        let lim = limit.clamp(1, 500) as i64;
        let rows = if let Some(qt) = qtype {
            client
                .query(
                    "SELECT id, COALESCE(qtype,''), COALESCE(model,''), created_at,
                            COALESCE(state_sha256,''), COALESCE(request,'')
                     FROM decision
                     WHERE namespace = $1 AND qtype = $2
                     ORDER BY created_at DESC LIMIT $3",
                    &[&namespace, &qt, &lim],
                )
                .await
                .map_err(pg_err)?
        } else {
            client
                .query(
                    "SELECT id, COALESCE(qtype,''), COALESCE(model,''), created_at,
                            COALESCE(state_sha256,''), COALESCE(request,'')
                     FROM decision
                     WHERE namespace = $1
                     ORDER BY created_at DESC LIMIT $2",
                    &[&namespace, &lim],
                )
                .await
                .map_err(pg_err)?
        };
        Ok(rows
            .into_iter()
            .map(|r| DecisionSummary {
                id: r.get(0),
                qtype: r.get(1),
                model: r.get(2),
                created_at: r.get(3),
                state_sha256: r.get(4),
                request: r.get(5),
            })
            .collect())
    }

    pub(crate) async fn pg_decisions_for_node(
        &self,
        namespace: &str,
        node_id: &str,
        limit: usize,
    ) -> Result<Vec<DecisionSummary>> {
        let client = self.client().await?;
        let lim = limit.clamp(1, 200) as i64;
        let pattern = format!("%{node_id}%");
        let rows = client
            .query(
                "SELECT id, COALESCE(qtype,''), COALESCE(model,''), created_at,
                        COALESCE(state_sha256,''), COALESCE(request,'')
                 FROM decision
                 WHERE namespace = $1 AND request LIKE $2
                 ORDER BY created_at DESC LIMIT $3",
                &[&namespace, &pattern, &lim],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| DecisionSummary {
                id: r.get(0),
                qtype: r.get(1),
                model: r.get(2),
                created_at: r.get(3),
                state_sha256: r.get(4),
                request: r.get(5),
            })
            .collect())
    }

    pub(crate) async fn pg_get_decision(&self, id: &str) -> Result<Option<DecisionRecord>> {
        let client = self.client().await?;
        let row = client
            .query_opt(
                "SELECT id, namespace, COALESCE(qtype,''), COALESCE(state_sha256,''),
                        COALESCE(model,''), created_at, COALESCE(request,''), COALESCE(response,'')
                 FROM decision WHERE id = $1",
                &[&id],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.map(|r| DecisionRecord {
            id: r.get(0),
            namespace: r.get(1),
            qtype: r.get(2),
            state_sha256: r.get(3),
            model: r.get(4),
            created_at: r.get(5),
            request: r.get(6),
            response: r.get(7),
        }))
    }

    // ── Usage & Action Memory ────────────────────────────────────────────────

    pub(crate) fn pg_record_usage(&self, ids: &[String], channel: usize) {
        if ids.is_empty() || channel > CH_TAG {
            return;
        }
        if let Ok(mut buf) = self.usage.lock() {
            for id in ids {
                let entry = buf.nodes.entry(id.clone()).or_insert([0; 4]);
                entry[channel] += 1;
            }
        }
    }

    pub(crate) fn pg_record_edge_usage(&self, ids: &[String], channel: usize) {
        if ids.is_empty() || channel > CH_EDGE_JUDGE {
            return;
        }
        if let Ok(mut buf) = self.usage.lock() {
            for id in ids {
                let entry = buf.edges.entry(id.clone()).or_insert([0; 2]);
                entry[channel] += 1;
            }
        }
    }

    pub(crate) async fn pg_flush_usage(&self) {
        let (nodes, edges) = {
            let Ok(mut buf) = self.usage.lock() else {
                return;
            };
            (
                std::mem::take(&mut buf.nodes),
                std::mem::take(&mut buf.edges),
            )
        };
        if nodes.is_empty() && edges.is_empty() {
            return;
        }
        let Ok(client) = self.client().await else {
            return;
        };
        let now = now_utc_iso();
        for (nid, c) in nodes {
            let total = c[CH_RECALL] + c[CH_TRAVERSAL] + c[CH_JUDGE] + c[CH_TAG];
            let _ = client
                .execute(
                    "INSERT INTO node_usage(node_id, use_count, recall_hits, traversal_visits, judge_inclusions, tag_selections, first_used_at, last_used_at)
                     SELECT id, $2, $3, $4, $5, $6, $7, $7 FROM node WHERE id = $1
                     ON CONFLICT(node_id) DO UPDATE SET
                       use_count = node_usage.use_count + excluded.use_count,
                       recall_hits = node_usage.recall_hits + excluded.recall_hits,
                       traversal_visits = node_usage.traversal_visits + excluded.traversal_visits,
                       judge_inclusions = node_usage.judge_inclusions + excluded.judge_inclusions,
                       tag_selections = node_usage.tag_selections + excluded.tag_selections,
                       last_used_at = excluded.last_used_at",
                    &[&nid, &total, &c[CH_RECALL], &c[CH_TRAVERSAL], &c[CH_JUDGE], &c[CH_TAG], &now],
                )
                .await;
        }
        for (eid, c) in edges {
            let total = c[CH_EDGE_TRAVERSAL] + c[CH_EDGE_JUDGE];
            let _ = client
                .execute(
                    "INSERT INTO edge_usage(edge_id, use_count, traversal_visits, judge_inclusions, first_used_at, last_used_at)
                     SELECT id, $2, $3, $4, $5, $5 FROM edge WHERE id = $1
                     ON CONFLICT(edge_id) DO UPDATE SET
                       use_count = edge_usage.use_count + excluded.use_count,
                       traversal_visits = edge_usage.traversal_visits + excluded.traversal_visits,
                       judge_inclusions = edge_usage.judge_inclusions + excluded.judge_inclusions,
                       last_used_at = excluded.last_used_at",
                    &[&eid, &total, &c[CH_EDGE_TRAVERSAL], &c[CH_EDGE_JUDGE], &now],
                )
                .await;
        }
    }

    pub(crate) async fn pg_usage_for(&self, ids: &[String]) -> HashMap<String, (i64, f64)> {
        self.pg_flush_usage().await;
        if ids.is_empty() {
            return HashMap::new();
        }
        let Ok(client) = self.client().await else {
            return HashMap::new();
        };
        let Ok(rows) = client
            .query(
                "SELECT n.id, COALESCE(u.use_count, 0), n.created_at
                 FROM node n LEFT JOIN node_usage u ON u.node_id = n.id
                 WHERE n.id = ANY($1)",
                &[&ids],
            )
            .await
        else {
            return HashMap::new();
        };
        rows.into_iter()
            .map(|r| {
                let created: String = r.get(2);
                (r.get(0), (r.get(1), parse_age_days(&created)))
            })
            .collect()
    }

    pub(crate) async fn pg_node_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> HashMap<String, NodeUsage> {
        self.pg_flush_usage().await;
        if ids.is_empty() {
            return HashMap::new();
        }
        let Ok(client) = self.client().await else {
            return HashMap::new();
        };
        let Ok(rows) = client
            .query(
                "SELECT n.id, COALESCE(u.use_count,0), COALESCE(u.recall_hits,0),
                        COALESCE(u.traversal_visits,0), COALESCE(u.judge_inclusions,0),
                        COALESCE(u.tag_selections,0), u.first_used_at, u.last_used_at, n.created_at
                 FROM node n LEFT JOIN node_usage u ON u.node_id = n.id
                 WHERE n.namespace = $1 AND n.id = ANY($2)",
                &[&namespace, &ids],
            )
            .await
        else {
            return HashMap::new();
        };
        rows.into_iter()
            .map(|r| {
                let created: String = r.get(8);
                let age_days = parse_age_days(&created);
                (
                    r.get(0),
                    NodeUsage {
                        use_count: r.get(1),
                        recall_hits: r.get(2),
                        traversal_visits: r.get(3),
                        judge_inclusions: r.get(4),
                        tag_selections: r.get(5),
                        first_used_at: r.get(6),
                        last_used_at: r.get(7),
                        created_at: created,
                        age_days,
                    },
                )
            })
            .collect()
    }

    pub(crate) async fn pg_edge_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> HashMap<String, EdgeUsage> {
        self.pg_flush_usage().await;
        if ids.is_empty() {
            return HashMap::new();
        }
        let Ok(client) = self.client().await else {
            return HashMap::new();
        };
        let Ok(rows) = client
            .query(
                "SELECT e.id, COALESCE(u.use_count,0), COALESCE(u.traversal_visits,0),
                        COALESCE(u.judge_inclusions,0), u.first_used_at, u.last_used_at, e.created_at
                 FROM edge e LEFT JOIN edge_usage u ON u.edge_id = e.id
                 WHERE e.namespace = $1 AND e.id = ANY($2)",
                &[&namespace, &ids],
            )
            .await
        else {
            return HashMap::new();
        };
        rows.into_iter()
            .map(|r| {
                let created: String = r.get(6);
                let age_days = parse_age_days(&created);
                (
                    r.get(0),
                    EdgeUsage {
                        use_count: r.get(1),
                        traversal_visits: r.get(2),
                        judge_inclusions: r.get(3),
                        first_used_at: r.get(4),
                        last_used_at: r.get(5),
                        created_at: created,
                        age_days,
                    },
                )
            })
            .collect()
    }

    pub(crate) async fn pg_record_action(
        &self,
        query_embedding: &[f32],
        tag_ids: &[String],
    ) -> Result<()> {
        let client = self.client().await?;
        let id = Uuid::now_v7().to_string();
        let bytes = vec_to_bytes(query_embedding);
        let tags_json = serde_json::to_string(tag_ids).unwrap_or_else(|_| "[]".into());
        let now = now_utc_iso();
        client
            .execute(
                "INSERT INTO action_memory(id, query_embedding, tag_ids, use_count, last_used_at)
                 VALUES ($1, $2, $3, 1, $4)",
                &[&id, &bytes, &tags_json, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_action_suggestions(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Vec<(Vec<String>, f32)> {
        let Ok(client) = self.client().await else {
            return Vec::new();
        };
        let Ok(rows) = client
            .query(
                "SELECT query_embedding, tag_ids FROM action_memory
                 WHERE query_embedding IS NOT NULL",
                &[],
            )
            .await
        else {
            return Vec::new();
        };
        let mut scored: Vec<(Vec<String>, f32)> = rows
            .into_iter()
            .filter_map(|r| {
                let b: Vec<u8> = r.get(0);
                let t: String = r.get(1);
                let v = bytes_to_vec(&b);
                let sim = cosine_similarity(query_embedding, &v);
                let tags: Vec<String> = serde_json::from_str(&t).ok()?;
                Some((tags, sim))
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(k);
        scored
    }

    // ── Store & Namespace Introspection ──────────────────────────────────────

    pub(crate) async fn pg_namespaces(&self) -> Result<Vec<String>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT DISTINCT namespace FROM node WHERE deleted_at IS NULL
                 UNION
                 SELECT DISTINCT namespace FROM layer_meta
                 ORDER BY namespace ASC",
                &[],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.into_iter().map(|r| r.get(0)).collect())
    }

    pub(crate) async fn pg_primary_namespace(&self) -> Result<Option<String>> {
        let client = self.client().await?;
        let row = client
            .query_opt(
                "SELECT namespace FROM node WHERE deleted_at IS NULL
                 GROUP BY namespace ORDER BY COUNT(*) DESC, namespace ASC LIMIT 1",
                &[],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.map(|r| r.get(0)))
    }

    pub(crate) async fn pg_meta_all(&self) -> Result<BTreeMap<String, String>> {
        let client = self.client().await?;
        let rows = client
            .query("SELECT key, value FROM meta ORDER BY key ASC", &[])
            .await
            .map_err(pg_err)?;
        Ok(rows.into_iter().map(|r| (r.get(0), r.get(1))).collect())
    }

    pub(crate) async fn pg_namespace_stats(&self, namespace: &str) -> Result<NamespaceStats> {
        let client = self.client().await?;
        let mut st = NamespaceStats::default();

        for r in client
            .query(
                "SELECT kind, COUNT(*) FROM node
                 WHERE namespace = $1 AND deleted_at IS NULL
                 GROUP BY kind",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
        {
            let k: String = r.get(0);
            let cnt: i64 = r.get(1);
            st.nodes_by_kind.insert(k.clone(), cnt);
            match k.as_str() {
                "relation" => st.relation_nodes = cnt,
                "label" => st.label_tags = cnt,
                "summary" => {}
                _ => st.content_nodes += cnt,
            }
        }

        for r in client
            .query(
                "SELECT e.status, COUNT(*) FROM edge e
                 JOIN node ns ON ns.id = e.src AND ns.deleted_at IS NULL
                 JOIN node nd ON nd.id = e.dst AND nd.deleted_at IS NULL
                 WHERE e.namespace = $1
                 GROUP BY e.status",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
        {
            let s: String = r.get(0);
            let cnt: i64 = r.get(1);
            st.edges_by_status.insert(s.clone(), cnt);
            match s.as_str() {
                "confirmed" => st.confirmed_edges = cnt,
                "tentative" => st.tentative_edges = cnt,
                "proposed" => st.proposed_edges = cnt,
                "rejected" => st.rejected_edges = cnt,
                "superseded" => st.superseded_edges = cnt,
                _ => {}
            }
        }

        st.unjudged_edges = client
            .query_one(
                "SELECT COUNT(*) FROM edge e
                 JOIN node ns ON ns.id = e.src AND ns.deleted_at IS NULL
                 JOIN node nd ON nd.id = e.dst AND nd.deleted_at IS NULL
                 WHERE e.namespace = $1 AND e.status = 'proposed' AND e.judge_p IS NULL",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
            .get(0);

        st.untagged_relations = client
            .query_one(
                "SELECT COUNT(*) FROM node n
                 WHERE n.namespace = $1 AND n.kind = 'relation' AND n.deleted_at IS NULL
                   AND NOT EXISTS (SELECT 1 FROM node_label nl WHERE nl.node_id = n.id AND nl.namespace = n.namespace)",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
            .get(0);

        st.aliases = client
            .query_one(
                "SELECT COUNT(*) FROM relation_alias a JOIN node n ON n.id = a.alias_id WHERE n.namespace = $1",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
            .get(0);

        st.inverses = client
            .query_one(
                "SELECT COUNT(*) FROM relation_inverse i JOIN node n ON n.id = i.rel_a WHERE n.namespace = $1",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
            .get(0);

        st.total_contradictions = client
            .query_one(
                "SELECT COUNT(*) FROM contradiction c JOIN edge e ON e.id = c.edge_a WHERE e.namespace = $1",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
            .get(0);

        st.open_contradictions = client
            .query_one(
                "SELECT COUNT(*) FROM contradiction c JOIN edge e ON e.id = c.edge_a WHERE e.namespace = $1 AND c.resolved = 0",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
            .get(0);

        st.variant_links = client
            .query_one(
                "SELECT COUNT(*) FROM edge_resolved e JOIN node r ON r.id = e.rel_id
                 WHERE e.namespace = $1 AND LOWER(r.label) IN ('variant_of', 'alias_of')
                   AND e.status IN ('confirmed', 'tentative', 'proposed')",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
            .get(0);

        st.decisions = client
            .query_one(
                "SELECT COUNT(*) FROM decision WHERE namespace = $1",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
            .get(0);

        st.sources = client
            .query_one(
                "SELECT COUNT(DISTINCT s.id) FROM source s
                 WHERE EXISTS (SELECT 1 FROM node n WHERE n.namespace = $1 AND n.source_id = s.id AND n.deleted_at IS NULL)
                    OR EXISTS (SELECT 1 FROM mention m JOIN node n ON n.id = m.node_id WHERE n.namespace = $1 AND m.source_id = s.id AND n.deleted_at IS NULL)
                    OR EXISTS (SELECT 1 FROM edge_evidence ee JOIN edge e ON e.id = ee.edge_id WHERE e.namespace = $1 AND ee.source_id = s.id)",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
            .get(0);

        Ok(st)
    }

    pub(crate) async fn pg_global_usage_summary(
        &self,
        top_limit: usize,
    ) -> Result<GlobalUsageSummary> {
        self.pg_flush_usage().await;
        let client = self.client().await?;
        let total_nodes: i64 = client
            .query_one("SELECT COUNT(*) FROM node WHERE deleted_at IS NULL", &[])
            .await
            .map_err(pg_err)?
            .get(0);
        let agg = client
            .query_one(
                "SELECT COALESCE(SUM(use_count), 0)::bigint, COALESCE(MAX(use_count), 0)::bigint FROM node_usage",
                &[],
            )
            .await
            .map_err(pg_err)?;
        let lim = top_limit.clamp(1, 200) as i64;
        let top_nodes = client
            .query(
                "SELECT n.id, n.label, u.use_count, u.recall_hits, u.traversal_visits, u.judge_inclusions
                 FROM node_usage u JOIN node n ON n.id = u.node_id
                 WHERE n.deleted_at IS NULL
                 ORDER BY u.use_count DESC, n.label ASC
                 LIMIT $1",
                &[&lim],
            )
            .await
            .map_err(pg_err)?
            .into_iter()
            .map(|r| GlobalUsageRow {
                id: r.get(0),
                label: r.get(1),
                use_count: r.get(2),
                recall_hits: r.get(3),
                traversal_visits: r.get(4),
                judge_inclusions: r.get(5),
            })
            .collect();
        Ok(GlobalUsageSummary {
            total_nodes,
            usage_total: agg.get(0),
            usage_max: agg.get(1),
            top_nodes,
        })
    }
}
