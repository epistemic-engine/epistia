//! PostgreSQL node CRUD, soft-delete/restore, atomic `apply_batch`, `JSONB` `query_nodes`,
//! and `pgvector` vector operations.

use pgvector::Vector;
use serde_json::{json, Value};
use tokio_postgres::types::ToSql;
use tokio_postgres::Transaction;
use uuid::Uuid;

use crate::error::{Error, Result};
use crate::model::{
    normalize_layer_name, validate_prop_path, validate_props_object, BatchOp, BatchReport,
    CommunityEdge, EdgeRow, Node, NodeFilter, NodeOrder, NodeSummary, NodeUpdate, PropFilter,
    PropsPatch, RestoreOutcome, SlugPatch,
};
use crate::temporal::{normalize_optional_timestamp, now_utc_iso};

use super::{edge_from_row, node_from_row, normalize_label, pg_err, rfc7396_merge_patch, PostgresStore};

const NODE_COLS: &str =
    "id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at";

fn prop_path_segments(path: &str) -> Result<Vec<String>> {
    // Validate with the canonical path validator, then return clean key segments
    // for PostgreSQL `props #> text[]` (without the SQLite `$.` prefix or quotes).
    let _ = validate_prop_path(path)?;
    let raw = path.trim();
    let trimmed = raw
        .strip_prefix("$.")
        .or_else(|| raw.strip_prefix('$'))
        .unwrap_or(raw);
    Ok(trimmed.split('.').map(String::from).collect())
}

enum PgParam {
    Text(String),
    TextVec(Vec<String>),
    Json(Value),
    JsonVec(Vec<Value>),
}

impl PgParam {
    fn as_tosql(&self) -> &(dyn ToSql + Sync) {
        match self {
            PgParam::Text(s) => s,
            PgParam::TextVec(v) => v,
            PgParam::Json(j) => j,
            PgParam::JsonVec(v) => v,
        }
    }
}

fn build_node_filter_where_pg(
    namespace: &str,
    filter: &NodeFilter,
) -> Result<(String, Vec<PgParam>)> {
    let mut clauses: Vec<String> = vec!["namespace = $1".to_string()];
    let mut params: Vec<PgParam> = vec![PgParam::Text(namespace.to_string())];

    if filter.only_deleted {
        clauses.push("deleted_at IS NOT NULL".to_string());
    } else if !filter.include_deleted {
        clauses.push("deleted_at IS NULL".to_string());
    }

    let push = |params: &mut Vec<PgParam>, p: PgParam| -> String {
        params.push(p);
        format!("${}", params.len())
    };

    // Merge `kind` and `kinds`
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
    if has_explicit_kinds {
        if norm_kinds.is_empty() {
            clauses.push("FALSE".to_string());
        } else {
            let ph = push(&mut params, PgParam::TextVec(norm_kinds));
            clauses.push(format!("LOWER(kind) = ANY({ph})"));
        }
    } else if !filter.include_metanodes {
        clauses.push("kind NOT IN ('relation', 'label', 'summary')".to_string());
    }

    if let Some(layers) = &filter.layers {
        let norm_layers: Vec<String> = layers
            .iter()
            .filter_map(|l| normalize_layer_name(l).ok())
            .collect();
        if norm_layers.is_empty() {
            clauses.push("FALSE".to_string());
        } else {
            let ph = push(&mut params, PgParam::TextVec(norm_layers));
            clauses.push(format!("layer = ANY({ph})"));
        }
    }

    if let Some(prefix) = &filter.slug_prefix {
        let escaped = prefix
            .replace('\\', "\\\\")
            .replace('%', "\\%")
            .replace('_', "\\_");
        let ph = push(&mut params, PgParam::Text(format!("{escaped}%")));
        clauses.push(format!("slug LIKE {ph} ESCAPE '\\'"));
    }

    for pred in &filter.props {
        match pred {
            PropFilter::Exists(path) => {
                let p_ph = push(&mut params, PgParam::TextVec(prop_path_segments(path)?));
                clauses.push(format!(
                    "(props #> {p_ph}) IS NOT NULL AND jsonb_typeof(props #> {p_ph}) <> 'null'"
                ));
            }
            PropFilter::Eq(path, val) => {
                let p_ph = push(&mut params, PgParam::TextVec(prop_path_segments(path)?));
                if val.is_null() {
                    clauses.push(format!(
                        "((props #> {p_ph}) IS NULL OR jsonb_typeof(props #> {p_ph}) = 'null')"
                    ));
                } else {
                    let v_ph = push(&mut params, PgParam::Json(val.clone()));
                    clauses.push(format!("(props #> {p_ph}) = {v_ph}"));
                }
            }
            PropFilter::Ne(path, val) => {
                let p_ph = push(&mut params, PgParam::TextVec(prop_path_segments(path)?));
                if val.is_null() {
                    clauses.push(format!(
                        "((props #> {p_ph}) IS NOT NULL AND jsonb_typeof(props #> {p_ph}) <> 'null')"
                    ));
                } else {
                    let v_ph = push(&mut params, PgParam::Json(val.clone()));
                    clauses.push(format!(
                        "((props #> {p_ph}) IS NULL OR (props #> {p_ph}) <> {v_ph})"
                    ));
                }
            }
            PropFilter::In(path, vals) => {
                if vals.is_empty() {
                    clauses.push("FALSE".to_string());
                } else {
                    let p_ph = push(&mut params, PgParam::TextVec(prop_path_segments(path)?));
                    let v_ph = push(&mut params, PgParam::JsonVec(vals.clone()));
                    clauses.push(format!("(props #> {p_ph}) = ANY({v_ph})"));
                }
            }
            PropFilter::NotIn(path, vals) => {
                if vals.is_empty() {
                    clauses.push("TRUE".to_string());
                } else {
                    let p_ph = push(&mut params, PgParam::TextVec(prop_path_segments(path)?));
                    let has_null = vals.iter().any(Value::is_null);
                    let non_null: Vec<Value> =
                        vals.iter().filter(|v| !v.is_null()).cloned().collect();
                    if has_null {
                        if non_null.is_empty() {
                            clauses.push(format!(
                                "((props #> {p_ph}) IS NOT NULL AND jsonb_typeof(props #> {p_ph}) <> 'null')"
                            ));
                        } else {
                            let v_ph = push(&mut params, PgParam::JsonVec(non_null));
                            clauses.push(format!(
                                "((props #> {p_ph}) IS NOT NULL AND jsonb_typeof(props #> {p_ph}) <> 'null' AND NOT ((props #> {p_ph}) = ANY({v_ph})))"
                            ));
                        }
                    } else {
                        let v_ph = push(&mut params, PgParam::JsonVec(non_null));
                        clauses.push(format!(
                            "((props #> {p_ph}) IS NULL OR jsonb_typeof(props #> {p_ph}) = 'null' OR NOT ((props #> {p_ph}) = ANY({v_ph})))"
                        ));
                    }
                }
            }
            PropFilter::Gte(path, val)
            | PropFilter::Lte(path, val)
            | PropFilter::Gt(path, val)
            | PropFilter::Lt(path, val) => {
                let op = match pred {
                    PropFilter::Gte(_, _) => ">=",
                    PropFilter::Lte(_, _) => "<=",
                    PropFilter::Gt(_, _) => ">",
                    PropFilter::Lt(_, _) => "<",
                    _ => unreachable!(),
                };
                let p_ph = push(&mut params, PgParam::TextVec(prop_path_segments(path)?));
                let v_ph = push(&mut params, PgParam::Json(val.clone()));
                clauses.push(format!(
                    "((props #> {p_ph}) IS NOT NULL AND jsonb_typeof(props #> {p_ph}) = jsonb_typeof({v_ph}) AND (props #> {p_ph}) {op} {v_ph})"
                ));
            }
            PropFilter::MissingOrEq(path, val) => {
                let p_ph = push(&mut params, PgParam::TextVec(prop_path_segments(path)?));
                if val.is_null() {
                    clauses.push(format!(
                        "((props #> {p_ph}) IS NULL OR jsonb_typeof(props #> {p_ph}) = 'null')"
                    ));
                } else {
                    let v_ph = push(&mut params, PgParam::Json(val.clone()));
                    clauses.push(format!(
                        "((props #> {p_ph}) IS NULL OR jsonb_typeof(props #> {p_ph}) = 'null' OR (props #> {p_ph}) = {v_ph})"
                    ));
                }
            }
            PropFilter::MissingOrLte(path, val) => {
                let p_ph = push(&mut params, PgParam::TextVec(prop_path_segments(path)?));
                let v_ph = push(&mut params, PgParam::Json(val.clone()));
                clauses.push(format!(
                    "((props #> {p_ph}) IS NULL OR jsonb_typeof(props #> {p_ph}) = 'null' OR (jsonb_typeof(props #> {p_ph}) = jsonb_typeof({v_ph}) AND (props #> {p_ph}) <= {v_ph}))"
                ));
            }
            PropFilter::MissingOrGt(path, val) => {
                let p_ph = push(&mut params, PgParam::TextVec(prop_path_segments(path)?));
                let v_ph = push(&mut params, PgParam::Json(val.clone()));
                clauses.push(format!(
                    "((props #> {p_ph}) IS NULL OR jsonb_typeof(props #> {p_ph}) = 'null' OR (jsonb_typeof(props #> {p_ph}) = jsonb_typeof({v_ph}) AND (props #> {p_ph}) > {v_ph}))"
                ));
            }
        }
    }

    Ok((clauses.join(" AND "), params))
}

async fn insert_node_tx(
    tx: &Transaction<'_>,
    namespace: &str,
    node: Node,
    embedding: Option<&[f32]>,
    has_vec: bool,
) -> Result<String> {
    if let Some(p) = &node.props {
        validate_props_object(p)?;
    }
    let layer = normalize_layer_name(&node.layer)?;
    let id = node.id.unwrap_or_else(|| Uuid::now_v7().to_string());
    let now = now_utc_iso();

    tx.execute(
        "INSERT INTO node(id, namespace, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, created_at, updated_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $12)",
        &[
            &id,
            &namespace,
            &node.kind,
            &node.label,
            &node.slug,
            &node.body,
            &node.confidence,
            &node.source_id,
            &layer,
            &node.props,
            &node.deleted_at,
            &now,
        ],
    )
    .await
    .map_err(pg_err)?;

    if let Some(vec) = embedding {
        if has_vec && node.deleted_at.is_none() {
            let v = Vector::from(vec.to_vec());
            tx.execute(
                "INSERT INTO node_vec(node_id, namespace, kind, embedding)
                 VALUES ($1, $2, $3, $4)
                 ON CONFLICT(node_id) DO UPDATE SET namespace = excluded.namespace, kind = excluded.kind, embedding = excluded.embedding",
                &[&id, &namespace, &node.kind, &v],
            )
            .await
            .map_err(pg_err)?;
        }
    }
    Ok(id)
}

async fn update_node_tx(
    tx: &Transaction<'_>,
    namespace: &str,
    id: &str,
    u: &NodeUpdate,
    embedding: Option<&[f32]>,
    has_vec: bool,
) -> Result<bool> {
    let existing = tx
        .query_opt(
            &format!("SELECT {NODE_COLS} FROM node WHERE id = $1 AND namespace = $2"),
            &[&id, &namespace],
        )
        .await
        .map_err(pg_err)?;
    let Some(row) = existing else {
        return Ok(false);
    };
    let cur = node_from_row(&row);
    let new_label = u.label.clone().unwrap_or(cur.label);
    let new_body = u.body.clone().unwrap_or(cur.body);
    let new_kind = u.kind.clone().unwrap_or(cur.kind);
    let new_slug = match &u.slug {
        SlugPatch::Keep => cur.slug,
        SlugPatch::Set(s) => Some(s.clone()),
        SlugPatch::Clear => None,
    };
    let new_props = match &u.props {
        None => cur.props,
        Some(PropsPatch::Replace(None)) => None,
        Some(PropsPatch::Replace(Some(v))) => {
            validate_props_object(v)?;
            Some(v.clone())
        }
        Some(PropsPatch::Merge(patch)) => {
            validate_props_object(patch)?;
            let mut base = cur
                .props
                .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
            rfc7396_merge_patch(&mut base, patch.clone());
            Some(base)
        }
    };
    let now = now_utc_iso();

    tx.execute(
        "UPDATE node SET label = $1, body = $2, kind = $3, slug = $4, props = $5, updated_at = $6
         WHERE id = $7 AND namespace = $8",
        &[
            &new_label,
            &new_body,
            &new_kind,
            &new_slug,
            &new_props,
            &now,
            &id,
            &namespace,
        ],
    )
    .await
    .map_err(pg_err)?;

    if has_vec {
        if let Some(vec) = embedding {
            if cur.deleted_at.is_none() {
                let v = Vector::from(vec.to_vec());
                tx.execute(
                    "INSERT INTO node_vec(node_id, namespace, kind, embedding)
                     VALUES ($1, $2, $3, $4)
                     ON CONFLICT(node_id) DO UPDATE SET kind = excluded.kind, embedding = excluded.embedding",
                    &[&id, &namespace, &new_kind, &v],
                )
                .await
                .map_err(pg_err)?;
            }
        } else if u.kind.is_some() {
            let _ = tx
                .execute(
                    "UPDATE node_vec SET kind = $1 WHERE node_id = $2",
                    &[&new_kind, &id],
                )
                .await;
        }
    }

    Ok(true)
}

async fn soft_delete_node_tx(
    tx: &Transaction<'_>,
    namespace: &str,
    id: &str,
    has_vec: bool,
) -> Result<bool> {
    let now = now_utc_iso();
    let n = tx
        .execute(
            "UPDATE node SET deleted_at = $1, updated_at = $1
             WHERE id = $2 AND namespace = $3 AND deleted_at IS NULL",
            &[&now, &id, &namespace],
        )
        .await
        .map_err(pg_err)?;
    if n > 0 && has_vec {
        tx.execute("DELETE FROM node_vec WHERE node_id = $1", &[&id])
            .await
            .map_err(pg_err)?;
    }
    Ok(n > 0)
}

async fn restore_node_tx(
    tx: &Transaction<'_>,
    namespace: &str,
    id: &str,
) -> Result<RestoreOutcome> {
    let row = tx
        .query_opt(
            "SELECT slug, deleted_at FROM node WHERE id = $1 AND namespace = $2",
            &[&id, &namespace],
        )
        .await
        .map_err(pg_err)?;
    let Some(r) = row else {
        return Ok(RestoreOutcome {
            restored: false,
            already_active: false,
            cleared_conflicting_slug: None,
            slug: None,
            note: None,
        });
    };
    let orig_slug: Option<String> = r.get(0);
    let deleted_at: Option<String> = r.get(1);
    if deleted_at.is_none() {
        return Ok(RestoreOutcome {
            restored: false,
            already_active: true,
            cleared_conflicting_slug: None,
            slug: orig_slug,
            note: None,
        });
    }

    let mut final_slug = orig_slug.clone();
    let mut cleared_conflict: Option<String> = None;
    let mut note: Option<String> = None;

    if let Some(ref s) = orig_slug {
        let taken: bool = tx
            .query_one(
                "SELECT EXISTS(
                    SELECT 1 FROM node
                    WHERE namespace = $1 AND slug = $2 AND deleted_at IS NULL AND id <> $3
                 )",
                &[&namespace, s, &id],
            )
            .await
            .map_err(pg_err)?
            .get(0);
        if taken {
            final_slug = None;
            cleared_conflict = Some(s.clone());
            note = Some(format!(
                "Restored node {id}, but cleared original slug '{s}' because another active node now uses it."
            ));
        }
    }

    let now = now_utc_iso();
    tx.execute(
        "UPDATE node SET deleted_at = NULL, slug = $1, updated_at = $2
         WHERE id = $3 AND namespace = $4",
        &[&final_slug, &now, &id, &namespace],
    )
    .await
    .map_err(pg_err)?;

    Ok(RestoreOutcome {
        restored: true,
        already_active: false,
        cleared_conflicting_slug: cleared_conflict,
        slug: final_slug,
        note,
    })
}

impl PostgresStore {
    pub(crate) async fn pg_add_node(&self, namespace: &str, node: Node) -> Result<String> {
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let id = insert_node_tx(&tx, namespace, node, None, false).await?;
        tx.commit().await.map_err(pg_err)?;
        Ok(id)
    }

    pub(crate) async fn pg_add_nodes_with_vectors(
        &self,
        namespace: &str,
        items: Vec<(Node, Option<Vec<f32>>)>,
    ) -> Result<Vec<String>> {
        if let Some(dim) = items.iter().find_map(|(_, v)| v.as_ref().map(|x| x.len())) {
            self.ensure_node_vec(dim).await?;
        }
        let has_vec = self.has_node_vec_table().await;
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let mut ids = Vec::with_capacity(items.len());
        for (node, vec_opt) in items {
            let id = insert_node_tx(&tx, namespace, node, vec_opt.as_deref(), has_vec).await?;
            ids.push(id);
        }
        tx.commit().await.map_err(pg_err)?;
        Ok(ids)
    }

    pub(crate) async fn pg_get_node(&self, namespace: &str, id: &str) -> Result<Option<Node>> {
        let client = self.client().await?;
        let row = client
            .query_opt(
                &format!("SELECT {NODE_COLS} FROM node WHERE id = $1 AND namespace = $2"),
                &[&id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.as_ref().map(node_from_row))
    }

    pub(crate) async fn pg_get_node_by_slug(
        &self,
        namespace: &str,
        slug: &str,
    ) -> Result<Option<Node>> {
        let client = self.client().await?;
        let row = client
            .query_opt(
                &format!(
                    "SELECT {NODE_COLS} FROM node
                     WHERE namespace = $1 AND slug = $2 AND deleted_at IS NULL"
                ),
                &[&namespace, &slug],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.as_ref().map(node_from_row))
    }

    pub(crate) async fn pg_node_exists(&self, namespace: &str, id: &str) -> Result<bool> {
        let client = self.client().await?;
        let exists: bool = client
            .query_one(
                "SELECT EXISTS(SELECT 1 FROM node WHERE id = $1 AND namespace = $2)",
                &[&id, &namespace],
            )
            .await
            .map_err(pg_err)?
            .get(0);
        Ok(exists)
    }

    pub(crate) async fn pg_nodes_by_ids(&self, namespace: &str, ids: &[String]) -> Result<Vec<Node>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let client = self.client().await?;
        let rows = client
            .query(
                &format!(
                    "SELECT {NODE_COLS} FROM node
                     WHERE namespace = $1 AND id = ANY($2)"
                ),
                &[&namespace, &ids],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.iter().map(node_from_row).collect())
    }

    pub(crate) async fn pg_update_node_with_vector(
        &self,
        namespace: &str,
        id: &str,
        u: &NodeUpdate,
        embedding: Option<&[f32]>,
    ) -> Result<bool> {
        if let Some(vec) = embedding {
            self.ensure_node_vec(vec.len()).await?;
        }
        let has_vec = self.has_node_vec_table().await;
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let updated = update_node_tx(&tx, namespace, id, u, embedding, has_vec).await?;
        tx.commit().await.map_err(pg_err)?;
        Ok(updated)
    }

    pub(crate) async fn pg_delete_node(&self, namespace: &str, id: &str) -> Result<()> {
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        tx.execute(
            "DELETE FROM edge WHERE namespace = $1 AND (src = $2 OR dst = $2 OR rel_id = $2)",
            &[&namespace, &id],
        )
        .await
        .map_err(pg_err)?;
        tx.execute(
            "DELETE FROM node WHERE namespace = $1 AND id = $2",
            &[&namespace, &id],
        )
        .await
        .map_err(pg_err)?;
        tx.commit().await.map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_soft_delete_node(&self, namespace: &str, id: &str) -> Result<bool> {
        let has_vec = self.has_node_vec_table().await;
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let ok = soft_delete_node_tx(&tx, namespace, id, has_vec).await?;
        tx.commit().await.map_err(pg_err)?;
        Ok(ok)
    }

    pub(crate) async fn pg_restore_node(&self, namespace: &str, id: &str) -> Result<RestoreOutcome> {
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let out = restore_node_tx(&tx, namespace, id).await?;
        tx.commit().await.map_err(pg_err)?;
        Ok(out)
    }

    pub(crate) async fn pg_apply_batch(
        &self,
        namespace: &str,
        ops: Vec<BatchOp>,
    ) -> Result<BatchReport> {
        if let Some(dim) = ops.iter().find_map(|op| match op {
            BatchOp::CreateNode { embedding, .. } | BatchOp::UpdateNode { embedding, .. } => {
                embedding.as_ref().map(|v| v.len())
            }
            _ => None,
        }) {
            self.ensure_node_vec(dim).await?;
        }
        let has_vec = self.has_node_vec_table().await;
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let mut report = BatchReport::default();

        for op in ops {
            match op {
                BatchOp::CreateNode { node, embedding } => {
                    let id = insert_node_tx(&tx, namespace, node, embedding.as_deref(), has_vec)
                        .await?;
                    report.created_node_ids.push(id);
                }
                BatchOp::UpdateNode {
                    id,
                    update,
                    embedding,
                } => {
                    let ok =
                        update_node_tx(&tx, namespace, &id, &update, embedding.as_deref(), has_vec)
                            .await?;
                    if !ok {
                        return Err(Error::Other(format!(
                            "apply_batch: UpdateNode target {id} not found in namespace {namespace}"
                        )));
                    }
                    report.updated_node_ids.push(id);
                }
                BatchOp::SoftDeleteNode { id } => {
                    let exists: bool = tx
                        .query_one(
                            "SELECT EXISTS(SELECT 1 FROM node WHERE id = $1 AND namespace = $2)",
                            &[&id, &namespace],
                        )
                        .await
                        .map_err(pg_err)?
                        .get(0);
                    if !exists {
                        return Err(Error::Other(format!(
                            "apply_batch: SoftDeleteNode target {id} not found in namespace {namespace}"
                        )));
                    }
                    if soft_delete_node_tx(&tx, namespace, &id, has_vec).await? {
                        report.soft_deleted_node_ids.push(id);
                    }
                }
                BatchOp::RestoreNode { id } => {
                    let outcome = restore_node_tx(&tx, namespace, &id).await?;
                    if !outcome.restored && !outcome.already_active {
                        return Err(Error::Other(format!(
                            "apply_batch: RestoreNode target {id} not found in namespace {namespace}"
                        )));
                    }
                    if outcome.restored {
                        report.restored_node_ids.push(id);
                    }
                    if let Some(n) = outcome.note {
                        report.notes.push(n);
                    }
                }
                BatchOp::AddEdge { edge } => {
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
                    tx.execute(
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
                    report.added_edge_ids.push(id);
                }
                BatchOp::SetEdgeStatus {
                    edge_id,
                    status,
                    reason,
                } => {
                    let cur: Option<Option<String>> = tx
                        .query_opt(
                            "SELECT evidence FROM edge WHERE id = $1 AND namespace = $2",
                            &[&edge_id, &namespace],
                        )
                        .await
                        .map_err(pg_err)?
                        .map(|r| r.get(0));
                    let Some(ev_raw) = cur else {
                        return Err(Error::Other(format!(
                            "apply_batch: SetEdgeStatus target {edge_id} not found in namespace {namespace}"
                        )));
                    };
                    let new_ev = if let Some(r_txt) = reason {
                        let mut obj = ev_raw
                            .as_deref()
                            .and_then(|s| serde_json::from_str::<Value>(s).ok())
                            .filter(|v| v.is_object())
                            .unwrap_or_else(|| json!({}));
                        obj["batch_status_change"] = json!({
                            "status": status.as_str(),
                            "reason": r_txt,
                            "at": now_utc_iso(),
                        });
                        Some(obj.to_string())
                    } else {
                        ev_raw
                    };
                    let st = status.as_str();
                    tx.execute(
                        "UPDATE edge SET status = $1, evidence = $2 WHERE id = $3 AND namespace = $4",
                        &[&st, &new_ev, &edge_id, &namespace],
                    )
                    .await
                    .map_err(pg_err)?;
                    report.updated_edge_ids.push(edge_id);
                }
            }
        }

        tx.commit().await.map_err(pg_err)?;
        Ok(report)
    }

    pub(crate) async fn pg_edges_for_nodes_raw(
        &self,
        namespace: &str,
        node_ids: &[String],
        extra_edge_ids: &[String],
    ) -> Result<Vec<EdgeRow>> {
        if node_ids.is_empty() && extra_edge_ids.is_empty() {
            return Ok(Vec::new());
        }
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer
                 FROM edge
                 WHERE namespace = $1
                   AND (src = ANY($2) OR dst = ANY($2) OR id = ANY($3))
                 ORDER BY id ASC",
                &[&namespace, &node_ids, &extra_edge_ids],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.iter().map(edge_from_row).collect())
    }

    pub(crate) async fn pg_upsert_vector(
        &self,
        namespace: &str,
        id: &str,
        embedding: &[f32],
    ) -> Result<()> {
        self.ensure_node_vec(embedding.len()).await?;
        let client = self.client().await?;
        let row = client
            .query_opt(
                "SELECT kind, deleted_at FROM node WHERE id = $1 AND namespace = $2",
                &[&id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        let Some(r) = row else {
            return Err(Error::Other(format!(
                "upsert_vector: node {id} not found in namespace {namespace}"
            )));
        };
        let kind: String = r.get(0);
        let deleted_at: Option<String> = r.get(1);
        if deleted_at.is_some() {
            return Ok(());
        }
        let v = Vector::from(embedding.to_vec());
        client
            .execute(
                "INSERT INTO node_vec(node_id, namespace, kind, embedding)
                 VALUES ($1, $2, $3, $4)
                 ON CONFLICT(node_id) DO UPDATE SET namespace = excluded.namespace, kind = excluded.kind, embedding = excluded.embedding",
                &[&id, &namespace, &kind, &v],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_set_embedder(&self, model: &str, dim: usize) -> Result<()> {
        let client = self.client().await?;
        let stored_model: Option<String> = client
            .query_opt("SELECT value FROM meta WHERE key = 'embedding_model'", &[])
            .await
            .map_err(pg_err)?
            .map(|r| r.get(0));
        let stored_dim: Option<String> = client
            .query_opt("SELECT value FROM meta WHERE key = 'embedding_dim'", &[])
            .await
            .map_err(pg_err)?
            .map(|r| r.get(0));

        if let (Some(sm), Some(sd)) = (&stored_model, &stored_dim) {
            if sm != model || sd != &dim.to_string() {
                return Err(Error::EmbedderMismatch {
                    stored_model: sm.clone(),
                    stored_dim: sd.clone(),
                    model: model.to_string(),
                    dim,
                });
            }
        } else {
            let dim_s = dim.to_string();
            client
                .execute(
                    "INSERT INTO meta(key, value) VALUES ('embedding_model', $1)
                     ON CONFLICT(key) DO NOTHING",
                    &[&model],
                )
                .await
                .map_err(pg_err)?;
            client
                .execute(
                    "INSERT INTO meta(key, value) VALUES ('embedding_dim', $1)
                     ON CONFLICT(key) DO NOTHING",
                    &[&dim_s],
                )
                .await
                .map_err(pg_err)?;
        }
        self.ensure_node_vec(dim).await
    }

    pub(crate) async fn pg_find_relation_node(
        &self,
        namespace: &str,
        label: &str,
        body: Option<&str>,
    ) -> Result<Option<String>> {
        let client = self.client().await?;
        let norm = normalize_label(label);
        let rows = client
            .query(
                "SELECT id, label, body FROM node
                 WHERE namespace = $1 AND kind = 'relation' AND deleted_at IS NULL",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        for r in rows {
            let id: String = r.get(0);
            let lbl: String = r.get(1);
            let b: String = r.get(2);
            if normalize_label(&lbl) == norm {
                match body {
                    Some(target_b) if normalize_label(&b) == normalize_label(target_b) => {
                        return Ok(Some(id));
                    }
                    None => return Ok(Some(id)),
                    _ => {}
                }
            }
        }
        Ok(None)
    }

    pub(crate) async fn pg_find_content_node_by_label(
        &self,
        namespace: &str,
        label: &str,
        preferred_kind: Option<&str>,
    ) -> Result<Option<String>> {
        let client = self.client().await?;
        let norm = normalize_label(label);
        let rows = client
            .query(
                "SELECT id, kind, label FROM node
                 WHERE namespace = $1
                   AND kind NOT IN ('relation', 'label', 'summary')
                   AND deleted_at IS NULL",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        let mut fallback: Option<String> = None;
        for r in rows {
            let id: String = r.get(0);
            let k: String = r.get(1);
            let lbl: String = r.get(2);
            if normalize_label(&lbl) == norm {
                if let Some(pk) = preferred_kind {
                    if k.eq_ignore_ascii_case(pk) {
                        return Ok(Some(id));
                    }
                } else {
                    return Ok(Some(id));
                }
                if fallback.is_none() {
                    fallback = Some(id);
                }
            }
        }
        Ok(fallback)
    }

    pub(crate) async fn pg_find_relation_by_label(
        &self,
        namespace: &str,
        label: &str,
    ) -> Result<Option<String>> {
        self.pg_find_relation_node(namespace, label, None).await
    }

    pub(crate) async fn pg_find_relation_body_by_label(
        &self,
        namespace: &str,
        rel_label: &str,
    ) -> Result<Option<String>> {
        let client = self.client().await?;
        let norm = normalize_label(rel_label);
        let rows = client
            .query(
                "SELECT label, body FROM node
                 WHERE namespace = $1 AND kind = 'relation' AND deleted_at IS NULL",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        for r in rows {
            let lbl: String = r.get(0);
            let body: String = r.get(1);
            if normalize_label(&lbl) == norm && !body.trim().is_empty() {
                return Ok(Some(body));
            }
        }
        Ok(None)
    }

    pub(crate) async fn pg_find_similar_relation_same_label(
        &self,
        namespace: &str,
        rel_label: &str,
        query_vec: &[f32],
        min_cosine: f32,
    ) -> Result<Option<(String, f32)>> {
        if !self.has_node_vec_table().await {
            return Ok(None);
        }
        let client = self.client().await?;
        let qv = Vector::from(query_vec.to_vec());
        let norm = normalize_label(rel_label);
        let rows = client
            .query(
                "SELECT n.id, n.label, (1.0 - (v.embedding <=> $1))::real AS sim
                 FROM node_vec v
                 JOIN node n ON n.id = v.node_id
                 WHERE n.namespace = $2 AND n.kind = 'relation' AND n.deleted_at IS NULL
                 ORDER BY v.embedding <=> $1
                 LIMIT 25",
                &[&qv, &namespace],
            )
            .await
            .map_err(pg_err)?;
        for r in rows {
            let id: String = r.get(0);
            let lbl: String = r.get(1);
            let sim: f32 = r.get(2);
            if normalize_label(&lbl) == norm && sim >= min_cosine {
                return Ok(Some((id, sim)));
            }
        }
        Ok(None)
    }

    pub(crate) async fn pg_relation_nodes(&self, namespace: &str) -> Result<Vec<Node>> {
        let client = self.client().await?;
        let rows = client
            .query(
                &format!(
                    "SELECT {NODE_COLS} FROM node
                     WHERE namespace = $1 AND kind = 'relation' AND deleted_at IS NULL
                     ORDER BY label ASC"
                ),
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.iter().map(node_from_row).collect())
    }

    pub(crate) async fn pg_content_nodes_summary(
        &self,
        namespace: &str,
    ) -> Result<Vec<NodeSummary>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT id, label, kind, layer FROM node
                 WHERE namespace = $1
                   AND kind NOT IN ('relation', 'label', 'summary')
                   AND deleted_at IS NULL
                 ORDER BY label ASC",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| NodeSummary {
                id: r.get(0),
                label: r.get(1),
                kind: r.get(2),
                layer: r.get(3),
            })
            .collect())
    }

    pub(crate) async fn pg_list_nodes_by_kind(
        &self,
        namespace: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Node>> {
        let client = self.client().await?;
        let lim = limit.clamp(1, 50_000) as i64;
        let rows = if let Some(k) = kind {
            client
                .query(
                    &format!(
                        "SELECT {NODE_COLS} FROM node
                         WHERE namespace = $1 AND kind = $2 AND deleted_at IS NULL
                         ORDER BY created_at DESC LIMIT $3"
                    ),
                    &[&namespace, &k, &lim],
                )
                .await
                .map_err(pg_err)?
        } else {
            client
                .query(
                    &format!(
                        "SELECT {NODE_COLS} FROM node
                         WHERE namespace = $1 AND kind NOT IN ('relation', 'label', 'summary')
                           AND deleted_at IS NULL
                         ORDER BY created_at DESC LIMIT $2"
                    ),
                    &[&namespace, &lim],
                )
                .await
                .map_err(pg_err)?
        };
        Ok(rows.iter().map(node_from_row).collect())
    }

    pub(crate) async fn pg_list_nodes_in_layer(
        &self,
        namespace: &str,
        layer: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Node>> {
        let client = self.client().await?;
        let lay = normalize_layer_name(layer)?;
        let lim = limit.clamp(1, 50_000) as i64;
        let rows = if let Some(k) = kind {
            client
                .query(
                    &format!(
                        "SELECT {NODE_COLS} FROM node
                         WHERE namespace = $1 AND layer = $2 AND kind = $3 AND deleted_at IS NULL
                         ORDER BY label ASC LIMIT $4"
                    ),
                    &[&namespace, &lay, &k, &lim],
                )
                .await
                .map_err(pg_err)?
        } else {
            client
                .query(
                    &format!(
                        "SELECT {NODE_COLS} FROM node
                         WHERE namespace = $1 AND layer = $2 AND deleted_at IS NULL
                         ORDER BY label ASC LIMIT $3"
                    ),
                    &[&namespace, &lay, &lim],
                )
                .await
                .map_err(pg_err)?
        };
        Ok(rows.iter().map(node_from_row).collect())
    }

    pub(crate) async fn pg_query_nodes(
        &self,
        namespace: &str,
        filter: &NodeFilter,
    ) -> Result<Vec<Node>> {
        let (where_sql, mut params) = build_node_filter_where_pg(namespace, filter)?;
        let order_sql = match &filter.order_by {
            NodeOrder::LabelAsc => "LOWER(label) ASC, id ASC".to_string(),
            NodeOrder::CreatedDesc => "created_at DESC, id DESC".to_string(),
            NodeOrder::UpdatedDesc => "updated_at DESC, id DESC".to_string(),
            NodeOrder::PropAsc(p) => {
                params.push(PgParam::TextVec(prop_path_segments(p)?));
                format!("(props #> ${}) ASC NULLS LAST, LOWER(label) ASC", params.len())
            }
            NodeOrder::PropDesc(p) => {
                params.push(PgParam::TextVec(prop_path_segments(p)?));
                format!("(props #> ${}) DESC NULLS LAST, LOWER(label) ASC", params.len())
            }
        };
        let lim = filter.limit.clamp(1, 50_000) as i64;
        let off = filter.offset as i64;
        let sql = format!(
            "SELECT {NODE_COLS} FROM node WHERE {where_sql} ORDER BY {order_sql} LIMIT {lim} OFFSET {off}"
        );
        let refs: Vec<&(dyn ToSql + Sync)> = params.iter().map(PgParam::as_tosql).collect();
        let client = self.client().await?;
        let rows = client.query(&sql, &refs).await.map_err(pg_err)?;
        Ok(rows.iter().map(node_from_row).collect())
    }

    pub(crate) async fn pg_count_nodes(
        &self,
        namespace: &str,
        filter: &NodeFilter,
    ) -> Result<usize> {
        let (where_sql, params) = build_node_filter_where_pg(namespace, filter)?;
        let sql = format!("SELECT COUNT(*) FROM node WHERE {where_sql}");
        let refs: Vec<&(dyn ToSql + Sync)> = params.iter().map(PgParam::as_tosql).collect();
        let client = self.client().await?;
        let n: i64 = client.query_one(&sql, &refs).await.map_err(pg_err)?.get(0);
        Ok(n.max(0) as usize)
    }

    pub(crate) async fn pg_community_graph_edges(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
        include_tentative: bool,
    ) -> Result<Vec<CommunityEdge>> {
        let client = self.client().await?;
        let status_clause = if include_tentative {
            "(e.status = 'confirmed' OR (e.status = 'proposed' AND COALESCE(e.judge_p, 0.0) >= 0.5))"
        } else {
            "e.status = 'confirmed'"
        };
        let rows = if let Some(ls) = layers {
            let norm: Vec<String> = ls.iter().filter_map(|l| normalize_layer_name(l).ok()).collect();
            if norm.is_empty() {
                return Ok(Vec::new());
            }
            client
                .query(
                    &format!(
                        "SELECT e.id, e.src, e.dst, r.label, e.weight, e.judge_p, e.status,
                                GREATEST(1, (SELECT COUNT(*) FROM edge_evidence ee WHERE ee.edge_id = e.id))
                         FROM edge_resolved e
                         JOIN node ns ON ns.id = e.src
                         JOIN node nd ON nd.id = e.dst
                         JOIN node r  ON r.id  = e.rel_id
                         WHERE e.namespace = $1 AND {status_clause}
                           AND ns.deleted_at IS NULL AND nd.deleted_at IS NULL
                           AND ns.kind NOT IN ('relation', 'label', 'summary')
                           AND nd.kind NOT IN ('relation', 'label', 'summary')
                           AND e.layer = ANY($2) AND ns.layer = ANY($2) AND nd.layer = ANY($2)"
                    ),
                    &[&namespace, &norm],
                )
                .await
                .map_err(pg_err)?
        } else {
            client
                .query(
                    &format!(
                        "SELECT e.id, e.src, e.dst, r.label, e.weight, e.judge_p, e.status,
                                GREATEST(1, (SELECT COUNT(*) FROM edge_evidence ee WHERE ee.edge_id = e.id))
                         FROM edge_resolved e
                         JOIN node ns ON ns.id = e.src
                         JOIN node nd ON nd.id = e.dst
                         JOIN node r  ON r.id  = e.rel_id
                         WHERE e.namespace = $1 AND {status_clause}
                           AND ns.deleted_at IS NULL AND nd.deleted_at IS NULL
                           AND ns.kind NOT IN ('relation', 'label', 'summary')
                           AND nd.kind NOT IN ('relation', 'label', 'summary')"
                    ),
                    &[&namespace],
                )
                .await
                .map_err(pg_err)?
        };
        Ok(rows
            .into_iter()
            .map(|r| CommunityEdge {
                id: r.get(0),
                src: r.get(1),
                dst: r.get(2),
                rel_label: r.get(3),
                weight: r.get::<_, f64>(4) as f32,
                judge_p: r.get::<_, Option<f64>>(5).map(|v| v as f32),
                status: r.get(6),
                source_count: r.get::<_, i64>(7).max(1) as usize,
            })
            .collect())
    }

    pub(crate) async fn pg_nodes_by_kind_all_namespaces(
        &self,
        kind: &str,
    ) -> Result<Vec<(String, String, String)>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT id, namespace, label FROM node WHERE kind = $1 AND deleted_at IS NULL",
                &[&kind],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| (r.get(0), r.get(1), r.get(2)))
            .collect())
    }

    pub(crate) async fn pg_nearest_content_nodes(
        &self,
        namespace: &str,
        query_vec: &[f32],
        limit: usize,
        min_cosine: f32,
    ) -> Result<Vec<(String, String, String, f32)>> {
        if !self.has_node_vec_table().await {
            return Ok(Vec::new());
        }
        let client = self.client().await?;
        let qv = Vector::from(query_vec.to_vec());
        let lim = limit.clamp(1, 500) as i64;
        let rows = client
            .query(
                "SELECT n.id, n.label, n.kind, (1.0 - (v.embedding <=> $1))::real AS sim
                 FROM node_vec v
                 JOIN node n ON n.id = v.node_id
                 WHERE n.namespace = $2
                   AND n.deleted_at IS NULL
                   AND n.kind NOT IN ('relation', 'label', 'summary')
                 ORDER BY v.embedding <=> $1
                 LIMIT $3",
                &[&qv, &namespace, &lim],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .filter_map(|r| {
                let sim: f32 = r.get(3);
                if sim >= min_cosine {
                    Some((r.get(0), r.get(1), r.get(2), sim))
                } else {
                    None
                }
            })
            .collect())
    }

    pub(crate) async fn pg_topic_nodes_with_optional_vectors(
        &self,
        namespace: &str,
    ) -> Result<Vec<(String, String, String, Option<Vec<f32>>)>> {
        let client = self.client().await?;
        if self.has_node_vec_table().await {
            let rows = client
                .query(
                    "SELECT n.id, n.label, n.kind, v.embedding
                     FROM node n
                     LEFT JOIN node_vec v ON v.node_id = n.id
                     WHERE n.namespace = $1
                       AND n.deleted_at IS NULL
                       AND n.kind NOT IN ('relation', 'label', 'summary')
                     ORDER BY n.label ASC",
                    &[&namespace],
                )
                .await
                .map_err(pg_err)?;
            Ok(rows
                .into_iter()
                .map(|r| {
                    let vec_opt: Option<Vector> = r.get(3);
                    (
                        r.get(0),
                        r.get(1),
                        r.get(2),
                        vec_opt.map(|v| v.to_vec()),
                    )
                })
                .collect())
        } else {
            let rows = client
                .query(
                    "SELECT id, label, kind FROM node
                     WHERE namespace = $1
                       AND deleted_at IS NULL
                       AND kind NOT IN ('relation', 'label', 'summary')
                     ORDER BY label ASC",
                    &[&namespace],
                )
                .await
                .map_err(pg_err)?;
            Ok(rows
                .into_iter()
                .map(|r| (r.get(0), r.get(1), r.get(2), None))
                .collect())
        }
    }
}
