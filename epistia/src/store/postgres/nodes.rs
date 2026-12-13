//! PostgreSQL node CRUD, soft-delete/restore, atomic `apply_batch`, `JSONB` `query_nodes`,
//! and `pgvector` vector operations.

use pgvector::Vector;
use serde_json::{json, Value};
use tokio_postgres::types::ToSql;
use tokio_postgres::Transaction;
use uuid::Uuid;

use crate::error::{Error, Result};
use crate::model::{
    matches_prop_filters, normalize_layer_name, validate_prop_path, validate_props_object, BatchOp,
    BatchReport, CommunityEdge, EdgeRow, Node, NodeFilter, NodeOrder, NodeSummary, NodeUpdate,
    NodeVersion, PropFilter, PropsPatch, RestoreOutcome, SlugPatch, ValidTimePatch,
};
use crate::temporal::{
    is_valid_at, next_monotonic_utc, normalize_optional_timestamp, normalize_timestamp, now_utc_iso,
    validate_validity_interval,
};

use super::{edge_from_row, node_from_row, normalize_label, pg_err, rfc7396_merge_patch, PostgresStore};

const NODE_COLS: &str =
    "id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until";

pub(crate) fn prop_path_segments(path: &str) -> Result<Vec<String>> {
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

pub(crate) enum PgParam {
    Text(String),
    OptText(Option<String>),
    TextVec(Vec<String>),
    OptTextVec(Option<Vec<String>>),
    Json(Value),
    JsonVec(Vec<Value>),
    Int(i64),
}

impl PgParam {
    pub(crate) fn as_tosql(&self) -> &(dyn ToSql + Sync) {
        match self {
            PgParam::Text(s) => s,
            PgParam::OptText(s) => s,
            PgParam::TextVec(v) => v,
            PgParam::OptTextVec(v) => v,
            PgParam::Json(j) => j,
            PgParam::JsonVec(v) => v,
            PgParam::Int(i) => i,
        }
    }
}

pub(crate) fn append_pg_prop_filters(
    col: &str,
    preds: &[PropFilter],
    clauses: &mut Vec<String>,
    params: &mut Vec<PgParam>,
) -> Result<()> {
    let push = |params: &mut Vec<PgParam>, p: PgParam| -> String {
        params.push(p);
        format!("${}", params.len())
    };
    for pred in preds {
        match pred {
            PropFilter::Exists(path) => {
                let p_ph = push(params, PgParam::TextVec(prop_path_segments(path)?));
                clauses.push(format!(
                    "({col} #> {p_ph}) IS NOT NULL AND jsonb_typeof({col} #> {p_ph}) <> 'null'"
                ));
            }
            PropFilter::Eq(path, val) => {
                let p_ph = push(params, PgParam::TextVec(prop_path_segments(path)?));
                if val.is_null() {
                    clauses.push(format!(
                        "(({col} #> {p_ph}) IS NULL OR jsonb_typeof({col} #> {p_ph}) = 'null')"
                    ));
                } else {
                    let v_ph = push(params, PgParam::Json(val.clone()));
                    clauses.push(format!("({col} #> {p_ph}) = {v_ph}"));
                }
            }
            PropFilter::Ne(path, val) => {
                let p_ph = push(params, PgParam::TextVec(prop_path_segments(path)?));
                if val.is_null() {
                    clauses.push(format!(
                        "(({col} #> {p_ph}) IS NOT NULL AND jsonb_typeof({col} #> {p_ph}) <> 'null')"
                    ));
                } else {
                    let v_ph = push(params, PgParam::Json(val.clone()));
                    clauses.push(format!(
                        "(({col} #> {p_ph}) IS NULL OR ({col} #> {p_ph}) <> {v_ph})"
                    ));
                }
            }
            PropFilter::In(path, vals) => {
                if vals.is_empty() {
                    clauses.push("FALSE".to_string());
                } else {
                    let p_ph = push(params, PgParam::TextVec(prop_path_segments(path)?));
                    let v_ph = push(params, PgParam::JsonVec(vals.clone()));
                    clauses.push(format!("({col} #> {p_ph}) = ANY({v_ph})"));
                }
            }
            PropFilter::NotIn(path, vals) => {
                if vals.is_empty() {
                    clauses.push("TRUE".to_string());
                } else {
                    let p_ph = push(params, PgParam::TextVec(prop_path_segments(path)?));
                    let has_null = vals.iter().any(Value::is_null);
                    let non_null: Vec<Value> =
                        vals.iter().filter(|v| !v.is_null()).cloned().collect();
                    if has_null {
                        if non_null.is_empty() {
                            clauses.push(format!(
                                "(({col} #> {p_ph}) IS NOT NULL AND jsonb_typeof({col} #> {p_ph}) <> 'null')"
                            ));
                        } else {
                            let v_ph = push(params, PgParam::JsonVec(non_null));
                            clauses.push(format!(
                                "(({col} #> {p_ph}) IS NOT NULL AND jsonb_typeof({col} #> {p_ph}) <> 'null' AND NOT (({col} #> {p_ph}) = ANY({v_ph})))"
                            ));
                        }
                    } else {
                        let v_ph = push(params, PgParam::JsonVec(non_null));
                        clauses.push(format!(
                            "(({col} #> {p_ph}) IS NULL OR jsonb_typeof({col} #> {p_ph}) = 'null' OR NOT (({col} #> {p_ph}) = ANY({v_ph})))"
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
                let p_ph = push(params, PgParam::TextVec(prop_path_segments(path)?));
                let v_ph = push(params, PgParam::Json(val.clone()));
                clauses.push(format!(
                    "(({col} #> {p_ph}) IS NOT NULL AND jsonb_typeof({col} #> {p_ph}) = jsonb_typeof({v_ph}) AND ({col} #> {p_ph}) {op} {v_ph})"
                ));
            }
            PropFilter::MissingOrEq(path, val) => {
                let p_ph = push(params, PgParam::TextVec(prop_path_segments(path)?));
                if val.is_null() {
                    clauses.push(format!(
                        "(({col} #> {p_ph}) IS NULL OR jsonb_typeof({col} #> {p_ph}) = 'null')"
                    ));
                } else {
                    let v_ph = push(params, PgParam::Json(val.clone()));
                    clauses.push(format!(
                        "(({col} #> {p_ph}) IS NULL OR jsonb_typeof({col} #> {p_ph}) = 'null' OR ({col} #> {p_ph}) = {v_ph})"
                    ));
                }
            }
            PropFilter::MissingOrLte(path, val) => {
                let p_ph = push(params, PgParam::TextVec(prop_path_segments(path)?));
                let v_ph = push(params, PgParam::Json(val.clone()));
                clauses.push(format!(
                    "(({col} #> {p_ph}) IS NULL OR jsonb_typeof({col} #> {p_ph}) = 'null' OR (jsonb_typeof({col} #> {p_ph}) = jsonb_typeof({v_ph}) AND ({col} #> {p_ph}) <= {v_ph}))"
                ));
            }
            PropFilter::MissingOrGt(path, val) => {
                let p_ph = push(params, PgParam::TextVec(prop_path_segments(path)?));
                let v_ph = push(params, PgParam::Json(val.clone()));
                clauses.push(format!(
                    "(({col} #> {p_ph}) IS NULL OR jsonb_typeof({col} #> {p_ph}) = 'null' OR (jsonb_typeof({col} #> {p_ph}) = jsonb_typeof({v_ph}) AND ({col} #> {p_ph}) > {v_ph}))"
                ));
            }
        }
    }
    Ok(())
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
    if !filter.include_aliases {
        clauses.push("NOT EXISTS (SELECT 1 FROM node_alias na WHERE na.alias_id = node.id)".to_string());
    }

    let push = |params: &mut Vec<PgParam>, p: PgParam| -> String {
        params.push(p);
        format!("${}", params.len())
    };

    if let Some(raw_ts) = &filter.as_of {
        let ts = normalize_timestamp(raw_ts)?;
        let ph = push(&mut params, PgParam::Text(ts));
        clauses.push(format!(
            "(valid_from IS NULL OR valid_from <= {ph}) AND (valid_until IS NULL OR valid_until > {ph})"
        ));
    }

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

    append_pg_prop_filters("props", &filter.props, &mut clauses, &mut params)?;

    Ok((clauses.join(" AND "), params))
}

async fn alias_node_tx(
    tx: &Transaction<'_>,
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
    let a = tx
        .query_opt(
            "SELECT namespace, kind, deleted_at FROM node WHERE id = $1",
            &[&alias_id],
        )
        .await
        .map_err(pg_err)?
        .ok_or_else(|| Error::Other(format!("node_alias: node {alias_id} not found")))?;
    let c = tx
        .query_opt(
            "SELECT namespace, kind, deleted_at FROM node WHERE id = $1",
            &[&canonical_id],
        )
        .await
        .map_err(pg_err)?
        .ok_or_else(|| Error::Other(format!("node_alias: node {canonical_id} not found")))?;
    let (a_ns, a_kind, a_del): (String, String, Option<String>) = (a.get(0), a.get(1), a.get(2));
    let (c_ns, c_kind, c_del): (String, String, Option<String>) = (c.get(0), c.get(1), c.get(2));
    if a_ns != namespace || c_ns != namespace {
        return Err(Error::Other("node_alias cannot cross namespaces".into()));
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
    let canon_is_alias: bool = tx
        .query_one(
            "SELECT EXISTS(SELECT 1 FROM node_alias WHERE alias_id = $1)",
            &[&canonical_id],
        )
        .await
        .map_err(pg_err)?
        .get(0);
    if canon_is_alias {
        return Err(Error::Other(format!(
            "node_alias 1-hop invariant: canonical_id {canonical_id} is itself already an alias"
        )));
    }
    // Atomically flatten any existing `X -> alias_id` links to `X -> canonical_id`.
    tx.execute(
        "UPDATE node_alias SET canonical_id = $2 WHERE canonical_id = $1",
        &[&alias_id, &canonical_id],
    )
    .await
    .map_err(pg_err)?;
    let now = now_utc_iso();
    tx.execute(
        "INSERT INTO node_alias(alias_id, canonical_id, source_id, judge_p, decision_id, created_at)
         VALUES ($1, $2, $3, $4, $5, $6)
         ON CONFLICT(alias_id) DO UPDATE SET
           canonical_id = excluded.canonical_id,
           source_id = excluded.source_id,
           judge_p = excluded.judge_p,
           decision_id = excluded.decision_id",
        &[&alias_id, &canonical_id, &source_id, &judge_p, &decision_id, &now],
    )
    .await
    .map_err(pg_err)?;
    Ok(())
}

async fn unalias_node_tx(tx: &Transaction<'_>, namespace: &str, alias_id: &str) -> Result<bool> {
    let n = tx
        .execute(
            "DELETE FROM node_alias
             WHERE alias_id = $1
               AND EXISTS (SELECT 1 FROM node WHERE id = $1 AND namespace = $2)",
            &[&alias_id, &namespace],
        )
        .await
        .map_err(pg_err)?;
    Ok(n > 0)
}

async fn archive_node_version_tx(
    tx: &Transaction<'_>,
    namespace: &str,
    id: &str,
) -> Result<Option<String>> {
    let row = tx
        .query_opt(
            "SELECT kind, label, slug, body, layer, props, valid_from, valid_until, source_id, deleted_at, updated_at
             FROM node WHERE id = $1 AND namespace = $2",
            &[&id, &namespace],
        )
        .await
        .map_err(pg_err)?;
    let Some(r) = row else {
        return Ok(None);
    };
    let kind: String = r.get(0);
    let label: String = r.get(1);
    let slug: Option<String> = r.get(2);
    let body: String = r.get(3);
    let layer: String = r.get(4);
    let props: Option<Value> = r.get(5);
    let valid_from: Option<String> = r.get(6);
    let valid_until: Option<String> = r.get(7);
    let source_id: Option<String> = r.get(8);
    let deleted_at: Option<String> = r.get(9);
    let old_updated_at: String = r.get(10);

    let next_ver: i64 = tx
        .query_one(
            "SELECT COALESCE(MAX(version_num), 0) + 1 FROM node_version WHERE node_id = $1",
            &[&id],
        )
        .await
        .map_err(pg_err)?
        .get(0);
    let new_ts = next_monotonic_utc(&old_updated_at);
    let ver_id = Uuid::now_v7().to_string();
    tx.execute(
        "INSERT INTO node_version(
           id, node_id, namespace, version_num, kind, label, slug, body, layer,
           props, valid_from, valid_until, source_id, deleted_at, tx_from, tx_until
         ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)",
        &[
            &ver_id,
            &id,
            &namespace,
            &next_ver,
            &kind,
            &label,
            &slug,
            &body,
            &layer,
            &props,
            &valid_from,
            &valid_until,
            &source_id,
            &deleted_at,
            &old_updated_at,
            &new_ts,
        ],
    )
    .await
    .map_err(pg_err)?;
    Ok(Some(new_ts))
}

pub(crate) async fn check_layer_writable_pg<C: tokio_postgres::GenericClient + Sync>(
    client: &C,
    namespace: &str,
    layer: &str,
) -> Result<()> {
    let ro: Option<i32> = client
        .query_opt(
            "SELECT readonly FROM layer_meta WHERE namespace = $1 AND name = $2",
            &[&namespace, &layer],
        )
        .await
        .map_err(pg_err)?
        .map(|r| r.get(0));
    if ro.unwrap_or(0) != 0 {
        return Err(Error::Other(format!(
            "layer '{layer}' in namespace '{namespace}' is read-only; write refused"
        )));
    }
    Ok(())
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
    check_layer_writable_pg(tx, namespace, &layer).await?;
    let vf = normalize_optional_timestamp(node.valid_from.as_deref())?;
    let vu = normalize_optional_timestamp(node.valid_until.as_deref())?;
    validate_validity_interval(vf.as_deref(), vu.as_deref())?;
    let id = node.id.unwrap_or_else(|| Uuid::now_v7().to_string());
    let now = now_utc_iso();

    tx.execute(
        "INSERT INTO node(id, namespace, kind, label, slug, body, confidence, source_id, layer, props, deleted_at, valid_from, valid_until, created_at, updated_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $14)",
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
            &vf,
            &vu,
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
    check_layer_writable_pg(tx, namespace, &cur.layer).await?;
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
    let new_vf = match &u.valid_from {
        ValidTimePatch::Keep => cur.valid_from,
        ValidTimePatch::Set(raw) => Some(normalize_timestamp(raw)?),
        ValidTimePatch::Clear => None,
    };
    let new_vu = match &u.valid_until {
        ValidTimePatch::Keep => cur.valid_until,
        ValidTimePatch::Set(raw) => Some(normalize_timestamp(raw)?),
        ValidTimePatch::Clear => None,
    };
    validate_validity_interval(new_vf.as_deref(), new_vu.as_deref())?;
    let now = archive_node_version_tx(tx, namespace, id)
        .await?
        .unwrap_or_else(now_utc_iso);

    tx.execute(
        "UPDATE node SET label = $1, body = $2, kind = $3, slug = $4, props = $5, valid_from = $6, valid_until = $7, updated_at = $8
         WHERE id = $9 AND namespace = $10",
        &[
            &new_label,
            &new_body,
            &new_kind,
            &new_slug,
            &new_props,
            &new_vf,
            &new_vu,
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
    let row = tx
        .query_opt(
            "SELECT layer, deleted_at FROM node WHERE id = $1 AND namespace = $2",
            &[&id, &namespace],
        )
        .await
        .map_err(pg_err)?;
    let Some(r) = row else {
        return Ok(false);
    };
    let layer: String = r.get(0);
    let deleted_at: Option<String> = r.get(1);
    check_layer_writable_pg(tx, namespace, &layer).await?;
    if deleted_at.is_some() {
        return Ok(false);
    }
    let now = archive_node_version_tx(tx, namespace, id)
        .await?
        .unwrap_or_else(now_utc_iso);
    tx.execute(
        "DELETE FROM node_alias WHERE alias_id = $1 OR canonical_id = $1",
        &[&id],
    )
    .await
    .map_err(pg_err)?;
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
            "SELECT slug, deleted_at, layer FROM node WHERE id = $1 AND namespace = $2",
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
    let layer: String = r.get(2);
    check_layer_writable_pg(tx, namespace, &layer).await?;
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

    let now = archive_node_version_tx(tx, namespace, id)
        .await?
        .unwrap_or_else(now_utc_iso);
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

    pub(crate) async fn pg_get_node_at_norm(
        client: &tokio_postgres::Client,
        namespace: &str,
        id: &str,
        as_of: Option<&str>,
        known_at: Option<&str>,
        include_deleted: bool,
    ) -> Result<Option<Node>> {
        let head = client
            .query_opt(
                &format!(
                    "SELECT {NODE_COLS}, created_at, updated_at FROM node WHERE id = $1 AND namespace = $2"
                ),
                &[&id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        let Some(r) = head else {
            return Ok(None);
        };
        let head_node = node_from_row(&r);
        let created_at: String = r.get(12);
        let updated_at: String = r.get(13);

        let resolved = if let Some(t_tx) = known_at {
            if created_at.as_str() > t_tx {
                return Ok(None);
            }
            if updated_at.as_str() <= t_tx {
                head_node
            } else {
                let hist = client
                    .query_opt(
                        "SELECT node_id, kind, label, slug, body, $3::double precision, source_id, layer, props, deleted_at, valid_from, valid_until
                         FROM node_version
                         WHERE node_id = $1 AND namespace = $2 AND tx_from <= $4 AND tx_until > $4
                         ORDER BY version_num DESC LIMIT 1",
                        &[&id, &namespace, &head_node.confidence, &t_tx],
                    )
                    .await
                    .map_err(pg_err)?;
                if let Some(hr) = hist {
                    node_from_row(&hr)
                } else {
                    let earliest = client
                        .query_opt(
                            "SELECT node_id, kind, label, slug, body, $3::double precision, source_id, layer, props, deleted_at, valid_from, valid_until
                             FROM node_version
                             WHERE node_id = $1 AND namespace = $2
                             ORDER BY version_num ASC LIMIT 1",
                            &[&id, &namespace, &head_node.confidence],
                        )
                        .await
                        .map_err(pg_err)?;
                    earliest.as_ref().map(node_from_row).unwrap_or(head_node)
                }
            }
        } else {
            head_node
        };

        if !include_deleted && resolved.deleted_at.is_some() {
            return Ok(None);
        }
        if let Some(t_valid) = as_of {
            if !is_valid_at(
                resolved.valid_from.as_deref(),
                resolved.valid_until.as_deref(),
                t_valid,
            ) {
                return Ok(None);
            }
        }
        Ok(Some(resolved))
    }

    pub(crate) async fn pg_get_node_at(
        &self,
        namespace: &str,
        id: &str,
        as_of: Option<&str>,
        known_at: Option<&str>,
    ) -> Result<Option<Node>> {
        let norm_as_of = normalize_optional_timestamp(as_of)?;
        let norm_known_at = normalize_optional_timestamp(known_at)?;
        let client = self.client().await?;
        Self::pg_get_node_at_norm(
            &client,
            namespace,
            id,
            norm_as_of.as_deref(),
            norm_known_at.as_deref(),
            false,
        )
        .await
    }

    pub(crate) async fn pg_node_history(
        &self,
        namespace: &str,
        id: &str,
    ) -> Result<Vec<NodeVersion>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT id, node_id, namespace, version_num, kind, label, slug, body, layer,
                        props, valid_from, valid_until, source_id, deleted_at, tx_from, tx_until
                 FROM node_version
                 WHERE node_id = $1 AND namespace = $2
                 ORDER BY version_num ASC",
                &[&id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        let mut out: Vec<NodeVersion> = rows
            .into_iter()
            .map(|r| NodeVersion {
                id: r.get(0),
                node_id: r.get(1),
                namespace: r.get(2),
                version_num: r.get(3),
                kind: r.get(4),
                label: r.get(5),
                slug: r.get(6),
                body: r.get(7),
                layer: r.get(8),
                props: r.get(9),
                valid_from: r.get(10),
                valid_until: r.get(11),
                source_id: r.get(12),
                deleted_at: r.get(13),
                tx_from: r.get(14),
                tx_until: Some(r.get::<_, String>(15)),
            })
            .collect();
        let head = client
            .query_opt(
                &format!(
                    "SELECT {NODE_COLS}, updated_at FROM node WHERE id = $1 AND namespace = $2"
                ),
                &[&id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        if let Some(r) = head {
            let n = node_from_row(&r);
            let updated_at: String = r.get(12);
            let next_ver = out.last().map(|v| v.version_num + 1).unwrap_or(1);
            out.push(NodeVersion {
                id: format!("head:{id}"),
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
        let Some(r) = tx
            .query_opt(
                "SELECT layer FROM node WHERE namespace = $1 AND id = $2",
                &[&namespace, &id],
            )
            .await
            .map_err(pg_err)?
        else {
            return Ok(());
        };
        let layer: String = r.get(0);
        check_layer_writable_pg(&*tx, namespace, &layer).await?;
        tx.execute(
            "DELETE FROM edge WHERE namespace = $1 AND (src = $2 OR dst = $2)",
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
                    if let Some(p) = &edge.props {
                        validate_props_object(p)?;
                    }
                    let id = edge.id.unwrap_or_else(|| Uuid::now_v7().to_string());
                    let now = now_utc_iso();
                    let status = edge.status.as_str();
                    tx.execute(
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
                    let new_ts = super::edges::archive_edge_history_pg(&tx, namespace, &edge_id)
                        .await?
                        .unwrap_or_else(now_utc_iso);
                    let sup_at: Option<&str> = if status == crate::model::EdgeStatus::Superseded {
                        Some(new_ts.as_str())
                    } else {
                        None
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
                            "at": new_ts,
                        });
                        Some(obj.to_string())
                    } else {
                        ev_raw
                    };
                    let st = status.as_str();
                    tx.execute(
                        "UPDATE edge SET status = $1, superseded_at = $2, evidence = $3 WHERE id = $4 AND namespace = $5",
                        &[&st, &sup_at, &new_ev, &edge_id, &namespace],
                    )
                    .await
                    .map_err(pg_err)?;
                    report.updated_edge_ids.push(edge_id);
                }
                BatchOp::UpdateEdge { edge_id, update } => {
                    let ok = super::edges::update_edge_tx(&tx, namespace, &edge_id, &update).await?;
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
                    alias_node_tx(
                        &tx,
                        namespace,
                        &alias_id,
                        &canonical_id,
                        source_id.as_deref(),
                        judge_p,
                        decision_id.as_deref(),
                    )
                    .await?;
                    report.updated_node_ids.push(alias_id);
                }
                BatchOp::UnaliasNode { alias_id } => {
                    if unalias_node_tx(&tx, namespace, &alias_id).await? {
                        report.updated_node_ids.push(alias_id);
                    }
                }
            }
        }

        tx.commit().await.map_err(pg_err)?;
        Ok(report)
    }

    pub(crate) async fn pg_alias_node(
        &self,
        namespace: &str,
        alias_id: &str,
        canonical_id: &str,
        source_id: Option<&str>,
        judge_p: Option<f64>,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        alias_node_tx(&tx, namespace, alias_id, canonical_id, source_id, judge_p, decision_id).await?;
        tx.commit().await.map_err(pg_err)?;
        Ok(())
    }

    pub(crate) async fn pg_unalias_node(&self, namespace: &str, alias_id: &str) -> Result<bool> {
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let ok = unalias_node_tx(&tx, namespace, alias_id).await?;
        tx.commit().await.map_err(pg_err)?;
        Ok(ok)
    }

    pub(crate) async fn pg_list_node_aliases(
        &self,
        namespace: &str,
        canonical_id: Option<&str>,
    ) -> Result<Vec<crate::model::NodeAliasRow>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT na.alias_id, na.canonical_id, a.label, c.label,
                        na.source_id, na.judge_p, na.decision_id, na.created_at
                 FROM node_alias na
                 JOIN node a ON a.id = na.alias_id
                 JOIN node c ON c.id = na.canonical_id
                 WHERE a.namespace = $1
                   AND ($2::text IS NULL OR na.canonical_id = $2)
                 ORDER BY na.created_at ASC, na.alias_id ASC",
                &[&namespace, &canonical_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| crate::model::NodeAliasRow {
                alias_id: r.get(0),
                canonical_id: r.get(1),
                alias_label: r.get(2),
                canonical_label: r.get(3),
                source_id: r.get(4),
                judge_p: r.get(5),
                decision_id: r.get(6),
                created_at: r.get(7),
            })
            .collect())
    }

    pub(crate) async fn pg_resolve_canonical_node_id(
        &self,
        namespace: &str,
        id: &str,
    ) -> Result<String> {
        let client = self.client().await?;
        let row = client
            .query_opt(
                "SELECT na.canonical_id
                 FROM node_alias na
                 JOIN node a ON a.id = na.alias_id
                 WHERE a.namespace = $1 AND na.alias_id = $2",
                &[&namespace, &id],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.map(|r| r.get(0)).unwrap_or_else(|| id.to_string()))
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
                "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer, props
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
                   AND deleted_at IS NULL
                   AND NOT EXISTS (SELECT 1 FROM node_alias na WHERE na.alias_id = node.id)",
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
        if let Some(raw_ka) = filter.known_at.as_deref() {
            let t_tx = normalize_timestamp(raw_ka)?;
            return self.pg_query_nodes_bitemporal(namespace, filter, &t_tx).await;
        }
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
        if let Some(raw_ka) = filter.known_at.as_deref() {
            let t_tx = normalize_timestamp(raw_ka)?;
            let mut full = filter.clone();
            full.limit = usize::MAX;
            full.offset = 0;
            return Ok(self.pg_query_nodes_bitemporal(namespace, &full, &t_tx).await?.len());
        }
        let (where_sql, params) = build_node_filter_where_pg(namespace, filter)?;
        let sql = format!("SELECT COUNT(*) FROM node WHERE {where_sql}");
        let refs: Vec<&(dyn ToSql + Sync)> = params.iter().map(PgParam::as_tosql).collect();
        let client = self.client().await?;
        let n: i64 = client.query_one(&sql, &refs).await.map_err(pg_err)?.get(0);
        Ok(n.max(0) as usize)
    }

    async fn pg_query_nodes_bitemporal(
        &self,
        namespace: &str,
        filter: &NodeFilter,
        t_tx: &str,
    ) -> Result<Vec<Node>> {
        use std::collections::HashSet;

        let as_of_norm = normalize_optional_timestamp(filter.as_of.as_deref())?;
        let client = self.client().await?;

        let alias_set: HashSet<String> = if !filter.include_aliases {
            client
                .query(
                    "SELECT na.alias_id FROM node_alias na
                     JOIN node n ON n.id = na.alias_id
                     WHERE n.namespace = $1 AND na.created_at <= $2",
                    &[&namespace, &t_tx],
                )
                .await
                .map_err(pg_err)?
                .into_iter()
                .map(|r| r.get(0))
                .collect()
        } else {
            HashSet::new()
        };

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

        let raw_rows = client
            .query(
                "SELECT id, created_at, updated_at FROM node WHERE namespace = $1 AND created_at <= $2",
                &[&namespace, &t_tx],
            )
            .await
            .map_err(pg_err)?;

        let mut matched: Vec<(Node, String, String)> = Vec::new();
        for r in raw_rows {
            let id: String = r.get(0);
            let created_at: String = r.get(1);
            let updated_at: String = r.get(2);
            if !filter.include_aliases && alias_set.contains(&id) {
                continue;
            }
            let Some(node) = Self::pg_get_node_at_norm(
                &client,
                namespace,
                &id,
                as_of_norm.as_deref(),
                Some(t_tx),
                true,
            )
            .await?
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

        match &filter.order_by {
            NodeOrder::LabelAsc => matched.sort_by(|a, b| a.0.label.to_lowercase().cmp(&b.0.label.to_lowercase()).then_with(|| a.0.id.cmp(&b.0.id))),
            NodeOrder::CreatedDesc => matched.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.id.cmp(&a.0.id))),
            NodeOrder::UpdatedDesc => matched.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.0.id.cmp(&a.0.id))),
            NodeOrder::PropAsc(p) | NodeOrder::PropDesc(p) => {
                let segs = prop_path_segments(p)?;
                let desc = matches!(filter.order_by, NodeOrder::PropDesc(_));
                let extract = |n: &Node| -> Option<String> {
                    let mut cur = n.props.as_ref()?;
                    for s in &segs {
                        cur = cur.get(s)?;
                    }
                    match cur {
                        Value::Null => None,
                        Value::String(s) => Some(s.clone()),
                        other => Some(other.to_string()),
                    }
                };
                matched.sort_by(|a, b| {
                    let va = extract(&a.0);
                    let vb = extract(&b.0);
                    let ord = if desc { vb.cmp(&va) } else { va.cmp(&vb) };
                    va.is_none()
                        .cmp(&vb.is_none())
                        .then_with(|| ord)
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

    pub(crate) async fn pg_community_graph_edges(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
        include_tentative: bool,
    ) -> Result<Vec<CommunityEdge>> {
        let client = self.client().await?;
        let status_clause = if include_tentative {
            "(e.status = 'confirmed' OR (e.status = 'tentative' AND e.judge_p IS NOT NULL AND e.judge_p >= 0.5))"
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
                   AND NOT EXISTS (SELECT 1 FROM node_alias na WHERE na.alias_id = n.id)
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
