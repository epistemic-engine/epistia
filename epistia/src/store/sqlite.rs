//! `SqliteStore` — one file, WAL, FTS5 + (lazy) vec0.
//!
//! Rules enforced here:
//! - `schema.sql` is the verified spec, embedded verbatim (do not retype).
//! - `node_vec` is created lazily on first embedder configuration; its whole
//!   lifecycle is core-owned — no trigger may reference it (v0.11 fix, D18).
//! - `meta` guards refuse a different embedder model/dimension (D17).
//! - Ids are UUIDv7; slugs are unique per namespace (D42).
//!
//! The store is **synchronous** (rusqlite); the async `GraphStore` impl below
//! runs each call on a blocking thread (Q7).

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, Once};

use async_trait::async_trait;
use rusqlite::{Connection, OptionalExtension};
use uuid::Uuid;

use crate::error::{Error, Result};
use crate::graph::{self, Decay, ExpandOpts, Subgraph, SubgraphEdge, SubgraphNode};
use crate::model::{
    normalize_layer_name, validate_prop_path, validate_props_object, BatchOp, BatchReport,
    CommunityEdge, ContradictionDetail, ContradictionEdgeSummary, Decision, DecisionRecord,
    DecisionSummary, Edge, EdgeEvidenceInput, EdgeEvidenceRow, EdgeRow, EdgeStatus,
    ExistingEdgeMatch, GlobalUsageRow, GlobalUsageSummary, Hit, HitSource, LayerImportReport,
    LayerInfo, LayerMeta, LayerSnapshot, NamespaceStats, Node, NodeFilter, NodeMention, NodeOrder,
    NodeSummary, NodeUpdate, PropFilter, PropsPatch, RecallMode, RecallOpts, RelationAliasRow,
    RelationInverseRow, ResolvedEdgeRow, RestoreOutcome, SlugPatch, SourceSpan, DEFAULT_LAYER,
};
use crate::search::{self, hybrid, text};

use super::{meta, GraphStore};

/// Verbatim from `Epistia Core.md` §6 (v0.12). Executed as the first migration.
const SCHEMA: &str = include_str!("schema.sql");
/// Migration v2 (Manage MD5 / core §15): usage basis. Buffered aggregates.
const SCHEMA_V2: &str = "
CREATE TABLE IF NOT EXISTS node_usage (
  node_id TEXT PRIMARY KEY REFERENCES node(id) ON DELETE CASCADE,
  use_count INTEGER NOT NULL DEFAULT 0,
  recall_hits INTEGER NOT NULL DEFAULT 0,
  traversal_visits INTEGER NOT NULL DEFAULT 0,
  judge_inclusions INTEGER NOT NULL DEFAULT 0,
  tag_selections INTEGER NOT NULL DEFAULT 0,
  first_used_at TEXT, last_used_at TEXT
);
CREATE TABLE IF NOT EXISTS action_memory (
  id TEXT PRIMARY KEY,
  query_embedding BLOB,
  tag_ids TEXT,
  use_count INTEGER NOT NULL DEFAULT 1,
  last_used_at TEXT
);
";
const SCHEMA_V3: &str = "
CREATE TABLE IF NOT EXISTS edge_usage (
  edge_id TEXT PRIMARY KEY REFERENCES edge(id) ON DELETE CASCADE,
  use_count INTEGER NOT NULL DEFAULT 0,
  traversal_visits INTEGER NOT NULL DEFAULT 0,
  judge_inclusions INTEGER NOT NULL DEFAULT 0,
  first_used_at TEXT, last_used_at TEXT
);
";
/// Migration v4 (TODO #2): core-resident relation tag metadata & assignments so
/// SQL checks, retrieval, ask, manage, ingest, and view share one SQLite file.
const SCHEMA_V4: &str = "
CREATE TABLE IF NOT EXISTS label_meta (
  label_id        TEXT PRIMARY KEY REFERENCES node(id) ON DELETE CASCADE,
  namespace       TEXT NOT NULL,
  directional     INTEGER NOT NULL DEFAULT 1,
  threshold       REAL NOT NULL DEFAULT 0.85,
  source          TEXT NOT NULL DEFAULT 'manual',
  last_checked_at TEXT,
  created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  updated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX IF NOT EXISTS label_meta_ns ON label_meta(namespace);

CREATE TABLE IF NOT EXISTS node_label (
  node_id     TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
  label_id    TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
  namespace   TEXT NOT NULL,
  orientation TEXT NOT NULL DEFAULT 'categorical',
  p           REAL NOT NULL,
  source      TEXT NOT NULL DEFAULT 'nearline',
  decision_id TEXT REFERENCES decision(id),
  created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  PRIMARY KEY (node_id, label_id)
);
CREATE INDEX IF NOT EXISTS node_label_ns_label ON node_label(namespace, label_id);
CREATE INDEX IF NOT EXISTS node_label_node ON node_label(node_id);
";
/// Migration v5 (TODO #3): bi-temporal edge validity (`valid_from` / `valid_until`)
/// alongside transaction/ingestion time (`created_at`). Backfills `valid_until` on
/// already-superseded edges from `evidence.superseded.at` and updates views.
const SCHEMA_V5: &str = "
ALTER TABLE edge ADD COLUMN valid_from TEXT;
ALTER TABLE edge ADD COLUMN valid_until TEXT;
CREATE INDEX IF NOT EXISTS edge_validity ON edge(namespace, status, valid_from, valid_until);
UPDATE edge
  SET valid_until = json_extract(evidence, '$.superseded.at')
  WHERE status = 'superseded'
    AND valid_until IS NULL
    AND json_extract(evidence, '$.superseded.at') IS NOT NULL;
DROP VIEW IF EXISTS edge_traversable;
DROP VIEW IF EXISTS edge_resolved;
CREATE VIEW edge_resolved AS
SELECT e.id, e.namespace, e.src, e.dst,
       COALESCE(a.canonical_id, e.rel_id) AS rel_id,
       e.weight, e.judge_p, e.status, e.evidence, e.created_at,
       e.valid_from, e.valid_until
FROM edge e
LEFT JOIN relation_alias a ON a.alias_id = e.rel_id;
CREATE VIEW edge_traversable AS
SELECT id, namespace, src AS from_id, dst AS to_id, rel_id, status, 0 AS flipped, valid_from, valid_until
FROM edge_resolved
UNION ALL
SELECT e.id, e.namespace, e.dst AS from_id, e.src AS to_id,
       i.inverse AS rel_id, e.status, 1 AS flipped, e.valid_from, e.valid_until
FROM edge_resolved e
JOIN relation_inverse_both i ON i.rel = e.rel_id;
";
/// Migration v6: normalized per-source corroborating evidence (`edge_evidence`)
/// and `judge_p` projected on `edge_traversable` for probabilistic tentative traversal.
const SCHEMA_V6: &str = "
CREATE TABLE IF NOT EXISTS edge_evidence (
  edge_id     TEXT NOT NULL REFERENCES edge(id) ON DELETE CASCADE,
  source_id   TEXT NOT NULL REFERENCES source(id) ON DELETE CASCADE,
  section     TEXT,
  quote       TEXT,
  note        TEXT,
  judge_p     REAL,
  decision_id TEXT REFERENCES decision(id),
  created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  judged_at   TEXT,
  PRIMARY KEY (edge_id, source_id)
);
CREATE INDEX IF NOT EXISTS edge_evidence_unjudged ON edge_evidence(edge_id) WHERE judge_p IS NULL;
CREATE INDEX IF NOT EXISTS edge_evidence_source ON edge_evidence(source_id);
DROP VIEW IF EXISTS edge_traversable;
CREATE VIEW edge_traversable AS
SELECT id, namespace, src AS from_id, dst AS to_id, rel_id, judge_p, status, 0 AS flipped, valid_from, valid_until
FROM edge_resolved
UNION ALL
SELECT e.id, e.namespace, e.dst AS from_id, e.src AS to_id,
       i.inverse AS rel_id, e.judge_p, e.status, 1 AS flipped, e.valid_from, e.valid_until
FROM edge_resolved e
JOIN relation_inverse_both i ON i.rel = e.rel_id;
";
/// Migration v7: domain-agnostic overlay layers (`node.layer`, `edge.layer`, `layer_meta`).
/// Nodes and edges belong to one owner layer (default `'base'`); edges may freely connect
/// nodes across layers within the same namespace.
const SCHEMA_V7: &str = "
ALTER TABLE node ADD COLUMN layer TEXT NOT NULL DEFAULT 'base';
ALTER TABLE edge ADD COLUMN layer TEXT NOT NULL DEFAULT 'base';
CREATE INDEX IF NOT EXISTS node_ns_layer ON node(namespace, layer);
CREATE INDEX IF NOT EXISTS edge_ns_layer ON edge(namespace, layer, status);
CREATE TABLE IF NOT EXISTS layer_meta (
  namespace   TEXT NOT NULL,
  name        TEXT NOT NULL,
  label       TEXT,
  color       TEXT,
  description TEXT,
  readonly    INTEGER NOT NULL DEFAULT 0,
  source_ref  TEXT,
  sort_order  INTEGER NOT NULL DEFAULT 0,
  created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  PRIMARY KEY (namespace, name)
);
DROP VIEW IF EXISTS edge_traversable;
DROP VIEW IF EXISTS edge_resolved;
CREATE VIEW edge_resolved AS
SELECT e.id, e.namespace, e.src, e.dst,
       COALESCE(a.canonical_id, e.rel_id) AS rel_id,
       e.weight, e.judge_p, e.status, e.evidence, e.created_at,
       e.valid_from, e.valid_until, e.layer
FROM edge e
LEFT JOIN relation_alias a ON a.alias_id = e.rel_id;
CREATE VIEW edge_traversable AS
SELECT id, namespace, src AS from_id, dst AS to_id, rel_id, judge_p, status, 0 AS flipped, valid_from, valid_until, layer
FROM edge_resolved
UNION ALL
SELECT e.id, e.namespace, e.dst AS from_id, e.src AS to_id,
       i.inverse AS rel_id, e.judge_p, e.status, 1 AS flipped, e.valid_from, e.valid_until, e.layer
FROM edge_resolved e
JOIN relation_inverse_both i ON i.rel = e.rel_id;
";
/// Migration v8: structured domain metadata JSON column (`node.props`), strictly outside FTS5
/// and vector embeddings, plus composite `(namespace, layer, kind)` index for fast filtered queries.
const SCHEMA_V8: &str = "
ALTER TABLE node ADD COLUMN props TEXT;
CREATE INDEX IF NOT EXISTS node_ns_layer_kind ON node(namespace, layer, kind);
";
/// Migration v9 DDL (post-column): soft-delete partial slug index, soft-delete-aware FTS5 triggers,
/// and isolated application-state tables (`app_documents`, `app_threads`, `app_messages`, `app_audit_events`).
const SCHEMA_V9_DDL: &str = "
DROP INDEX IF EXISTS node_ns_slug;
CREATE UNIQUE INDEX node_ns_slug ON node(namespace, slug)
  WHERE slug IS NOT NULL AND deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS node_ns_deleted ON node(namespace, deleted_at);

DROP TRIGGER IF EXISTS node_fts_ins;
DROP TRIGGER IF EXISTS node_fts_del;
DROP TRIGGER IF EXISTS node_fts_upd;
DROP TRIGGER IF EXISTS node_fts_upd_del;
DROP TRIGGER IF EXISTS node_fts_upd_ins;
DROP TRIGGER IF EXISTS node_fts_upd_active;
DROP TRIGGER IF EXISTS node_fts_upd_soft_del;
DROP TRIGGER IF EXISTS node_fts_upd_restore;

CREATE TRIGGER node_fts_ins AFTER INSERT ON node
WHEN new.deleted_at IS NULL
BEGIN
  INSERT INTO node_fts(rowid, label, body) VALUES (new.rowid, new.label, new.body);
END;

CREATE TRIGGER node_fts_del AFTER DELETE ON node
WHEN old.deleted_at IS NULL
BEGIN
  INSERT INTO node_fts(node_fts, rowid, label, body) VALUES ('delete', old.rowid, old.label, old.body);
END;

CREATE TRIGGER node_fts_upd_active AFTER UPDATE OF label, body, deleted_at ON node
WHEN old.deleted_at IS NULL AND new.deleted_at IS NULL
  AND (new.label <> old.label OR new.body <> old.body)
BEGIN
  INSERT INTO node_fts(node_fts, rowid, label, body) VALUES ('delete', old.rowid, old.label, old.body);
  INSERT INTO node_fts(rowid, label, body) VALUES (new.rowid, new.label, new.body);
END;

CREATE TRIGGER node_fts_upd_soft_del AFTER UPDATE OF label, body, deleted_at ON node
WHEN old.deleted_at IS NULL AND new.deleted_at IS NOT NULL
BEGIN
  INSERT INTO node_fts(node_fts, rowid, label, body) VALUES ('delete', old.rowid, old.label, old.body);
END;

CREATE TRIGGER node_fts_upd_restore AFTER UPDATE OF label, body, deleted_at ON node
WHEN old.deleted_at IS NOT NULL AND new.deleted_at IS NULL
BEGIN
  INSERT INTO node_fts(rowid, label, body) VALUES (new.rowid, new.label, new.body);
END;

CREATE TABLE IF NOT EXISTS app_documents (
  namespace  TEXT NOT NULL,
  kind       TEXT NOT NULL,
  doc_key    TEXT NOT NULL,
  title      TEXT NOT NULL DEFAULT '',
  body_text  TEXT NOT NULL DEFAULT '',
  data_json  TEXT NOT NULL DEFAULT '{}',
  updated_at TEXT NOT NULL,
  PRIMARY KEY (namespace, kind, doc_key)
);
CREATE INDEX IF NOT EXISTS app_documents_ns_kind
  ON app_documents(namespace, kind, updated_at DESC);

CREATE TABLE IF NOT EXISTS app_threads (
  id          TEXT PRIMARY KEY,
  namespace   TEXT NOT NULL,
  thread_key  TEXT NOT NULL,
  title       TEXT NOT NULL DEFAULT '',
  meta_json   TEXT NOT NULL DEFAULT '{}',
  created_at  TEXT NOT NULL,
  updated_at  TEXT NOT NULL,
  UNIQUE(namespace, thread_key)
);

CREATE TABLE IF NOT EXISTS app_messages (
  id          TEXT PRIMARY KEY,
  thread_id   TEXT NOT NULL REFERENCES app_threads(id) ON DELETE CASCADE,
  seq         INTEGER NOT NULL,
  role        TEXT NOT NULL,
  content     TEXT NOT NULL,
  meta_json   TEXT NOT NULL DEFAULT '{}',
  created_at  TEXT NOT NULL,
  UNIQUE(thread_id, seq)
);
CREATE INDEX IF NOT EXISTS app_messages_thread_seq
  ON app_messages(thread_id, seq);

CREATE TABLE IF NOT EXISTS app_audit_events (
  seq               INTEGER PRIMARY KEY AUTOINCREMENT,
  id                TEXT NOT NULL UNIQUE,
  namespace         TEXT NOT NULL,
  scope             TEXT NOT NULL,
  actor             TEXT NOT NULL,
  origin            TEXT NOT NULL,
  action            TEXT NOT NULL,
  summary           TEXT NOT NULL,
  target_ids_json   TEXT NOT NULL DEFAULT '[]',
  meta_json         TEXT NOT NULL DEFAULT '{}',
  before_json       TEXT NOT NULL DEFAULT '{}',
  after_json        TEXT NOT NULL DEFAULT '{}',
  undoable          INTEGER NOT NULL DEFAULT 1,
  undone_at         TEXT,
  redone_at         TEXT,
  redo_invalidated  INTEGER NOT NULL DEFAULT 0,
  linked_event_id   TEXT,
  created_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS app_audit_ns_seq
  ON app_audit_events(namespace, seq DESC);
CREATE INDEX IF NOT EXISTS app_audit_ns_scope_seq
  ON app_audit_events(namespace, scope, seq DESC);
";
const SCHEMA_VERSION: &str = "9";

fn node_from_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<Node> {
    Ok(Node {
        id: Some(r.get(0)?),
        kind: r.get(1)?,
        label: r.get(2)?,
        slug: r.get(3)?,
        body: r.get(4)?,
        confidence: r.get(5)?,
        source_id: r.get(6)?,
        layer: r.get(7)?,
        props: parse_props_col(r.get(8)?),
        deleted_at: r.get(9)?,
    })
}

fn parse_props_col(raw: Option<String>) -> Option<serde_json::Value> {
    raw.and_then(|s| match serde_json::from_str(&s) {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("epistia WARN: malformed JSON in node.props: {e}");
            None
        }
    })
}

fn serialize_props_opt(props: &Option<serde_json::Value>) -> Result<Option<String>> {
    match props {
        Some(v) => {
            validate_props_object(v)?;
            serde_json::to_string(v)
                .map(Some)
                .map_err(|e| Error::Other(format!("props serialization: {e}")))
        }
        None => Ok(None),
    }
}

fn json_scalar_to_sql(val: &serde_json::Value) -> Result<rusqlite::types::Value> {
    use rusqlite::types::Value as SqlVal;
    match val {
        serde_json::Value::Null => Ok(SqlVal::Null),
        // SQLite json_extract() returns integers 1/0 for JSON booleans true/false.
        serde_json::Value::Bool(b) => Ok(SqlVal::Integer(if *b { 1 } else { 0 })),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(SqlVal::Integer(i))
            } else if let Some(u) = n.as_u64() {
                if u <= i64::MAX as u64 {
                    Ok(SqlVal::Integer(u as i64))
                } else {
                    Ok(SqlVal::Real(u as f64))
                }
            } else if let Some(f) = n.as_f64() {
                Ok(SqlVal::Real(f))
            } else {
                Err(Error::Other("unsupported JSON number in PropFilter".into()))
            }
        }
        serde_json::Value::String(s) => Ok(SqlVal::Text(s.clone())),
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => Err(Error::Other(
            "PropFilter scalar predicate requires string, number, boolean, or null".into(),
        )),
    }
}

fn build_node_filter_where(
    namespace: &str,
    filter: &NodeFilter,
) -> Result<(String, Vec<rusqlite::types::Value>)> {
    use rusqlite::types::Value as SqlVal;

    let mut clauses: Vec<String> = vec!["namespace = ?1".to_string()];
    if filter.only_deleted {
        clauses.push("deleted_at IS NOT NULL".to_string());
    } else if !filter.include_deleted {
        clauses.push("deleted_at IS NULL".to_string());
    }
    let mut params: Vec<SqlVal> = vec![SqlVal::Text(namespace.to_string())];

    let push = |params: &mut Vec<SqlVal>, v: SqlVal| -> String {
        params.push(v);
        format!("?{}", params.len())
    };

    // Merge `kind` and `kinds`.
    let has_explicit_kinds_filter = filter.kind.is_some() || filter.kinds.is_some();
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
    if has_explicit_kinds_filter {
        if norm_kinds.is_empty() {
            clauses.push("1 = 0".to_string());
        } else {
            let phs: Vec<String> = norm_kinds
                .into_iter()
                .map(|k| push(&mut params, SqlVal::Text(k)))
                .collect();
            clauses.push(format!("lower(trim(kind)) IN ({})", phs.join(", ")));
        }
    } else if !filter.include_metanodes {
        clauses.push("kind NOT IN ('relation', 'label', 'summary')".to_string());
    }

    // Layers filter.
    if let Some(ls) = &filter.layers {
        if ls.is_empty() {
            clauses.push("1 = 0".to_string());
        } else {
            let mut phs = Vec::with_capacity(ls.len());
            for l in ls {
                let nl = normalize_layer_name(l)?;
                phs.push(push(&mut params, SqlVal::Text(nl)));
            }
            clauses.push(format!("layer IN ({})", phs.join(", ")));
        }
    }

    // Slug prefix filter (escaped LIKE).
    if let Some(prefix) = &filter.slug_prefix {
        if !prefix.is_empty() {
            let mut escaped = String::with_capacity(prefix.len() + 1);
            for ch in prefix.chars() {
                match ch {
                    '\\' | '%' | '_' => {
                        escaped.push('\\');
                        escaped.push(ch);
                    }
                    _ => escaped.push(ch),
                }
            }
            escaped.push('%');
            let p = push(&mut params, SqlVal::Text(escaped));
            clauses.push(format!("slug LIKE {p} ESCAPE '\\'"));
        }
    }

    // Structured JSON property predicates.
    for pred in &filter.props {
        match pred {
            PropFilter::Eq(path, val) => {
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                if val.is_null() {
                    clauses.push(format!("json_extract(props, {pp}) IS NULL"));
                } else {
                    let vp = push(&mut params, json_scalar_to_sql(val)?);
                    clauses.push(format!("json_extract(props, {pp}) = {vp}"));
                }
            }
            PropFilter::Ne(path, val) => {
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                if val.is_null() {
                    clauses.push(format!("json_extract(props, {pp}) IS NOT NULL"));
                } else {
                    let vp = push(&mut params, json_scalar_to_sql(val)?);
                    clauses.push(format!(
                        "(json_extract(props, {pp}) IS NULL OR json_extract(props, {pp}) != {vp})"
                    ));
                }
            }
            PropFilter::In(path, vals) => {
                let jp = validate_prop_path(path)?;
                if vals.is_empty() {
                    clauses.push("1 = 0".to_string());
                } else {
                    let pp = push(&mut params, SqlVal::Text(jp));
                    let mut has_null = false;
                    let mut vphs = Vec::new();
                    for v in vals {
                        if v.is_null() {
                            has_null = true;
                        } else {
                            vphs.push(push(&mut params, json_scalar_to_sql(v)?));
                        }
                    }
                    let mut parts = Vec::new();
                    if !vphs.is_empty() {
                        parts.push(format!(
                            "json_extract(props, {pp}) IN ({})",
                            vphs.join(", ")
                        ));
                    }
                    if has_null {
                        parts.push(format!("json_extract(props, {pp}) IS NULL"));
                    }
                    clauses.push(format!("({})", parts.join(" OR ")));
                }
            }
            PropFilter::NotIn(path, vals) => {
                let jp = validate_prop_path(path)?;
                if vals.is_empty() {
                    clauses.push("1 = 1".to_string());
                } else {
                    let pp = push(&mut params, SqlVal::Text(jp));
                    let mut has_null = false;
                    let mut vphs = Vec::new();
                    for v in vals {
                        if v.is_null() {
                            has_null = true;
                        } else {
                            vphs.push(push(&mut params, json_scalar_to_sql(v)?));
                        }
                    }
                    if has_null {
                        if vphs.is_empty() {
                            clauses.push(format!("json_extract(props, {pp}) IS NOT NULL"));
                        } else {
                            clauses.push(format!(
                                "(json_extract(props, {pp}) IS NOT NULL AND json_extract(props, {pp}) NOT IN ({}))",
                                vphs.join(", ")
                            ));
                        }
                    } else {
                        clauses.push(format!(
                            "(json_extract(props, {pp}) IS NULL OR json_extract(props, {pp}) NOT IN ({}))",
                            vphs.join(", ")
                        ));
                    }
                }
            }
            PropFilter::Gte(path, val)
            | PropFilter::Lte(path, val)
            | PropFilter::Gt(path, val)
            | PropFilter::Lt(path, val) => {
                if val.is_null() {
                    return Err(Error::Other(
                        "PropFilter range comparison cannot compare against null".into(),
                    ));
                }
                let op = match pred {
                    PropFilter::Gte(..) => ">=",
                    PropFilter::Lte(..) => "<=",
                    PropFilter::Gt(..) => ">",
                    PropFilter::Lt(..) => "<",
                    _ => unreachable!(),
                };
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                let vp = push(&mut params, json_scalar_to_sql(val)?);
                clauses.push(format!("json_extract(props, {pp}) {op} {vp}"));
            }
            PropFilter::Exists(path) => {
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                clauses.push(format!("json_type(props, {pp}) IS NOT NULL"));
            }
            PropFilter::MissingOrEq(path, val) => {
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                if val.is_null() {
                    clauses.push(format!("json_extract(props, {pp}) IS NULL"));
                } else {
                    let vp = push(&mut params, json_scalar_to_sql(val)?);
                    clauses.push(format!(
                        "(json_extract(props, {pp}) IS NULL OR json_extract(props, {pp}) = {vp})"
                    ));
                }
            }
            PropFilter::MissingOrLte(path, val) => {
                if val.is_null() {
                    return Err(Error::Other(
                        "PropFilter::MissingOrLte cannot compare against null".into(),
                    ));
                }
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                let vp = push(&mut params, json_scalar_to_sql(val)?);
                clauses.push(format!(
                    "(json_extract(props, {pp}) IS NULL OR json_extract(props, {pp}) <= {vp})"
                ));
            }
            PropFilter::MissingOrGt(path, val) => {
                if val.is_null() {
                    return Err(Error::Other(
                        "PropFilter::MissingOrGt cannot compare against null".into(),
                    ));
                }
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                let vp = push(&mut params, json_scalar_to_sql(val)?);
                clauses.push(format!(
                    "(json_extract(props, {pp}) IS NULL OR json_extract(props, {pp}) > {vp})"
                ));
            }
        }
    }

    Ok((clauses.join(" AND "), params))
}

/// Node usage channels (index into the delta array).
pub const CH_RECALL: usize = 0;
pub const CH_TRAVERSAL: usize = 1;
pub const CH_JUDGE: usize = 2;
pub const CH_TAG: usize = 3;
const CH_COLS: [&str; 4] = ["recall_hits", "traversal_visits", "judge_inclusions", "tag_selections"];

/// Edge usage channels.
pub const CH_EDGE_TRAVERSAL: usize = 0;
pub const CH_EDGE_JUDGE: usize = 1;
const EDGE_CH_COLS: [&str; 2] = ["traversal_visits", "judge_inclusions"];

#[derive(Default)]
struct UsageBuf {
    deltas: std::collections::HashMap<String, [i64; 4]>,
    edge_deltas: std::collections::HashMap<String, [i64; 2]>,
    last_flush: Option<std::time::Instant>,
}

#[derive(Clone)]
pub struct SqliteStore {
    conn: Arc<Mutex<Connection>>,
    usage: Arc<Mutex<UsageBuf>>,
}

impl SqliteStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        register_sqlite_vec();
        Self::from_connection(Connection::open(path)?)
    }

    pub fn open_in_memory() -> Result<Self> {
        register_sqlite_vec();
        Self::from_connection(Connection::open_in_memory()?)
    }

    fn from_connection(conn: Connection) -> Result<Self> {
        migrate(&conn)?;
        Ok(Self { conn: Arc::new(Mutex::new(conn)), usage: Arc::new(Mutex::new(UsageBuf::default())) })
    }

    /// Record usage deltas (buffered; flushed at ~1s or 64 deltas). Cheap:
    /// no synchronous hot-row write on the access path (Manage MD5).
    pub fn record_usage(&self, ids: &[String], channel: usize) {
        if ids.is_empty() || channel > 3 {
            return;
        }
        let mut buf = self.usage.lock().expect("usage mutex");
        for id in ids {
            let d = buf.deltas.entry(id.clone()).or_default();
            d[channel] += 1;
        }
        let due = buf.deltas.len() + buf.edge_deltas.len() >= 64
            || buf.last_flush.map(|t| t.elapsed() >= std::time::Duration::from_secs(1)).unwrap_or(true);
        if due {
            Self::flush_buf(&self.conn, &mut buf);
        }
    }

    /// Record edge usage deltas (buffered; flushed alongside `node_usage`).
    pub fn record_edge_usage(&self, ids: &[String], channel: usize) {
        if ids.is_empty() || channel > 1 {
            return;
        }
        let mut buf = self.usage.lock().expect("usage mutex");
        for id in ids {
            let d = buf.edge_deltas.entry(id.clone()).or_default();
            d[channel] += 1;
        }
        let due = buf.deltas.len() + buf.edge_deltas.len() >= 64
            || buf.last_flush.map(|t| t.elapsed() >= std::time::Duration::from_secs(1)).unwrap_or(true);
        if due {
            Self::flush_buf(&self.conn, &mut buf);
        }
    }

    /// Force-flush buffered node + edge usage (tests / shutdown).
    pub fn flush_usage(&self) {
        let mut buf = self.usage.lock().expect("usage mutex");
        Self::flush_buf(&self.conn, &mut buf);
    }

    fn flush_buf(conn: &Arc<Mutex<Connection>>, buf: &mut UsageBuf) {
        if buf.deltas.is_empty() && buf.edge_deltas.is_empty() {
            buf.last_flush = Some(std::time::Instant::now());
            return;
        }
        let c = conn.lock().expect("store mutex");
        let now = "strftime('%Y-%m-%dT%H:%M:%fZ','now')";
        for (id, d) in buf.deltas.drain() {
            let total: i64 = d.iter().sum();
            let _ = c.execute(
                &format!(
                    "INSERT INTO node_usage(node_id, use_count, {c0}, {c1}, {c2}, {c3}, first_used_at, last_used_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, {now}, {now})
                     ON CONFLICT(node_id) DO UPDATE SET
                       use_count = use_count + ?2,
                       {c0} = {c0} + ?3, {c1} = {c1} + ?4, {c2} = {c2} + ?5, {c3} = {c3} + ?6,
                       last_used_at = {now}",
                    c0 = CH_COLS[0], c1 = CH_COLS[1], c2 = CH_COLS[2], c3 = CH_COLS[3], now = now
                ),
                rusqlite::params![id, total, d[0], d[1], d[2], d[3]],
            );
        }
        for (id, d) in buf.edge_deltas.drain() {
            let total: i64 = d.iter().sum();
            let _ = c.execute(
                &format!(
                    "INSERT INTO edge_usage(edge_id, use_count, {c0}, {c1}, first_used_at, last_used_at)
                     VALUES (?1, ?2, ?3, ?4, {now}, {now})
                     ON CONFLICT(edge_id) DO UPDATE SET
                       use_count = use_count + ?2,
                       {c0} = {c0} + ?3, {c1} = {c1} + ?4,
                       last_used_at = {now}",
                    c0 = EDGE_CH_COLS[0], c1 = EDGE_CH_COLS[1], now = now
                ),
                rusqlite::params![id, total, d[0], d[1]],
            );
        }
        buf.last_flush = Some(std::time::Instant::now());
    }

    /// Usage aggregates for a set of nodes (for re-rank / display).
    /// Optional usage-based re-rank prior (Manage §5.2, default OFF).
    /// Multiplies rrf by (1 + w * ln(1+use_count) * recency_decay); re-orders.
    fn apply_usage_weight(&self, hits: &mut [Hit], w: f32) {
        if w <= 0.0 || hits.is_empty() {
            return;
        }
        let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
        let usage = self.usage_for(&ids);
        for h in hits.iter_mut() {
            if let Some((count, age_days)) = usage.get(&h.id) {
                let recency = 0.5f32.powf((*age_days as f32) / 30.0);
                let factor = (1.0 + (*count as f32)).ln() * recency;
                h.rrf *= 1.0 + w * factor;
            }
        }
        hits.sort_by(|a, b| b.rrf.partial_cmp(&a.rrf).unwrap_or(std::cmp::Ordering::Equal));
        for (i, h) in hits.iter_mut().enumerate() {
            h.rank = (i + 1) as u32;
        }
    }

    /// Usage aggregates for a set of nodes: (use_count, age_days).
    pub fn usage_for(&self, ids: &[String]) -> std::collections::HashMap<String, (i64, f64)> {
        let mut out = std::collections::HashMap::new();
        if ids.is_empty() {
            return out;
        }
        let c = self.conn();
        let ph = (1..=ids.len()).map(|i| format!("?{i}")).collect::<Vec<_>>().join(",");
        if let Ok(mut stmt) = c.prepare(&format!("SELECT node_id, use_count, (julianday('now') - julianday(last_used_at)) FROM node_usage WHERE node_id IN ({ph})")) {
            let refs: Vec<&dyn rusqlite::ToSql> = ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            if let Ok(rows) = stmt.query_map(refs.as_slice(), |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?, r.get::<_, Option<f64>>(2)?.unwrap_or(0.0)))) {
                for row in rows.flatten() {
                    out.insert(row.0, (row.1, row.2));
                }
            }
        }
        out
    }

    /// Detailed read/access counters and age for a batch of nodes.
    pub fn node_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> std::collections::HashMap<String, crate::model::NodeUsage> {
        let mut out = std::collections::HashMap::new();
        if ids.is_empty() {
            return out;
        }
        self.flush_usage();
        let c = self.conn();
        let ph = graph::placeholders_from(ids.len(), 2);
        let sql = format!(
            "SELECT n.id, n.created_at, MAX(0.0, julianday('now') - julianday(n.created_at)),
                    COALESCE(u.use_count, 0), COALESCE(u.recall_hits, 0),
                    COALESCE(u.traversal_visits, 0), COALESCE(u.judge_inclusions, 0),
                    COALESCE(u.tag_selections, 0), u.first_used_at, u.last_used_at
             FROM node n
             LEFT JOIN node_usage u ON u.node_id = n.id
             WHERE n.namespace = ?1 AND n.id IN ({ph})"
        );
        let mut refs: Vec<&dyn rusqlite::ToSql> = vec![&namespace];
        for id in ids {
            refs.push(id);
        }
        if let Ok(mut stmt) = c.prepare(&sql) {
            if let Ok(rows) = stmt.query_map(refs.as_slice(), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    crate::model::NodeUsage {
                        created_at: r.get(1)?,
                        age_days: r.get::<_, Option<f64>>(2)?.unwrap_or(0.0),
                        use_count: r.get(3)?,
                        recall_hits: r.get(4)?,
                        traversal_visits: r.get(5)?,
                        judge_inclusions: r.get(6)?,
                        tag_selections: r.get(7)?,
                        first_used_at: r.get(8)?,
                        last_used_at: r.get(9)?,
                    },
                ))
            }) {
                for (id, st) in rows.flatten() {
                    out.insert(id, st);
                }
            }
        }
        out
    }

    /// Detailed read/access counters and age for a batch of edges.
    pub fn edge_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> std::collections::HashMap<String, crate::model::EdgeUsage> {
        let mut out = std::collections::HashMap::new();
        if ids.is_empty() {
            return out;
        }
        self.flush_usage();
        let c = self.conn();
        let ph = graph::placeholders_from(ids.len(), 2);
        let sql = format!(
            "SELECT e.id, e.created_at, MAX(0.0, julianday('now') - julianday(e.created_at)),
                    COALESCE(u.use_count, 0), COALESCE(u.traversal_visits, 0),
                    COALESCE(u.judge_inclusions, 0), u.first_used_at, u.last_used_at
             FROM edge e
             LEFT JOIN edge_usage u ON u.edge_id = e.id
             WHERE e.namespace = ?1 AND e.id IN ({ph})"
        );
        let mut refs: Vec<&dyn rusqlite::ToSql> = vec![&namespace];
        for id in ids {
            refs.push(id);
        }
        if let Ok(mut stmt) = c.prepare(&sql) {
            if let Ok(rows) = stmt.query_map(refs.as_slice(), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    crate::model::EdgeUsage {
                        created_at: r.get(1)?,
                        age_days: r.get::<_, Option<f64>>(2)?.unwrap_or(0.0),
                        use_count: r.get(3)?,
                        traversal_visits: r.get(4)?,
                        judge_inclusions: r.get(5)?,
                        first_used_at: r.get(6)?,
                        last_used_at: r.get(7)?,
                    },
                ))
            }) {
                for (id, st) in rows.flatten() {
                    out.insert(id, st);
                }
            }
        }
        out
    }

    /// Record an action (query embedding + tags used) for later reuse (MD5).
    pub fn record_action(&self, query_embedding: &[f32], tag_ids: &[String]) -> Result<()> {
        let blob: Vec<u8> = query_embedding.iter().flat_map(|f| f.to_le_bytes()).collect();
        let tags = serde_json::to_string(tag_ids).unwrap_or_default();
        self.conn().execute(
            "INSERT INTO action_memory(id, query_embedding, tag_ids, use_count, last_used_at)
             VALUES (?1, ?2, ?3, 1, strftime('%Y-%m-%dT%H:%M:%fZ','now'))",
            rusqlite::params![uuid::Uuid::now_v7().to_string(), blob, tags],
        )?;
        Ok(())
    }

    /// Suggest tags from similar past actions (KNN cosine over query embeddings).
    /// Returns (tag_ids, similarity) decaying suggestion priors, not hard filters.
    pub fn action_suggestions(&self, query_embedding: &[f32], k: usize) -> Vec<(Vec<String>, f32)> {
        let c = self.conn();
        let mut rows: Vec<(Vec<f32>, Vec<String>, f64)> = Vec::new();
        if let Ok(mut stmt) = c.prepare("SELECT query_embedding, tag_ids, (julianday('now') - julianday(last_used_at)) FROM action_memory") {
            if let Ok(it) = stmt.query_map([], |r| {
                Ok((r.get::<_, Vec<u8>>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<f64>>(2)?.unwrap_or(0.0)))
            }) {
                for row in it.flatten() {
                    let emb: Vec<f32> = row.0.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                    let tags: Vec<String> = serde_json::from_str(&row.1).unwrap_or_default();
                    rows.push((emb, tags, row.2));
                }
            }
        }
        let mut scored: Vec<(Vec<String>, f32)> = rows
            .iter()
            .map(|(emb, tags, age)| {
                let dot: f32 = emb.iter().zip(query_embedding).map(|(a, b)| a * b).sum();
                let na: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
                let nb: f32 = query_embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
                let cos = if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) };
                let decay = 0.5f32.powf((*age as f32) / 30.0);
                (tags.clone(), cos * decay)
            })
            .filter(|(_, s)| *s > 0.5)
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        scored
    }

    /// Internal seam for tests and later phases (search, judge).
    /// **Do not call other `SqliteStore` methods while holding this guard** —
    /// the mutex is not reentrant and they will deadlock.
    /// Direct connection handle (internal / SQLite-specific tests only; not on `GraphStore`).
    #[doc(hidden)]
    pub fn conn(&self) -> MutexGuard<'_, Connection> {
        self.conn.lock().expect("store mutex poisoned")
    }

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
                "INSERT INTO node(id, namespace, kind, label, slug, body, confidence, source_id, layer, props)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                rusqlite::params![
                    id, namespace, node.kind, node.label, node.slug,
                    node.body, node.confidence, node.source_id, node.layer, props_json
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
                    let updated = tx.execute(
                        "UPDATE edge
                         SET status = 'superseded',
                             valid_until = COALESCE(valid_until, ?3),
                             evidence = json_set(
                               COALESCE(evidence, '{}'),
                               '$.superseded',
                               json_object(
                                 'reason', 'source updated',
                                 'old_source_id', ?4,
                                 'new_source_id', ?5,
                                 'at', ?3
                               )
                             )
                         WHERE id = ?1 AND namespace = ?2 AND status IN ('confirmed', 'proposed')",
                        rusqlite::params![eid, namespace, &norm_ts, old_source_id, new_source_id],
                    )?;
                    edges_superseded += updated;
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
                   AND e.src = ?2
                   AND e.dst = ?3
                   AND e.status IN ('confirmed', 'proposed')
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
                   AND e.src = ?2
                   AND e.dst = ?3
                   AND e.status IN ('confirmed', 'proposed', 'rejected')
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
                            WHEN 'proposed' THEN 1
                            ELSE 2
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
        let meta: Option<(String, Option<String>)> = conn
            .query_row(
                "SELECT status, evidence FROM edge WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![edge_id, namespace],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((current_status, evidence_json)) = meta else {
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

        let Some(effective_p) = crate::corroboration::combine_corroboration_p(&scores, alpha)
        else {
            return Ok(None);
        };

        let has_human_review = evidence_json
            .as_deref()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            .and_then(|v| v.get("human_review").cloned())
            .is_some();

        let final_status = if has_human_review || current_status == "superseded" {
            // Preserve explicit human curation or supersession; still refresh judge_p for transparency.
            conn.execute(
                "UPDATE edge SET judge_p = ?3 WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![edge_id, namespace, effective_p],
            )?;
            match current_status.as_str() {
                "confirmed" => EdgeStatus::Confirmed,
                "rejected" => EdgeStatus::Rejected,
                "superseded" => EdgeStatus::Superseded,
                _ => EdgeStatus::Proposed,
            }
        } else {
            let st = crate::corroboration::classify_edge_status(effective_p, margin);
            conn.execute(
                "UPDATE edge SET judge_p = ?3, status = ?4 WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![edge_id, namespace, effective_p, st.as_str()],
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
            "SELECT s.id, s.uri, s.payload, m.char_start, m.char_end
             FROM mention m
             JOIN source s ON s.id = m.source_id
             JOIN node n ON n.id = m.node_id
             WHERE n.namespace = ?1 AND m.node_id IN ({ph})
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
                "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at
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
                "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at
                 FROM node
                 WHERE namespace = ?1 AND slug = ?2 AND deleted_at IS NULL",
                [namespace, slug],
                node_from_row,
            )
            .optional()
            .map_err(Into::into)
    }

    /// Field-level update. Returns whether the node existed. FTS is kept in
    /// sync by trigger; re-embedding is the caller's (facade's) job.
    pub fn update_node(&self, namespace: &str, id: &str, u: &NodeUpdate) -> Result<bool> {
        self.update_node_with_vector(namespace, id, u, None)
    }

    fn update_node_in_tx(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        id: &str,
        u: &NodeUpdate,
        vec_json: Option<&str>,
    ) -> Result<bool> {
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

        let existing_meta: Option<(String, Option<String>)> = tx
            .query_row(
                "SELECT layer, deleted_at FROM node WHERE id = ?1 AND namespace = ?2",
                [id, namespace],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((node_layer, deleted_at)) = existing_meta else {
            return Ok(false);
        };
        check_layer_writable(tx, namespace, &node_layer)?;

        let existed = if sets.is_empty() {
            true
        } else {
            sets.push("updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')".to_string());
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
        let props_json = serialize_props_opt(&node.props)?;
        let id = node.id.unwrap_or_else(|| Uuid::now_v7().to_string());
        tx.execute(
            "INSERT INTO node(id, namespace, kind, label, slug, body, confidence, source_id, layer, props, deleted_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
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
                node.deleted_at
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
        let now = crate::temporal::now_utc_iso();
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

        let now = crate::temporal::now_utc_iso();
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
        check_layer_writable(tx, namespace, &layer)?;
        tx.execute(
            "INSERT INTO edge(id, namespace, src, dst, rel_id, weight, status, evidence, valid_from, valid_until, layer)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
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
                layer
            ],
        )?;
        Ok(id)
    }

    fn set_edge_status_in_tx(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        edge_id: &str,
        status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<bool> {
        let n = if let Some(r) = reason {
            tx.execute(
                "UPDATE edge SET status = ?3,
                 evidence = json_set(COALESCE(evidence, '{}'), '$.human_review',
                            json_object('status', ?3, 'reason', ?4, 'at', strftime('%Y-%m-%dT%H:%M:%fZ','now')))
                 WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![edge_id, namespace, status.as_str(), r],
            )?
        } else {
            tx.execute(
                "UPDATE edge SET status = ?3 WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![edge_id, namespace, status.as_str()],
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
            "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer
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
            tx.execute("DELETE FROM edge_evidence WHERE edge_id = ?1", [eid])?;
            tx.execute("DELETE FROM edge_usage WHERE edge_id = ?1", [eid])?;
            tx.execute("DELETE FROM edge WHERE id = ?1", [eid])?;
        }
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

    // -- search ---------------------------------------------------------------

    /// Text-only arm (no embedder needed, D18). Hybrid/semantic modes need a
    /// query vector — use `recall_vectorized`.
    pub fn recall(&self, namespace: &str, query: &str, opts: &RecallOpts) -> Result<Vec<Hit>> {
        match opts.mode {
            RecallMode::TextOnly => self.recall_text(namespace, query, opts),
            _ => Err(Error::NoEmbedder),
        }
    }

    pub fn recall_text(&self, namespace: &str, query: &str, opts: &RecallOpts) -> Result<Vec<Hit>> {
        let match_expr = text::fts_query(query);
        if match_expr.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn();
        // Namespace and optional layer filter run BEFORE ranking/limit (v0.11).
        let mut next_param = 4usize;
        let kind_clause = if opts.kind.is_some() {
            let kp = next_param;
            next_param += 1;
            format!("AND n.kind = ?{kp}")
        } else {
            "AND n.kind NOT IN ('relation', 'label', 'summary')".to_string()
        };
        let layer_list: Vec<String> = opts
            .layers
            .as_ref()
            .map(|ls| ls.iter().map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default();
        let layer_clause = if !layer_list.is_empty() {
            let ph = graph::placeholders_from(layer_list.len(), next_param);
            format!("AND n.layer IN ({ph})")
        } else {
            String::new()
        };
        let sql = format!(
            "SELECT n.id, n.label, n.kind
             FROM node_fts f JOIN node n ON n.rowid = f.rowid
             WHERE node_fts MATCH ?1 AND n.namespace = ?2 AND n.deleted_at IS NULL {kind_clause} {layer_clause}
             ORDER BY bm25(node_fts) LIMIT ?3"
        );
        let lim = opts.limit as i64;
        let mut params: Vec<&dyn rusqlite::ToSql> = vec![&match_expr, &namespace, &lim];
        if let Some(kind) = &opts.kind {
            params.push(kind);
        }
        for l in &layer_list {
            params.push(l);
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
                    "WITH text_hits AS (
                       SELECT f.rowid, ROW_NUMBER() OVER (ORDER BY bm25(node_fts)) AS rk
                       FROM node_fts f JOIN node n ON n.rowid = f.rowid
                       WHERE node_fts MATCH ?1 AND n.namespace = ?3 AND n.deleted_at IS NULL AND n.layer IN ({lph})
                         AND ((?5 IS NULL AND n.kind NOT IN ('relation', 'label', 'summary')) OR n.kind = ?5)
                       LIMIT 100
                     ),
                     vec_hits AS (
                       SELECT rowid, ROW_NUMBER() OVER (ORDER BY distance) AS rk
                       FROM node_vec
                       WHERE embedding MATCH ?2 AND k = 100 AND namespace = ?3
                     ),
                     fused AS (
                       SELECT n.id, n.label, n.kind,
                              COALESCE(1.0/(60 + t.rk), 0) + COALESCE(1.0/(60 + v.rk), 0) AS rrf,
                              (t.rowid IS NOT NULL) AS via_text, (v.rowid IS NOT NULL) AS via_vec
                       FROM node n
                       LEFT JOIN text_hits t ON t.rowid = n.rowid
                       LEFT JOIN vec_hits  v ON v.rowid = n.rowid
                       WHERE n.namespace = ?3 AND n.deleted_at IS NULL AND n.layer IN ({lph}) AND (t.rowid IS NOT NULL OR v.rowid IS NOT NULL)
                         AND ((?5 IS NULL AND n.kind NOT IN ('relation', 'label', 'summary')) OR n.kind = ?5)
                     )
                     SELECT * FROM fused ORDER BY rrf DESC LIMIT ?4"
                ),
                RecallMode::SemanticOnly => format!(
                    "WITH vec_hits AS (
                       SELECT rowid, ROW_NUMBER() OVER (ORDER BY distance) AS rk
                       FROM node_vec
                       WHERE embedding MATCH ?2 AND k = 100 AND namespace = ?3
                     )
                     SELECT n.id, n.label, n.kind, 1.0/(60 + v.rk) AS rrf, 0 AS via_text, 1 AS via_vec
                     FROM node n
                     JOIN vec_hits v ON v.rowid = n.rowid
                     WHERE n.namespace = ?3 AND n.deleted_at IS NULL AND n.layer IN ({lph})
                       AND ((?5 IS NULL AND n.kind NOT IN ('relation', 'label', 'summary')) OR n.kind = ?5)
                     ORDER BY rrf DESC LIMIT ?4"
                ),
                RecallMode::TextOnly => unreachable!(),
            };
            &sql_owned
        };
        let conn = self.conn();
        let mut stmt = conn.prepare(sql)?;
        let lim = opts.limit as i64;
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
        let conn = self.conn();
        // Tag-aware `via`: if any `via` item matches a `kind='label'` tag (by id or
        // normalized label), expand it to its assigned relation node ids from `node_label`.
        let effective_opts = if let Some(via) = &opts.via {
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
            let mut cloned = opts.clone();
            cloned.via = Some(expanded_via);
            std::borrow::Cow::Owned(cloned)
        } else {
            std::borrow::Cow::Borrowed(opts)
        };
        let is_point_in_time = effective_opts.as_of.is_some();
        let (sql, _last, has_ts, has_min_p) = graph::walk_sql(&effective_opts);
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
        let edge_sql = graph::edges_sql(
            ids.len(),
            is_point_in_time,
            effective_opts.include_proposed,
            has_ts,
            has_min_p,
            layer_list.len(),
        );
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
                ))
            })?
            .map(|row| {
                let (id, src, dst, rel_id, weight, judge_p, status, age_days, valid_from, valid_until, source_count, layer) = row?;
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
        let conn = self.conn();

        // Scope seeds defensively to `namespace` (v0.14) and optional `opts.layers`.
        let layer_list: Vec<String> = opts
            .layers
            .as_ref()
            .map(|ls| ls.iter().map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default();
        let seed_ph = graph::placeholders_from(opts.seeds.len(), 2);
        let seed_layer_clause = if !layer_list.is_empty() {
            let lph = graph::placeholders_from(layer_list.len(), 2 + opts.seeds.len());
            format!(" AND layer IN ({lph})")
        } else {
            String::new()
        };
        let seed_sql = format!(
            "SELECT id FROM node WHERE namespace = ?1 AND deleted_at IS NULL AND id IN ({seed_ph}){seed_layer_clause}"
        );
        let mut seed_params: Vec<&dyn rusqlite::ToSql> =
            Vec::with_capacity(opts.seeds.len() + layer_list.len() + 1);
        seed_params.push(&namespace);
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
        let is_point_in_time = opts.as_of.is_some();
        let cutoff_ts = match &opts.as_of {
            Some(raw) => crate::temporal::normalize_timestamp(raw)?,
            None => crate::temporal::now_utc_iso(),
        };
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
            let esql = graph::edges_sql(
                ids.len(),
                is_point_in_time,
                opts.include_proposed,
                true,
                ppr_min_p.is_some(),
                layer_list.len(),
            );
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
                    ))
                })?
                .map(|row| {
                    let (id, src, dst, rel_id, weight, judge_p, status, age_days, valid_from, valid_until, source_count, layer) = row?;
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
                "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer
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
            "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer
             FROM edge WHERE namespace = ?1 AND status = 'proposed' ORDER BY created_at",
        )?;
        let rows = stmt.query_map([namespace], edge_row)?.collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// Non-rejected edges between two nodes (either direction is NOT implied;
    /// this is the stored direction only — traversal handles inverses).
    pub fn edges_between(&self, namespace: &str, src: &str, dst: &str) -> Result<Vec<EdgeRow>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer
             FROM edge WHERE namespace = ?1 AND src = ?2 AND dst = ?3 AND status <> 'rejected'",
        )?;
        let rows = stmt.query_map(rusqlite::params![namespace, src, dst], edge_row)?
            .collect::<std::result::Result<_, _>>()?;
        Ok(rows)
    }

    /// P1 outcome: always record judge_p; status transitions are the
    /// caller's policy (reason.rs applies the D39-consistent rule).
    pub fn set_edge_judgement(&self, namespace: &str, id: &str, judge_p: f32, status: &str) -> Result<()> {
        self.conn().execute(
            "UPDATE edge SET judge_p = ?3, status = ?4 WHERE id = ?1 AND namespace = ?2",
            rusqlite::params![id, namespace, judge_p, status],
        )?;
        Ok(())
    }

    /// Human review decision (the D39 caller, View V3): status only, judge_p
    /// untouched; the decision is stamped into evidence as human_review.
    pub fn set_edge_status(&self, namespace: &str, id: &str, status: &str) -> Result<bool> {
        let n = self.conn().execute(
            "UPDATE edge SET status = ?3,
             evidence = json_set(COALESCE(evidence, '{}'), '$.human_review',
                        json_object('status', ?3, 'at', strftime('%Y-%m-%dT%H:%M:%fZ','now')))
             WHERE id = ?1 AND namespace = ?2",
            rusqlite::params![id, namespace, status],
        )?;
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
        let n = self.conn().execute(
            "UPDATE edge SET status = ?3,
             evidence = json_set(COALESCE(evidence, '{}'), '$.human_review',
                        json_object('status', ?3, 'reason', ?4, 'at', strftime('%Y-%m-%dT%H:%M:%fZ','now')))
             WHERE id = ?1 AND namespace = ?2",
            rusqlite::params![id, namespace, status.as_str(), reason],
        )?;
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
        let conn = self.conn();
        // Close `old_edge.valid_until` automatically if still open, aligning with
        // `new_edge.valid_from` (when set) or `now` so point-in-time queries see a seamless transition.
        let new_valid_from: Option<String> = conn
            .query_row(
                "SELECT valid_from FROM edge WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![new_edge_id, namespace],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        conn.execute(
            "UPDATE edge SET status = 'superseded',
             valid_until = COALESCE(valid_until, ?5, strftime('%Y-%m-%dT%H:%M:%fZ','now')),
             evidence = json_set(COALESCE(evidence, '{}'), '$.superseded',
                        json_object('by', ?3, 'reason', ?4, 'at', strftime('%Y-%m-%dT%H:%M:%fZ','now')))
             WHERE id = ?1 AND namespace = ?2",
            rusqlite::params![old_edge_id, namespace, new_edge_id, reason, new_valid_from],
        )?;
        conn.execute(
            "UPDATE edge SET status = 'confirmed',
             evidence = json_set(COALESCE(evidence, '{}'), '$.supersedes',
                        json_object('edge_id', ?3, 'reason', ?4, 'at', strftime('%Y-%m-%dT%H:%M:%fZ','now')))
             WHERE id = ?1 AND namespace = ?2",
            rusqlite::params![new_edge_id, namespace, old_edge_id, reason],
        )?;
        let (ea, eb) = if old_edge_id < new_edge_id {
            (old_edge_id, new_edge_id)
        } else {
            (new_edge_id, old_edge_id)
        };
        conn.execute(
            "UPDATE contradiction SET resolved = 1 WHERE edge_a = ?1 AND edge_b = ?2",
            rusqlite::params![ea, eb],
        )?;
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
            conn.execute(
                "UPDATE edge SET status = 'confirmed',
                 evidence = json_set(COALESCE(evidence, '{}'), '$.resolution',
                            json_object('contradiction_id', ?3, 'outcome', 'kept', 'replaced', ?4, 'reason', ?5, 'at', strftime('%Y-%m-%dT%H:%M:%fZ','now')))
                 WHERE id = ?1 AND namespace = ?2",
                rusqlite::params![winner, namespace, contradiction_id, loser, reason],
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
            let valid_until_sql = if loser_status == EdgeStatus::Superseded {
                "valid_until = COALESCE(valid_until, ?7, strftime('%Y-%m-%dT%H:%M:%fZ','now')),"
            } else {
                ""
            };
            conn.execute(
                &format!(
                    "UPDATE edge SET status = ?3,
                     {valid_until_sql}
                     evidence = json_set(COALESCE(evidence, '{{}}'), '{ev_path}',
                                json_object('by', ?4, 'contradiction_id', ?5, 'outcome', ?3, 'reason', ?6, 'at', strftime('%Y-%m-%dT%H:%M:%fZ','now')))
                     WHERE id = ?1 AND namespace = ?2"
                ),
                rusqlite::params![loser, namespace, loser_status.as_str(), winner, contradiction_id, reason, winner_valid_from],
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
                    "SELECT e.dst, d.label, lower(trim(r.label)), e.src, s.label
                     FROM edge_resolved e
                     JOIN node s ON s.id = e.src
                     JOIN node d ON d.id = e.dst
                     JOIN node r ON r.id = e.rel_id
                     WHERE e.namespace = ?1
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
                    "SELECT e.dst, d.label, lower(trim(r.label)), e.src, s.label
                     FROM edge_resolved e
                     JOIN node s ON s.id = e.src
                     JOIN node d ON d.id = e.dst
                     JOIN node r ON r.id = e.rel_id
                     WHERE e.namespace = ?1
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
                    "SELECT lower(trim(r.label)) AS rel,
                            COUNT(*) AS cnt,
                            COUNT(DISTINCT e.src) AS srcs,
                            COUNT(DISTINCT e.dst) AS dsts
                     FROM edge_resolved e
                     JOIN node r ON r.id = e.rel_id
                     WHERE e.namespace = ?1
                       AND {status_sql}
                       AND (e.valid_from IS NULL OR e.valid_from <= ?3)
                       AND (e.valid_until IS NULL OR e.valid_until > ?3)
                       AND lower(trim(r.label)) = ?2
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
                    "SELECT lower(trim(r.label)) AS rel,
                            COUNT(*) AS cnt,
                            COUNT(DISTINCT e.src) AS srcs,
                            COUNT(DISTINCT e.dst) AS dsts
                     FROM edge_resolved e
                     JOIN node r ON r.id = e.rel_id
                     WHERE e.namespace = ?1
                       AND {status_sql}
                       AND (e.valid_from IS NULL OR e.valid_from <= ?2)
                       AND (e.valid_until IS NULL OR e.valid_until > ?2)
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
                    "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at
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
                    "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at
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
                    "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at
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
                    "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at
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
    /// and parameterized `node.props` predicates (Schema v8).
    pub fn query_nodes(&self, namespace: &str, filter: &NodeFilter) -> Result<Vec<Node>> {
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
            "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at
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
                "(e.status = 'confirmed' OR (e.status = 'proposed' AND e.judge_p IS NOT NULL AND e.judge_p >= {}))",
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
            "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at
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
             WHERE e.namespace = ?1 AND e.status IN ('confirmed', 'proposed')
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
            "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.created_at,
                    (SELECT COUNT(*) FROM edge e WHERE e.namespace = n.namespace AND e.rel_id = n.id AND e.status != 'rejected')
             FROM node n
             WHERE n.namespace = ?1 AND n.deleted_at IS NULL AND n.kind = 'relation' AND n.created_at > ?2
             ORDER BY n.created_at ASC, n.id ASC"
        } else {
            "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, n.created_at,
                    (SELECT COUNT(*) FROM edge e WHERE e.namespace = n.namespace AND e.rel_id = n.id AND e.status != 'rejected')
             FROM node n
             WHERE n.namespace = ?1 AND n.deleted_at IS NULL AND n.kind = 'relation'
             ORDER BY n.created_at ASC, n.id ASC"
        };
        let mut stmt = conn.prepare(sql)?;
        let mapper = |r: &rusqlite::Row<'_>| {
            Ok((
                node_from_row(r)?,
                r.get::<_, String>(10)?,
                r.get::<_, i64>(11)? as usize,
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
            "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at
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
            "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at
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
            "SELECT id, kind, label, slug, body, confidence, source_id, layer, props, deleted_at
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
                    e.valid_from, e.valid_until, e.layer
             FROM edge_resolved e
             JOIN node s ON s.id = e.src
             JOIN node d ON d.id = e.dst
             JOIN node r ON r.id = e.rel_id
             WHERE e.namespace = ?1
               AND s.deleted_at IS NULL AND d.deleted_at IS NULL AND r.deleted_at IS NULL
               AND e.status IN ({status_list}){temporal_sql}
             ORDER BY CASE e.status WHEN 'confirmed' THEN 0 WHEN 'proposed' THEN 1 ELSE 2 END,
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
                    e.valid_from, e.valid_until, e.layer
             FROM edge_resolved e
             JOIN node s ON s.id = e.src
             JOIN node d ON d.id = e.dst
             JOIN node r ON r.id = e.rel_id
             WHERE e.namespace = ?1
               AND s.deleted_at IS NULL AND d.deleted_at IS NULL AND r.deleted_at IS NULL
               AND (e.src = ?2 OR e.dst = ?2)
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
                    e.valid_from, e.valid_until, e.layer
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
            "SELECT m.node_id, s.id, s.uri, m.char_start, m.char_end, s.ingested_at
             FROM mention m
             JOIN source s ON s.id = m.source_id
             WHERE m.node_id IN ({ph})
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
                "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, v.embedding
                 FROM node n
                 LEFT JOIN node_vec v ON v.rowid = n.rowid
                 WHERE n.namespace = ?1 AND n.deleted_at IS NULL{node_layer_clause}
                 ORDER BY n.created_at ASC, n.id ASC"
            )
        } else {
            format!(
                "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, NULL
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
                let blob_opt: Option<Vec<u8>> = r.get(10)?;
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
            "SELECT id, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer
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
                    "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, v.embedding
                     FROM node n
                     LEFT JOIN node_vec v ON v.rowid = n.rowid
                     WHERE n.namespace = ?1 AND n.deleted_at IS NULL AND n.id IN ({ph})"
                )
            } else {
                format!(
                    "SELECT n.id, n.kind, n.label, n.slug, n.body, n.confidence, n.source_id, n.layer, n.props, n.deleted_at, NULL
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
                let blob_opt: Option<Vec<u8>> = r.get(10)?;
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
            tx.execute(
                "INSERT INTO node(id, namespace, kind, label, slug, body, confidence, source_id, layer, props)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                 ON CONFLICT(id) DO UPDATE SET
                   kind = excluded.kind,
                   label = excluded.label,
                   slug = excluded.slug,
                   body = excluded.body,
                   confidence = excluded.confidence,
                   source_id = excluded.source_id,
                   layer = excluded.layer,
                   props = excluded.props,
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
            tx.execute(
                "INSERT INTO edge(id, namespace, src, dst, rel_id, weight, judge_p, status, evidence, valid_from, valid_until, layer)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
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
                   layer = excluded.layer",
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

fn edge_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<EdgeRow> {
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
    })
}

// -- async seam (Q7): sync store on blocking threads -------------------------

#[async_trait]
impl GraphStore for SqliteStore {
    async fn add_node(&self, namespace: &str, node: Node) -> Result<String> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.add_node(&ns, node)).await?
    }

    async fn add_nodes_with_vectors(
        &self,
        namespace: &str,
        items: Vec<(Node, Option<Vec<f32>>)>,
    ) -> Result<Vec<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.add_nodes_with_vectors(&ns, items)).await?
    }

    async fn get_node(&self, namespace: &str, id: &str) -> Result<Option<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.get_node(&ns, &id)).await?
    }

    async fn get_node_by_slug(&self, namespace: &str, slug: &str) -> Result<Option<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let slug = slug.to_string();
        tokio::task::spawn_blocking(move || s.get_node_by_slug(&ns, &slug)).await?
    }

    async fn soft_delete_node(&self, namespace: &str, id: &str) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.soft_delete_node(&ns, &id)).await?
    }

    async fn restore_node(&self, namespace: &str, id: &str) -> Result<RestoreOutcome> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.restore_node(&ns, &id)).await?
    }

    async fn apply_batch(&self, namespace: &str, ops: Vec<BatchOp>) -> Result<BatchReport> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.apply_batch(&ns, ops)).await?
    }

    async fn edges_for_nodes_raw(
        &self,
        namespace: &str,
        node_ids: &[String],
        extra_edge_ids: &[String],
    ) -> Result<Vec<EdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let nids = node_ids.to_vec();
        let eids = extra_edge_ids.to_vec();
        tokio::task::spawn_blocking(move || s.edges_for_nodes_raw(&ns, &nids, &eids)).await?
    }

    async fn node_exists(&self, namespace: &str, id: &str) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.node_exists(&ns, &id)).await?
    }

    async fn nodes_by_ids(&self, namespace: &str, ids: &[String]) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = ids.to_vec();
        tokio::task::spawn_blocking(move || s.nodes_by_ids(&ns, &ids)).await?
    }

    async fn update_node(&self, namespace: &str, id: &str, u: &NodeUpdate) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let u = u.clone();
        tokio::task::spawn_blocking(move || s.update_node(&ns, &id, &u)).await?
    }

    async fn update_node_with_vector(
        &self,
        namespace: &str,
        id: &str,
        u: &NodeUpdate,
        embedding: Option<&[f32]>,
    ) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let u = u.clone();
        let emb = embedding.map(|e| e.to_vec());
        tokio::task::spawn_blocking(move || s.update_node_with_vector(&ns, &id, &u, emb.as_deref()))
            .await?
    }

    async fn delete_node(&self, namespace: &str, id: &str) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.delete_node(&ns, &id)).await?
    }

    async fn upsert_vector(&self, namespace: &str, id: &str, embedding: &[f32]) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let v = embedding.to_vec();
        tokio::task::spawn_blocking(move || s.upsert_vector(&ns, &id, &v)).await?
    }

    async fn set_embedder(&self, model: &str, dim: usize) -> Result<()> {
        let s = self.clone();
        let model = model.to_string();
        tokio::task::spawn_blocking(move || s.set_embedder(&model, dim)).await?
    }

    async fn node_vec_exists(&self) -> bool {
        let s = self.clone();
        tokio::task::spawn_blocking(move || s.node_vec_exists())
            .await
            .unwrap_or(false)
    }

    async fn find_relation_node(
        &self,
        namespace: &str,
        label: &str,
        body: Option<&str>,
    ) -> Result<Option<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let label = label.to_string();
        let body = body.map(str::to_string);
        tokio::task::spawn_blocking(move || s.find_relation_node(&ns, &label, body.as_deref()))
            .await?
    }

    async fn find_content_node_by_label(
        &self,
        namespace: &str,
        label: &str,
        preferred_kind: Option<&str>,
    ) -> Result<Option<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let label = label.to_string();
        let pref = preferred_kind.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.find_content_node_by_label(&ns, &label, pref.as_deref())
        })
        .await?
    }

    async fn find_relation_by_label(&self, namespace: &str, label: &str) -> Result<Option<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let label = label.to_string();
        tokio::task::spawn_blocking(move || s.find_relation_by_label(&ns, &label)).await?
    }

    async fn find_relation_body_by_label(
        &self,
        namespace: &str,
        rel_label: &str,
    ) -> Result<Option<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rl = rel_label.to_string();
        tokio::task::spawn_blocking(move || s.find_relation_body_by_label(&ns, &rl)).await?
    }

    async fn find_similar_relation_same_label(
        &self,
        namespace: &str,
        rel_label: &str,
        query_vec: &[f32],
        min_cosine: f32,
    ) -> Result<Option<(String, f32)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rl = rel_label.to_string();
        let qv = query_vec.to_vec();
        tokio::task::spawn_blocking(move || {
            s.find_similar_relation_same_label(&ns, &rl, &qv, min_cosine)
        })
        .await?
    }

    async fn relation_nodes(&self, namespace: &str) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.relation_nodes(&ns)).await?
    }

    async fn content_nodes_summary(&self, namespace: &str) -> Result<Vec<NodeSummary>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.content_nodes_summary(&ns)).await?
    }

    async fn list_nodes_by_kind(
        &self,
        namespace: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let kind = kind.map(str::to_string);
        tokio::task::spawn_blocking(move || s.list_nodes_by_kind(&ns, kind.as_deref(), limit))
            .await?
    }

    async fn nodes_by_kind_all_namespaces(
        &self,
        kind: &str,
    ) -> Result<Vec<(String, String, String)>> {
        let s = self.clone();
        let kind = kind.to_string();
        tokio::task::spawn_blocking(move || s.nodes_by_kind_all_namespaces(&kind)).await?
    }

    async fn list_nodes_in_layer(
        &self,
        namespace: &str,
        layer: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let layer = layer.to_string();
        let kind = kind.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.list_nodes_in_layer(&ns, &layer, kind.as_deref(), limit)
        })
        .await?
    }

    async fn query_nodes(&self, namespace: &str, filter: &NodeFilter) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let filter = filter.clone();
        tokio::task::spawn_blocking(move || s.query_nodes(&ns, &filter)).await?
    }

    async fn count_nodes(&self, namespace: &str, filter: &NodeFilter) -> Result<usize> {
        let s = self.clone();
        let ns = namespace.to_string();
        let filter = filter.clone();
        tokio::task::spawn_blocking(move || s.count_nodes(&ns, &filter)).await?
    }

    async fn community_graph_edges(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
        include_tentative: bool,
    ) -> Result<Vec<CommunityEdge>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let layers = layers.map(|l| l.to_vec());
        tokio::task::spawn_blocking(move || {
            s.community_graph_edges(&ns, layers.as_deref(), include_tentative)
        })
        .await?
    }

    async fn nearest_content_nodes(
        &self,
        namespace: &str,
        query_vec: &[f32],
        limit: usize,
        min_cosine: f32,
    ) -> Result<Vec<(String, String, String, f32)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let qv = query_vec.to_vec();
        tokio::task::spawn_blocking(move || s.nearest_content_nodes(&ns, &qv, limit, min_cosine))
            .await?
    }

    async fn topic_nodes_with_optional_vectors(
        &self,
        namespace: &str,
    ) -> Result<Vec<(String, String, String, Option<Vec<f32>>)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.topic_nodes_with_optional_vectors(&ns)).await?
    }

    async fn add_source(&self, uri: &str, mime: Option<&str>, payload: &str) -> Result<String> {
        let s = self.clone();
        let uri = uri.to_string();
        let mime = mime.map(str::to_string);
        let payload = payload.to_string();
        tokio::task::spawn_blocking(move || s.add_source(&uri, mime.as_deref(), &payload)).await?
    }

    async fn find_source_in_namespace(
        &self,
        namespace: &str,
        payload: &str,
    ) -> Result<Option<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let payload = payload.to_string();
        tokio::task::spawn_blocking(move || s.find_source_in_namespace(&ns, &payload)).await?
    }

    async fn find_latest_source_by_uri(
        &self,
        namespace: &str,
        uri: &str,
    ) -> Result<Option<(String, String, String)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let uri = uri.to_string();
        tokio::task::spawn_blocking(move || s.find_latest_source_by_uri(&ns, &uri)).await?
    }

    async fn migrate_unchanged_source_evidence(
        &self,
        namespace: &str,
        old_source_id: &str,
        new_source_id: &str,
        layer: &str,
        unchanged_sections: &[String],
    ) -> Result<usize> {
        let s = self.clone();
        let ns = namespace.to_string();
        let old_sid = old_source_id.to_string();
        let new_sid = new_source_id.to_string();
        let layer = layer.to_string();
        let secs = unchanged_sections.to_vec();
        tokio::task::spawn_blocking(move || {
            s.migrate_unchanged_source_evidence(&ns, &old_sid, &new_sid, &layer, &secs)
        })
        .await?
    }

    async fn invalidate_source_evidence(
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
        let s = self.clone();
        let ns = namespace.to_string();
        let old_sid = old_source_id.to_string();
        let layer = layer.to_string();
        let secs = sections.map(|x| x.to_vec());
        let eff = effective_at.to_string();
        let new_sid = new_source_id.to_string();
        tokio::task::spawn_blocking(move || {
            s.invalidate_source_evidence(
                &ns,
                &old_sid,
                &layer,
                secs.as_deref(),
                &eff,
                &new_sid,
                alpha,
                margin,
            )
        })
        .await?
    }

    async fn add_mention(
        &self,
        node_id: &str,
        source_id: &str,
        char_start: i64,
        char_end: i64,
    ) -> Result<String> {
        let s = self.clone();
        let nid = node_id.to_string();
        let sid = source_id.to_string();
        tokio::task::spawn_blocking(move || s.add_mention(&nid, &sid, char_start, char_end)).await?
    }

    async fn source_spans_for_nodes(
        &self,
        namespace: &str,
        node_ids: &[String],
        margin_chars: usize,
    ) -> Result<Vec<SourceSpan>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = node_ids.to_vec();
        tokio::task::spawn_blocking(move || s.source_spans_for_nodes(&ns, &ids, margin_chars))
            .await?
    }

    async fn mentions_for_nodes(
        &self,
        ids: &[String],
    ) -> Result<std::collections::HashMap<String, Vec<NodeMention>>> {
        let s = self.clone();
        let ids = ids.to_vec();
        tokio::task::spawn_blocking(move || s.mentions_for_nodes(&ids)).await?
    }

    async fn sources_by_ids(
        &self,
        source_ids: &[String],
    ) -> Result<std::collections::HashMap<String, (String, String)>> {
        let s = self.clone();
        let ids = source_ids.to_vec();
        tokio::task::spawn_blocking(move || s.sources_by_ids(&ids)).await?
    }

    async fn add_edge(&self, namespace: &str, edge: Edge) -> Result<String> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.add_edge(&ns, edge)).await?
    }

    async fn get_edge(&self, namespace: &str, id: &str) -> Result<Option<EdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.get_edge(&ns, &id)).await?
    }

    async fn has_active_edge(
        &self,
        namespace: &str,
        src: &str,
        rel_label: &str,
        dst: &str,
    ) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let src = src.to_string();
        let rel = rel_label.to_string();
        let dst = dst.to_string();
        tokio::task::spawn_blocking(move || s.has_active_edge(&ns, &src, &rel, &dst)).await?
    }

    async fn find_edge_by_endpoints_and_rel(
        &self,
        namespace: &str,
        src: &str,
        rel_label: &str,
        dst: &str,
    ) -> Result<Option<ExistingEdgeMatch>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let src = src.to_string();
        let rel = rel_label.to_string();
        let dst = dst.to_string();
        tokio::task::spawn_blocking(move || {
            s.find_edge_by_endpoints_and_rel(&ns, &src, &rel, &dst)
        })
        .await?
    }

    async fn upsert_edge_evidence(
        &self,
        namespace: &str,
        ev: EdgeEvidenceInput,
    ) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.upsert_edge_evidence(&ns, ev)).await?
    }

    async fn edge_evidence_for_edges(
        &self,
        namespace: &str,
        edge_ids: &[String],
    ) -> Result<std::collections::HashMap<String, Vec<EdgeEvidenceRow>>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = edge_ids.to_vec();
        tokio::task::spawn_blocking(move || s.edge_evidence_for_edges(&ns, &ids)).await?
    }

    async fn edge_source_counts(
        &self,
        namespace: &str,
        edge_ids: &[String],
    ) -> Result<std::collections::HashMap<String, usize>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = edge_ids.to_vec();
        tokio::task::spawn_blocking(move || s.edge_source_counts(&ns, &ids)).await?
    }

    async fn record_edge_evidence_judgement(
        &self,
        namespace: &str,
        edge_id: &str,
        source_id: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let eid = edge_id.to_string();
        let sid = source_id.to_string();
        let did = decision_id.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.record_edge_evidence_judgement(&ns, &eid, &sid, judge_p, did.as_deref())
        })
        .await?
    }

    async fn recompute_edge_corroboration(
        &self,
        namespace: &str,
        edge_id: &str,
        alpha: f32,
        margin: f32,
    ) -> Result<Option<(f32, EdgeStatus)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let eid = edge_id.to_string();
        tokio::task::spawn_blocking(move || {
            s.recompute_edge_corroboration(&ns, &eid, alpha, margin)
        })
        .await?
    }

    async fn upsert_layer(&self, namespace: &str, meta: LayerMeta) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.upsert_layer(&ns, meta)).await?
    }

    async fn list_layers(&self, namespace: &str) -> Result<Vec<LayerInfo>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.list_layers(&ns)).await?
    }

    async fn delete_layer(&self, namespace: &str, layer: &str) -> Result<(usize, usize)> {
        let s = self.clone();
        let ns = namespace.to_string();
        let l = layer.to_string();
        tokio::task::spawn_blocking(move || s.delete_layer(&ns, &l)).await?
    }

    async fn layer_is_readonly(&self, namespace: &str, layer: &str) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let l = layer.to_string();
        tokio::task::spawn_blocking(move || s.layer_is_readonly(&ns, &l)).await?
    }

    async fn export_layer_snapshot(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
    ) -> Result<LayerSnapshot> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ls = layers.map(|x| x.to_vec());
        tokio::task::spawn_blocking(move || s.export_layer_snapshot(&ns, ls.as_deref())).await?
    }

    async fn apply_layer_snapshot(
        &self,
        namespace: &str,
        target_layer: &str,
        snapshot: LayerSnapshot,
        readonly: bool,
        source_ref: Option<&str>,
    ) -> Result<LayerImportReport> {
        let s = self.clone();
        let ns = namespace.to_string();
        let tl = target_layer.to_string();
        let sr = source_ref.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.apply_layer_snapshot(&ns, &tl, snapshot, readonly, sr.as_deref())
        })
        .await?
    }

    async fn proposed_edges(&self, namespace: &str) -> Result<Vec<EdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.proposed_edges(&ns)).await?
    }

    async fn edges_between(&self, namespace: &str, src: &str, dst: &str) -> Result<Vec<EdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let src = src.to_string();
        let dst = dst.to_string();
        tokio::task::spawn_blocking(move || s.edges_between(&ns, &src, &dst)).await?
    }

    async fn resolved_edges(
        &self,
        namespace: &str,
        statuses: &[EdgeStatus],
        as_of: Option<&str>,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let statuses = statuses.to_vec();
        let as_of = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || s.resolved_edges(&ns, &statuses, as_of.as_deref()))
            .await?
    }

    async fn resolved_edges_for_node(
        &self,
        namespace: &str,
        node_id: &str,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let nid = node_id.to_string();
        tokio::task::spawn_blocking(move || s.resolved_edges_for_node(&ns, &nid)).await?
    }

    async fn resolved_edges_by_ids(&self, edge_ids: &[String]) -> Result<Vec<ResolvedEdgeRow>> {
        let s = self.clone();
        let ids = edge_ids.to_vec();
        tokio::task::spawn_blocking(move || s.resolved_edges_by_ids(&ids)).await?
    }

    async fn edge_endpoints_for_relations(&self, rel_ids: &[String]) -> Result<Vec<(String, String)>> {
        let s = self.clone();
        let ids = rel_ids.to_vec();
        tokio::task::spawn_blocking(move || s.edge_endpoints_for_relations(&ids)).await?
    }

    async fn set_edge_judgement(
        &self,
        namespace: &str,
        id: &str,
        judge_p: f32,
        status: &str,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let status = status.to_string();
        tokio::task::spawn_blocking(move || s.set_edge_judgement(&ns, &id, judge_p, &status)).await?
    }

    async fn set_edge_status(&self, namespace: &str, id: &str, status: &str) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let status = status.to_string();
        tokio::task::spawn_blocking(move || s.set_edge_status(&ns, &id, &status)).await?
    }

    async fn review_edge(
        &self,
        namespace: &str,
        id: &str,
        status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let reason = reason.map(str::to_string);
        tokio::task::spawn_blocking(move || s.review_edge(&ns, &id, status, reason.as_deref()))
            .await?
    }

    async fn supersede_edge(
        &self,
        namespace: &str,
        old_edge_id: &str,
        new_edge_id: &str,
        reason: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let old_id = old_edge_id.to_string();
        let new_id = new_edge_id.to_string();
        let reason = reason.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.supersede_edge(&ns, &old_id, &new_id, reason.as_deref())
        })
        .await?
    }

    async fn add_contradiction(
        &self,
        edge_a: &str,
        edge_b: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<String> {
        let s = self.clone();
        let a = edge_a.to_string();
        let b = edge_b.to_string();
        let did = decision_id.map(str::to_string);
        tokio::task::spawn_blocking(move || s.add_contradiction(&a, &b, judge_p, did.as_deref()))
            .await?
    }

    async fn resolve_contradiction(
        &self,
        namespace: &str,
        contradiction_id: &str,
        winner_edge_id: Option<&str>,
        loser_status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<(String, String)> {
        let s = self.clone();
        let ns = namespace.to_string();
        let cid = contradiction_id.to_string();
        let win = winner_edge_id.map(str::to_string);
        let reason = reason.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.resolve_contradiction(&ns, &cid, win.as_deref(), loser_status, reason.as_deref())
        })
        .await?
    }

    async fn open_contradictions(&self, namespace: &str) -> Result<Vec<ContradictionDetail>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.open_contradictions(&ns)).await?
    }

    async fn contradictions_for_edges(
        &self,
        edge_ids: &[String],
    ) -> Result<Vec<ContradictionDetail>> {
        let s = self.clone();
        let ids = edge_ids.to_vec();
        tokio::task::spawn_blocking(move || s.contradictions_for_edges(&ids)).await?
    }

    async fn recall(
        &self,
        namespace: &str,
        query: &str,
        vec: Option<&[f32]>,
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let q = query.to_string();
        let v = vec.map(|x| x.to_vec());
        let o = opts.clone();
        tokio::task::spawn_blocking(move || match v {
            Some(v) => s.recall_vectorized(&ns, &q, &v, &o),
            None => s.recall(&ns, &q, &o),
        })
        .await?
    }

    async fn recall_text(
        &self,
        namespace: &str,
        query: &str,
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let q = query.to_string();
        let o = opts.clone();
        tokio::task::spawn_blocking(move || s.recall_text(&ns, &q, &o)).await?
    }

    async fn recall_vectorized(
        &self,
        namespace: &str,
        query: &str,
        query_vec: &[f32],
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let q = query.to_string();
        let v = query_vec.to_vec();
        let o = opts.clone();
        tokio::task::spawn_blocking(move || s.recall_vectorized(&ns, &q, &v, &o)).await?
    }

    async fn expand(
        &self,
        namespace: &str,
        opts: &ExpandOpts,
        decay: &Decay,
    ) -> Result<Subgraph> {
        let s = self.clone();
        let ns = namespace.to_string();
        let o = opts.clone();
        let d = decay.clone();
        tokio::task::spawn_blocking(move || s.expand(&ns, &o, &d)).await?
    }

    async fn ppr_rank(
        &self,
        namespace: &str,
        opts: &graph::PprOpts,
        decay: &Decay,
    ) -> Result<graph::PprResult> {
        let s = self.clone();
        let ns = namespace.to_string();
        let o = opts.clone();
        let d = decay.clone();
        tokio::task::spawn_blocking(move || s.ppr_rank(&ns, &o, &d)).await?
    }

    async fn shared_targets(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
    ) -> Result<Vec<crate::model::SharedTargetGroup>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rl = rel_label.map(str::to_string);
        tokio::task::spawn_blocking(move || s.shared_targets(&ns, rl.as_deref())).await?
    }

    async fn shared_targets_as_of(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<crate::model::SharedTargetGroup>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rl = rel_label.map(str::to_string);
        let ao = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || s.shared_targets_as_of(&ns, rl.as_deref(), ao.as_deref()))
            .await?
    }

    async fn relation_counts(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
    ) -> Result<Vec<crate::model::RelationCount>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rl = rel_label.map(str::to_string);
        tokio::task::spawn_blocking(move || s.relation_counts(&ns, rl.as_deref())).await?
    }

    async fn relation_counts_as_of(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<crate::model::RelationCount>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rl = rel_label.map(str::to_string);
        let ao = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.relation_counts_as_of(&ns, rl.as_deref(), ao.as_deref())
        })
        .await?
    }

    async fn find_exact_label_matches(
        &self,
        namespace: &str,
        text: &str,
        limit: usize,
    ) -> Result<Vec<(String, String)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let text = text.to_string();
        tokio::task::spawn_blocking(move || s.find_exact_label_matches(&ns, &text, limit)).await?
    }

    async fn entity_pair_connectivity(
        &self,
        namespace: &str,
        node_ids: &[String],
    ) -> Result<crate::model::EntityConnectivity> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = node_ids.to_vec();
        tokio::task::spawn_blocking(move || s.entity_pair_connectivity(&ns, &ids)).await?
    }

    async fn nodes_missing_relation(
        &self,
        namespace: &str,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
    ) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let k = kind.map(str::to_string);
        let rl = rel_label.to_string();
        tokio::task::spawn_blocking(move || {
            s.nodes_missing_relation(&ns, k.as_deref(), &rl, outgoing)
        })
        .await?
    }

    async fn nodes_missing_relation_as_of(
        &self,
        namespace: &str,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let k = kind.map(str::to_string);
        let rl = rel_label.to_string();
        let ao = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.nodes_missing_relation_as_of(&ns, k.as_deref(), &rl, outgoing, ao.as_deref())
        })
        .await?
    }

    async fn shared_targets_for_tag(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
    ) -> Result<Vec<crate::model::SharedTargetGroup>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        let lname = label_name.to_string();
        tokio::task::spawn_blocking(move || {
            s.shared_targets_for_tag(&ns, &lid, &lname, query_flipped)
        })
        .await?
    }

    async fn shared_targets_for_tag_as_of(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<crate::model::SharedTargetGroup>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        let lname = label_name.to_string();
        let ao = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.shared_targets_for_tag_as_of(&ns, &lid, &lname, query_flipped, ao.as_deref())
        })
        .await?
    }

    async fn relation_counts_for_tag(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
    ) -> Result<(Option<crate::model::RelationCount>, Vec<crate::model::RelationCount>)> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        let lname = label_name.to_string();
        tokio::task::spawn_blocking(move || {
            s.relation_counts_for_tag(&ns, &lid, &lname, query_flipped)
        })
        .await?
    }

    async fn relation_counts_for_tag_as_of(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<(Option<crate::model::RelationCount>, Vec<crate::model::RelationCount>)> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        let lname = label_name.to_string();
        let ao = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.relation_counts_for_tag_as_of(&ns, &lid, &lname, query_flipped, ao.as_deref())
        })
        .await?
    }

    async fn nodes_missing_relation_for_tag(
        &self,
        namespace: &str,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
    ) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let k = kind.map(str::to_string);
        let lid = label_id.to_string();
        tokio::task::spawn_blocking(move || {
            s.nodes_missing_relation_for_tag(&ns, k.as_deref(), &lid, outgoing, query_flipped)
        })
        .await?
    }

    async fn nodes_missing_relation_for_tag_as_of(
        &self,
        namespace: &str,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let k = kind.map(str::to_string);
        let lid = label_id.to_string();
        let ao = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.nodes_missing_relation_for_tag_as_of(
                &ns,
                k.as_deref(),
                &lid,
                outgoing,
                query_flipped,
                ao.as_deref(),
            )
        })
        .await?
    }

    async fn namespace_schema_summary(&self, namespace: &str) -> Result<(Vec<String>, Vec<String>)> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.namespace_schema_summary(&ns)).await?
    }

    async fn top_relation_labels(
        &self,
        namespace: &str,
        limit: usize,
    ) -> Result<Vec<(String, usize)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.top_relation_labels(&ns, limit)).await?
    }

    async fn list_relation_tags(&self, namespace: &str) -> Result<Vec<crate::model::RelationTag>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.list_relation_tags(&ns)).await?
    }

    async fn find_tag_by_label(
        &self,
        namespace: &str,
        label: &str,
    ) -> Result<Option<crate::model::RelationTag>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let label = label.to_string();
        tokio::task::spawn_blocking(move || s.find_tag_by_label(&ns, &label)).await?
    }

    async fn upsert_label_meta(
        &self,
        namespace: &str,
        label_id: &str,
        directional: bool,
        threshold: f32,
        source: &str,
        last_checked_at: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        let src = source.to_string();
        let lca = last_checked_at.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.upsert_label_meta(&ns, &lid, directional, threshold, &src, lca.as_deref())
        })
        .await?
    }

    async fn update_label_watermark(
        &self,
        namespace: &str,
        label_id: &str,
        last_checked_at: &str,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        let lca = last_checked_at.to_string();
        tokio::task::spawn_blocking(move || s.update_label_watermark(&ns, &lid, &lca)).await?
    }

    async fn upsert_node_label(
        &self,
        namespace: &str,
        node_id: &str,
        label_id: &str,
        orientation: &str,
        p: f32,
        source: &str,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let nid = node_id.to_string();
        let lid = label_id.to_string();
        let orient = orientation.to_string();
        let src = source.to_string();
        let did = decision_id.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.upsert_node_label(&ns, &nid, &lid, &orient, p, &src, did.as_deref())
        })
        .await?
    }

    async fn tag_assignments_for_label(
        &self,
        namespace: &str,
        label_id: &str,
    ) -> Result<Vec<crate::model::TaggedRelationMember>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        tokio::task::spawn_blocking(move || s.tag_assignments_for_label(&ns, &lid)).await?
    }

    async fn relation_nodes_with_edges(
        &self,
        namespace: &str,
        after_created_at: Option<&str>,
    ) -> Result<Vec<(Node, String, usize)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let after = after_created_at.map(str::to_string);
        tokio::task::spawn_blocking(move || s.relation_nodes_with_edges(&ns, after.as_deref()))
            .await?
    }

    async fn latest_relation_created_at(&self, namespace: &str) -> Result<Option<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.latest_relation_created_at(&ns)).await?
    }

    async fn relation_vectors(
        &self,
        namespace: &str,
        only_untagged: bool,
    ) -> Result<Vec<(String, String, String, usize, Vec<f32>)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.relation_vectors(&ns, only_untagged)).await?
    }

    async fn embedded_relations(
        &self,
        namespace: Option<&str>,
    ) -> Result<Vec<(NodeSummary, Vec<f32>)>> {
        let s = self.clone();
        let ns = namespace.map(str::to_string);
        tokio::task::spawn_blocking(move || s.embedded_relations(ns.as_deref())).await?
    }

    async fn existing_variant_alias_pairs(
        &self,
        namespace: &str,
    ) -> Result<std::collections::HashSet<(String, String)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.existing_variant_alias_pairs(&ns)).await?
    }

    async fn inverse_ids(&self, namespace: &str, rel_id: &str) -> Result<Vec<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rid = rel_id.to_string();
        tokio::task::spawn_blocking(move || s.inverse_ids(&ns, &rid)).await?
    }

    async fn relation_aliases(&self, namespace: &str) -> Result<Vec<RelationAliasRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.relation_aliases(&ns)).await?
    }

    async fn relation_inverses(&self, namespace: &str) -> Result<Vec<RelationInverseRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.relation_inverses(&ns)).await?
    }

    async fn all_relation_inverses(&self) -> Result<Vec<(String, String)>> {
        let s = self.clone();
        tokio::task::spawn_blocking(move || s.all_relation_inverses()).await?
    }

    async fn aliased_relation_ids(&self, namespace: &str) -> Result<Vec<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.aliased_relation_ids(&ns)).await?
    }

    async fn add_alias(
        &self,
        alias_id: &str,
        canonical_id: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let a = alias_id.to_string();
        let c = canonical_id.to_string();
        let did = decision_id.map(str::to_string);
        tokio::task::spawn_blocking(move || s.add_alias(&a, &c, judge_p, did.as_deref())).await?
    }

    async fn remove_alias(&self, namespace: &str, alias_id: &str) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let a = alias_id.to_string();
        tokio::task::spawn_blocking(move || s.remove_alias(&ns, &a)).await?
    }

    async fn add_inverse(
        &self,
        rel_a: &str,
        rel_b: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let a = rel_a.to_string();
        let b = rel_b.to_string();
        let did = decision_id.map(str::to_string);
        tokio::task::spawn_blocking(move || s.add_inverse(&a, &b, judge_p, did.as_deref())).await?
    }

    async fn judge_caps(&self, model: &str) -> Result<Option<crate::judge::JudgeCaps>> {
        let s = self.clone();
        let m = model.to_string();
        tokio::task::spawn_blocking(move || s.judge_caps(&m)).await?
    }

    async fn set_judge_caps(&self, model: &str, caps: &crate::judge::JudgeCaps) -> Result<()> {
        let s = self.clone();
        let m = model.to_string();
        let c = caps.clone();
        tokio::task::spawn_blocking(move || s.set_judge_caps(&m, &c)).await?
    }

    async fn clear_judge_caps(&self, model: &str) -> Result<()> {
        let s = self.clone();
        let m = model.to_string();
        tokio::task::spawn_blocking(move || s.clear_judge_caps(&m)).await?
    }

    async fn log_decision(&self, d: &Decision) -> Result<()> {
        let s = self.clone();
        let d = d.clone();
        tokio::task::spawn_blocking(move || s.log_decision(&d)).await?
    }

    async fn decisions_list(
        &self,
        namespace: &str,
        qtype: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DecisionSummary>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let qt = qtype.map(str::to_string);
        tokio::task::spawn_blocking(move || s.decisions_list(&ns, qt.as_deref(), limit)).await?
    }

    async fn decisions_for_node(
        &self,
        namespace: &str,
        node_id: &str,
        limit: usize,
    ) -> Result<Vec<DecisionSummary>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let nid = node_id.to_string();
        tokio::task::spawn_blocking(move || s.decisions_for_node(&ns, &nid, limit)).await?
    }

    async fn get_decision(&self, id: &str) -> Result<Option<DecisionRecord>> {
        let s = self.clone();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.get_decision(&id)).await?
    }

    fn record_usage(&self, ids: &[String], channel: usize) {
        SqliteStore::record_usage(self, ids, channel);
    }

    fn record_edge_usage(&self, ids: &[String], channel: usize) {
        SqliteStore::record_edge_usage(self, ids, channel);
    }

    async fn flush_usage(&self) {
        let s = self.clone();
        let _ = tokio::task::spawn_blocking(move || s.flush_usage()).await;
    }

    async fn usage_for(&self, ids: &[String]) -> std::collections::HashMap<String, (i64, f64)> {
        let s = self.clone();
        let ids = ids.to_vec();
        tokio::task::spawn_blocking(move || s.usage_for(&ids))
            .await
            .unwrap_or_default()
    }

    async fn node_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> std::collections::HashMap<String, crate::model::NodeUsage> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = ids.to_vec();
        tokio::task::spawn_blocking(move || s.node_usage_stats(&ns, &ids))
            .await
            .unwrap_or_default()
    }

    async fn edge_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> std::collections::HashMap<String, crate::model::EdgeUsage> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = ids.to_vec();
        tokio::task::spawn_blocking(move || s.edge_usage_stats(&ns, &ids))
            .await
            .unwrap_or_default()
    }

    async fn record_action(&self, query_embedding: &[f32], tag_ids: &[String]) -> Result<()> {
        let s = self.clone();
        let q = query_embedding.to_vec();
        let tags = tag_ids.to_vec();
        tokio::task::spawn_blocking(move || s.record_action(&q, &tags)).await?
    }

    async fn action_suggestions(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Vec<(Vec<String>, f32)> {
        let s = self.clone();
        let q = query_embedding.to_vec();
        tokio::task::spawn_blocking(move || s.action_suggestions(&q, k))
            .await
            .unwrap_or_default()
    }

    async fn namespaces(&self) -> Result<Vec<String>> {
        let s = self.clone();
        tokio::task::spawn_blocking(move || s.namespaces()).await?
    }

    async fn primary_namespace(&self) -> Result<Option<String>> {
        let s = self.clone();
        tokio::task::spawn_blocking(move || s.primary_namespace()).await?
    }

    async fn meta_all(&self) -> Result<std::collections::BTreeMap<String, String>> {
        let s = self.clone();
        tokio::task::spawn_blocking(move || s.meta_all()).await?
    }

    async fn namespace_stats(&self, namespace: &str) -> Result<NamespaceStats> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.namespace_stats(&ns)).await?
    }

    async fn global_usage_summary(&self, top_limit: usize) -> Result<GlobalUsageSummary> {
        let s = self.clone();
        tokio::task::spawn_blocking(move || s.global_usage_summary(top_limit)).await?
    }
}

// -- helpers ------------------------------------------------------------------

fn check_layer_writable(conn: &Connection, namespace: &str, layer: &str) -> Result<()> {
    let ro: Option<i64> = conn
        .query_row(
            "SELECT readonly FROM layer_meta WHERE namespace = ?1 AND name = ?2",
            rusqlite::params![namespace, layer],
            |r| r.get(0),
        )
        .optional()?;
    if ro.unwrap_or(0) != 0 {
        return Err(Error::Other(format!(
            "layer '{layer}' in namespace '{namespace}' is read-only; write refused"
        )));
    }
    Ok(())
}

fn normalize_label(s: &str) -> String {
    s.trim().to_lowercase()
}

fn cosine_from_blob(a: &[f32], blob: &[u8]) -> Option<f32> {
    if blob.len() != a.len() * 4 || a.is_empty() {
        return None;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let (chunks, _) = blob.as_chunks::<4>();
    for (x, chunk) in a.iter().zip(chunks) {
        let y = f32::from_le_bytes(*chunk) as f64;
        let xf = *x as f64;
        dot += xf * y;
        na += xf * xf;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 0.0 {
        None
    } else {
        Some((dot / denom) as f32)
    }
}

fn find_word_boundary_span(haystack_lower: &str, needle_lower: &str) -> Option<(usize, usize)> {
    let mut start = 0;
    while let Some(rel) = haystack_lower[start..].find(needle_lower) {
        let idx = start + rel;
        let end = idx + needle_lower.len();
        let before_ok = haystack_lower[..idx]
            .chars()
            .next_back()
            .map(|c| !c.is_alphanumeric())
            .unwrap_or(true);
        let after_ok = haystack_lower[end..]
            .chars()
            .next()
            .map(|c| !c.is_alphanumeric())
            .unwrap_or(true);
        if before_ok && after_ok {
            return Some((idx, end));
        }
        start = end;
    }
    None
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn hit_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<(String, String, String)> {
    Ok((row.get(0)?, row.get(1)?, row.get(2)?))
}

/// sqlite-vec is statically linked; register it once per process so every
/// connection opened afterwards has vec0 available (pattern from the
/// sqlite-vec crate's own tests).
fn register_sqlite_vec() {
    static VEC_INIT: Once = Once::new();
    VEC_INIT.call_once(|| unsafe {
        type AutoExtFn = unsafe extern "C" fn(
            *mut rusqlite::ffi::sqlite3,
            *mut *mut std::ffi::c_char,
            *const rusqlite::ffi::sqlite3_api_routines,
        ) -> std::ffi::c_int;
        rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute::<*const (), AutoExtFn>(
            sqlite_vec::sqlite3_vec_init as *const (),
        )));
    });
}

fn node_vec_exists(conn: &Connection) -> bool {
    conn.query_row(
        "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'node_vec'",
        [],
        |r| r.get::<_, i64>(0),
    )
    .map(|n| n > 0)
    .unwrap_or(false)
}

/// Split the verbatim schema into (batch without node_vec, node_vec template).
/// The vec0 DDL is the only statement containing `USING vec0`; it ends at the
/// first newline-terminated `);` (a `;` inside a SQL comment must not end the
/// match — a known trap from the verification harness).
fn split_node_vec(schema: &str) -> Result<(String, String)> {
    let start = schema
        .find("CREATE VIRTUAL TABLE node_vec")
        .ok_or_else(|| Error::Schema("node_vec DDL missing from schema.sql".into()))?;
    let end = schema[start..]
        .find("\n);")
        .map(|i| start + i + 3)
        .ok_or_else(|| Error::Schema("node_vec DDL unterminated".into()))?;
    let template = schema[start..end].to_string();
    let batch = format!("{}{}", &schema[..start], &schema[end..]);
    Ok((batch, template))
}

fn table_has_column(conn: &Connection, table: &str, column: &str) -> Result<bool> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let name: String = row.get(1)?;
        if name == column {
            return Ok(true);
        }
    }
    Ok(false)
}

fn migrate_v9(conn: &Connection) -> Result<()> {
    if !table_has_column(conn, "node", "deleted_at")? {
        conn.execute_batch("ALTER TABLE node ADD COLUMN deleted_at TEXT;")?;
    }
    conn.execute_batch(SCHEMA_V9_DDL)?;
    Ok(())
}

fn migrate(conn: &Connection) -> Result<()> {
    let has_meta: bool = conn.query_row(
        "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'meta'",
        [],
        |r| r.get::<_, i64>(0),
    )? > 0;
    if !has_meta {
        let (batch, _template) = split_node_vec(SCHEMA)?;
        conn.execute_batch(&batch)?;
        conn.execute_batch(SCHEMA_V2)?;
        conn.execute_batch(SCHEMA_V3)?;
        conn.execute_batch(SCHEMA_V4)?;
        conn.execute_batch(SCHEMA_V5)?;
        conn.execute_batch(SCHEMA_V6)?;
        conn.execute_batch(SCHEMA_V7)?;
        conn.execute_batch(SCHEMA_V8)?;
        migrate_v9(conn)?;
        meta::set(conn, "schema_version", SCHEMA_VERSION)?;
        return Ok(());
    }
    match meta::get(conn, "schema_version")?.as_deref() {
        Some("1") => {
            conn.execute_batch(SCHEMA_V2)?;
            conn.execute_batch(SCHEMA_V3)?;
            conn.execute_batch(SCHEMA_V4)?;
            conn.execute_batch(SCHEMA_V5)?;
            conn.execute_batch(SCHEMA_V6)?;
            conn.execute_batch(SCHEMA_V7)?;
            conn.execute_batch(SCHEMA_V8)?;
            migrate_v9(conn)?;
            meta::set(conn, "schema_version", SCHEMA_VERSION)?;
            Ok(())
        }
        Some("2") => {
            conn.execute_batch(SCHEMA_V3)?;
            conn.execute_batch(SCHEMA_V4)?;
            conn.execute_batch(SCHEMA_V5)?;
            conn.execute_batch(SCHEMA_V6)?;
            conn.execute_batch(SCHEMA_V7)?;
            conn.execute_batch(SCHEMA_V8)?;
            migrate_v9(conn)?;
            meta::set(conn, "schema_version", SCHEMA_VERSION)?;
            Ok(())
        }
        Some("3") => {
            conn.execute_batch(SCHEMA_V4)?;
            conn.execute_batch(SCHEMA_V5)?;
            conn.execute_batch(SCHEMA_V6)?;
            conn.execute_batch(SCHEMA_V7)?;
            conn.execute_batch(SCHEMA_V8)?;
            migrate_v9(conn)?;
            meta::set(conn, "schema_version", SCHEMA_VERSION)?;
            Ok(())
        }
        Some("4") => {
            conn.execute_batch(SCHEMA_V5)?;
            conn.execute_batch(SCHEMA_V6)?;
            conn.execute_batch(SCHEMA_V7)?;
            conn.execute_batch(SCHEMA_V8)?;
            migrate_v9(conn)?;
            meta::set(conn, "schema_version", SCHEMA_VERSION)?;
            Ok(())
        }
        Some("5") => {
            conn.execute_batch(SCHEMA_V6)?;
            conn.execute_batch(SCHEMA_V7)?;
            conn.execute_batch(SCHEMA_V8)?;
            migrate_v9(conn)?;
            meta::set(conn, "schema_version", SCHEMA_VERSION)?;
            Ok(())
        }
        Some("6") => {
            conn.execute_batch(SCHEMA_V7)?;
            conn.execute_batch(SCHEMA_V8)?;
            migrate_v9(conn)?;
            meta::set(conn, "schema_version", SCHEMA_VERSION)?;
            Ok(())
        }
        Some("7") => {
            conn.execute_batch(SCHEMA_V8)?;
            migrate_v9(conn)?;
            meta::set(conn, "schema_version", SCHEMA_VERSION)?;
            Ok(())
        }
        Some("8") => {
            migrate_v9(conn)?;
            meta::set(conn, "schema_version", SCHEMA_VERSION)?;
            Ok(())
        }
        Some(SCHEMA_VERSION) => Ok(()),
        other => Err(Error::Schema(format!(
            "unsupported schema_version {other:?}; migrations land with later phases"
        ))),
    }
}

fn ensure_node_vec(conn: &Connection, dim: usize) -> Result<()> {
    if node_vec_exists(conn) {
        return Ok(()); // dimension is fixed at creation; guards already ran
    }
    let (_batch, template) = split_node_vec(SCHEMA)?;
    let ddl = template.replace("float[1024]", &format!("float[{dim}]"));
    conn.execute_batch(&ddl)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::EdgeStatus;

    fn store() -> SqliteStore {
        SqliteStore::open_in_memory().unwrap()
    }

    fn counts(conn: &Connection) -> (i64, i64, i64) {
        let q = |t: &str| {
            conn.query_row("SELECT count(*) FROM sqlite_master WHERE type = ?1", [t], |r| r.get(0))
                .unwrap()
        };
        (q("table"), q("view"), q("trigger"))
    }

    #[test]
    fn migration_creates_verified_schema_minus_lazy_vec() {
        let s = store();
        let conn = s.conn();
        // node_vec is lazy: 15 - 1 = 14, plus v2/v3 usage tables (3),
        // v4 tag tables (2), v6 corroboration table (1), v7 layer_meta (1),
        // and v9 app tables (app_documents, app_threads, app_messages,
        // app_audit_events + sqlite_sequence) = 26 tables until first embedder config.
        // Triggers: 9 (node_fts_upd replaced by 3 mutually exclusive triggers:
        // node_fts_upd_active, node_fts_upd_soft_del, node_fts_upd_restore).
        assert_eq!(counts(&conn), (26, 3, 9));
        assert_eq!(meta::get(&conn, "schema_version").unwrap().as_deref(), Some("9"));
        assert!(!node_vec_exists(&conn));
    }

    #[test]
    fn add_node_and_text_recall() {
        let s = store();
        let id = s.add_node("a", Node::new("entity", "Mimir", "PostgreSQL server").slug("mimir")).unwrap();
        s.add_node("a", Node::new("entity", "Saga", "Wiki server")).unwrap();
        let hits = s.recall("a", "postgresql", &RecallOpts::text_only(10)).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, id);
        assert_eq!(hits[0].rank, 1);
        assert!((hits[0].rrf - 1.0 / 61.0).abs() < 1e-6);
        assert_eq!(hits[0].via, HitSource::Text);
        assert!(hits[0].p_relevant.is_none());
        // UUIDv7 minted
        assert_eq!(id.len(), 36);
    }

    #[test]
    fn recall_is_namespace_isolated_and_kind_filterable() {
        let s = store();
        s.add_node("a", Node::new("entity", "Mimir", "database")).unwrap();
        s.add_node("a", Node::new("fact", "DB host", "database runs on mimir")).unwrap();
        s.add_node("b", Node::new("entity", "Mimir", "database")).unwrap();
        s.add_node("a", Node::new("relation", "runs on", "database hosting relation")).unwrap();
        s.add_node("a", Node::new("label", "infrastructure", "database infrastructure tag")).unwrap();
        // Default recall returns content nodes in namespace "a" only (excludes namespace "b" and metanodes)
        let hits = s.recall("a", "database", &RecallOpts::text_only(10)).unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|h| h.kind != "relation" && h.kind != "label"));
        // Explicit kind filter still finds relations and labels
        let rels = s.recall("a", "database", &RecallOpts::text_only(10).kind("relation")).unwrap();
        assert_eq!(rels.len(), 1);
        assert_eq!(rels[0].kind, "relation");
        let labels = s.recall("a", "database", &RecallOpts::text_only(10).kind("label")).unwrap();
        assert_eq!(labels.len(), 1);
        assert_eq!(labels[0].kind, "label");
    }

    #[test]
    fn slug_unique_per_namespace() {
        let s = store();
        s.add_node("a", Node::new("entity", "Mimir", "").slug("mimir")).unwrap();
        let dup = s.add_node("a", Node::new("entity", "Mimir clone", "").slug("mimir"));
        assert!(dup.is_err());
        s.add_node("b", Node::new("entity", "Mimir", "").slug("mimir")).unwrap();
        s.add_node("a", Node::new("entity", "No slug 1", "")).unwrap();
        s.add_node("a", Node::new("entity", "No slug 2", "")).unwrap();
    }

    #[test]
    fn edge_integrity_triggers() {
        let s = store();
        let n1 = s.add_node("a", Node::new("entity", "Mimir", "")).unwrap();
        let n2 = s.add_node("a", Node::new("entity", "Sindri", "")).unwrap();
        let rel = s.add_node("a", Node::new("relation", "runs on", "hosted on")).unwrap();
        let e = s.add_edge("a", Edge::proposed(&n1, &rel, &n2)).unwrap();
        assert_eq!(e.len(), 36);
        // rel_id must be a relation node
        assert!(s.add_edge("a", Edge::proposed(&n1, &n1, &n2)).is_err());
        // cross-namespace edge rejected (D26)
        let nb = s.add_node("b", Node::new("entity", "Other", "")).unwrap();
        assert!(s.add_edge("a", Edge::proposed(&n1, &rel, &nb)).is_err());
        // status defaults to proposed
        let status: String = s.conn()
            .query_row("SELECT status FROM edge WHERE id = ?1", [&e], |r| r.get(0))
            .unwrap();
        assert_eq!(status, EdgeStatus::Proposed.as_str());
    }

    #[test]
    fn delete_works_without_node_vec_and_cleans_fts() {
        let s = store();
        let id = s.add_node("a", Node::new("entity", "Mimir", "database")).unwrap();
        assert_eq!(s.recall("a", "mimir", &RecallOpts::text_only(10)).unwrap().len(), 1);
        s.delete_node("a", &id).unwrap(); // degraded mode: no node_vec exists
        assert!(s.recall("a", "mimir", &RecallOpts::text_only(10)).unwrap().is_empty());
    }

    #[test]
    fn meta_guard_refuses_foreign_embedder() {
        let s = store();
        s.set_embedder("qwen3-embedding:4b", 1024).unwrap();
        assert!(s.node_vec_exists());
        let err = s.set_embedder("other-model", 1024).unwrap_err();
        assert!(matches!(err, Error::EmbedderMismatch { .. }));
        let err = s.set_embedder("qwen3-embedding:4b", 512).unwrap_err();
        assert!(matches!(err, Error::EmbedderMismatch { .. }));
        // same config again is fine
        s.set_embedder("qwen3-embedding:4b", 1024).unwrap();
    }

    #[test]
    fn update_node_fields_and_fts_sync() {
        let s = store();
        let id = s.add_node("a", Node::new("entity", "Mimir", "database")).unwrap();
        assert!(s.update_node("a", &id, &NodeUpdate { body: Some("wiki server".into()), ..Default::default() }).unwrap());
        assert!(s.recall("a", "database", &RecallOpts::text_only(10)).unwrap().is_empty());
        assert_eq!(s.recall("a", "wiki", &RecallOpts::text_only(10)).unwrap().len(), 1);
        assert!(!s.update_node("a", "nonexistent", &NodeUpdate { label: Some("x".into()), ..Default::default() }).unwrap());
    }

    #[test]
    fn reopen_file_keeps_schema_and_data() {
        let dir = std::env::temp_dir().join(format!("epistia-test-{}", Uuid::now_v7()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.db");
        let id = {
            let s = SqliteStore::open(&path).unwrap();
            s.add_node("a", Node::new("entity", "Mimir", "database")).unwrap()
        };
        let s = SqliteStore::open(&path).unwrap();
        let hits = s.recall("a", "mimir", &RecallOpts::text_only(10)).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, id);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn edge_evidence_corroboration_lifecycle() {
        let s = store();
        let a = s.add_node("ns", Node::new("entity", "Mem0", "Memory system")).unwrap();
        let b = s.add_node("ns", Node::new("entity", "Neo4j", "Graph DB")).unwrap();
        let rel = s.add_node("ns", Node::new("relation", "uses", "Uses component")).unwrap();
        let s1 = s.add_source("paper-1.md", None, "Mem0 mentions Neo4j.").unwrap();
        let s2 = s.add_source("paper-2.md", None, "Mem0 stores graph relations in Neo4j.").unwrap();
        let s3 = s.add_source("paper-3.md", None, "Unrelated text.").unwrap();

        let eid = s.add_edge("ns", Edge::proposed(&a, &rel, &b)).unwrap();
        assert!(s.upsert_edge_evidence("ns", EdgeEvidenceInput {
            edge_id: eid.clone(),
            source_id: s1.clone(),
            section: Some("§2".into()),
            quote: Some("Mem0 mentions Neo4j.".into()),
            note: None,
        }).unwrap());
        // Same source_id with identical quote is idempotent (anti-echo-chamber)
        s.record_edge_evidence_judgement("ns", &eid, &s1, 0.62, None).unwrap();
        assert!(!s.upsert_edge_evidence("ns", EdgeEvidenceInput {
            edge_id: eid.clone(),
            source_id: s1.clone(),
            section: Some("§2".into()),
            quote: Some("Mem0 mentions Neo4j.".into()),
            note: None,
        }).unwrap());
        let (p1, st1) = s.recompute_edge_corroboration("ns", &eid, 0.70, 0.20).unwrap().unwrap();
        assert!((p1 - 0.62).abs() < 1e-5);
        assert_eq!(st1, EdgeStatus::Proposed);

        // Second independent source corroborates -> crosses 0.70 -> promotes to Confirmed!
        assert!(s.upsert_edge_evidence("ns", EdgeEvidenceInput {
            edge_id: eid.clone(),
            source_id: s2.clone(),
            section: Some("§4".into()),
            quote: Some("Mem0 stores graph relations in Neo4j.".into()),
            note: None,
        }).unwrap());
        s.record_edge_evidence_judgement("ns", &eid, &s2, 0.64, None).unwrap();
        let (p2, st2) = s.recompute_edge_corroboration("ns", &eid, 0.70, 0.20).unwrap().unwrap();
        assert!(p2 >= 0.70, "expected promotion >= 0.70, got {p2}");
        assert_eq!(st2, EdgeStatus::Confirmed);
        assert_eq!(s.edge_source_counts("ns", std::slice::from_ref(&eid)).unwrap().get(&eid), Some(&2));

        // Rehabilitation of a rejected edge by a strong new source
        let eid2 = s.add_edge("ns", Edge::proposed(&b, &rel, &a)).unwrap();
        s.upsert_edge_evidence("ns", EdgeEvidenceInput {
            edge_id: eid2.clone(),
            source_id: s3.clone(),
            section: None,
            quote: Some("Unrelated text.".into()),
            note: None,
        }).unwrap();
        s.record_edge_evidence_judgement("ns", &eid2, &s3, 0.25, None).unwrap();
        let (_, st_rej) = s.recompute_edge_corroboration("ns", &eid2, 0.70, 0.20).unwrap().unwrap();
        assert_eq!(st_rej, EdgeStatus::Rejected);
        // find_edge_by_endpoints_and_rel finds the rejected edge so a strong new source can rehabilitate it
        let found = s.find_edge_by_endpoints_and_rel("ns", &b, "uses", &a).unwrap().unwrap();
        assert_eq!(found.id, eid2);
        assert_eq!(found.status, "rejected");
        s.upsert_edge_evidence("ns", EdgeEvidenceInput {
            edge_id: eid2.clone(),
            source_id: s2.clone(),
            section: None,
            quote: Some("Strong proof".into()),
            note: None,
        }).unwrap();
        s.record_edge_evidence_judgement("ns", &eid2, &s2, 0.85, None).unwrap();
        let (p_rehab, st_rehab) = s.recompute_edge_corroboration("ns", &eid2, 0.70, 0.20).unwrap().unwrap();
        assert!((p_rehab - 0.85).abs() < 1e-5);
        assert_eq!(st_rehab, EdgeStatus::Confirmed);

        // Human-reviewed edges keep their manual status even if corroboration recomputes
        s.review_edge("ns", &eid2, EdgeStatus::Rejected, Some("human override")).unwrap();
        let (_, st_manual) = s.recompute_edge_corroboration("ns", &eid2, 0.70, 0.20).unwrap().unwrap();
        assert_eq!(st_manual, EdgeStatus::Rejected);
    }
}
