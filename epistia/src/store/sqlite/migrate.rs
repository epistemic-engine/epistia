//! Transactional SQLite schema migrations (v1 -> v10) and lazy `node_vec` DDL.

use rusqlite::Connection;

use crate::error::{Error, Result};

use super::super::meta;
use super::node_vec_exists;

/// Verbatim from `Epistia Core.md` §6 (v0.12). Executed as the first migration.
pub(super) const SCHEMA: &str = include_str!("../schema.sql");
/// Migration v2 (Manage MD5 / core §15): usage basis. Buffered aggregates.
pub(super) const SCHEMA_V2: &str = "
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
pub(super) const SCHEMA_V3: &str = "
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
pub(super) const SCHEMA_V4: &str = "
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
pub(super) const SCHEMA_V5: &str = "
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
pub(super) const SCHEMA_V6: &str = "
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
pub(super) const SCHEMA_V7: &str = "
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
pub(super) const SCHEMA_V8: &str = "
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
pub(super) const SCHEMA_VERSION: &str = "10";


/// Split the verbatim schema into (batch without node_vec, node_vec template).
/// The vec0 DDL is the only statement containing `USING vec0`; it ends at the
/// first newline-terminated `);` (a `;` inside a SQL comment must not end the
/// match — a known trap from the verification harness).
pub(super) fn split_node_vec(schema: &str) -> Result<(String, String)> {
    let start = schema
        .find("CREATE VIRTUAL TABLE node_vec")
        .ok_or_else(|| Error::Schema("node_vec DDL missing from schema.sql".into()))?;
    let end = schema[start..]
        .find("\n);")
        .map(|i| start + i + 3)
        .ok_or_else(|| Error::Schema("node_vec DDL unterminated".into()))?;
    let template = schema[start..end].to_string();
    // Strip top-level PRAGMA lines (executed outside the migration transaction in `from_connection`).
    let raw_batch = format!("{}{}", &schema[..start], &schema[end..]);
    let batch = raw_batch
        .lines()
        .filter(|line| !line.trim_start().to_ascii_uppercase().starts_with("PRAGMA "))
        .collect::<Vec<_>>()
        .join("\n");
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

pub(super) fn migrate_v9(conn: &Connection) -> Result<()> {
    if !table_has_column(conn, "node", "deleted_at")? {
        conn.execute_batch("ALTER TABLE node ADD COLUMN deleted_at TEXT;")?;
    }
    conn.execute_batch(SCHEMA_V9_DDL)?;
    Ok(())
}

/// Migration v10:
/// - Phase 1: explicit `tentative` edge status backfill for judged below-margin edges.
/// - Phase 2: multilingual FTS5 (`unicode61 remove_diacritics 2`) with soft-delete-safe repopulation.
fn migrate_v10(conn: &Connection) -> Result<()> {
    // Phase 1: backfill judged proposed edges to explicit `tentative`.
    conn.execute(
        "UPDATE edge SET status = 'tentative' WHERE status = 'proposed' AND judge_p IS NOT NULL",
        [],
    )?;

    // Phase 2: upgrade FTS5 from English `porter unicode61` to language-neutral
    // `unicode61 remove_diacritics 2`, preserving soft-delete invisibility (NEVER use
    // FTS5 `'rebuild'` on external-content tables, as it would re-index soft-deleted rows)
    // and never touching `node_vec` (D18).
    let fts_sql: Option<String> = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'node_fts'",
            [],
            |r| r.get(0),
        )
        .ok();
    if fts_sql
        .as_deref()
        .is_none_or(|s| !s.contains("remove_diacritics 2"))
    {
        conn.execute_batch(
            "DROP TRIGGER IF EXISTS node_fts_ins;
             DROP TRIGGER IF EXISTS node_fts_del;
             DROP TRIGGER IF EXISTS node_fts_upd;
             DROP TRIGGER IF EXISTS node_fts_upd_del;
             DROP TRIGGER IF EXISTS node_fts_upd_ins;
             DROP TRIGGER IF EXISTS node_fts_upd_active;
             DROP TRIGGER IF EXISTS node_fts_upd_soft_del;
             DROP TRIGGER IF EXISTS node_fts_upd_restore;
             DROP TABLE IF EXISTS node_fts;
             CREATE VIRTUAL TABLE node_fts USING fts5(
               label, body,
               content='node', content_rowid='rowid',
               tokenize='unicode61 remove_diacritics 2'
             );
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
             INSERT INTO node_fts(rowid, label, body)
             SELECT rowid, label, body FROM node WHERE deleted_at IS NULL;",
        )?;
    }

    // Phase 3: structured `edge.props` JSON-object column.
    if !table_has_column(conn, "edge", "props")? {
        conn.execute_batch("ALTER TABLE edge ADD COLUMN props TEXT;")?;
    }

    // Phase 4: reversible `node_alias` table + integrity/1-hop triggers + alias-resolving views.
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS node_alias (
           alias_id     TEXT PRIMARY KEY REFERENCES node(id) ON DELETE CASCADE,
           canonical_id TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
           source_id    TEXT REFERENCES source(id) ON DELETE SET NULL,
           judge_p      REAL,
           decision_id  TEXT REFERENCES decision(id),
           created_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
           CHECK (alias_id <> canonical_id)
         );
         CREATE INDEX IF NOT EXISTS node_alias_canonical ON node_alias(canonical_id);

         DROP TRIGGER IF EXISTS node_alias_check_ins;
         DROP TRIGGER IF EXISTS node_alias_check_upd;

         CREATE TRIGGER node_alias_check_ins
         BEFORE INSERT ON node_alias
         BEGIN
           SELECT RAISE(ABORT, 'node_alias cannot cross namespaces')
           WHERE COALESCE((SELECT namespace FROM node WHERE id = NEW.alias_id), '')
              <> COALESCE((SELECT namespace FROM node WHERE id = NEW.canonical_id), '');
           SELECT RAISE(ABORT, 'node_alias cannot link kind=relation nodes')
           WHERE COALESCE((SELECT kind FROM node WHERE id = NEW.alias_id), '') = 'relation'
              OR COALESCE((SELECT kind FROM node WHERE id = NEW.canonical_id), '') = 'relation';
           SELECT RAISE(ABORT, 'node_alias cannot link soft-deleted nodes')
           WHERE (SELECT deleted_at FROM node WHERE id = NEW.alias_id) IS NOT NULL
              OR (SELECT deleted_at FROM node WHERE id = NEW.canonical_id) IS NOT NULL;
           SELECT RAISE(ABORT, 'node_alias 1-hop invariant: canonical_id is already an alias')
           WHERE EXISTS (SELECT 1 FROM node_alias WHERE alias_id = NEW.canonical_id);
           SELECT RAISE(ABORT, 'node_alias 1-hop invariant: alias_id is already a canonical target')
           WHERE EXISTS (SELECT 1 FROM node_alias WHERE canonical_id = NEW.alias_id);
         END;

         CREATE TRIGGER node_alias_check_upd
         BEFORE UPDATE ON node_alias
         BEGIN
           SELECT RAISE(ABORT, 'node_alias cannot cross namespaces')
           WHERE COALESCE((SELECT namespace FROM node WHERE id = NEW.alias_id), '')
              <> COALESCE((SELECT namespace FROM node WHERE id = NEW.canonical_id), '');
           SELECT RAISE(ABORT, 'node_alias cannot link kind=relation nodes')
           WHERE COALESCE((SELECT kind FROM node WHERE id = NEW.alias_id), '') = 'relation'
              OR COALESCE((SELECT kind FROM node WHERE id = NEW.canonical_id), '') = 'relation';
           SELECT RAISE(ABORT, 'node_alias cannot link soft-deleted nodes')
           WHERE (SELECT deleted_at FROM node WHERE id = NEW.alias_id) IS NOT NULL
              OR (SELECT deleted_at FROM node WHERE id = NEW.canonical_id) IS NOT NULL;
           SELECT RAISE(ABORT, 'node_alias 1-hop invariant: canonical_id is already an alias')
           WHERE EXISTS (SELECT 1 FROM node_alias WHERE alias_id = NEW.canonical_id AND alias_id <> NEW.alias_id);
           SELECT RAISE(ABORT, 'node_alias 1-hop invariant: alias_id is already a canonical target')
           WHERE EXISTS (SELECT 1 FROM node_alias WHERE canonical_id = NEW.alias_id);
         END;",
    )?;

    // Phase 5: full bi-temporality on nodes & edges (`valid_from`/`valid_until` on `node`,
    // `judged_at`/`superseded_at` on `edge`, append-only `node_version` and `edge_history`).
    if !table_has_column(conn, "node", "valid_from")? {
        conn.execute_batch("ALTER TABLE node ADD COLUMN valid_from TEXT;")?;
    }
    if !table_has_column(conn, "node", "valid_until")? {
        conn.execute_batch("ALTER TABLE node ADD COLUMN valid_until TEXT;")?;
    }
    if !table_has_column(conn, "edge", "judged_at")? {
        conn.execute_batch("ALTER TABLE edge ADD COLUMN judged_at TEXT;")?;
    }
    if !table_has_column(conn, "edge", "superseded_at")? {
        conn.execute_batch("ALTER TABLE edge ADD COLUMN superseded_at TEXT;")?;
    }
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS node_validity ON node(namespace, valid_from, valid_until);
         CREATE INDEX IF NOT EXISTS edge_tx_time ON edge(namespace, created_at, judged_at, superseded_at);

         UPDATE edge
         SET superseded_at = COALESCE(json_extract(evidence, '$.superseded.at'), created_at)
         WHERE status = 'superseded' AND superseded_at IS NULL;

         UPDATE edge
         SET judged_at = COALESCE(
           (SELECT MAX(ee.judged_at) FROM edge_evidence ee WHERE ee.edge_id = edge.id AND ee.judged_at IS NOT NULL),
           created_at
         )
         WHERE judge_p IS NOT NULL AND judged_at IS NULL;

         CREATE TABLE IF NOT EXISTS node_version (
           id          TEXT PRIMARY KEY,
           node_id     TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
           namespace   TEXT NOT NULL,
           version_num INTEGER NOT NULL,
           kind        TEXT NOT NULL,
           label       TEXT NOT NULL,
           slug        TEXT,
           body        TEXT NOT NULL,
           layer       TEXT NOT NULL,
           props       TEXT,
           valid_from  TEXT,
           valid_until TEXT,
           source_id   TEXT REFERENCES source(id),
           deleted_at  TEXT,
           tx_from     TEXT NOT NULL,
           tx_until    TEXT NOT NULL,
           UNIQUE (node_id, version_num)
         );
         CREATE INDEX IF NOT EXISTS node_version_lookup ON node_version(node_id, tx_from, tx_until);

         CREATE TABLE IF NOT EXISTS edge_history (
           id            TEXT PRIMARY KEY,
           edge_id       TEXT NOT NULL REFERENCES edge(id) ON DELETE CASCADE,
           namespace     TEXT NOT NULL,
           version_num   INTEGER NOT NULL,
           weight        REAL NOT NULL,
           judge_p       REAL,
           status        TEXT NOT NULL,
           evidence      TEXT,
           valid_from    TEXT,
           valid_until   TEXT,
           layer         TEXT NOT NULL,
           props         TEXT,
           judged_at     TEXT,
           superseded_at TEXT,
           tx_from       TEXT NOT NULL,
           tx_until      TEXT NOT NULL,
           UNIQUE (edge_id, version_num)
         );
         CREATE INDEX IF NOT EXISTS edge_history_lookup ON edge_history(edge_id, tx_from, tx_until);

         DROP VIEW IF EXISTS edge_traversable;
         DROP VIEW IF EXISTS edge_resolved;
         CREATE VIEW edge_resolved AS
         SELECT e.id, e.namespace,
                COALESCE(sa.canonical_id, e.src) AS src,
                COALESCE(da.canonical_id, e.dst) AS dst,
                COALESCE(ra.canonical_id, e.rel_id) AS rel_id,
                e.weight, e.judge_p, e.status, e.evidence, e.created_at,
                e.valid_from, e.valid_until, e.layer, e.props,
                e.judged_at, e.superseded_at,
                e.src AS raw_src, e.dst AS raw_dst, e.rel_id AS raw_rel_id
         FROM edge e
         LEFT JOIN node_alias sa ON sa.alias_id = e.src
         LEFT JOIN node_alias da ON da.alias_id = e.dst
         LEFT JOIN relation_alias ra ON ra.alias_id = e.rel_id;
         CREATE VIEW edge_traversable AS
         SELECT id, namespace, src AS from_id, dst AS to_id, rel_id, judge_p, status, 0 AS flipped, valid_from, valid_until, layer, props, judged_at, superseded_at
         FROM edge_resolved
         WHERE src <> dst OR raw_src = raw_dst
         UNION ALL
         SELECT e.id, e.namespace, e.dst AS from_id, e.src AS to_id,
                i.inverse AS rel_id, e.judge_p, e.status, 1 AS flipped, e.valid_from, e.valid_until, e.layer, e.props, e.judged_at, e.superseded_at
         FROM edge_resolved e
         JOIN relation_inverse_both i ON i.rel = e.rel_id
         WHERE e.src <> e.dst OR e.raw_src = e.raw_dst;",
    )?;
    Ok(())
}

const SCHEMA_VERSION_NUM: u32 = 10;

fn apply_migration_step(conn: &Connection, target_version: u32) -> Result<()> {
    match target_version {
        2 => conn.execute_batch(SCHEMA_V2)?,
        3 => conn.execute_batch(SCHEMA_V3)?,
        4 => conn.execute_batch(SCHEMA_V4)?,
        5 => conn.execute_batch(SCHEMA_V5)?,
        6 => conn.execute_batch(SCHEMA_V6)?,
        7 => conn.execute_batch(SCHEMA_V7)?,
        8 => conn.execute_batch(SCHEMA_V8)?,
        9 => migrate_v9(conn)?,
        10 => migrate_v10(conn)?,
        other => {
            return Err(Error::Schema(format!(
                "internal error: no migration step for schema_version {other}"
            )));
        }
    }
    Ok(())
}

pub(super) fn migrate(conn: &mut Connection) -> Result<()> {
    let has_meta: bool = conn.query_row(
        "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'meta'",
        [],
        |r| r.get::<_, i64>(0),
    )? > 0;
    if !has_meta {
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let (batch, _template) = split_node_vec(SCHEMA)?;
        tx.execute_batch(&batch)?;
        for ver in 2..=SCHEMA_VERSION_NUM {
            apply_migration_step(&tx, ver)?;
        }
        meta::set(&tx, "schema_version", SCHEMA_VERSION)?;
        tx.commit()?;
        return Ok(());
    }
    let raw_ver = meta::get(conn, "schema_version")?;
    let Some(cur_ver) = raw_ver
        .as_deref()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&n| (1..=SCHEMA_VERSION_NUM).contains(&n))
    else {
        return Err(Error::Schema(format!(
            "unsupported schema_version {raw_ver:?}; expected 1..={SCHEMA_VERSION_NUM}"
        )));
    };
    for next_ver in (cur_ver + 1)..=SCHEMA_VERSION_NUM {
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        apply_migration_step(&tx, next_ver)?;
        meta::set(&tx, "schema_version", &next_ver.to_string())?;
        tx.commit()?;
    }
    Ok(())
}

pub(super) fn ensure_node_vec(conn: &Connection, dim: usize) -> Result<()> {
    if node_vec_exists(conn) {
        return Ok(()); // dimension is fixed at creation; guards already ran
    }
    let (_batch, template) = split_node_vec(SCHEMA)?;
    let ddl = template.replace("float[1024]", &format!("float[{dim}]"));
    conn.execute_batch(&ddl)?;
    Ok(())
}

