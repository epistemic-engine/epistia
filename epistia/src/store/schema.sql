PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 5000;

CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE source (
  id           TEXT PRIMARY KEY,
  uri          TEXT NOT NULL,
  mime         TEXT,
  sha256       TEXT UNIQUE,
  payload      TEXT,                 -- parsed content, when known
  ingested_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE node (
  rowid      INTEGER PRIMARY KEY,    -- link target for FTS5 and vec0
  id         TEXT NOT NULL UNIQUE,   -- UUIDv7, minted locally; time-ordered (D42)
  namespace  TEXT NOT NULL,
  kind       TEXT NOT NULL,
  label      TEXT NOT NULL,
  slug       TEXT,                   -- human label, nullable; per-namespace unique (D42)
  body       TEXT NOT NULL DEFAULT '',
  confidence REAL NOT NULL DEFAULT 1.0,
  source_id  TEXT REFERENCES source(id),
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX node_ns_kind ON node(namespace, kind);
-- slug is for display/authoring/projection only; edges always reference id,
-- so renaming a node never touches an edge (D42). NULL slugs are allowed many.
CREATE UNIQUE INDEX node_ns_slug ON node(namespace, slug);

-- text arm: external content, so body is not stored twice (language-neutral unicode61)
CREATE VIRTUAL TABLE node_fts USING fts5(
  label, body,
  content='node', content_rowid='rowid',
  tokenize='unicode61 remove_diacritics 2'
);

-- semantic arm: created lazily once embedding_dim is known.
-- namespace is a partition key, so KNN can be filtered per project.
CREATE VIRTUAL TABLE node_vec USING vec0(
  embedding float[1024],             -- N from meta.embedding_dim; see D27
  namespace text partition key,
  kind      text metadata
);

-- FTS5 is kept in sync by trigger. node_vec deliberately is NOT: vec0 requires
-- a real vector at insert time and is created lazily, so its whole lifecycle
-- (insert, upsert after embed, delete) is owned by core code. A trigger must
-- never reference node_vec: before the first embed the table does not exist,
-- and any DELETE on node would abort (breaks degraded mode, D18).
CREATE TRIGGER node_fts_ins AFTER INSERT ON node BEGIN
  INSERT INTO node_fts(rowid, label, body) VALUES (new.rowid, new.label, new.body);
END;
CREATE TRIGGER node_fts_del AFTER DELETE ON node BEGIN
  INSERT INTO node_fts(node_fts, rowid, label, body) VALUES ('delete', old.rowid, old.label, old.body);
END;
CREATE TRIGGER node_fts_upd AFTER UPDATE OF label, body ON node BEGIN
  INSERT INTO node_fts(node_fts, rowid, label, body) VALUES ('delete', old.rowid, old.label, old.body);
  INSERT INTO node_fts(rowid, label, body) VALUES (new.rowid, new.label, new.body);
END;

CREATE TABLE edge (
  id         TEXT PRIMARY KEY,       -- UUIDv7 (D42); edges carry no slug
  namespace  TEXT NOT NULL,
  src        TEXT NOT NULL REFERENCES node(id),
  dst        TEXT NOT NULL REFERENCES node(id),
  rel_id     TEXT NOT NULL REFERENCES node(id),   -- must be kind='relation' (trigger below)
  weight     REAL NOT NULL DEFAULT 0.5,
  judge_p    REAL,                        -- last entailment probability
  status     TEXT NOT NULL DEFAULT 'proposed',   -- proposed|confirmed|rejected
  evidence   TEXT,                        -- JSON
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX edge_src ON edge(src, status);
CREATE INDEX edge_dst ON edge(dst, status);
CREATE INDEX edge_rel ON edge(rel_id);

-- Integrity: rel_id must point at a relation node. A plain FK cannot express
-- this, so a trigger does.
CREATE TRIGGER edge_rel_must_be_relation
BEFORE INSERT ON edge
BEGIN
  SELECT RAISE(ABORT, 'edge.rel_id must reference a node with kind=relation')
  WHERE COALESCE((SELECT kind FROM node WHERE id = NEW.rel_id), '') <> 'relation';
END;

-- Namespace isolation is a correctness property (D26), not a convention.
-- An edge, its relation and both endpoints must share one namespace.
CREATE TRIGGER edge_same_namespace
BEFORE INSERT ON edge
BEGIN
  SELECT RAISE(ABORT, 'edge, its relation and its endpoints must share one namespace')
  WHERE NEW.namespace <> COALESCE((SELECT namespace FROM node WHERE id = NEW.rel_id), NEW.namespace)
     OR NEW.namespace <> COALESCE((SELECT namespace FROM node WHERE id = NEW.src),     NEW.namespace)
     OR NEW.namespace <> COALESCE((SELECT namespace FROM node WHERE id = NEW.dst),     NEW.namespace);
END;

CREATE TABLE mention (                    -- node -> exact source span
  id TEXT PRIMARY KEY,
  node_id   TEXT NOT NULL REFERENCES node(id),
  source_id TEXT NOT NULL REFERENCES source(id),
  char_start INTEGER, char_end INTEGER
);

CREATE TABLE decision (                   -- every judge call, replayable
  id           TEXT PRIMARY KEY,
  namespace    TEXT,
  qtype        TEXT,                      -- noul|choice|score
  state_sha256 TEXT,
  model        TEXT,
  request      TEXT,                      -- JSON
  response     TEXT,                      -- JSON
  created_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX decision_ns ON decision(namespace, created_at);

-- relation canonicalization: merges are reversible, edges are never rewritten
CREATE TABLE relation_alias (
  alias_id     TEXT PRIMARY KEY REFERENCES node(id),
  canonical_id TEXT NOT NULL REFERENCES node(id),
  judge_p      REAL,
  decision_id  TEXT REFERENCES decision(id),
  created_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX alias_canonical ON relation_alias(canonical_id);

-- a merge may never reach across namespaces (D26)
CREATE TRIGGER alias_same_namespace
BEFORE INSERT ON relation_alias
BEGIN
  SELECT RAISE(ABORT, 'relation_alias cannot cross namespaces')
  WHERE COALESCE((SELECT namespace FROM node WHERE id = NEW.alias_id), '')
     <> COALESCE((SELECT namespace FROM node WHERE id = NEW.canonical_id), '');
END;

-- inverse relation pairs: recorded, never merged (D24)
CREATE TABLE relation_inverse (
  id          TEXT PRIMARY KEY,
  rel_a       TEXT NOT NULL REFERENCES node(id),
  rel_b       TEXT NOT NULL REFERENCES node(id),
  judge_p     REAL,
  decision_id TEXT REFERENCES decision(id),
  created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  CHECK (rel_a <> rel_b),
  CHECK (rel_a < rel_b)                 -- canonical order: one row per unordered pair
);
CREATE UNIQUE INDEX inverse_pair ON relation_inverse(rel_a, rel_b);

-- likewise for inverses: a flipped hop must stay inside one namespace
CREATE TRIGGER inverse_same_namespace
BEFORE INSERT ON relation_inverse
BEGIN
  SELECT RAISE(ABORT, 'relation_inverse cannot cross namespaces')
  WHERE COALESCE((SELECT namespace FROM node WHERE id = NEW.rel_a), '')
     <> COALESCE((SELECT namespace FROM node WHERE id = NEW.rel_b), '');
END;

-- symmetric lookup, so traversal never has to know which side it stored
CREATE VIEW relation_inverse_both AS
SELECT rel_a AS rel, rel_b AS inverse FROM relation_inverse
UNION ALL
SELECT rel_b AS rel, rel_a AS inverse FROM relation_inverse;

-- contradiction is a judgement between two edges, not a domain predicate
CREATE TABLE contradiction (
  id          TEXT PRIMARY KEY,
  edge_a      TEXT NOT NULL REFERENCES edge(id),
  edge_b      TEXT NOT NULL REFERENCES edge(id),
  judge_p     REAL,
  decision_id TEXT REFERENCES decision(id),
  resolved    INTEGER NOT NULL DEFAULT 0,
  created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  CHECK (edge_a <> edge_b),
  CHECK (edge_a < edge_b)              -- canonical order, as for relation_inverse
);
CREATE UNIQUE INDEX contradiction_pair ON contradiction(edge_a, edge_b);

-- Traversal and search read through this, so aliases resolve to canonical
-- relations without any edge ever being updated.
CREATE VIEW edge_resolved AS
SELECT e.id, e.namespace, e.src, e.dst,
       COALESCE(a.canonical_id, e.rel_id) AS rel_id,
       e.weight, e.judge_p, e.status, e.evidence, e.created_at
FROM edge e
LEFT JOIN relation_alias a ON a.alias_id = e.rel_id;

-- Directed traversal surface. Each edge appears once forward, and once flipped
-- for every judged inverse of its relation. A single recursive term then walks
-- both directions uniformly (SQLite allows only one recursive term per CTE).
CREATE VIEW edge_traversable AS
SELECT id, namespace, src AS from_id, dst AS to_id, rel_id, status, 0 AS flipped
FROM edge_resolved
UNION ALL
SELECT e.id, e.namespace, e.dst AS from_id, e.src AS to_id,
       i.inverse AS rel_id, e.status, 1 AS flipped
FROM edge_resolved e
JOIN relation_inverse_both i ON i.rel = e.rel_id;
