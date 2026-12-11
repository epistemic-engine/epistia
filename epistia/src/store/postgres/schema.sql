-- Epistia Schema v9 for PostgreSQL + pgvector
-- Idempotent DDL covering both GraphStore and isolated AppStore (`app_*`) tables.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS source (
  id          TEXT PRIMARY KEY,
  uri         TEXT NOT NULL,
  mime        TEXT,
  sha256      TEXT UNIQUE,
  payload     TEXT,
  ingested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS node (
  id         TEXT PRIMARY KEY,
  namespace  TEXT NOT NULL,
  kind       TEXT NOT NULL,
  label      TEXT NOT NULL,
  slug       TEXT,
  body       TEXT NOT NULL DEFAULT '',
  confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
  source_id  TEXT REFERENCES source(id),
  layer      TEXT NOT NULL DEFAULT 'base',
  props      JSONB,
  deleted_at TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  search_tsv tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('simple', coalesce(label, '')), 'A') ||
    setweight(to_tsvector('simple', coalesce(body, '')), 'B')
  ) STORED
);

CREATE INDEX IF NOT EXISTS node_ns_kind ON node(namespace, kind);
CREATE INDEX IF NOT EXISTS node_ns_layer ON node(namespace, layer);
CREATE INDEX IF NOT EXISTS node_ns_layer_kind ON node(namespace, layer, kind);
CREATE INDEX IF NOT EXISTS node_ns_deleted ON node(namespace, deleted_at);
CREATE UNIQUE INDEX IF NOT EXISTS node_ns_slug ON node(namespace, slug)
  WHERE slug IS NOT NULL AND deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS node_search_tsv_idx ON node USING GIN (search_tsv)
  WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS node_props_gin ON node USING GIN (props);

CREATE TABLE IF NOT EXISTS edge (
  id          TEXT PRIMARY KEY,
  namespace   TEXT NOT NULL,
  src         TEXT NOT NULL REFERENCES node(id),
  dst         TEXT NOT NULL REFERENCES node(id),
  rel_id      TEXT NOT NULL REFERENCES node(id),
  weight      DOUBLE PRECISION NOT NULL DEFAULT 0.5,
  judge_p     DOUBLE PRECISION,
  status      TEXT NOT NULL DEFAULT 'proposed',
  evidence    TEXT,
  valid_from  TEXT,
  valid_until TEXT,
  layer       TEXT NOT NULL DEFAULT 'base',
  created_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS edge_src ON edge(src, status);
CREATE INDEX IF NOT EXISTS edge_dst ON edge(dst, status);
CREATE INDEX IF NOT EXISTS edge_rel ON edge(rel_id);
CREATE INDEX IF NOT EXISTS edge_validity ON edge(namespace, status, valid_from, valid_until);
CREATE INDEX IF NOT EXISTS edge_ns_layer ON edge(namespace, layer, status);

CREATE TABLE IF NOT EXISTS mention (
  id         TEXT PRIMARY KEY,
  node_id    TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
  source_id  TEXT NOT NULL REFERENCES source(id) ON DELETE CASCADE,
  char_start BIGINT,
  char_end   BIGINT
);
CREATE INDEX IF NOT EXISTS mention_node ON mention(node_id);
CREATE INDEX IF NOT EXISTS mention_source ON mention(source_id);

CREATE TABLE IF NOT EXISTS decision (
  id           TEXT PRIMARY KEY,
  namespace    TEXT,
  qtype        TEXT,
  state_sha256 TEXT,
  model        TEXT,
  request      TEXT,
  response     TEXT,
  created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS decision_ns ON decision(namespace, created_at);

CREATE TABLE IF NOT EXISTS relation_alias (
  alias_id     TEXT PRIMARY KEY REFERENCES node(id) ON DELETE CASCADE,
  canonical_id TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
  judge_p      DOUBLE PRECISION,
  decision_id  TEXT REFERENCES decision(id),
  created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS alias_canonical ON relation_alias(canonical_id);

CREATE TABLE IF NOT EXISTS relation_inverse (
  id          TEXT PRIMARY KEY,
  rel_a       TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
  rel_b       TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
  judge_p     DOUBLE PRECISION,
  decision_id TEXT REFERENCES decision(id),
  created_at  TEXT NOT NULL,
  CHECK (rel_a <> rel_b),
  CHECK (rel_a < rel_b)
);
CREATE UNIQUE INDEX IF NOT EXISTS inverse_pair ON relation_inverse(rel_a, rel_b);

CREATE TABLE IF NOT EXISTS contradiction (
  id          TEXT PRIMARY KEY,
  edge_a      TEXT NOT NULL REFERENCES edge(id) ON DELETE CASCADE,
  edge_b      TEXT NOT NULL REFERENCES edge(id) ON DELETE CASCADE,
  judge_p     DOUBLE PRECISION,
  decision_id TEXT REFERENCES decision(id),
  resolved    INTEGER NOT NULL DEFAULT 0,
  created_at  TEXT NOT NULL,
  CHECK (edge_a <> edge_b),
  CHECK (edge_a < edge_b)
);
CREATE UNIQUE INDEX IF NOT EXISTS contradiction_pair ON contradiction(edge_a, edge_b);

CREATE TABLE IF NOT EXISTS edge_evidence (
  edge_id     TEXT NOT NULL REFERENCES edge(id) ON DELETE CASCADE,
  source_id   TEXT NOT NULL REFERENCES source(id) ON DELETE CASCADE,
  section     TEXT,
  quote       TEXT,
  note        TEXT,
  judge_p     DOUBLE PRECISION,
  decision_id TEXT REFERENCES decision(id),
  created_at  TEXT NOT NULL,
  judged_at   TEXT,
  PRIMARY KEY (edge_id, source_id)
);
CREATE INDEX IF NOT EXISTS edge_evidence_unjudged ON edge_evidence(edge_id) WHERE judge_p IS NULL;
CREATE INDEX IF NOT EXISTS edge_evidence_source ON edge_evidence(source_id);

CREATE TABLE IF NOT EXISTS layer_meta (
  namespace   TEXT NOT NULL,
  name        TEXT NOT NULL,
  label       TEXT,
  color       TEXT,
  description TEXT,
  readonly    INTEGER NOT NULL DEFAULT 0,
  source_ref  TEXT,
  sort_order  INTEGER NOT NULL DEFAULT 0,
  created_at  TEXT NOT NULL,
  PRIMARY KEY (namespace, name)
);

CREATE TABLE IF NOT EXISTS label_meta (
  label_id        TEXT PRIMARY KEY REFERENCES node(id) ON DELETE CASCADE,
  namespace       TEXT NOT NULL,
  directional     INTEGER NOT NULL DEFAULT 1,
  threshold       DOUBLE PRECISION NOT NULL DEFAULT 0.85,
  source          TEXT NOT NULL DEFAULT 'manual',
  last_checked_at TEXT,
  created_at      TEXT NOT NULL,
  updated_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS label_meta_ns ON label_meta(namespace);

CREATE TABLE IF NOT EXISTS node_label (
  node_id     TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
  label_id    TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
  namespace   TEXT NOT NULL,
  orientation TEXT NOT NULL DEFAULT 'categorical',
  p           DOUBLE PRECISION NOT NULL,
  source      TEXT NOT NULL DEFAULT 'nearline',
  decision_id TEXT REFERENCES decision(id),
  created_at  TEXT NOT NULL,
  PRIMARY KEY (node_id, label_id)
);
CREATE INDEX IF NOT EXISTS node_label_ns_label ON node_label(namespace, label_id);
CREATE INDEX IF NOT EXISTS node_label_node ON node_label(node_id);

CREATE TABLE IF NOT EXISTS node_usage (
  node_id          TEXT PRIMARY KEY REFERENCES node(id) ON DELETE CASCADE,
  use_count        BIGINT NOT NULL DEFAULT 0,
  recall_hits      BIGINT NOT NULL DEFAULT 0,
  traversal_visits BIGINT NOT NULL DEFAULT 0,
  judge_inclusions BIGINT NOT NULL DEFAULT 0,
  tag_selections   BIGINT NOT NULL DEFAULT 0,
  first_used_at    TEXT,
  last_used_at     TEXT
);

CREATE TABLE IF NOT EXISTS edge_usage (
  edge_id          TEXT PRIMARY KEY REFERENCES edge(id) ON DELETE CASCADE,
  use_count        BIGINT NOT NULL DEFAULT 0,
  traversal_visits BIGINT NOT NULL DEFAULT 0,
  judge_inclusions BIGINT NOT NULL DEFAULT 0,
  first_used_at    TEXT,
  last_used_at     TEXT
);

CREATE TABLE IF NOT EXISTS action_memory (
  id              TEXT PRIMARY KEY,
  query_embedding BYTEA,
  tag_ids         TEXT,
  use_count       BIGINT NOT NULL DEFAULT 1,
  last_used_at    TEXT
);

-- Integrity triggers (exact parity with SQLite schema)

CREATE OR REPLACE FUNCTION epistia_check_edge_integrity() RETURNS TRIGGER AS $$
DECLARE
  rel_kind TEXT;
  rel_ns   TEXT;
  src_ns   TEXT;
  dst_ns   TEXT;
BEGIN
  SELECT kind, namespace INTO rel_kind, rel_ns FROM node WHERE id = NEW.rel_id;
  IF COALESCE(rel_kind, '') <> 'relation' THEN
    RAISE EXCEPTION 'edge.rel_id must reference a node with kind=relation';
  END IF;
  SELECT namespace INTO src_ns FROM node WHERE id = NEW.src;
  SELECT namespace INTO dst_ns FROM node WHERE id = NEW.dst;
  IF NEW.namespace <> COALESCE(rel_ns, NEW.namespace)
     OR NEW.namespace <> COALESCE(src_ns, NEW.namespace)
     OR NEW.namespace <> COALESCE(dst_ns, NEW.namespace) THEN
    RAISE EXCEPTION 'edge, its relation and its endpoints must share one namespace';
  END IF;
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_edge_integrity ON edge;
CREATE TRIGGER trg_edge_integrity
BEFORE INSERT ON edge
FOR EACH ROW EXECUTE FUNCTION epistia_check_edge_integrity();

CREATE OR REPLACE FUNCTION epistia_check_alias_ns() RETURNS TRIGGER AS $$
DECLARE
  a_ns TEXT;
  c_ns TEXT;
BEGIN
  SELECT namespace INTO a_ns FROM node WHERE id = NEW.alias_id;
  SELECT namespace INTO c_ns FROM node WHERE id = NEW.canonical_id;
  IF COALESCE(a_ns, '') <> COALESCE(c_ns, '') THEN
    RAISE EXCEPTION 'relation_alias cannot cross namespaces';
  END IF;
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_alias_ns ON relation_alias;
CREATE TRIGGER trg_alias_ns
BEFORE INSERT ON relation_alias
FOR EACH ROW EXECUTE FUNCTION epistia_check_alias_ns();

CREATE OR REPLACE FUNCTION epistia_check_inverse_ns() RETURNS TRIGGER AS $$
DECLARE
  a_ns TEXT;
  b_ns TEXT;
BEGIN
  SELECT namespace INTO a_ns FROM node WHERE id = NEW.rel_a;
  SELECT namespace INTO b_ns FROM node WHERE id = NEW.rel_b;
  IF COALESCE(a_ns, '') <> COALESCE(b_ns, '') THEN
    RAISE EXCEPTION 'relation_inverse cannot cross namespaces';
  END IF;
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_inverse_ns ON relation_inverse;
CREATE TRIGGER trg_inverse_ns
BEFORE INSERT ON relation_inverse
FOR EACH ROW EXECUTE FUNCTION epistia_check_inverse_ns();

-- Views (exact parity with Schema v9)

CREATE OR REPLACE VIEW relation_inverse_both AS
SELECT rel_a AS rel, rel_b AS inverse FROM relation_inverse
UNION ALL
SELECT rel_b AS rel, rel_a AS inverse FROM relation_inverse;

CREATE OR REPLACE VIEW edge_resolved AS
SELECT e.id, e.namespace, e.src, e.dst,
       COALESCE(a.canonical_id, e.rel_id) AS rel_id,
       e.weight, e.judge_p, e.status, e.evidence, e.created_at,
       e.valid_from, e.valid_until, e.layer
FROM edge e
LEFT JOIN relation_alias a ON a.alias_id = e.rel_id;

CREATE OR REPLACE VIEW edge_traversable AS
SELECT id, namespace, src AS from_id, dst AS to_id, rel_id, judge_p, status, 0 AS flipped, valid_from, valid_until, layer
FROM edge_resolved
UNION ALL
SELECT e.id, e.namespace, e.dst AS from_id, e.src AS to_id,
       i.inverse AS rel_id, e.judge_p, e.status, 1 AS flipped, e.valid_from, e.valid_until, e.layer
FROM edge_resolved e
JOIN relation_inverse_both i ON i.rel = e.rel_id;

-- Isolated Application State Tables (Schema v9 AppStore)

CREATE TABLE IF NOT EXISTS app_documents (
  namespace  TEXT NOT NULL,
  kind       TEXT NOT NULL,
  doc_key    TEXT NOT NULL,
  title      TEXT NOT NULL DEFAULT '',
  body_text  TEXT NOT NULL DEFAULT '',
  data_json  JSONB NOT NULL DEFAULT '{}'::jsonb,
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
  meta_json   JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at  TEXT NOT NULL,
  updated_at  TEXT NOT NULL,
  UNIQUE(namespace, thread_key)
);

CREATE TABLE IF NOT EXISTS app_messages (
  id          TEXT PRIMARY KEY,
  thread_id   TEXT NOT NULL REFERENCES app_threads(id) ON DELETE CASCADE,
  seq         BIGINT NOT NULL,
  role        TEXT NOT NULL,
  content     TEXT NOT NULL,
  meta_json   JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at  TEXT NOT NULL,
  UNIQUE(thread_id, seq)
);
CREATE INDEX IF NOT EXISTS app_messages_thread_seq
  ON app_messages(thread_id, seq);

CREATE TABLE IF NOT EXISTS app_audit_events (
  seq               BIGSERIAL PRIMARY KEY,
  id                TEXT NOT NULL UNIQUE,
  namespace         TEXT NOT NULL,
  scope             TEXT NOT NULL,
  actor             TEXT NOT NULL,
  origin            TEXT NOT NULL,
  action            TEXT NOT NULL,
  summary           TEXT NOT NULL,
  target_ids_json   JSONB NOT NULL DEFAULT '[]'::jsonb,
  meta_json         JSONB NOT NULL DEFAULT '{}'::jsonb,
  before_json       JSONB NOT NULL DEFAULT '{}'::jsonb,
  after_json        JSONB NOT NULL DEFAULT '{}'::jsonb,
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
