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
  valid_from TEXT,
  valid_until TEXT,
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
CREATE INDEX IF NOT EXISTS node_validity ON node(namespace, valid_from, valid_until);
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
  layer         TEXT NOT NULL DEFAULT 'base',
  props         JSONB,
  judged_at     TEXT,
  superseded_at TEXT,
  created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS edge_src ON edge(src, status);
CREATE INDEX IF NOT EXISTS edge_dst ON edge(dst, status);
CREATE INDEX IF NOT EXISTS edge_rel ON edge(rel_id);
CREATE INDEX IF NOT EXISTS edge_validity ON edge(namespace, status, valid_from, valid_until);
CREATE INDEX IF NOT EXISTS edge_ns_layer ON edge(namespace, layer, status);
CREATE INDEX IF NOT EXISTS edge_props_gin ON edge USING GIN (props);
CREATE INDEX IF NOT EXISTS edge_tx_time ON edge(namespace, created_at, judged_at, superseded_at);

-- Append-only transaction-time version histories (Schema v10)
CREATE TABLE IF NOT EXISTS node_version (
  id          TEXT PRIMARY KEY,
  node_id     TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
  namespace   TEXT NOT NULL,
  version_num BIGINT NOT NULL,
  kind        TEXT NOT NULL,
  label       TEXT NOT NULL,
  slug        TEXT,
  body        TEXT NOT NULL,
  layer       TEXT NOT NULL,
  props       JSONB,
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
  version_num   BIGINT NOT NULL,
  weight        DOUBLE PRECISION NOT NULL,
  judge_p       DOUBLE PRECISION,
  status        TEXT NOT NULL,
  evidence      TEXT,
  valid_from    TEXT,
  valid_until   TEXT,
  layer         TEXT NOT NULL,
  props         JSONB,
  judged_at     TEXT,
  superseded_at TEXT,
  tx_from       TEXT NOT NULL,
  tx_until      TEXT NOT NULL,
  UNIQUE (edge_id, version_num)
);
CREATE INDEX IF NOT EXISTS edge_history_lookup ON edge_history(edge_id, tx_from, tx_until);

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

-- Reversible content-node alias (Schema v10, symmetric with relation_alias)
CREATE TABLE IF NOT EXISTS node_alias (
  alias_id     TEXT PRIMARY KEY REFERENCES node(id) ON DELETE CASCADE,
  canonical_id TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
  source_id    TEXT REFERENCES source(id) ON DELETE SET NULL,
  judge_p      DOUBLE PRECISION,
  decision_id  TEXT REFERENCES decision(id),
  created_at   TEXT NOT NULL,
  CHECK (alias_id <> canonical_id)
);
CREATE INDEX IF NOT EXISTS node_alias_canonical ON node_alias(canonical_id);

CREATE OR REPLACE FUNCTION epistia_check_node_alias() RETURNS TRIGGER AS $$
DECLARE
  a_ns   TEXT;
  c_ns   TEXT;
  a_kind TEXT;
  c_kind TEXT;
  a_del  TEXT;
  c_del  TEXT;
BEGIN
  SELECT namespace, kind, deleted_at INTO a_ns, a_kind, a_del FROM node WHERE id = NEW.alias_id;
  SELECT namespace, kind, deleted_at INTO c_ns, c_kind, c_del FROM node WHERE id = NEW.canonical_id;
  IF COALESCE(a_ns, '') <> COALESCE(c_ns, '') THEN
    RAISE EXCEPTION 'node_alias cannot cross namespaces';
  END IF;
  IF COALESCE(a_kind, '') = 'relation' OR COALESCE(c_kind, '') = 'relation' THEN
    RAISE EXCEPTION 'node_alias cannot link kind=relation nodes';
  END IF;
  IF a_del IS NOT NULL OR c_del IS NOT NULL THEN
    RAISE EXCEPTION 'node_alias cannot link soft-deleted nodes';
  END IF;
  IF EXISTS (SELECT 1 FROM node_alias WHERE alias_id = NEW.canonical_id AND alias_id <> NEW.alias_id) THEN
    RAISE EXCEPTION 'node_alias 1-hop invariant: canonical_id is already an alias';
  END IF;
  IF EXISTS (SELECT 1 FROM node_alias WHERE canonical_id = NEW.alias_id) THEN
    RAISE EXCEPTION 'node_alias 1-hop invariant: alias_id is already a canonical target';
  END IF;
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_node_alias_check ON node_alias;
CREATE TRIGGER trg_node_alias_check
BEFORE INSERT OR UPDATE ON node_alias
FOR EACH ROW EXECUTE FUNCTION epistia_check_node_alias();

-- Views (Schema v10: resolve src, dst, and rel_id through node_alias + relation_alias)

CREATE OR REPLACE VIEW relation_inverse_both AS
SELECT rel_a AS rel, rel_b AS inverse FROM relation_inverse
UNION ALL
SELECT rel_b AS rel, rel_a AS inverse FROM relation_inverse;

CREATE OR REPLACE VIEW edge_resolved AS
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

CREATE OR REPLACE VIEW edge_traversable AS
SELECT id, namespace, src AS from_id, dst AS to_id, rel_id, judge_p, status, 0 AS flipped, valid_from, valid_until, layer, props, judged_at, superseded_at
FROM edge_resolved
WHERE src <> dst OR raw_src = raw_dst
UNION ALL
SELECT e.id, e.namespace, e.dst AS from_id, e.src AS to_id,
       i.inverse AS rel_id, e.judge_p, e.status, 1 AS flipped, e.valid_from, e.valid_until, e.layer, e.props, e.judged_at, e.superseded_at
FROM edge_resolved e
JOIN relation_inverse_both i ON i.rel = e.rel_id
WHERE e.src <> e.dst OR e.raw_src = e.raw_dst;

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
