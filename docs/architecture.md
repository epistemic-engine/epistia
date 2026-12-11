# Architecture & Storage Backends

Epistia cleanly separates **knowledge graph persistence** (`GraphStore`) from **application state** (`AppStore`), and runs both over two parity-tested backends behind the exact same async Rust traits:

1. **Zero-Config SQLite (`SqliteStore`, default):** Single portable `.db` file with WAL concurrency, FTS5 full-text search, and compiled-in `sqlite-vec` vector search.
2. **PostgreSQL 17 + `pgvector` (`PostgresStore`, optional Cargo feature `postgres`):** Connection-pooled multi-tenant server backend using generated multilingual `'simple'` `tsvector` + GIN, `pgvector` HNSW cosine indexes, `JSONB` property queries, and `FOR UPDATE` transactional sequencing.

```mermaid
flowchart TD
    Clients["AI Agents (MCP) · CLI · Rust Apps · Epistia Studio (HTTP/UI)"] --> Facade["epistia::Epistia Facade"]
    Facade --> GS["GraphStore trait (graph, search, layers, provenance)"]
    Facade --> AS["AppStore trait via db.app() (docs, threads, audit Undo/Redo)"]
    Facade --> Emb["Embedder trait (Ollama / OpenAI-compatible)"]
    Facade --> Jdg["Judge trait (Calibrated Decision Model: System One Jev / Open Kev on Ollama)"]
    GS --> Sqlite["SqliteStore (WAL, FTS5, sqlite-vec)"]
    AS --> Sqlite
    GS --> Postgres["PostgresStore (pgvector HNSW, tsvector, JSONB)"]
    AS --> Postgres
```

---

## 1. Strict Graph Purity (`GraphStore` vs. `AppStore`)

Applications built on a knowledge graph need structured documents, persistent AI chat histories, audit trails, and Undo/Redo stacks. Storing those as graph nodes pollutes search, embeddings, and reasoning.

Epistia stores application state in dedicated `app_*` tables inside the **same** SQLite or PostgreSQL database:

| Tables | Role | Visible in `recall` / `query_nodes` / Studio Graph? |
|---|---|---|
| `node`, `edge`, `node_fts`/`node_vec`, `source`, `mention`, `edge_evidence`, `layer_meta`, `decision`, `contradiction` | Verified knowledge graph & provenance | Yes (active rows where `deleted_at IS NULL`) |
| `app_documents` | Structured per-namespace app documents (`kind`, `doc_key`, `title`, `body_text`, `data_json`) | **Never** |
| `app_threads`, `app_messages` | Context-bound chat histories with transactional monotonic `seq` and atomic JSON merge-patching | **Never** |
| `app_audit_events` | Linear Undo/Redo log storing `before`/`after` graph snapshots | **Never** |

---

## 2. Core Storage Guarantees

- **Zero-reembed metadata updates (`node.props`):** Pure domain metadata lives in `node.props` (JSON / `JSONB`) strictly outside `node.body`, full-text indexes, and vector embeddings. Updating `props`, `slug`, or `kind` alone performs **0 embedder calls**.
- **Safe soft-delete & slug reuse:** `node.deleted_at` hides deleted nodes from active queries and vectors while a partial unique index (`WHERE slug IS NOT NULL AND deleted_at IS NULL`) immediately frees the slug for reuse. Restoring a node whose old slug was claimed clears the conflicting slug cleanly with an explicit note.
- **Atomic multi-operation batches (`apply_batch`):** Mixed node and edge mutations execute inside a single database transaction with full rollback on any error.
- **Embedder identity guard:** The `meta` table records `(embedding_model, embedding_dim)` on the first vector write. Re-opening a database with an incompatible embedder fails fast instead of silently mixing incompatible vector spaces.
- **Automatic idempotent schema setup:** Opening older SQLite databases migrates automatically without data loss; connecting `PostgresStore` applies the idempotent PostgreSQL DDL and `CREATE EXTENSION IF NOT EXISTS vector` automatically.

---

## 3. Configuration Precedence & PostgreSQL Setup

Settings merge cleanly in this order (lowest → highest priority):

1. `epistia.yaml` (process working directory)
2. `<db-dir>/default.yaml` (shared workspace defaults, when using `--db-dir`)
3. `<name>.db.yaml` (per-database traveling sidecar)
4. `EPISTIA_*` environment variables (`EPISTIA_SQLITE`, `EPISTIA_POSTGRES`, `EPISTIA_NAMESPACE`, `EPISTIA_EMBEDDER_*`, `EPISTIA_JUDGE_*`, `EPISTIA_LLM_*`)
5. Explicit Rust `Epistia::builder()` calls

### Switching to PostgreSQL 17 + `pgvector`
1. Compile with `--features postgres` (`epistia`, `epistia-view`, `epistia-mcp`).
2. Configure via `Epistia::builder().postgres(dsn)`, `EPISTIA_POSTGRES=postgres://...`, or `store: { postgres: "${EPISTIA_POSTGRES}" }` in YAML.
3. Both backends are continuously verified against the shared parity test suite (`epistia/tests/store_parity.rs`) in GitHub Actions against `pgvector/pgvector:pg17`.
