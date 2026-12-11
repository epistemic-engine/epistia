# Inside the Epistia Knowledge Graph

Most AI systems store knowledge as flat text chunks inside a vector database. That makes simple keyword or topic lookup easy, but breaks down as soon as you need **multi-hop traceability**, **conflict detection**, **time-travel**, **domain layers**, or **structured application state**.

Epistia's core (`epistia` crate) is a **verified, layered, bi-temporal knowledge graph** paired with an **isolated application-state store** — running inside one portable SQLite file or a PostgreSQL 17 + `pgvector` database.

---

## 1. Nodes: Clean Prose vs. Structured Metadata

Every node has:
- **`id`**: globally unique, time-ordered `UUIDv7` (edges always reference immutable IDs, never mutable names).
- **`kind`**: flexible role or domain type — built-in structural roles cover `"topic"` (entities, systems, concepts, events), `"claim"` (assertions, rules, results), `"document"`, plus custom domain kinds (e.g. `"service"`, `"policy"`, `"testcase"`) and system metanodes (`"relation"`, `"label"`, `"summary"`).
- **`slug`** *(optional)*: human-readable unique key per namespace (e.g. `"svc-billing"`), enabling fast O(1) lookups via `get_node_by_slug("svc-billing")`.
- **`label` & `body`**: clean human-readable prose indexed in full-text search and vector embeddings.
- **`props`** *(optional JSON object)*: structured domain metadata — IDs, workflow statuses, numeric parameters, dates, flags, or tables — stored **strictly outside** `body`, full-text search, and embeddings.

### Why separating `body` and `props` matters
In traditional RAG systems, stuffing JSON metadata into text chunks pollutes vector similarity and forces expensive re-embedding every time a status flag changes. In Epistia:
- Updating `props` (`PropsPatch::Merge` via RFC 7396 JSON merge patch, `Replace`, or `Clear`), `slug`, or `kind` without editing `label`/`body` triggers **zero embedder calls and zero full-text re-indexing**.
- You can run exact, parameterized SQL queries over `node.props` via `query_nodes(NodeFilter)` / `count_nodes(NodeFilter)` (`Eq`, `Ne`, `In`, `Gt`, `Gte`, `Lt`, `Lte`, `Exists`, `MissingOrEq`, `MissingOrLte`, `MissingOrGt`) — fast, deterministic, and zero LLM cost.

### First-Class Soft-Delete, Restore & Atomic Batches
- **`soft_delete_node(id)`** stamps `deleted_at`, immediately hides the node from active search/vectors/traversal, and frees its `slug` (via a partial unique index `WHERE slug IS NOT NULL AND deleted_at IS NULL`) so a replacement node can reuse the slug cleanly.
- **`restore_node(id)`** brings the node back into full-text and vector search, automatically clearing its old slug with an explicit warning note if another active node claimed that slug in the meantime.
- **`apply_batch(Vec<BatchOp>)`** runs mixed node and edge mutations (`CreateNode`, `UpdateNode`, `SoftDeleteNode`, `RestoreNode`, `AddEdge`, `SetEdgeStatus`) inside a **single atomic transaction** — rolling back completely if any step fails.

---

## 2. First-Class Relations & Probabilistic Edges

In Epistia, relationship types are **first-class nodes** (`kind = "relation"`) with their own label and plain-English definition (for example, `depends_on`: *"Subject requires object at runtime"*). Edges connect `src --[rel_id]--> dst` and carry rich epistemic state:

| Field | Purpose |
|---|---|
| **`status`** | `proposed` (extracted, awaiting verification) → `confirmed` (verified above margin) \| `rejected` (contradicted/unsupported) \| `superseded` (replaced by a newer fact) |
| **`judge_p` & `weight`** | Calibrated probability score from the judge and combined corroboration weight |
| **`valid_from` / `valid_until`** | Half-open real-world validity interval `[valid_from, valid_until)` normalized to UTC ISO-8601 |
| **`layer`** | Overlay layer owning this edge (edges freely link nodes across different layers) |

### Verbatim Provenance & Multi-Source Corroboration
- **Exact source spans (`source` + `mention`):** Nodes and extracted facts link back to the exact character offsets in the source document that introduced them. When the judge verifies an edge, it sees the exact surrounding source passages — not a lossy summary.
- **Multi-source corroboration (`edge_evidence`):** When three independent documents assert the same relationship (even with synonymous verbs like `uses` vs. `utilizes`), Epistia attaches one evidence row per source rather than creating duplicate edges. Independent positive sources combine via **damped log-odds** — promoting corroborated facts cleanly while never allowing repeated negative or weak claims to inflate confidence.
- **Contradiction radar (`contradiction`):** Conflicting edges on the same pair *or* conflicting targets for the same subject and relation (e.g. `Billing --[hosted_on]--> ServerA` vs. `Billing --[hosted_on]--> ServerB`) are recorded explicitly rather than silently overwritten.

---

## 3. Stackable Overlay Layers & Strict Isolation

Every node and edge belongs to a single named **layer** (default: `"base"`). Cross-layer edges are first-class: an upper layer can point directly into stable `base` node UUIDs without modifying `base`.

```mermaid
flowchart TB
    subgraph L4["Layer: tests (independent verification)"]
        T1["Test Case: Peak Tariff"]
    end
    subgraph L3["Layer: rules (implementation logic)"]
        R1["Decision Rule: Energy Tier"]
    end
    subgraph L2["Layer: summaries (readonly, auto-generated)"]
        M1["Theme: Pricing & Exceptions"]
    end
    subgraph L1["Layer: base (readonly source documents)"]
        B1["Policy Doc §4.2"]
        B2["Exception Memo 2026"]
    end

    R1 -- "interprets" --> B1
    T1 -- "validates_against" --> B1
    T1 -- "validates_against" --> B2
    M1 -- "summarizes" --> B1
    M1 -- "summarizes" --> B2
```

### What overlay layers enable in real applications
1. **Immutable source grounding:** Mark `base` (or an imported reference layer) `readonly: true`. Domain teams and AI agents can iterate freely in upper layers (`analysis`, `rules`, `draft-2027`) — even wiping and rebuilding a layer — without ever risking corruption of the underlying sources.
2. **Enforced "Four-Eyes" / Information Barriers:** Because layer filters (`layers: ["base", "specs"]`) are enforced directly in SQL across `recall`, `expand`, `ppr_rank`, `epistia-ask`, and `epistia-mcp`, an independent QA or compliance-testing agent can inspect `base` and `specs` while being strictly blind to the `rules` layer it is validating.
3. **Cross-Layer Impact Analysis:** When a source document in `base` changes, a single bidirectional `expand` walk traces every downstream concept, rule, mapping, and test case in higher layers affected by that change.
4. **Cross-Database Composition (`import_layer`):** Synchronize a shared reference graph from another Epistia database into a local `readonly` overlay layer while preserving exact node UUIDs and embeddings, so existing cross-layer edges stay intact across refreshes.

---

## 4. Bi-Temporal Truth & Incremental `v1 → v2` Updates

Real-world knowledge changes over time. Deleting old facts destroys auditability; keeping them without dates causes contradictions.

Epistia tracks **both** system time (`created_at`) and real-world validity (`[valid_from, valid_until)`):
- **Point-in-time queries (`as_of: "2025-06-01"`):** Automatically include historical `superseded` edges that were valid on `2025-06-01`, while hiding newer edges that took effect later.
- **Superseding facts (`supersede_edge`):** Atomically marks the old edge `superseded`, stamps its `valid_until`, and activates the replacement edge.
- **Incremental document updates (`update_document` / `--update`):** When you re-ingest an updated version of a document (same URI):
  1. Unchanged sections are skipped (**0 LLM calls**), migrating their evidence forward cleanly.
  2. Removed or changed sections invalidate only that source's evidence: multi-source edges recalculate confidence and remain active if other sources still back them; sole-source edges close cleanly with `valid_until = effective_at`.
  3. New or modified sections are extracted with `valid_from = effective_at`.

---

## 5. Retrieval, Multi-Hop Traversal & Global Sensemaking

Epistia combines five complementary retrieval methods on the same graph:

1. **Hybrid Search (`recall`):** Fuses full-text BM25 (`FTS5` in SQLite, `tsvector` in PostgreSQL) with vector cosine similarity (`sqlite-vec` or `pgvector` HNSW) using Reciprocal Rank Fusion (RRF). Also supports `text_only` (100% offline) and `semantic_only`.
2. **Bidirectional Multi-Hop Expansion (`expand`):** Walks outgoing and incoming edges (including inverse relations like `uses` ↔ `used_by`), with optional confidence/time decay, tentative-edge inclusion, `as_of`, and `layers`.
3. **Personalized PageRank (`ppr_rank`):** Surfaces multi-hop bridging entities across disconnected phrasing where direct keyword or vector similarity misses the link.
4. **Deterministic Symbolic SQL:** Exact full-graph answers for `shared_targets`, `relation_counts`, `nodes_missing_relation`, and parameterized `query_nodes` over `node.props`.
5. **Verified Hierarchical Community Summaries (`summaries` layer):** Pure-Rust 2-level Louvain clustering groups related facts into micro-communities (Level 0) and macro-themes (Level 1). Each summary sentence is checked by the judge against the underlying triples, unsupported sentences are pruned, and unchanged communities are reused in milliseconds via SHA-256 content fingerprints.

---

## 6. Isolated Application State (`epistia::app`)

Real applications built on a knowledge graph also need **documents**, **context-bound AI chat histories**, and **Undo/Redo audit trails**. Putting those into graph nodes pollutes search and embeddings; spinning up a second database complicates deployment.

Epistia solves this with **`AppStore`** (`let app = db.app()?;`), backed by dedicated `app_*` tables in the **same** SQLite or PostgreSQL database:

| Component | Tables | Capabilities |
|---|---|---|
| **DocumentStore** | `app_documents` | Structured app documents keyed by `(namespace, kind, doc_key)` with `title`, `body_text`, and `data_json` |
| **ThreadStore** | `app_threads`, `app_messages` | Context-bound chat threads with transactional monotonic `seq` and atomic RFC 7396 `patch_message_meta` |
| **AuditStore & Undo/Redo** | `app_audit_events` | Captures `before`/`after` graph snapshots (`capture_graph_bundle`), executes atomic `undo_last` / `redo_last` via `apply_batch`, and exports Markdown audit reports |

**Strict Graph Purity Guarantee:** `app_*` rows never appear in `recall`, `query_nodes`, `expand`, `epistia-ask`, `namespace_stats`, or the graph canvas in Epistia Studio.

---

## 7. One Trait, Two Backends: SQLite & PostgreSQL + `pgvector`

Both `GraphStore` (all graph, search, layer, and provenance operations) and `AppStore` (documents, threads, audit Undo/Redo) are 100% backend-agnostic async Rust traits:

- **`SqliteStore` (default):** Zero-config single `.db` file with WAL mode, FTS5, and compiled-in `sqlite-vec`. Ideal for CLI tools, desktop apps, single-user AI agents, and portable project dossiers.
- **`PostgresStore` (`--features postgres`):** Connection-pooled **PostgreSQL 17 + `pgvector`** server backend using generated multilingual `'simple'` `tsvector` + GIN, `pgvector` HNSW cosine indexes, and native `JSONB` `node.props` filtering. Verified continuously against `SqliteStore` by the shared parity test suite (`epistia/tests/store_parity.rs`).
