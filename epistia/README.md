# `epistia` — Core Knowledge Graph & Application-State Library

`epistia` is the core Rust crate behind Epistia. It combines a **verified, layered, bi-temporal knowledge graph** (`GraphStore`) with an **isolated application-state store** (`AppStore`) — running over a single zero-config SQLite file by default, or an optional **PostgreSQL 17 + `pgvector`** backend (`features = ["postgres"]`).

## Quickstart (Zero-Config Offline)

```rust
use epistia::{Epistia, Node, RecallOpts};

#[tokio::main]
async fn main() -> epistia::Result<()> {
    // Runs completely offline with full-text search (no external daemon needed)
    let db = Epistia::open("./knowledge.db")?;

    let pg = db
        .add_node(
            Node::new("topic", "PostgreSQL", "Primary relational database.")
                .slug("db-postgres")
                .props(serde_json::json!({ "port": 5432, "tier": "production" })),
        )
        .await?;

    let hits = db.recall("relational database", RecallOpts::text_only(5)).await?;
    assert_eq!(hits[0].id, pg);
    Ok(())
}
```

## Full Builder (Embedder + Judge + Sidecar Config)

```rust
use epistia::Epistia;

let db = Epistia::builder()
    .sqlite("./knowledge.db")
    .namespace("my-project")
    .embedder(epistia::embed::ollama("http://127.0.0.1:11434", "qwen3-embedding:4b", 1024))
    // Calibrated decision model: Google gemini-decision-1, Kev on local Ollama, or System One Jev:
    .judge(epistia::judge::systemone("http://127.0.0.1:11434", "kev:9b-nvfp4", None))
    // Or: .judge(epistia::judge::gemini(std::env::var("GEMINI_API_KEY")?, None))
    .build()
    .await?;
```

Or auto-discover `epistia.yaml`, `<db>.yaml`, and `EPISTIA_*` environment variables:

```rust
let db = Epistia::configured().await?;
```

## Optional PostgreSQL 17 + `pgvector` Backend (`features = ["postgres"]`)

Enable `features = ["postgres"]` to run the exact same `Epistia`, `GraphStore`, and `AppStore` APIs on PostgreSQL 17 + `pgvector`:

```rust
let db = Epistia::builder()
    .postgres("postgres://epistia:epistia@127.0.0.1:5432/epistia")
    .namespace("my-project")
    .build()
    .await?;
```

To run the live SQLite vs. PostgreSQL 17 parity test suite locally:

```bash
podman run --rm -d --name epistia-pg17 -e POSTGRES_USER=epistia -e POSTGRES_PASSWORD=epistia -e POSTGRES_DB=epistia_test -p 55432:5432 docker.io/pgvector/pgvector:pg17
EPISTIA_TEST_POSTGRES_URL=postgres://epistia:epistia@127.0.0.1:55432/epistia_test \
  cargo test -p epistia --features postgres --test store_parity
```

## Core Capabilities (Schema v10)

| Area | Key APIs | Highlights |
|---|---|---|
| **Graph & Search** | `add_node`, `update_node`, `get_node_by_slug`, `recall`, `expand`, `ppr_rank` | Hybrid multilingual BM25 (`unicode61 remove_diacritics 2`) + vector RRF, bidirectional multi-hop traversal, Personalized PageRank, full bi-temporal `as_of` × `known_at`, overlay `layers` |
| **Structured Metadata & Aliasing** | `Node::props`, `Edge::props`, `PropsPatch::{Merge, Replace, Clear}`, `query_nodes`, `query_edges`, `alias_node` / `unalias_node` | Pure domain metadata strictly outside `body` / FTS / embeddings (0 embedder calls on metadata-only updates); reversible 1-hop `node_alias` preserving raw provenance |
| **Bi-Temporal History & Batches** | `get_node_at`, `node_history`, `edge_history`, `soft_delete_node`, `restore_node`, `apply_batch`, `diff_upsert_source` | Append-only `node_version` & `edge_history` for exact `known_at` reconstruction; frees deleted slugs via partial unique index; atomic multi-op transactions & deterministic 0-LLM `v1 → v2` source sync |
| **Epistemic Verification** | `entail_pending`, `reason`, `check_contradictions`, `corroboration` | Explicit 5-state lifecycle (`proposed`, `tentative`, `confirmed`, `rejected`, `superseded`), margin-gated entailment & choice (with explicit `"none"`), positive-only damped log-odds corroboration, conflict tracking |
| **Isolated App State** | `db.app()?` → `put_document`, `append_message`, `record_audit_event`, `undo_last` / `redo_last` | Dedicated `app_*` tables in the same DB; never pollutes graph search, reasoning, or Studio; Undo/Redo keeps `node_version`/`edge_history` strictly append-only |

## Further Reading

- **[Runnable Rust Cookbook (6 End-to-End Examples)](../examples/README.md)**
- [Core Knowledge Graph Deep-Dive](../docs/knowledge-graph.md)
- [Epistemic Reasoning & Judges](../docs/epistemics.md)
- [Architecture & Storage Backends](../docs/architecture.md)
