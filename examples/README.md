# Epistia Rust Cookbook & Runnable Examples

Every example below compiles and runs **100% offline with zero API keys required** (using `:memory:` SQLite and tiny deterministic mock providers where a Judge or LLM is demonstrated), so you can clone the repository and explore Epistia's core capabilities in seconds.

## Runnable Examples

| Example | Run Command | What You'll Learn |
|---|---|---|
| **[quickstart](./quickstart/src/main.rs)** | `cargo run --manifest-path examples/quickstart/Cargo.toml` | Standalone external-project integration in ~10 lines of Rust |
| **[01 — Layers, Bi-Temporal `as_of` & `node.props`](./cookbook/examples/01_layers_and_bitemporal.rs)** | `cargo run --example 01_layers_and_bitemporal` | Readonly `base` + stackable overlay layers (`decisions`, `audit`), strict layer-scoped visibility, RFC 7396 zero-embed `node.props` updates, `NodeFilter`/`PropFilter`, and `ExpandOpts::as_of(...)` time-travel |
| **[02 — App State, Chat Threads, Trash & Undo/Redo](./cookbook/examples/02_app_state_undo_and_threads.rs)** | `cargo run --example 02_app_state_undo_and_threads` | Isolated `epistia::app` documents & multi-turn threads in the same `.db` file (zero FTS5/embedding leakage), soft-delete trash, atomic `Ctrl+Z` Undo/Redo, and Markdown audit export |
| **[03 — Structure-First CSV, JSON & XML Ingest](./cookbook/examples/03_structured_ingest_csv_json_xml.rs)** | `cargo run --example 03_structured_ingest_csv_json_xml` | Lossless 0-LLM `ingest_structured` on European CSV (with preamble, `2026*` provisional markers, footnotes, and auto-grouping), nested JSON (`json_path`), narrative XML (`xpath`), idempotency, and deterministic 0-LLM `QueryNodes` |
| **[04 — Neuro-Symbolic `epistia-ask` & Open-World Honesty](./cookbook/examples/04_neuro_symbolic_ask_and_open_world.rs)** | `cargo run --example 04_neuro_symbolic_ask_and_open_world` | Zero-router `QueryPlan` execution: `EvidencePack` with verbatim source spans, `Traverse` N-hop impact analysis, `CheckInvariants` completeness gates, Open-World `NegatedClaim` (`OpenWorldUnproven` vs. `Supported`), and `BatchAtomicClaims` |
| **[05 — 3-Tier Epistemic Triage & Lazy Materialization](./cookbook/examples/05_triage_and_lazy_materialization.rs)** | `cargo run --example 05_triage_and_lazy_materialization` | Optional 3-tier triage (`eager` / `deferred` / `out_of_scope`), lazy-aware `EvidencePack` (`surface_unmaterialized: true`), surgical per-node materialization without superseding siblings, SHA-256 unchanged skips, and 0-LLM `promote_nodes` |
| **[06 — Embed Epistia Studio + REST API in Axum](./cookbook/examples/06_embed_studio_in_axum.rs)** | `cargo run --example 06_embed_studio_in_axum` | Nesting `epistia_view::router` under `/graph` inside your own `axum::Router` in ~5 lines with Bearer token auth and verified live API responses |

---

## Switching Any Example to Production Storage & Live Providers

Every example uses `Epistia::builder().sqlite(":memory:")` so it runs offline in milliseconds. In your own application, swap the builder in one place — the rest of your code stays **100% identical**:

### 1. Single-File SQLite + `<db>.yaml` Sidecar (Recommended)
```rust
// Automatically discovers ./app.db.yaml (embedder, judge, llm, namespace, profiles)
let db = epistia::Epistia::builder()
    .sqlite("./app.db")
    .namespace("my-project")
    .build()
    .await?;
```
See **[docs/configuration.md](../docs/configuration.md)** for copy-paste `<db>.yaml` configs (Ollama local, OpenRouter All-in-One with Qwen3-4B + Jev 1.14 + DeepSeek, Google Gemini free tier, Anthropic + Voyage).

### 2. PostgreSQL 17 + `pgvector` (Multi-User / Server Mode)
Enable `epistia = { ..., features = ["postgres"] }`:
```rust
let db = epistia::Epistia::builder()
    .postgres("postgres://epistia:epistia@127.0.0.1:5432/epistia")
    .namespace("my-project")
    .build()
    .await?;
```

### 3. Wiring Providers Programmatically in Rust
```rust
let db = epistia::Epistia::builder()
    .sqlite("./app.db")
    .namespace("my-project")
    .embedder(epistia::embed::openai_compat(
        "https://openrouter.ai/api/v1",
        "qwen/qwen3-embedding-4b",
        1024,
        Some(std::env::var("OPENROUTER_API_KEY")?),
    ))
    .judge(epistia::judge::systemone(
        "https://openrouter.ai/api/alpha/decisions",
        "typesafe/jev-1.14",
        Some(std::env::var("OPENROUTER_API_KEY")?),
    ))
    .build()
    .await?;
```
