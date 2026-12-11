# `epistia-view` — Epistia Studio Web UI & HTTP REST API

`epistia-view` is both a **standalone single-binary web UI** (Axum + embedded Svelte 5 / Cytoscape.js — no Node.js required at runtime) and an **embeddable Axum router** for Rust host applications.

![Epistia Studio — Explore Graph & Inspector](../docs/images/studio-explore.png)

## Try the Built-In Demo in 10 Seconds

```bash
epistia-view --demo
# Opens http://127.0.0.1:8090 with a pre-seeded multi-layer graph,
# isolated App State (documents, threads, Undo/Redo audit log, Trash),
# and --allow-debug enabled so you can click every feature live.
```

## Standalone Usage

```bash
# Single database (read-only by default)
epistia-view ./graph.db --bind 127.0.0.1 --port 8090

# Multi-DB directory with write/debug actions enabled
epistia-view --db-dir ~/.epistia --bind 127.0.0.1 --port 8090 --allow-debug

# Non-localhost bind (authentication token is mandatory)
epistia-view ./graph.db --bind 0.0.0.0 --port 8090 --token "$EPISTIA_VIEW_TOKEN" --allow-debug
```

## Studio Tabs

| Tab | Capabilities |
|---|---|
| **Explore** | Interactive Cytoscape graph canvas, hybrid/text/semantic search, bidirectional neighborhood focus, stackable **Layers** toggles, bi-temporal `as_of` time-travel, **Properties** drawer (`node.props`), vocabulary & stats |
| **✦ Ingest** | Upload PDF/DOCX/HTML/Markdown or structured **CSV/TSV/JSON/XML** (auto-routed to lossless `ingest_structured`), fetch URLs, or paste Markdown directly into any namespace & overlay layer with incremental `--update` support |
| **✦ Ask** | Interactive neuro-symbolic query panel (auto, `choice_question`, `list_matching`, `global_summary`, negations/quantifiers) with graph highlighting |
| **Uncertain** | Curate tentative, low-confidence, and unjudged edges (confirm, reject, re-verify, "Why this score?" explanation) |
| **Maintain** | Health dashboard, contradiction resolution, variant linking, relation clustering & tag induction, batch edge verification, 1-click community summaries refresh |
| **App State** | Inspect isolated app state without polluting the graph: **Documents**, **Threads & Messages**, **Audit & Undo/Redo** (with Markdown export & `--allow-debug` Undo/Redo), and **Trash** (soft-deleted nodes with `--allow-debug` Restore & slug-conflict notices) |
| **Decisions** | Archived decision log with exact state snapshots and non-mutating **Replay** diffs |
| **Tags** | Canonical relation tag browser (definitions, directionality, thresholds) |
| **Settings** | Configure Embedder, Judge (calibrated decision model: Google `gemini-decision-1`, System One Jev, or open Kev on Ollama), LLM, PostgreSQL + `pgvector` DSN, and profiles right in the browser, run live **Test Connection & Model Discovery**, and hot-reload without restarting |

## Embedding in a Host Axum App

```rust
let epistia = std::sync::Arc::new(epistia::Epistia::configured().await?);
let studio = epistia_view::router(epistia, epistia_view::Options::read_only());
// app = app.nest("/graph", studio);
```

## Rebuilding the Frontend (Contributors)

```bash
npm --prefix view/frontend ci
npm --prefix view/frontend run build
cargo test -p epistia-view
```

See [docs/studio-api.md](../docs/studio-api.md) for the complete HTTP REST API reference.
