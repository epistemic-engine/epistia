# Getting Started with Epistia

This guide takes you from zero to a working Epistia knowledge graph in four progressive steps — starting completely offline, then adding local or cloud AI providers, and optionally scaling to PostgreSQL.

---

## Step 1 — Explore Epistia Studio in 10 Seconds (Zero Setup)

No Ollama, no API keys, no database server required:

```bash
cargo build --release -p epistia-view
./target/release/epistia-view --demo
```

Open **`http://127.0.0.1:8090`** in your browser. The `--demo` flag creates a temporary in-memory graph pre-populated with:
- Multi-layer nodes and cross-layer edges (`base`, `analysis`, `summaries`)
- Bi-temporal edges so you can slide the **`as_of`** date picker backward and forward in time
- Contradictions and uncertain edges you can inspect and explain
- Isolated **App State** (Documents, Chat Threads, Audit Log with live Undo/Redo, and Trash with Restore)
- The **Settings** tab for configuring and testing live servers

---

## Step 2 — Connect Local Ollama or a Cloud Provider

Epistia works offline as a full-text + graph + SQL engine. To unlock **semantic vector search**, **document extraction**, and **epistemic verification**, connect an embedder, judge, and/or LLM.

### Option A: Visual Configuration in Epistia Studio (Recommended)
```bash
./target/release/epistia-view ./my-knowledge.db --allow-debug
```
Open **`http://127.0.0.1:8090` → Settings**:
1. Pick a quick preset (**Local Ollama + Kev**, **Google Gemini (AI Studio) + Kev**, **OpenRouter All-in-One**, or **Anthropic + Voyage AI + Jev**).
2. Click **Test & Discover Models** on each server card to verify connectivity and auto-detect embedding dimensions.
3. Click **Save & Hot-Reload** — Epistia writes `./my-knowledge.db.yaml` atomically and activates your providers immediately without restarting.

> Looking for copy-paste YAML setups for **Google Gemini**, **Anthropic Claude**, **OpenAI**, **OpenRouter**, **Voyage AI**, or the complete field-by-field YAML schema? See **[Supported Providers](./providers.md)** and **[YAML Configuration Reference](./configuration.md)**.

### Option B: Sidecar YAML File (`my-knowledge.db.yaml`)
Every SQLite database automatically discovers a sibling `<name>.db.yaml` file (and `<dir>/default.yaml` when managing multiple databases):

```yaml
# my-knowledge.db.yaml — 100% local Ollama + open-weights Kev decision model
store:
  namespace: default

embedder:
  provider: ollama                      # or "openai"
  base_url: http://127.0.0.1:11434
  model: qwen3-embedding:4b
  dim: 1024

judge:
  provider: systemone                   # calibrated decision model (0 output tokens)
  base_url: http://127.0.0.1:11434      # or https://openrouter.ai/api/alpha/decisions for System One Jev
  model: kev:9b-nvfp4                   # or typesafe/jev-1.14 with api_key: ${OPENROUTER_API_KEY}
  default_margin: 0.20

llm:                                    # optional generative LLM (only for extraction, routing, narration)
  base_url: http://127.0.0.1:11434
  model: qwen3:8b
```

> **Tip for cloud API keys:** Always reference environment variables like `api_key: ${OPENROUTER_API_KEY}` rather than pasting literal secrets into YAML files.

---

## Step 3 — Ingest Documents, Track Changes & Ask Questions

Build the CLI tools once:

```bash
cargo build --release --workspace
```

### Ingest a Markdown folder (or convert PDFs/DOCX first)
```bash
# Optional: convert PDF/DOCX/HTML to clean Markdown
./target/release/epistia-convert ./spec-v1.pdf -o ./docs/spec.md

# Extract entities & relations, verify against source spans, and check for conflicts
./target/release/epistia-ingest my-knowledge.db ./docs/ \
  --entail --check-contradictions
```

### Update a document later without re-reading unchanged sections
```bash
# Unchanged headings cost 0 LLM calls; outdated facts close with valid_until instead of disappearing
./target/release/epistia-ingest my-knowledge.db ./docs/spec-v2.md \
  --update --reference-date 2026-01-01 --entail
```

### Build verified corpus-wide summaries
```bash
./target/release/epistia-ingest my-knowledge.db --build-summaries
```

### Ask questions with honest epistemic verdicts
```bash
# Ask a natural-language question with optional narration
./target/release/epistia-ask my-knowledge.db --narrate \
  "Which services depend on PostgreSQL?"

# Time-travel: ask what was true on an earlier date
./target/release/epistia-ask my-knowledge.db --as-of 2025-06-01 --narrate \
  "What was the billing rate in mid-2025?"

# Open visually in Epistia Studio
./target/release/epistia-view my-knowledge.db --allow-debug
```

---

## Step 4 — Embed in Rust or Scale to PostgreSQL 17 + `pgvector`

### Embedded Rust (~10 lines, zero external daemon)
See [examples/quickstart](../examples/quickstart/src/main.rs) or run it directly:

```bash
cargo run --manifest-path examples/quickstart/Cargo.toml
```

Want to see layers, bi-temporal `as_of`, `epistia::app` Undo/Redo, 0-LLM CSV/JSON/XML ingest, neuro-symbolic `epistia-ask`, lazy materialization, and embedding Epistia Studio in Axum? Check out the 6 runnable Rust examples in **[examples/README.md](../examples/README.md)**.

### Multi-User PostgreSQL 17 + `pgvector`
Need concurrent server access across services? Compile with `--features postgres` and point Epistia at PostgreSQL 17 with the `pgvector` extension:

```bash
# Spin up a local PostgreSQL 17 + pgvector container
podman run --rm -d --name epistia-pg17 \
  -e POSTGRES_USER=epistia -e POSTGRES_PASSWORD=epistia -e POSTGRES_DB=epistia \
  -p 5432:5432 docker.io/pgvector/pgvector:pg17

# Build with PostgreSQL support enabled
cargo build --release --workspace \
  --features epistia/postgres,epistia-view/postgres,epistia-mcp/postgres
```

In Rust:
```rust
let db = epistia::Epistia::builder()
    .postgres("postgres://epistia:epistia@127.0.0.1:5432/epistia")
    .namespace("my-project")
    .build()
    .await?;
```

Or declaratively via `EPISTIA_POSTGRES=postgres://...` / `store.postgres` in `epistia.yaml`. All tables, indexes, and `CREATE EXTENSION IF NOT EXISTS vector` are created automatically on first connect.

---

## Next Steps

- Learn how the graph, layers, time-travel, and App State fit together: **[Core Knowledge Graph](./knowledge-graph.md)**
- Connect Epistia as persistent memory for Claude / Cursor / Antigravity: **[MCP Setup Guide](./mcp-setup.md)**
- Understand confidence margins, corroboration, and Open-World answers: **[Epistemic Reasoning & Judges](./epistemics.md)**
