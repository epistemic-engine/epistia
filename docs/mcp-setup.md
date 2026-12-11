# MCP Setup Guide (`epistia-mcp`)

`epistia-mcp` turns Epistia into a persistent, verifiable long-term memory server for any **Model Context Protocol (MCP)** client — including Claude Code, Claude Desktop, Cursor, and Antigravity.

Instead of a flat text scratchpad that silently forgets or contradicts itself, your AI agent gets per-project knowledge graphs, semantic deduplication, contradiction warnings, time-travel queries, and a 1-click visual inspector (**Epistia Studio**).

---

## 1. Build the MCP Binary

```bash
cargo build --release -p epistia-mcp
# Optional: include PostgreSQL + pgvector support
cargo build --release -p epistia-mcp --features postgres
```

---

## 2. Connect to Your MCP Client

### Claude Code
```bash
claude mcp add epistia -- /path/to/epistia-mcp --db-dir ~/.epistia --default general
```

### Claude Desktop / Cursor / Antigravity
Add `epistia` to your MCP configuration file:

```json
{
  "mcpServers": {
    "epistia": {
      "command": "/path/to/epistia-mcp",
      "args": ["--db-dir", "/home/you/.epistia", "--default", "general"],
      "env": {
        "OPENROUTER_API_KEY": "sk-or-..."
      }
    }
  }
}
```

---

## 3. Configure Providers (`~/.epistia/default.yaml`)

Place a shared `default.yaml` inside `--db-dir` — or configure and test everything visually via `epistia-view --db-dir ~/.epistia --allow-debug` → **Settings**. Every new project database created inside `--db-dir` automatically inherits `default.yaml`, while per-project overrides live in `<project>.db.yaml`:

```yaml
# ~/.epistia/default.yaml
embedder:
  provider: ollama
  base_url: http://127.0.0.1:11434
  model: qwen3-embedding:4b
  dim: 1024

judge:
  provider: systemone       # calibrated decision model: local Kev on Ollama, or System One Jev via OpenRouter
  base_url: http://127.0.0.1:11434
  model: kev:9b-nvfp4
  default_margin: 0.20

llm:
  base_url: http://127.0.0.1:11434
  model: qwen3:8b
```

*(Running without an embedder or judge? Epistia still works completely offline with full-text search, graph traversal, and SQL queries.)*

---

## 4. Available MCP Tools, Prompts & Self-Documenting Guides

`epistia-mcp` exposes **13 annotated tools** (`readOnlyHint`, `destructiveHint`, `idempotentHint`, plus stateless per-call `db`, `namespace`, and `compact: true`), **4 MCP Prompts** (`briefing`, `record_adr`, `preflight_refactor`, `session_handoff`), live `notifications/progress`, and **5 built-in MCP Resources** (`epistia://guide`, `epistia://guide/ask-plans`, `epistia://guide/communities`, `epistia://guide/memory-workflow`, `epistia://workspace/current`):

| Tool | What It Does |
|---|---|
| `epistia_briefing` | **0-LLM (<50 ms) session bootstrap:** auto-resolves project DB from `cwd`, returning relevant decisions, traps, open contradictions, deferred sources, and latest handoff |
| `epistia_state` | Isolated `epistia::app` state (zero graph pollution): `save_handoff` / `get_handoff`, scratchpad `put_doc` / `get_doc` / `list_docs`, `audit_log`, atomic `undo` / `redo`, `trash_list` / `trash_restore` |
| `epistia_ingest` | Direct file (`path`) or inline (`content`) ingest for CSV/TSV/JSON/XML (0 LLM calls) and Markdown, with optional 3-tier `triage_scope` and progress notifications |
| `epistia_workspace` | List (`status`), switch/create (`switch`), or map a repo directory to its DB (`resolve`) |
| `epistia_recall` | Fast search (`hybrid`, `text`, `semantic`, or Personalized PageRank `ppr`) with `as_of` & `layers` filters |
| `epistia_remember` | Store structured `nodes`/`edges` (0 LLM calls, batched embeddings, semantic dedup, corroboration, conflict radar) **or** absorb a free-text `text` note |
| `epistia_check_claim` | Verify a single atomic positive claim against the graph and check for contradictions |
| `epistia_reason` | Answer a single-winner question with candidate probabilities, `p_none`, margin, and replayable `decision_id` |
| `epistia_ask` | Run any of the 11 neuro-symbolic query plans (`evidence_pack`, `list_matching`, `global_summary`, `cross_layer_contradictions`, `batch_atomic_claims`, `negated_claim`, `universal_check`, `counterexample_search`, `symbolic_check` / `traverse` / `check_invariants`, etc.) with optional `include_source_spans`, `surface_unmaterialized`, and opt-in `auto_materialize` |
| `epistia_explain_uncertainty` | Explain *why* a verdict, edge, or node is uncertain or conflicting |
| `epistia_resolve` | Curate facts safely: `update_node` (`props`/`merge_props`/`clear_props`), bi-temporal `supersede`, `resolve_contradiction`, `set_status` |
| `epistia_layers` | Manage overlay layers (`list`, `upsert`, `delete`, `import`), build/refresh `summaries` (`build_summaries`), or `promote` / `materialize` deferred nodes |
| `epistia_open_view` | Launch the embedded Epistia Studio web UI on `127.0.0.1` and return its clickable URL |

---

## 5. Shared Streamable HTTP Mode & Lifecycle Hooks

Run a single shared Streamable HTTP MCP server (`POST /mcp` with JSON & SSE progress streaming + `GET /health`) for multi-window IDEs, containers, or parallel agent swarms:

```bash
# Localhost (no token required)
epistia-mcp --db-dir ~/.epistia --http 127.0.0.1:8091

# Non-localhost bind (Bearer token is mandatory)
epistia-mcp --db-dir ~/.epistia --http 0.0.0.0:8091 --token "$EPISTIA_MCP_TOKEN"

# Generate ready-to-paste SessionStart / PreCompact hooks for Claude Code, Cursor, or Antigravity
epistia-mcp init-hooks --target claude --db-dir ~/.epistia
```
