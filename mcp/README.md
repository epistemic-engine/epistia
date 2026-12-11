# `epistia-mcp` — Model Context Protocol (MCP) Server for Epistia

`epistia-mcp` exposes Epistia over MCP `stdio` **and Streamable HTTP (`--http`)** JSON-RPC 2.0 (`2025-03-26`) as an honest, multi-agent-safe operational memory, ingestion, and reasoning backend for AI coding harnesses (Claude Code, Claude Desktop, Cursor, Antigravity, Codex, and agent swarms).

Every tool includes standard **MCP Tool Annotations** (`readOnlyHint`, `destructiveHint`, `idempotentHint`) and accepts stateless per-call `db`, `namespace`, and `compact: true` (40–60% token savings) so parallel agents never race over global state. Long-running operations emit live MCP `notifications/progress` frames.

## Exposed Tools (13)

| Tool | Purpose |
|---|---|
| `epistia_briefing` | **0-LLM (<50 ms) session bootstrap:** auto-resolves project DB from `cwd`, returns relevant decisions/traps, open contradictions, deferred candidates, latest handoff & Undo status |
| `epistia_state` | Isolated Schema v9 `epistia::app` state (zero graph pollution): `save_handoff` / `get_handoff`, `put_doc` / `get_doc` / `list_docs` / `delete_doc`, `audit_log`, atomic `undo` / `redo`, `trash_list` / `trash_restore` |
| `epistia_ingest` | Direct file (`path`) or inline (`content`) ingest: Structure-First CSV/TSV/JSON/XML (0 LLM calls) + table-safe Markdown + optional 3-tier `triage_scope` & progress notifications |
| `epistia_workspace` | `status`, `switch` (with optional `create: true`), or `resolve` (map a repo `cwd` to its project DB) |
| `epistia_recall` | Fast hybrid search (`text`, `semantic`, `hybrid`, `ppr`) with `layers`, `as_of`, and `usage_weight` |
| `epistia_remember` | Dual-mode memory writer: **structured** (`nodes` + `edges` + `props`, 0 extra LLM calls, batched embeddings, semantic dedup, optional judge verification & conflict check) OR **free-text** (`text` + optional `reference_date`) |
| `epistia_check_claim` | Verify a single atomic positive claim against the graph (rejects negations/quantifiers) |
| `epistia_reason` | Single-winner / best-fit calibrated choice reasoning over retrieved subgraph |
| `epistia_ask` | Neuro-symbolic router across all 11 QueryPlans (`evidence_pack`, `list_matching`, `global_summary`, `cross_layer_contradictions`, `batch_atomic_claims`, `negated_claim`, `universal_check`, `symbolic_check` / `traverse` / `check_invariants`) — supports direct JSON `plan`, `include_source_spans`, `surface_unmaterialized`, and opt-in `auto_materialize` |
| `epistia_explain_uncertainty` | Explains *why* a decision, edge, or node is uncertain or conflicting (with optional LLM motivation) |
| `epistia_resolve` | `supersede` (auto-closes `valid_until`), `resolve_contradiction`, `update_node` (`props` merge/replace/clear) |
| `epistia_layers` | `list`, `upsert`, `delete`, `import`, `build_summaries`, `promote`, and `materialize` |
| `epistia_open_view` | Launches embedded Epistia Studio on localhost and returns `http://127.0.0.1:<port>/?ns=<ns>` |

## Built-In MCP Prompts (4) & Resources (5)

- **Prompts (`prompts/list` + `prompts/get`):** `briefing`, `record_adr`, `preflight_refactor`, `session_handoff`
- **Resources (`resources/list` + `resources/read`):** `epistia://guide`, `epistia://guide/ask-plans`, `epistia://guide/communities`, `epistia://guide/memory-workflow`, `epistia://workspace/current`

## Streamable HTTP & Lifecycle Hooks

```bash
# Shared multi-agent Streamable HTTP server (POST /mcp + SSE progress + GET /health)
epistia-mcp --db-dir ~/.epistia --http 127.0.0.1:8091

# Print ready-to-paste lifecycle hooks for Claude Code, Cursor, or Antigravity
epistia-mcp init-hooks --target claude --db-dir ~/.epistia
```

## Client Setup

### Claude Desktop / Cursor / Antigravity (`mcpServers`)

```json
{
  "mcpServers": {
    "epistia": {
      "command": "epistia-mcp",
      "args": ["--db-dir", "/path/to/your/epistia-dbs", "--namespace", "default"]
    }
  }
}
```

### Claude Code CLI

```bash
claude mcp add epistia -- epistia-mcp --db-dir ~/.epistia --namespace default
```

See [docs/mcp-setup.md](../docs/mcp-setup.md) for environment variables, sidecar configuration, and agent memory best practices.
