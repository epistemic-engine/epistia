//! Self-documenting MCP Server Instructions and Resources (`epistia://guide/*` + live
//! `epistia://workspace/current`) so any AI model connecting to `epistia-mcp` understands
//! what Epistia is, how its epistemic guarantees work, and how to leverage `epistia_ask`,
//! community summaries (`summaries` overlay layer), bi-temporal queries, and memory modes.

use serde_json::{json, Value};

use crate::state::McpState;

/// Concise, high-signal system instructions returned during MCP `initialize`.
pub const SERVER_INSTRUCTIONS: &str = "\
Epistia is a single-file neuro-symbolic knowledge graph (Schema v10: SQLite + multilingual FTS5 `unicode61` + sqlite-vec, or PostgreSQL 17 + pgvector) with \
stackable overlay layers (`base`, `summaries`, custom layers), full bi-temporality on nodes & edges (`valid_from`/`valid_until` via `as_of`, plus append-only `node_version`/`edge_history` via `known_at`), \
explicit `tentative` edge status, multi-source corroboration, reversible `node_alias`, structured `node.props` & `edge.props` (outside FTS5/embeddings), and a calibrated decision-model judge.

## Epistemic Honesty (Non-Negotiable)
- All epistemic tools report real probability, margin, and contradictions honestly — never fabricate certainty \
when evidence is split (e.g. 50/50), below_margin, `uncertain`, `conflicting`, `open_world_unproven`, or `none_relevant`.
- Always call `epistia_explain_uncertainty` on a `decision_id`, `edge_id`, or `node_id` whenever a user asks why uncertainty exists.

## Tool-Selection Playbook
1. **Session bootstrap (`epistia_briefing`)**: Start non-trivial sessions with ONE 0-LLM (<50 ms) call `epistia_briefing(task=..., cwd=..., compact=true)` to auto-match the project DB and pull relevant decisions, traps, open contradictions, deferred candidates, and the latest handoff.
2. **Stateless multi-agent routing**: Every tool accepts optional per-call `db`, `namespace`, and `compact: true` (strips null/empty fields & telemetry to save 40–60% tokens) — prefer per-call `db`/`namespace` over mutating global workspace state when running parallel agents. Use `epistia_workspace(action='status'|'switch'|'resolve')` when needed.
3. **Fast retrieval (`epistia_recall`)**: Use `mode='hybrid'` (default) for semantic+lexical lookup, `mode='ppr'` for multi-hop bridging entities across disconnected phrasing, and optional `as_of` (valid time), `known_at` (transaction/system time), and `layers`.
4. **Storing memory & ingesting files (`epistia_remember` / `epistia_ingest`)**:
   - **Structured mode (`epistia_remember(nodes, edges)`)**: 0 extra LLM calls; semantic entity dedup (using reversible `node_alias` across distinct sources), qualified `edge.props`, multi-source relation synonym corroboration, extended contradiction checks (`same_pair` AND `same_src_rel`), and honest `related_existing_nodes`.
   - **Free-text note mode (`epistia_remember(text=...)`)**: Pulls existing graph context + `reference_date`, extracts grounded entities & relations via LLM, deduplicates, corroborates, and verifies.
   - **Direct file/structured ingest (`epistia_ingest`)**: Ingest `.csv`/`.tsv`/`.json`/`.xml` (0 LLM calls via `ingest_structured`) or `.md`/`.txt` incrementally with optional 3-tier lazy triage (`triage_scope`) and MCP progress notifications.
5. **Isolated session handoffs, scratchpads, Undo & History (`epistia_state`)**: Save/read session handoffs (`save_handoff`/`get_handoff`), store plans/docs in `app_documents`, inspect `audit_log`, run atomic `undo`/`redo`, inspect/restore soft-deleted nodes (`trash_list`/`trash_restore`), or inspect append-only bi-temporal revisions (`node_history`/`edge_history`) without polluting graph search.
6. **Verification & Reasoning — pick the right tool**:
   - One atomic positive claim (no negations or quantifiers) -> `epistia_check_claim`.
   - Singular / single-winner choice question -> `epistia_reason` (reports `top_answers` + `p_none`).
   - **Evidence packs, plural lists, corpus-wide themes (`global_summary`), negations, universal/counterexample checks, traversal, `query_nodes`/`query_edges`, invariants, or cross-layer conflicts** -> `epistia_ask` with a **direct structured `plan` JSON** (0 extra router-LLM hop!). Pass `surface_unmaterialized: true` (or opt-in `auto_materialize: true`) when using lazy materialization.
7. **Global Sensemaking & Overlay Layers (`epistia_layers`)**: Manage overlay layers (`list`/`upsert`/`delete`/`import`), build/refresh 2-level Louvain community summaries (`build_summaries`), or promote/materialize deferred base nodes (`promote`/`materialize`).
8. **Lifecycle curation (`epistia_resolve`)**: Never delete history — use `supersede`, `resolve_contradiction`, `confirm_edge`/`reject_edge`, `update_node` (`props`/`merge_props` = 0 embedder calls), `update_edge` (RFC 7396 `edge.props` merge), or `alias_node`/`unalias_node` (reversible entity aliasing).
9. **Visual inspector (`epistia_open_view`)**: Open Epistia Studio on localhost when the user wants to inspect the graph visually.

## Detailed Recipes (MCP Resources & Prompts)
Read these resources via `resources/read` whenever you need exact JSON schemas or live workspace status:
- `epistia://guide` — Full architecture & tool decision matrix
- `epistia://guide/ask-plans` — Copy-paste JSON cookbook for all 11 `epistia_ask` QueryPlans & AskStatus semantics
- `epistia://guide/communities` — How to build, refresh, and query the 2-level Louvain `summaries` overlay layer
- `epistia://guide/memory-workflow` — Structured vs free-text `epistia_remember`, dedup, `props`, `node_alias`, and conflict resolution
- `epistia://workspace/current` — Live active DB, namespace, providers, layers, and whether `summaries` is ready
Reusable MCP Prompts (`prompts/list`): `briefing`, `record_adr`, `preflight_refactor`, `session_handoff`.";

const GUIDE_OVERVIEW: &str = r#"# Epistia Operational Guide

## What Epistia Is
Epistia is a domain-agnostic, persistent **neuro-symbolic knowledge graph** stored in a single SQLite file (Schema v10: multilingual FTS5 `unicode61 remove_diacritics 2` + `sqlite-vec` + JSON1, or PostgreSQL 17 + `pgvector`). Unlike a plain RAG vector store, Epistia separates:
1. **Verified Graph Structure (`node` + `edge` + `node_alias`)**: Named entities/topics (`topic`), standalone findings (`claim`), sources (`document`), structured metadata (`node.props` & qualified `edge.props`, strictly outside FTS5 and embeddings so metadata never pollutes semantic recall), explicit edge lifecycle (`proposed` unjudged, `tentative` judged inside the uncertainty band, `confirmed`, `rejected`, `superseded`), and non-destructive reversible entity aliasing (`node_alias`).
2. **Evidence & Provenance (`source`, `mention`, `edge_evidence`)**: Every edge can accumulate independent corroborating sources whose probabilities combine via positive-only damped log-odds (`source_count`, `judge_p`).
3. **Full Bi-Temporality on Nodes & Edges (`as_of` × `known_at`)**: Both nodes and edges track real-world validity windows `[valid_from, valid_until)` (`as_of: "YYYY-MM-DD"`) AND append-only transaction/system history (`node_version`, `edge_history`, `edge.judged_at`, `edge.superseded_at`, alias `created_at`) so `known_at: "YYYY-MM-DDTHH:MM:SSZ"` reconstructs exactly what the system knew at that moment.
4. **Stackable Overlay Layers (`layer`, `layer_meta`)**: Every node and edge belongs to an overlay layer (default `"base"`). Derived layers like `"summaries"` or custom domain layers can link directly into `"base"` nodes via cross-layer edges without mutating `"base"`.
5. **Calibrated Judgement (Google `gemini-decision-1` / System One Jev / Open Kev on Ollama)**: Epistemic verification (`noul`, `choice` with explicit `none`, `score`) is performed by a calibrated single-forward-pass decision model (`0` output tokens — Google's `gemini-decision-1`, System One's Jev, or open-weights Kev running on Ollama) with auditable decision logs (`decision_id`) and explicit margins — completely separated from generative narration.

## Tool Decision Matrix

| Goal | Best Tool | Key Arguments |
|---|---|---|
| Check active DB, namespaces, layers | `epistia_workspace` / `epistia://workspace/current` | `action: "status"` or `"switch"` |
| Fast recall of known facts/entities | `epistia_recall` | `mode: "hybrid"` (or `"ppr"` for multi-hop bridges), `hops: 1..2`, optional `as_of`, `known_at`, `layers` |
| Save structured knowledge (0 extra LLM) | `epistia_remember` | `nodes: [...]`, `edges: [...]` (supports `edge.props`), `source_uri`, `source_text`, `verify: true` |
| Save a free-text note/decision automatically | `epistia_remember` | `text: "..."`, `source_uri`, optional `reference_date` |
| Verify ONE atomic positive claim | `epistia_check_claim` | `claim: "..."` (positive atomic claim, no negations/quantifiers), optional `as_of`, `known_at` |
| Pick ONE best answer | `epistia_reason` | `query: "..."`, optional `kind: "topic"`, `as_of`, `known_at`, `layers` |
| Find ALL matching items (plural!) | `epistia_ask` | `plan: {"kind":"list_matching", ...}` |
| Corpus-wide themes / high-level overview | `epistia_ask` | `plan: {"kind":"global_summary", ...}` (uses `summaries` layer) |
| Verify negation / "all X" / "no X" / SQL stats | `epistia_ask` | `plan: {"kind":"negated_claim"|"universal_check"|"counterexample_search"|"symbolic_check", ...}` (incl. `query_nodes`, `query_edges`) |
| Build or refresh community summaries | `epistia_layers` | `action: "build_summaries"` (incremental via SHA-256) |
| Replace outdated fact / update props / alias | `epistia_resolve` | `action: "supersede"|"resolve_contradiction"|"update_node"|"update_edge"|"alias_node"|"unalias_node"` |
| Inspect bi-temporal revision history / Undo | `epistia_state` | `action: "node_history"|"edge_history"|"undo"|"redo"|"audit_log"` |
| Explain WHY a result is uncertain/conflicting | `epistia_explain_uncertainty` | `decision_id` \| `edge_id` \| `node_id`, optional `motivate: true` |
| Visually inspect graph | `epistia_open_view` | `action: "open"` -> returns localhost Epistia Studio URL |
"#;

const GUIDE_ASK_PLANS: &str = r#"# `epistia_ask` Direct QueryPlan Cookbook

**Best practice for AI models:** Pass a structured `plan` JSON directly to `epistia_ask` instead of free-text `question`. This executes deterministically on Epistia + Judge with **ZERO extra router-LLM hop**, lower latency, and predictable schema. Every plan also accepts top-level `as_of: "YYYY-MM-DD"` (valid time), `known_at: "YYYY-MM-DDTHH:MM:SSZ"` (transaction/system time), `layers: ["base", ...]`, and `margin`.

## 1. `list_matching` — Plural / Multi-Answer Queries
Use whenever a question can have **multiple valid answers** ("which systems use X?", "list all services on Mimir", "which benchmarks test Y?"). Do NOT use `epistia_reason` (which picks only 1 winner).
```json
{
  "plan": {
    "kind": "list_matching",
    "search_query": "LOCOMO benchmark",
    "predicate_template": "{subject} was evaluated on the LOCOMO benchmark",
    "node_kind": "topic",
    "max_candidates": 25,
    "max_hops": 2
  }
}
```
- `predicate_template` MUST contain `{subject}` and be an **atomic positive** statement (no `not`/`never`/`all`).
- `max_hops: 2` enables judge-guided multi-hop beam expansion so indirect neighbors are found too.

## 2. `global_summary` — Corpus-Wide Themes & High-Level Sensemaking
Use for broad questions across the whole graph ("what are the main themes?", "summarize trade-offs across the corpus"). Runs top-down Level-1 macro themes -> Level-0 sub-communities with a Kev query-time relevance & abstention gate.
```json
{
  "plan": {
    "kind": "global_summary",
    "query": "What are the main architectural themes and trade-offs?",
    "summary_layer": "summaries",
    "limit": 12
  }
}
```
- If `summaries` is empty, first run `epistia_layers(action="build_summaries")`.
- Off-topic queries honestly return `status: "none_relevant"` (0 hallucination).

## 3. `choice_question` — Singular / Best-Fit Lookup
```json
{
  "plan": {
    "kind": "choice_question",
    "query": "Which server runs PostgreSQL?",
    "node_kind": "topic",
    "funnel": 25,
    "hops": 1
  }
}
```

## 4. `atomic_claim` — Single Atomic Positive Claim
```json
{
  "plan": {
    "kind": "atomic_claim",
    "claim": "HippoRAG uses Personalized PageRank"
  }
}
```

## 5. `negated_claim` — "X does not Y" (Honest Open-World Semantics)
Never send a negated string to `epistia_check_claim`. Pass the **positive** core statement here:
```json
{
  "plan": {
    "kind": "negated_claim",
    "positive_claim": "ServerA runs PostgreSQL"
  }
}
```
- If the graph has no evidence for the positive claim, Epistia returns **`open_world_unproven`** (absence of evidence != proof of absence).

## 6. `universal_check` — "All / Every X satisfy P(X)"
```json
{
  "plan": {
    "kind": "universal_check",
    "node_kind": "topic",
    "subject_query": "server",
    "predicate_template": "{subject} uses TLS"
  }
}
```
- Returns `supported_within_known_graph` (with open-world caveat), `counterexample_found`, or `uncertain`.

## 7. `counterexample_search` — "Nothing / No X satisfies P(X)"
```json
{
  "plan": {
    "kind": "counterexample_search",
    "search_query": "port 8080",
    "predicate_template": "{subject} listens on port 8080"
  }
}
```

## 8. `symbolic_check` — Exact Full-Graph Deterministic SQL & Traversal (0 LLM)
Supports `shared_targets`, `relation_counts`, `missing_relation`, `query_nodes`, `query_edges`, `traverse`, and `check_invariants`:
```json
{
  "plan": {
    "kind": "symbolic_check",
    "check": {
      "op": "traverse",
      "mode": "reachable",
      "start_slugs": ["article-1"],
      "direction": "out",
      "max_hops": 4,
      "stop_layers": ["tests"]
    }
  }
}
```
```json
{
  "plan": {
    "kind": "symbolic_check",
    "check": {
      "op": "check_invariants",
      "rules": [
        {
          "id": "every_rule_links_to_base",
          "kinds": ["rule"],
          "layers": ["rules"],
          "require_relation": { "direction": "out", "target_layers": ["base"], "min_count": 1 }
        }
      ]
    }
  }
}
```
```json
{
  "plan": {
    "kind": "symbolic_check",
    "check": {
      "op": "query_nodes",
      "kinds": ["article"],
      "layers": ["base"],
      "props": [{ "path": "archived", "op": "missing_or_eq", "value": false }],
      "order_by": "label_asc",
      "limit": 50
    }
  }
}
```

## 9. `evidence_pack` — Zero-Router Evidence Subgraph + Verbatim Source Spans
Use `mode: "fast"` (0 LLM, 0 Judge) for low-latency retrieval or `mode: "verified"` for calibrated Judge relevance filtering with honest `none_relevant` abstention. Any seed linked via `part_of` or `contains` automatically includes `parent_context` (parent document/dataset, sibling count/position, sample sibling labels). Pass optional `surface_unmaterialized: true` (default `false`) to report recalled `deferred`/`pending` base-layer hits in `data.unmaterialized_candidates`, pass `auto_materialize: true` (with `max_auto_materialize`, default `3`) to deepen & re-run in one call, pass `synthesize_answer: true` (with optional `allow_tentative_synthesis: true`) for decision-gated grounded answer synthesis (0 generator-LLM calls whenever Epistia abstains), or call `epistia_layers(action="promote" | "materialize", ...)` explicitly:
```json
{
  "plan": {
    "kind": "evidence_pack",
    "query": "PostgreSQL replication",
    "mode": "fast",
    "hops": 1,
    "include_source_spans": true
  }
}
```

## 10. `cross_layer_contradictions` — Layer-vs-Layer Conflict Audit
```json
{
  "plan": {
    "kind": "cross_layer_contradictions",
    "source_layers": ["policy"],
    "reference_layers": ["base"],
    "record": false
  }
}
```

## 11. `batch_atomic_claims` — Bounded-Parallel Claim Batch Verification
```json
{
  "plan": {
    "kind": "batch_atomic_claims",
    "claims": [
      { "id": "c1", "claim": "Service A uses PostgreSQL 17" },
      { "id": "c2", "claim": "Service B requires TLS" }
    ],
    "concurrency": 4
  },
  "include_source_spans": true
}
```

## Interpreting `AskStatus` Honestly
- `confident` / `supported` / `refuted`: passed Kev's margin gate cleanly.
- `open_world_unproven`: no contradicting/supporting evidence in the graph — report as unproven, NOT proven false.
- `supported_within_known_graph`: all known matching nodes satisfy the predicate (subject to Open-World assumption).
- `counterexample_found`: at least one verified node violates the universal/negative claim.
- `none_relevant`: Kev judged that none of the candidates/communities answer the question.
- `uncertain` / `conflicting` / `no_evidence`: report plainly and offer `epistia_explain_uncertainty`.
"#;

const GUIDE_COMMUNITIES: &str = r#"# Global Sensemaking & Community Summaries (`summaries` Overlay Layer)

## Why Community Summaries Exist
Local graph retrieval (`epistia_recall`, `expand`, `ppr`) excels at finding specific entities and multi-hop paths, but cannot answer corpus-wide questions like *"What are the main themes?"* or *"How do all these papers/decisions fit together?"*.

Epistia solves this cleanly with **Verified Hierarchical Global Sensemaking** on a dedicated, read-only **`summaries`** overlay layer:
1. **Pure-Rust 2-Level Louvain Clustering (0 LLM):**
   - Weights active content edges by confidence (`judge_p`/status) x multi-source corroboration (`1 + log2(source_count)`).
   - Recursively subdivides oversized communities (`> max_community_size`, default `35`) into crisp **Level-0 micro-communities**.
   - Clusters Level-0 communities into **Level-1 macro themes** (`Level 1 --[summarizes]--> Level 0 --[summarizes]--> base`).
2. **SHA-256 Fingerprint Incremental Refresh:**
   - Every community carries a deterministic content fingerprint (`slug = sum-l{level}-{fp}`).
   - Re-running `build_summaries` skips unchanged communities in milliseconds (**0 LLM calls, 0 Kev calls**) and only regenerates changed or new clusters.
3. **Judge Build-Time Faithfulness Gate:**
   - Every generated summary sentence is verified by Kev against the community's verified triples.
   - Unsupported sentences (`< 0.50`) are automatically pruned; `node.confidence` stores the calibrated weak-link faithfulness score.
4. **Isolation from Entity Recall:**
   - Summary nodes have `kind = 'summary'` and live on the `summaries` overlay layer, so they never pollute regular entity search or deduplication.

## Step-by-Step Workflow from MCP

### Step 1: Check whether `summaries` exists and is fresh
Read `epistia://workspace/current` or call `epistia_layers(action="list")` and look for the `summaries` layer node count.

### Step 2: Build or incrementally refresh `summaries`
```json
{
  "tool": "epistia_layers",
  "arguments": {
    "action": "build_summaries",
    "source_layers": ["base"],
    "full_rebuild": false,
    "verify_faithfulness": true
  }
}
```
- Tip: when `use_llm` is omitted, Epistia automatically checks whether `<db>.yaml` `llm:` or `EPISTIA_LLM_*` is configured and otherwise builds fast deterministic extractive Louvain summaries (pass `"use_llm": false` to force extractive mode explicitly).
- Pass `"full_rebuild": true` only if you want to wipe and regenerate every summary from scratch (e.g. after changing `max_community_size`).

### Step 3: Query globally with `epistia_ask`
```json
{
  "tool": "epistia_ask",
  "arguments": {
    "plan": {
      "kind": "global_summary",
      "query": "What are the core architectural themes and recurring trade-offs?",
      "summary_layer": "summaries",
      "limit": 12
    }
  }
}
```
- `global_summary` scores Level-1 macro themes first, drills down into relevant Level-0 sub-communities, filters off-topic clusters via Kev, and returns `decision_ids` so you can explain any score with `epistia_explain_uncertainty`.
"#;

const GUIDE_MEMORY_WORKFLOW: &str = r#"# Effective Operational Memory & Lifecycle Guide

## Choosing the Right `epistia_remember` Mode

### Mode 1: Structured (`nodes` + `edges`) — Fast, 0 extra LLM calls
Best when you (the calling agent) already know the exact entities, relations, and structured `props`:
```json
{
  "source_uri": "mcp://session/2026-12-06/inference-host",
  "source_text": "Kev decision judge was migrated to Inference-02 (192.0.2.38) on 2026-12-06.",
  "nodes": [
    {"kind": "topic", "label": "Inference-02", "body": "Dedicated inference server at 192.0.2.38", "props": {"ip": "192.0.2.38", "role": "inference"}}
  ],
  "edges": [
    {"src": "Kev", "rel_label": "runs_on", "rel_body": "Service is hosted on server", "note": "Migrated from Inference-01", "valid_from": "2026-12-06", "dst": "Inference-02"}
  ],
  "verify": true
}
```
What happens automatically under the hood:
1. **Two-stage semantic entity dedup** (`semantic_dedup: true` by default): exact match -> deterministic semantic tiers (with version/variant/acronym guards) -> batched Kev borderline entity verification (`0.78..0.88` when `verify: true`).
2. **Multi-source relation synonym corroboration**: repeated facts from independent sources strengthen `judge_p` and `source_count` instead of creating duplicate edges.
3. **Extended contradiction radar (`same_pair` + `same_src_rel`)**: detects BOTH direct conflicts on `(src, dst)` AND replacement conflicts like `Kev --[runs_on]--> MacMini` vs `Kev --[runs_on]--> LlamaBox`! Conflicts are recorded honestly in `contradictions` and **never silently overwritten**.
4. **Honest `related_existing_nodes`**: newly created nodes report their top nearby existing nodes (`cosine >= 0.72`) so you can spot missed links — Epistia never invents speculative `related_to` cosine edges.

### Mode 2: Free-Text Note (`text`) — Automatic Graph Extraction
Best when you have a raw decision, meeting note, or update in natural language and want Epistia to weave it into the existing graph automatically:
```json
{
  "text": "Starting today, Kev runs on LlamaBox (.38) instead of MacMini (.29) to free RAM for local embeddings.",
  "source_uri": "mcp://session/2026-12-06/move-kev",
  "reference_date": "2026-12-06",
  "verify": true
}
```
- Pulls 3-track existing graph context (known labels, known relation labels/tags, 1-hop confirmed edges) BEFORE extracting, anchors relative dates via `reference_date`, deduplicates, corroborates, runs edge entailment + extended contradiction checks, and optionally links `variant_of`/`alias_of` nodes.

## Structured Metadata (`node.props` & `edge.props`), Reversible `node_alias`, & Zero-Reembed Updates
- Keep `node.body` 100% clean human prose (used by FTS5 & embeddings).
- Put structured status flags, dates, IDs, or tables in `node.props` and edge qualifiers (dataset, metric, condition, scope) in `edge.props` (JSON objects `{...}` — strictly outside FTS5 & embeddings).
- Update metadata without triggering re-embedding via `epistia_resolve`:
  ```json
  {
    "action": "update_node",
    "node_label": "LlamaBox",
    "merge_props": {"status": "active", "old_key": null}
  }
  ```
- Update edge qualifiers via `epistia_resolve(action="update_edge", edge_id=..., merge_props={...})`.
- Cross-document entity dedup uses reversible `node_alias` links (preserving each source's own mentions and edges); manage manually via `epistia_resolve(action="alias_node"|"unalias_node", ...)`.

## Resolving Updates & Contradictions Cleanly
- When a user explicitly replaces an older fact: call `epistia_resolve(action="supersede", old_edge_id=..., new_edge_id=..., reason=...)` (or pass inline `replacement` with `valid_from`) — preserves full bi-temporal `as_of` & `known_at` history!
- When an **unexpected** contradiction appears in `contradictions`: report it to the user first, then call `epistia_resolve(action="resolve_contradiction", contradiction_id=..., winner_edge_id=...)` once confirmed.
- Inspect full append-only revision history anytime via `epistia_state(action="node_history"|"edge_history", ...)`.
"#;

/// Static + dynamic MCP resource descriptors returned by `resources/list`.
pub fn resource_definitions() -> Value {
    json!([
        {
            "uri": "epistia://guide",
            "name": "Epistia Operational Guide",
            "description": "What Epistia is, how its neuro-symbolic graph/layers/Kev judge work, and a complete tool-selection decision matrix.",
            "mimeType": "text/markdown"
        },
        {
            "uri": "epistia://guide/ask-plans",
            "name": "epistia_ask Direct QueryPlan Cookbook",
            "description": "Copy-paste JSON examples for all 8 epistia_ask QueryPlans (list_matching, global_summary, choice_question, negations, quantifiers, symbolic SQL) and AskStatus semantics.",
            "mimeType": "text/markdown"
        },
        {
            "uri": "epistia://guide/communities",
            "name": "Global Sensemaking & Community Summaries Guide",
            "description": "How the 2-level Louvain + Kev-verified `summaries` overlay layer works, how to build/refresh it via epistia_layers(action='build_summaries'), and how to query it via global_summary.",
            "mimeType": "text/markdown"
        },
        {
            "uri": "epistia://guide/memory-workflow",
            "name": "Effective Memory & Lifecycle Guide",
            "description": "Structured vs free-text epistia_remember, semantic dedup, same_src_rel contradiction detection, node.props zero-reembed updates, and bi-temporal supersede workflows.",
            "mimeType": "text/markdown"
        },
        {
            "uri": "epistia://workspace/current",
            "name": "Active Epistia Workspace Status",
            "description": "Live JSON snapshot of the active database, namespace, configured providers, overlay layers (including whether `summaries` is built), and open contradictions.",
            "mimeType": "application/json"
        }
    ])
}

/// Resolve a `resources/read` URI into an MCP `contents` array.
pub async fn read_resource(state: &McpState, uri: &str) -> Result<Value, String> {
    match uri {
        "epistia://guide" => Ok(json!([{
            "uri": uri,
            "mimeType": "text/markdown",
            "text": GUIDE_OVERVIEW,
        }])),
        "epistia://guide/ask-plans" => Ok(json!([{
            "uri": uri,
            "mimeType": "text/markdown",
            "text": GUIDE_ASK_PLANS,
        }])),
        "epistia://guide/communities" => Ok(json!([{
            "uri": uri,
            "mimeType": "text/markdown",
            "text": GUIDE_COMMUNITIES,
        }])),
        "epistia://guide/memory-workflow" => Ok(json!([{
            "uri": uri,
            "mimeType": "text/markdown",
            "text": GUIDE_MEMORY_WORKFLOW,
        }])),
        "epistia://workspace/current" => {
            let ws = state.status().await;
            let c = state.active_epistia().await;
            let ns = c.namespace();
            let layers = c.list_layers().await.unwrap_or_default();
            let open_contradictions = c
                .store()
                .open_contradictions(ns)
                .await
                .map(|v| v.len())
                .unwrap_or(0);
            let summary_nodes = layers
                .iter()
                .find(|l| l.name == epistia_ingest::DEFAULT_SUMMARIES_LAYER)
                .map(|l| l.node_count)
                .unwrap_or(0);
            let payload = json!({
                "workspace": ws,
                "active_namespace": ns,
                "layers": layers,
                "open_contradictions": open_contradictions,
                "summaries_layer_ready": summary_nodes > 0,
                "summaries_node_count": summary_nodes,
                "hint": if summary_nodes > 0 {
                    "Community summaries are ready: use epistia_ask(plan={\"kind\":\"global_summary\",\"query\":\"...\"}) for corpus-wide questions."
                } else {
                    "No community summaries built yet: call epistia_layers(action=\"build_summaries\") before using epistia_ask global_summary."
                }
            });
            let text =
                serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
            Ok(json!([{
                "uri": uri,
                "mimeType": "application/json",
                "text": text,
            }]))
        }
        other => Err(format!("unknown resource URI: {other}")),
    }
}
