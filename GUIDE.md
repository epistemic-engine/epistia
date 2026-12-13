# Epistia Operational Reference & Prerequisites Guide

> Looking for a quick introduction? Start with **[README.md](./README.md)**, **[Getting Started](./docs/getting-started.md)**, **[YAML Configuration](./docs/configuration.md)**, **[Providers](./docs/providers.md)**, and **[Core Knowledge Graph](./docs/knowledge-graph.md)**.

This reference summarizes **which providers each Epistia capability requires**, **how the major subsystems behave**, and **practical operational rules** to avoid common pitfalls.

---

## 1. Provider & Capability Matrix (What Requires What?)

Epistia degrades cleanly when optional providers are not configured.

| Capability | Storage (`SqliteStore` or `PostgresStore`) | Embedder (Ollama / OpenAI / Gemini / Voyage) | Judge (Decision Model: Google `gemini-decision-1` / System One Jev / Open Kev on Ollama) | Generative LLM (`llm:` — OpenAI / Anthropic / Gemini / Ollama) |
|---|:---:|:---:|:---:|:---:|
| Graph CRUD, `node.props` & `edge.props`, `query_nodes`, `query_edges`, `traverse`, `check_invariants`, `node_alias`, full-text `text_only` recall (`unicode61`) | Required | Optional | Optional | Not needed |
| `hybrid` / `semantic_only` recall & semantic deduplication | Required | **Required** | Optional | Not needed |
| Full bi-temporality (`as_of` valid time + `known_at` transaction time via `node_version` & `edge_history`), `diff_upsert_source`, structured CSV/JSON/XML ingest (`ingest_structured`), overlay layers, `import_layer` | Required | Optional | Not needed | Not needed |
| `expand`, `ppr_rank`, Louvain clustering (`detect_communities`) | Required | Optional | Not needed | Not needed |
| Isolated App State (`epistia::app`: Documents, Threads, Audit Undo/Redo) | Required | Not needed | Not needed | Not needed |
| `epistia_remember` (structured `nodes`/`edges`) | Required | Recommended | Optional (`verify=true`) | Not needed |
| `epistia_remember(text)` / `remember_note` (free-text) | Required | Recommended | Recommended (`verify=true`) | **Required** |
| `epistia-ingest` Markdown ingestion & `v1 → v2` updates | Required | Recommended | Optional (`--entail`) | **Required** |
| Edge verification, contradiction checks, variant linking, relation tags | Required | Recommended | **Required** | Not needed |
| `epistia_ask` with **direct `plan` JSON** (all 11 query plans + `include_source_spans`) | Required | Recommended | **Required** (except SQL & `evidence_pack` `fast`) | **Not needed** |
| `epistia_ask` with free-text `question` or `--narrate` | Required | Recommended | **Required** | **Required** |
| Community summaries (`--build-summaries` / `build_summaries`) | Required | Optional | Recommended (verification gate) | Recommended (extractive fallback exists) |

### Core Guarantees & Guards (Schema v10)
- **Embedder identity lock:** Once an embedder (`model` + `dim`) writes vectors to a database, Epistia refuses a different model or vector dimension on that database so incompatible vector spaces can never silently mix.
- **Safe embedding length cap:** Long node bodies are capped at `12,000` characters (`DEFAULT_MAX_EMBED_CHARS`, configurable via `embedder.max_chars` / `EPISTIA_EMBEDDER_MAX_CHARS`) on UTF-8 boundaries when calling the embedder, while keeping the full prose intact in storage and full-text search.
- **Multilingual SQLite FTS5 (`unicode61 remove_diacritics 2`):** Schema v10 drops the English-only `porter` stemmer from `node_fts` so Dutch, German, French, and other European languages index cleanly with diacritic folding (`coöperatie` / `cooperatie`, `éénmalig` / `eenmalig`). Migration v9 → v10 repopulates `node_fts` strictly for active (`deleted_at IS NULL`) rows.
- **Explicit 5-state edge lifecycle (`EdgeStatus::Tentative`):** `proposed` means **unjudged** (`judge_p IS NULL`); `tentative` means **judged** inside the uncertainty band (`0.5 - margin < judge_p < 0.5 + margin`); `confirmed`, `rejected`, and `superseded` cover resolved states. Traversal with `min_tentative_p` admits judged `tentative` edges while excluding unjudged `proposed` edges. `edge.judge_p` and `edge_evidence.judge_p` are the sole epistemic probabilities (`edge.weight` is only a fallback prior for unjudged `proposed` edges; `node.confidence` is legacy/deprecated).
- **Zero-reembed metadata (`node.props` & qualified `edge.props`):** Store domain metadata (IDs, statuses, dates, flags, tables) in `node.props` and edge qualifiers (`dataset`, `metric`, `condition`, `scope`, `jurisdiction`, `setting`, `version`) in `edge.props` (JSON objects `{...}` strictly outside `node.body`, FTS5, and embeddings). Document ingestion (`epistia-ingest`) and free-text memory (`epistia_remember(text=...)`) also extract optional flat scalar `edge.props` when explicitly stated and keep edges with differing scopes distinct during dedup and corroboration. Updating `node.props`, `slug`, `kind`, or `edge.props` (via RFC 7396 `merge_props` / `update_edge`) triggers **0 embedder calls** and **0 full-text writes**, and `edge.props` are surfaced to the judge during reasoning and contradiction checks so distinct scopes are visible.
- **Reversible entity aliasing (`node_alias`):** Symmetric with `relation_alias`, `node_alias` links an `alias_id` to a `canonical_id` (enforcing same-namespace, non-relation, active non-deleted endpoints, and a 1-hop flat invariant via DB triggers) without rewriting raw edges. `edge_resolved` and indexed 4-arm bidirectional `expand()` resolve `src`/`dst`/`rel_id` transparently (against the current alias table; for exact historical alias replay at `known_at`, use `query_edges` / `edge_history`), `recall` groups on `COALESCE(na.canonical_id, n.id)` in SQL *before* `LIMIT` while unioning mentions/source spans across all aliases, and `unalias_node` restores the original separated subgraphs losslessly. Cross-source entity deduplication during ingestion uses `node_alias` across distinct `source_id`s while keeping intra-source repeats on the same node.
- **Full Bi-Temporality (`as_of` × `known_at`, `node_version` & `edge_history`):** Both nodes and edges support two orthogonal time axes in normalized 24-char UTC ISO-8601 format:
  - **Valid time (`as_of`):** *"What was true in the real world at `t_valid`?"* (`[valid_from, valid_until)`).
  - **Transaction / System time (`known_at`):** *"What did the system believe at `t_tx`?"* Reconstructed from append-only `node_version` and `edge_history` tables plus `edge.judged_at`, `edge.superseded_at`, and `node_alias.created_at` / `relation_alias.created_at <= t_tx`.
  - **Honest indexing caveat for `recall` under `known_at`:** `node_fts` (SQLite FTS5) and `node_vec` (`sqlite-vec` / `pgvector`) index only the **current head row** of `node` so normal queries stay O(1) and offline degraded mode (zero triggers touching the lazy `node_vec` table) is preserved. When `known_at` is set, `recall` reconstructs and filters candidates through `node_version` (checking `created_at <= t_tx`, historical `deleted_at`, and `as_of` validity windows) and scans historical `node_version` text rows in lexical/hybrid mode to rescue nodes that were later soft-deleted or rewritten; however, semantic KNN similarity scores still originate from the current head-row embedding. For exact point-in-time historical queries over arbitrary fields, use `get_node_at`, `query_nodes(..., known_at=...)`, `query_edges(..., known_at=...)`, `node_history`, or `edge_history`.
- **Soft-delete, atomic batches & append-only Undo/Redo:** `soft_delete_node` hides nodes from active search/vectors while freeing their `slug` via a partial unique index; `restore_node` safely clears conflicting slugs with an explicit note; `apply_batch` runs mixed node/edge/alias writes inside one atomic transaction with full rollback on error. Undo/Redo snapshots restore `valid_from`/`valid_until`, `props`, and `judge_p` while keeping `node_version` and `edge_history` strictly append-only (never rewriting past system time).
- **Isolated Application State (`epistia::app`):** `app_documents`, `app_threads`/`app_messages`, and `app_audit_events` live in the same SQLite or PostgreSQL database but are completely isolated from graph recall, queries, and Epistia Studio's graph canvas.
- **PostgreSQL 17 + `pgvector` (`--features postgres`):** Full Schema v10 parity across `GraphStore` and `AppStore` (including `edge.props` GIN index, `node_alias` triggers, `node_version`, `edge_history`, and `known_at` queries) configured via `Epistia::builder().postgres(dsn)`, `EPISTIA_POSTGRES`, or `store.postgres` in YAML.
- **Read-only overlay layers:** Layers marked `readonly: true` (such as `summaries` or imported reference layers) reject direct mutations while still allowing cross-layer edges *from* writable layers *into* them.

---

## 2. Three Ways to Write Knowledge

### A. Deterministic Core Writes (`Epistia::add_node` / `update_node` / `apply_batch` / `diff_upsert_source`)
- **Best when:** Your host application owns the domain schema (e.g., structured records, rules, mappings, synced reference catalogs) and wants fast, deterministic writes with zero hidden LLM or judge calls.
- **Deterministic bi-temporal version sync (`diff_upsert_source`):** Push a structured `SourceVersionInput` snapshot at `effective_at` to skip identical payloads (SHA-256), leave unchanged nodes untouched (**0 embedder calls**), apply props-only updates with **0 embedder calls**, carry forward unchanged edges, bi-temporally close removed/changed sole-source edges (`status = 'superseded'`, `valid_until = effective_at`), and get back a `DiffReport` (`affected_node_ids`, `added_edge_ids`, `superseded_edge_ids`) ready for downstream `traverse` impact analysis.
- **Querying metadata:** Use `query_nodes(NodeFilter)` and `count_nodes(NodeFilter)` to filter on `kind`/`kinds`, `layers`, `slug_prefix`, and parameterized `PropFilter` predicates (`Eq`, `Ne`, `In`, `Gt`, `Gte`, `Lt`, `Lte`, `Exists`, `MissingOrEq`, `MissingOrLte`, `MissingOrGt`), paginated up to `50,000` rows per page.

### B. Document Ingestion, Structure-First CSV/JSON/XML & Incremental `v1 → v2` Updates (`epistia-ingest`)
- **Deterministic intake routing (`detect_input_kind`):** Binary/Office documents (`.pdf`, `.docx`, `.pptx`, images) go through Docling (`epistia-convert`); structured files (`.csv`, `.tsv`, `.json`, `.xml`) **bypass Docling completely** and run through `ingest_structured` (0 LLM calls); Markdown/plain text runs directly through table-safe `ingest_document`.
- **Structure-First CSV/TSV, JSON & XML (`ingest_structured` + optional `evaluate_structured_nodes`):** Preserves columns, European/ISO typed numbers, provisional markers (`2026*`), preamble/footnotes, JSON paths, XML XPaths/attributes, and `id`/`idref` cross-links deterministically in `layer = "base"` + `node.props` via `diff_upsert_source` (SHA-256 idempotent + bi-temporal `v1 → v2`). Dimension tables auto-group into `record_group` nodes (`2..=50` unique values); tables exceeding `max_graph_records` (default `250`) overflow cleanly to `epistia::app` (`doc_kind = "structured_table"`). Pass `--evaluate dataset|auto` for optional Layer-2 semantic evaluation (1 compact overview + footnote caveats for tabular data; optional Judge-triaged section extraction for `narrative` XML/JSON).
- **Optional 3-Tier Epistemic Triage & Per-Node Materialization (`triage_nodes_with_progress`, `promote_nodes`, `materialize_nodes_with_progress`):** Eager ingestion remains the default, and callers can optionally enable lazy materialization for large corpora. `triage_nodes_with_progress` partitions `base` nodes against a dynamic `scope_context` via `TriageMode::{Lazy, Conservative, Eager}` (`Gate::Accepted + true → eager`, `Gate::BelowMargin → deferred` at 0 LLM cost, `Gate::Accepted + false → out_of_scope`), persisting status strictly in `node.props` (0 embedder calls) and preserving `manual` / `on_demand` promotions across scope updates. `materialize_nodes_with_progress` deepens any selection of text and/or structured source nodes on isolated per-node URIs (`epistia://materialize/{target_layer}/{node_id}`) with SHA-256 unchanged-skip, deterministic `derived_from` provenance, and surgical edge entailment & contradiction checks only on newly proposed edges (never disturbing other materialized nodes). Can also be triggered on demand from MCP (`epistia_ask(..., auto_materialize: true)` or `epistia_layers(action="materialize")`) and Epistia Studio (`POST /api/materialize`, `POST /api/ask` with `auto_materialize: true`, or the 1-click **Materialize & re-ask** button in the Ask tab under `--allow-debug`).
- **Judge-gated cross-document entity dedup & self-loop guard:** During multi-document ingestion (`IngestOpts::judge_cross_doc_dedup = true`, default), intra-document matches reuse nodes immediately (`0` judge calls), whereas cross-document entity merges (both exact-label matches such as `Appendix A` / `Bijlage 1` and high-cosine semantic matches) are verified in batched single-pass `noul` calls (cached per document) rather than blindly merging — preventing document-local artifacts and analogous system components from bleeding across documents with zero language-specific string heuristics. Pure graph-topology self-loops (`src == dst`) are deterministically skipped (`allow_self_loops = false` by default).
- **Document & section grounding in edge entailment:** Edge verification automatically attaches `section` metadata and the preceding Markdown document/section headings (`document_context`) alongside the `±300`-char quote window so anaphoric excerpts (*"it"*, *"the system"*) retain full provenance context across all languages.
- **Table-safe Markdown splitting:** Splits Markdown into logical heading/semantic units with read-only context bridges; oversized Markdown tables (e.g. from PDF/DOCX via Docling) split strictly on row/group boundaries while repeating the exact header + separator on every continuation part and carrying table footnotes across parts.
- **Incremental updates (`--update`):** Diffs sections by heading against the previous version of the same URI — skipping unchanged sections (**0 LLM calls**), superseding removed/changed sole-source facts with `valid_until = effective_at`, and stamping new facts with `valid_from = effective_at`.
- **Operational tips:**
  - Keep `--concurrency 1` (default) for local single-GPU servers; use `--concurrency 3..4` for cloud APIs.
  - Pass `--reference-date YYYY-MM-DD` on dated reports or specifications so relative dates resolve accurately.
  - Always pair extraction with `--entail --check-contradictions` when a judge is configured; otherwise new edges remain `proposed`.

### C. Dual-Mode Operational Memory (`epistia_remember` / `--note`)
- **Structured mode (`nodes` + `edges`):** 0 extra LLM calls, one single batched embedder call, two-stage semantic entity deduplication (with judge check on borderline cosine `0.78..0.88` when `verify=true`), automatic RFC 7396 `props` merge on reused writable nodes, multi-source relation synonym corroboration, and batched contradiction checks (both same-pair and same-subject/relation conflicts).
- **Free-text mode (`text` / `--note`):** Pulls existing graph context + `reference_date` (default today UTC), deterministically resolves English/Dutch relative temporal phrases (`yesterday`, `last Saturday`, `3 weeks ago`, `gisteren`, `vorige maand`, etc.) into ISO-8601 anchors without mutating verbatim quote offsets (`epistia_ingest::temporal`), extracts grounded entities and relations via LLM, and persists + verifies through the structured pipeline (automatically falling back to multi-unit `ingest_document` for notes `> 4,500` chars).
- **Guardrails:** Never pass both `text` and `nodes`/`edges` in the same call; never store raw API keys/secrets or giant source file dumps in memory nodes; resolve surfaced contradictions explicitly via `epistia_resolve`.

---

## 3. Neuro-Symbolic Querying (`epistia-ask`)

`epistia-ask` executes **11 typed query plans** with honest Open-World semantics. Pass a direct JSON `plan` (`--plan` or `epistia_ask(plan=...)`) whenever possible to skip the router LLM completely (**0 extra LLM hop**).

| Plan `kind` | Best For | Key Rule |
|---|---|---|
| `evidence_pack` | Zero-router evidence bundle (`fast`: 0 LLM / 0 Judge; `verified`: Judge-filtered with `none_relevant`) | Returns seeds (with deterministic `parent_context` for chunked/dataset nodes), 1–2 hop neighbors, edges, and verbatim `source_spans`; supports `props` (`ne`, `not_in`, etc.), `layers`, `as_of`, optional `surface_unmaterialized: true` (`data.unmaterialized_candidates`), and opt-in decision-gated grounded answer synthesis (`synthesize_answer: true`, 0 generator-LLM calls whenever Epistia abstains). |
| `choice_question` | **Singular** / best-fit lookup (*"Which server runs PostgreSQL?"*) | Picks 1 winner (+ explicit `"none"` option). Do not use for plural lists. |
| `list_matching` | **Plural** / multi-answer lists (*"Which services depend on Redis?"*) | `predicate_template` must contain `{subject}` and be an atomic positive statement; supports `props` filters. |
| `global_summary` | Corpus-wide themes, overviews, cross-cutting trade-offs | Build the `summaries` overlay layer first (`--build-summaries` or `epistia_layers`). |
| `atomic_claim` | Verify one positive statement | Atomic positive statements only (no negations or quantifiers); uses bounded 2-hop reachability, seed-to-seed edge priority, and query-ranked verbatim `edge_evidence` quotes. |
| `batch_atomic_claims` | Verify up to 200 atomic positive claims in one bounded-parallel run | Accepts plain strings or `{"id","claim"}` objects; keeps per-claim context clean via bounded concurrency. |
| `negated_claim` | Verify *"X does not Y"* | Pass the positive core in `positive_claim`; returns `open_world_unproven` if absent. |
| `universal_check` | Verify *"All/every X satisfy P(X)"* | Supports `props` filters; returns `supported_within_known_graph` (Open-World caveat) or `counterexample_found`. |
| `counterexample_search` | Verify *"No/nothing X satisfies P(X)"* | Searches for concrete counterexamples; returns `counterexample_found` or `open_world_unproven`. |
| `cross_layer_contradictions` | Audit candidate layer(s) vs. authoritative layer(s) for substantive conflicts | Skips broad non-exclusive relations unless explicitly whitelisted in `rel_labels`; read-only by default (`record: false`). |
| `symbolic_check` | Deterministic SQL & graph checks (`shared_targets`, `relation_counts`, `missing_relation`, `query_nodes`, `query_edges`, `traverse`, `check_invariants`) | 0 LLM / 0 Judge for `query_nodes`, `query_edges` (supports `edge.props` `PropFilter`), `traverse` (`neighborhood`/`reachable`/`path_between`), and declarative batch `check_invariants`. |

- **Verbatim source citations (`include_source_spans: true` / `--source-spans`):** Available on *every* plan to hydrate `AskResult.source_spans` with exact `edge_evidence` quotes and `mention`+`source` character slices (capped via `max_spans_per_item`, 0 LLM / 0 Judge).
- **Bi-temporal time-travel & layer isolation:** Every plan accepts `as_of: "YYYY-MM-DD"` (valid time), `known_at: "YYYY-MM-DDTHH:MM:SSZ"` (transaction/system time), and `layers: ["base", ...]`.
- **Explainability:** Pass any returned `decision_id`, `edge_id`, or `node_id` to `epistia_explain_uncertainty` (or Studio's *"Why this score?"*) to inspect why a verdict is uncertain or conflicting.

---

## 4. Verified Hierarchical Community Summaries (`summaries` Layer)

1. **2-Level Pure-Rust Louvain Clustering (`detect_communities`, 0 LLM):** Groups active content edges weighted by confidence × multi-source corroboration into Level-0 micro-communities and Level-1 macro-themes.
2. **SHA-256 Fingerprint Incremental Refresh:** Unchanged communities are reused in milliseconds (**0 LLM, 0 Judge**).
3. **Sentence-Level Judge Verification:** Every generated summary sentence is checked against its community's verified triples; unsupported sentences (`< 0.50`) are pruned automatically.
4. **Top-Down Query Abstention (`global_summary`):** Scores Level-1 macro themes first, drills down into relevant Level-0 communities, and honestly returns `none_relevant` on off-topic questions.

**Operational notes:**
- Louvain requires connected active edges and at least `min_community_size` nodes (default `3`).
- Summaries always write to an overlay layer (default `"summaries"`, marked `readonly: true` after build) and are excluded from normal entity recall.
- When no generative LLM is configured (or `use_llm: false`), Epistia builds deterministic extractive summaries automatically.

---

## 5. MCP (`epistia-mcp`), Python SDK (`python/`), & Visual Inspection (`epistia-view`)

- **Self-documenting MCP server:** `epistia-mcp` returns a complete tool-selection playbook on `initialize` and exposes 5 live MCP Resources (`epistia://guide`, `epistia://guide/ask-plans`, `epistia://guide/communities`, `epistia://guide/memory-workflow`, `epistia://workspace/current`). Supports both local stdio and shared Streamable HTTP (`--http HOST:PORT --token ...`).
- **Python SDK (`python/`):** Zero-dependency Python 3.10+ package (`pip install -e python/`) backed by persistent `epistia-mcp` stdio JSON-RPC 2.0 or remote Streamable HTTP (`Epistia.connect(...)` with Bearer auth + SSE progress streaming). Exposes typed `Node`/`Edge`/`PropFilter`/`AskResult` wrappers for all 13 tools, zero-router QueryPlans, lossless CSV/JSON/XML ingest, decision-gated `synthesize_answer`, and isolated `epistia::app` state.
- **Epistia Studio (`epistia-view`):** Launch standalone (`epistia-view <db> --allow-debug`), try the built-in showcase (`epistia-view --demo`), or start on demand via `epistia_open_view`.
- **Security:** `--allow-debug` gates all write/ingest/review/undo/restore/settings endpoints; binding to any non-localhost address requires `--token` (or `EPISTIA_VIEW_TOKEN` / `EPISTIA_MCP_TOKEN`).
