# Changelog

All notable releases and changes to Epistia are documented in this file.

## Release v0.6.2 (2026-12-11) — Zenodo/ORCID Citation Metadata & Reliable macOS ARM64 Release Builds

Release range: `v0.6.1..develop` (`8966dbb`..`HEAD`).

### Citation & Archival Metadata
- **`.zenodo.json` & `CITATION.cff`:** Added machine-readable Zenodo archive metadata and Citation File Format v1.2.0 metadata (with author ORCID `0009-0009-7092-2557`, `Apache-2.0` license, and preferred preprint citation) for GitHub's *"Cite this repository"* widget and automatic Zenodo DOI minting.
- **Preprint ORCID Attribution:** Added clickable `ORCID: 0009-0009-7092-2557` to [paper/main.tex](paper/main.tex), [paper/main.pdf](paper/main.pdf), and [paper/arxiv_submission.tar.gz](paper/arxiv_submission.tar.gz).

### Release & Quality CI Hardening (`.github/workflows/ci.yml`, `.github/workflows/release.yml`, `.github/dependabot.yml`)
- **macOS Apple Silicon Cross-Compilation:** Switched `aarch64-apple-darwin` release builds from congested `macos-15` ARM64 hosted runners to cross-compilation on `macos-15-intel` (`MACOSX_DEPLOYMENT_TARGET=11.0`) so all three release targets (`x86_64-unknown-linux-gnu`, `aarch64-apple-darwin`, `x86_64-apple-darwin`) build reliably without runner queue cancellations.
- **Zero-Warning Clippy, RustSec Audit, Python Lint/Typecheck & Dependabot:** Resolved all 135 workspace Clippy warnings (including `await_holding_lock` and boxed Axum error responses), added `cargo clippy --workspace --all-targets -- -D warnings` (SQLite + PostgreSQL + quickstart), `rustsec/audit-check@v2`, `ruff` + `mypy` on the Python SDK, and weekly Dependabot updates for Cargo, npm, and GitHub Actions.

### Upgrade Notes
- **100% SQLite & PostgreSQL Schema v9 compatible** — drop-in upgrade from `v0.6.1`.

---

## Release v0.6.1 (2026-12-11) — Table-Preserving Claim Spans, Balanced Shared-Target P2 Retrieval & Paper Polish

Release range: `v0.6.0..develop` (`664b3fc`, `1c67cf1`, paper update).

### Retrieval & Claim-State Reasoning Upgrades (`1c67cf1`)
- **Shared-Target 1-Hop P2 Candidate Promotion & Round-Robin Edge Balancing (`epistia::reason`):** `promote_ppr_candidates` now includes direct 1-hop matching neighbors of exact query-matched targets alongside top PPR hits so shared-target multi-winner candidates compete side by side, and `build_p2_call` prioritizes `candidate ↔ query_target` edges (`prio = 0`) with round-robin per-candidate edge slots so high-degree hubs cannot starve competing candidates.
- **Compact Table-Preserving & Overlap-Deduplicated Claim Spans (`epistia-ask`):** Bare Markdown table-row quotes in `edge_evidence` are expanded to include their full compact table (caption, header, separator, and intermediate comparison rows up to 15 preceding rows) while keeping prose quotes concise, supplemented by at most one high-coverage multi-term source window for ternary/multi-entity claims and substring overlap deduplication (`is_heavily_redundant`, max 6 non-redundant spans).
- **Verified End-to-End Lift:** Raises the 5-paper meta-evaluation on `graphrag5-hydrogen` to **20/20 (100%)** (`T07` multi-winner abstention `m = 0.056`, `T09` `p = 0.798`) and lifts `graphrag5-v8-jev` from `16/20` to `17/20`, with 2 new unit tests (`260` Rust tests + `8` Python SDK tests passing).

### Preprint Manuscript Polish (`paper/`)
- Updated [paper/main.tex](paper/main.tex), [paper/main.pdf](paper/main.pdf) (12 pages, 0 Overfull/LaTeX warnings), and [paper/arxiv_submission.tar.gz](paper/arxiv_submission.tar.gz) with the 20/20 meta-evaluation results, exact Section 5.4 rejection rate (`11.2% → 8.7%`), split ablation sentences for readability, and synchronized `0.965–0.979` AUROC ranges across Abstract, Contributions, and Conclusion.

### Upgrade Notes
- **100% SQLite & PostgreSQL Schema v9 compatible** — drop-in upgrade from `v0.6.0`.

---

## Release v0.6.0 (2026-12-11) — Epistemic Hygiene Engine Upgrades, Zero-Dependency Python SDK, Decision-Gated Answer Synthesis & Reproducible Research Paper

Release range: `v0.5.0..develop` (`8247d9b`..`1f1026f`).

### Epistemic Hygiene & Reasoning Engine Upgrades (`c6d17aa`, `e6d0305`)
- **Judge-Gated Cross-Document Entity Deduplication (`epistia-ingest`):** Cross-document semantic merge candidates are now verified via C1-batched decision-model calls (`IngestOpts::judge_cross_doc_dedup = true`, zero language-specific string heuristics) with per-document caching and merge telemetry (`cross_doc_merges_approved` / `cross_doc_merges_rejected`), separating document-local artifacts (e.g., generic headings or section labels) while preserving genuine cross-document entity bridges.
- **Deterministic Self-Loop Guard (`epistia-ingest`):** Blocks `src == dst` self-loop edges deterministically at extraction and memory ingest (`IngestOpts::allow_self_loops = false`, `edges_self_loop_skipped`), eliminating raw self-loop noise without affecting valid cross-node edges.
- **P1 Document & Section Heading Context (`epistia`):** `entail_proposed_edges` extracts preceding Markdown/document headings (`extract_preceding_headings`) and attaches `document_context` + `section` metadata onto every P1 verification span, preventing false refusals on anaphoric or section-scoped quotes.
- **2-Hop Claim Reachability & Query-Ranked `edge_evidence` Quotes (`epistia-ask`, `epistia-mcp`):** `build_claim_state` expands 2 hops before excluding unrelated recall hits, prioritizes direct `seed ↔ seed` edges over `seed ↔ non-seed` edges, and selects query-relevant `edge_evidence` quotes ahead of chronological document spans.
- **Relative-Date Anchoring & Decision-Gated Grounded Answer Synthesis (`epistia-ingest`, `epistia-ask`):** Anchors relative temporal expressions to `reference_date` / `valid_from` during extraction, and adds opt-in 3-band decision-gated grounded answer synthesis (`p < 0.30` abstain with 0 generator calls; tentative/confirmed bands synthesize strictly from verified spans).

### Zero-Dependency Python SDK (`python/`, `9686948`)
- **Pure-Python 3.10+ Client (`epistia` v0.6.0):** Zero third-party runtime dependencies, PEP 561 typed (`py.typed`), supporting both `StdioTransport` (spawned `epistia-mcp`) and `HttpTransport` (Streamable HTTP JSON + SSE progress framing over `epistia-mcp --http`).
- **Ergonomic Typed Wrappers:** `Epistia` context manager with `Node`, `Edge`, `PropFilter`, `AskResult`, covering all 13 MCP tools (`briefing`, `remember`, `ingest`, `recall`, `check_claim`, `reason`, `ask`, `evidence_pack`, `query_nodes`, `traverse`, `resolve`, `layers`, `state`, `workspace`, `open_view`).
- **Tests, Examples & CI:** 8 end-to-end `unittest` tests, runnable `01_quickstart.py` and `02_structured_csv.py` examples, `python/README.md`, and a dedicated Python SDK job in `.github/workflows/ci.yml`.

### Research Paper & Reproducible Benchmark Suites (`paper/`, `benchmarks/`)
- **arXiv Preprint (`paper/main.pdf`, 12 pages + `paper/arxiv_submission.tar.gz`):** *"Calibrated Decision Models for Edge Verification, Retrieval, and Open-World Claim Evaluation in Knowledge Graphs"* (Friso ten Bosch), with deterministic PGFPlots vector figures and LaTeX tables generated from raw benchmark JSON via `paper/gen_figures_and_tables.py`.
- **Three Open Benchmark Suites:**
  - `benchmarks/decision_eval/` — 120-item source-grounded Epistemic KG Decision Benchmark across 9 models (7 decision models + 2 native Chat LLM-as-Judge baselines).
  - `benchmarks/meta_eval_5papers/` — End-to-end 5-paper GraphRAG/Memory 20-query Open-World benchmark (`bench_20_tests.py`) and 4-way component ablation (`run_component_ablation.py`, 32 queries).
  - `benchmarks/public_eval/` — Large-scale public validation on **SciFact Dev** (`N = 300`, 3-way Open-World) and **LoCoMo-Adversarial** (`N = 892`, all 446 Cat-5 adversarial + 446 stratified Cat 1–4 queries, including `Jev 1.14`, `Gemini Dec-1`, `Liquid d1.3`, `Pplx v1.3`, `DeepSeek Chat`, and `Gem 3.5 FL`, plus end-to-end 3-band QA evaluation).

### Upgrade Notes
- **100% SQLite & PostgreSQL Schema v9 compatible** — existing `.db` files and PostgreSQL databases open directly without any migration.
- **Rust callers constructing `IngestOpts` by struct literal:** Use `..Default::default()` (adds `judge_cross_doc_dedup: bool` and `allow_self_loops: bool`).

---

## Release v0.5.0 (2026-12-09) — Modern AI-Harness MCP Suite (13 Annotated Tools, Prompts, App-State/Undo, Direct Ingest, Progress, Streamable HTTP) & Ask-Triggered Materialization

Release range: `v0.4.0..develop` (`7246449`, `8938b55`).

### Modern AI-Harness MCP Server (`epistia-mcp`, `8938b55`)
- **Stateless Multi-Agent Routing & Project Auto-Detection (`mcp/src/state.rs`):** Every MCP tool now accepts optional per-call `db` and `namespace` overrides backed by an internal connection pool (never mutating global workspace state, safe for parallel subagents and multi-window IDEs), plus `epistia_workspace(action="resolve", cwd=...)` for automatic git-root / directory project matching.
- **MCP Tool Annotations & Token-Saving `compact: true` (`mcp/src/tools.rs`, `mcp/src/harness.rs`):** All 13 tools publish standard MCP annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) for frictionless read-only auto-approval, and accept `compact: true` to strip `null`/empty fields and verbose telemetry (40–60% token savings).
- **Zero-LLM Session Bootstrap (`epistia_briefing`):** Single <50 ms call that auto-resolves the project DB from `cwd` and returns a token-budgeted briefing: relevant prior architecture decisions & traps, open contradictions, matching `deferred` sources, latest isolated session handoff, and Undo status.
- **4 First-Class MCP Prompts (`mcp/src/prompts.rs`):** Implemented `prompts/list` + `prompts/get` with `briefing`, `record_adr`, `preflight_refactor`, and `session_handoff`.
- **Isolated App State, Session Handoffs & Agent Undo (`epistia_state`):** Exposes Schema v9 `epistia::app` strictly outside graph search and embeddings: `save_handoff` / `get_handoff`, `put_doc` / `get_doc` / `list_docs` / `delete_doc`, `audit_log`, atomic `undo` / `redo`, and `trash_list` / `trash_restore`.
- **Direct File & Structured Ingest via MCP (`epistia_ingest`):** Ingests local files (`path`) or inline UTF-8 (`content`) — routing CSV/TSV/JSON/XML to 0-LLM `ingest_structured` and Markdown/text to table-safe `update_document_with_progress` with optional 3-tier `triage_scope` and surgical `entail: true`.
- **MCP Progress Notifications (`mcp/src/progress.rs`):** Emits standard `notifications/progress` frames over both stdio and Streamable HTTP SSE whenever clients pass `_meta.progressToken`.
- **Streamable HTTP Transport & Lifecycle Hook Generator (`mcp/src/http.rs`, `mcp/src/main.rs`):** Run `epistia-mcp --db-dir ~/.epistia --http 127.0.0.1:8091` (`POST /mcp` JSON & SSE + `GET /health`, mandatory `--token` / `EPISTIA_MCP_TOKEN` outside localhost), and run `epistia-mcp init-hooks --target claude|cursor|antigravity` for ready-to-paste `SessionStart` / `PreCompact` templates.

### Ask-Triggered On-Demand & Auto-Materialization (`7246449`)
- **MCP (`epistia_ask` + `epistia_layers`):** Added opt-in `auto_materialize: true` (default `false`), `materialize_layer` (default `"knowledge"`), and `max_auto_materialize` (default `3`, max `10`) on `epistia_ask` — deepens matching deferred base sources and re-executes the query once while keeping `epistia-ask` itself strictly read-only — plus explicit `epistia_layers(action="materialize")`.
- **Epistia Studio API & UI (`view`):** Added `--allow-debug`-guarded `POST /api/materialize`, `mode: "evidence_pack"` / `plan` / `surface_unmaterialized` / opt-in `auto_materialize` on `POST /api/ask`, and a 1-click **Materialize & re-ask** card (plus optional *Auto-materialize deferred* checkbox) in `AskPanel.svelte` whenever deferred sources match.

### Upgrade Notes
- **100% SQLite & PostgreSQL Schema v9 compatible** — existing `.db` files and PostgreSQL databases open directly without any migration.

---

## Release v0.4.0 (2026-12-09) — Optional 3-Tier Epistemic Triage, Per-Node Materialization, Lazy-Aware `EvidencePack` & Public Launch Polish

Release range: `v0.3.0..develop` (`72edf2e`, `feff3ad`).

### Optional 3-Tier Epistemic Triage & Per-Node Incremental Materialization (`feff3ad`)
- **Eager-first default compatibility:** Existing eager workflows (`ingest_document`, `update_document_with_progress`, `epistia-ingest` CLI, Studio Ingest) remain 100% unchanged by default. Lazy materialization is purely opt-in.
- **3-Tier Epistemic Triage (`epistia-ingest::triage`):**
  - Added `triage_nodes` / `triage_nodes_with_progress` with `TriageMode::{Lazy, Conservative, Eager}`:
    - `Eager`: 0 Judge calls, marks all eligible nodes `eager` (`triage_source = "deterministic"`).
    - `Lazy`: maps `Gate::BelowMargin` → `deferred` (searchable in `base` at 0 LLM cost until demanded), `Gate::Accepted + Bool(true)` → `eager`, and `Gate::Accepted + Bool(false)` → `out_of_scope`.
    - `Conservative`: parks only `Gate::Accepted + Bool(false)` as `out_of_scope`; borderline items remain `eager`.
  - Respects `judge.caps()` (`max_questions`, `max_state_bytes`), caches unchanged `(scope_hash, content_hash)` decisions (**0 Judge calls** on repeat runs), persists metadata strictly in `node.props` (**0 embedder calls**), protects `manual` / `on_demand` promotions across scope changes, and degrades gracefully when no Judge is configured or a Judge batch errors.
  - Added 0-LLM / 0-embedder `promote_nodes` helper for explicit UI overrides and agent on-demand promotions.
- **Uniform Per-Node Materialization (`epistia-ingest::materialize`):**
  - Added `materialize_nodes` / `materialize_nodes_with_progress` working directly with or without prior triage across both unstructured text nodes and `v0.3.0` structured source roots (`dataset`, `structured_document`).
  - Isolates each source node on its own stable URI (`epistia://materialize/{target_layer}/{node_id}`) so on-demand deepening of node C never supersedes previously materialized nodes A and B in `target_layer`.
  - Skips unchanged nodes via `sha256(label + "\n" + body)` per target layer (`materialized_by_layer` + flat shortcut props), attaches deterministic `Confirmed` `derived_from` provenance edges back to the base source node, and runs surgical P1 entailment + P4 contradiction checks **only** on edges newly proposed by the current run.

### Lazy-Aware `epistia-ask`, `PropFilter::NotIn` Parity, MCP & Studio (`feff3ad`)
- **`PropFilter::NotIn` & Null-Safe `Ne` Parity:** Added `PropFilter::NotIn` (`op: "not_in"`) and aligned null-safe `ne` semantics across SQLite, PostgreSQL 17 + `pgvector`, and pure-Rust `matches_prop_conditions`, plus `#[serde(alias = "prop_filters")]` on `QueryPlan` property filters.
- **Lazy-Aware `EvidencePack` (`ExecuteOpts` / `AskOpts`):** Added opt-in `include_node_props: bool` and `surface_unmaterialized: bool` (both default `false`). When enabled, `EvidencePack` surfaces strong recalled `deferred`/`pending` base-layer hits under `data.unmaterialized_candidates` while never falsely flagging standard eager nodes or surfacing `out_of_scope` items.
- **MCP (`epistia-mcp`):** Exposed `include_node_props` and `surface_unmaterialized` on `epistia_ask`, and added `action: "promote"` on `epistia_layers`.
- **Epistia Studio:** Added subtle visual styling for `deferred` (dashed amber ring) and `out_of_scope` (dimmed) nodes while leaving standard eager nodes visually unchanged.

### Open-Source Polish, Screenshots & Release CI (`72edf2e`)
- Added crisp public **Epistia Studio** screenshots (`docs/images/studio-{explore,app-state,settings}.png`) embedded in [README.md](README.md) and [view/README.md](view/README.md), and fixed `${ENV_VAR}` placeholder escaping in `SettingsPanel.svelte`.
- Cleaned public `CHANGELOG.md` baseline from `v0.1.0` onward, synced `view/README.md`, `docs/studio-api.md`, and `epistia/README.md`, and verified zero broken relative Markdown links.
- Updated [.github/workflows/release.yml](.github/workflows/release.yml) to build prebuilt release binaries with `--features epistia/postgres,epistia-view/postgres,epistia-mcp/postgres` and replaced retired `macos-13` with `macos-15-intel`.

### Upgrade Notes
- **100% SQLite & PostgreSQL Schema v9 compatible** — existing `.db` files and PostgreSQL databases open directly without any migration.
- **Rust callers constructing `ExecuteOpts` or `AskOpts` by struct literal:** Use `..Default::default()` (or set `include_node_props` / `surface_unmaterialized`).

---

## Release v0.3.0 (2026-12-09) — Structure-First CSV/JSON/XML Ingest, Table-Safe Markdown Splitting, `EvidencePack` Parent Context & Epistia Studio Polish

Release range: `v0.2.0..develop` (`2c7b652`, `9746b44`, `b15cb78`).

### Structure-First Structured Document Ingest (`epistia-ingest::structured`, `9746b44`)
- **Deterministic Intake Router (`detect_input_kind`):** Automatically classifies incoming files by extension and content sniffing:
  - **CSV / TSV / JSON / XML** bypass Docling completely and run through deterministic `ingest_structured` (**0 LLM calls**, 100% lossless).
  - **PDF / DOCX / PPTX / XLSX / HTML / images** route to Docling (`epistia-convert`).
  - **Markdown / plain text** route directly to table-safe `ingest_document`.
- **Pure-Rust CSV / TSV Parser (`csv_parser.rs`):** Strips UTF-8 BOM, auto-detects delimiters (`;`, `,`, `\t`), separates title/metadata preamble and trailing single-cell footnotes (`Source: ...`, `* Provisional`) into `root.props`, parses per-column European (`88,5` → `88.5`) and ISO decimals, flags provisional markers (`2026*`), auto-clusters dimension tables (`2..=50` unique values with `≥ 2` rows each) into compact `record_group` nodes, and overflows large tables (`> max_graph_records`, default `250`) cleanly into `epistia::app` (`doc_kind = "structured_table"`) so embeddings and Louvain communities stay clean.
- **Pure-Rust JSON & XML Parsers (`json_parser.rs`, `xml_parser.rs`):**
  - JSON arrays of objects use the same table/group/overflow pipeline with `json_path` provenance; nested JSON objects preserve `structured_section` trees, `json_path`, scalar `props`, and searchable narrative text fields (`> 120` chars).
  - XML (`roxmltree`) preserves `xpath`, `xml_tag`, `xml_attrs`, `contains` hierarchy, `id`/`idref` cross-links (`references` edges), UTF-8 byte-offset mentions, and automatic `content_class` classification (`narrative` vs. `tabular`).
- **Bi-Temporal Idempotency:** Built directly on `Epistia::diff_upsert_source` — repeated ingests of an unchanged file are a SHA-256 no-op (**0 nodes/edges/embedder calls**), and `v1 → v2` dataset updates bi-temporally close removed or altered edges across both SQLite and PostgreSQL.
- **Selective Layer-2 Semantic Evaluation (`evaluate_structured_nodes`):** Opt-in (`--evaluate none|dataset|auto`, `--semantic-layer`, `--group-by`, `--max-graph-records`):
  - **Tabular datasets:** runs 1 compact LLM overview extracting dataset meaning, units, period ranges, footnote caveats, and cross-layer links to existing concepts without hallucinating row-by-row prose.
  - **Narrative XML / JSON sections:** optional Judge-triaged section extraction anchored directly to each section node's provenance (`xpath` / `json_path`).

### Table-Safe Markdown Splitting & `EvidencePack` Parent Context (`9746b44`)
- **Table-Safe Markdown Splitting (`ingestion/src/units.rs`):** Both structural and semantic splitters now detect Markdown tables (`| ... |` + `|---|---|`), split strictly on row boundaries, automatically repeat the exact header + separator on every continuation chunk, prefer entity group transitions in columns 0/1 to avoid splitting one entity across chunks, and propagate trailing table footnotes into `prev_context`.
- **Document & Dataset Chunk Awareness (`ask/src/extensions.rs`):** `QueryPlan::EvidencePack` now attaches deterministic `parent_context` (parent document/dataset, total sibling count, 1-based position, and sample sibling labels) to any seed linked via `part_of` or `contains` (**0 LLM / 0 Judge calls**), preventing downstream assistants from mistaking a single chunk or group for the whole document.

### Epistia Studio UX & Fixes (`2c7b652`, `9746b44`, `b15cb78`)
- **Automatic Structured Upload Routing (`view/src/ingest.rs`):** Uploading `.csv`, `.tsv`, `.json`, or `.xml` files in Epistia Studio **Ingest** routes straight to `ingest_structured` (with optional Layer-2 evaluation) instead of flattening tables through Docling.
- **Cleaner Force Layout Spacing (`GraphPanel.svelte`, `2c7b652`):** Increased `cose` node repulsion/edge spacing and added post-layout minimum-gap overlap relaxation (`enforceMinNodeSpacing`) so dense graphs stay legible instead of clumping together.
- **Ask / Reason / Settings Margin Input Fix (`service.rs`, `config_api.rs`, `AskPanel.svelte`, `App.svelte`, `SettingsPanel.svelte`, `b15cb78`):** Rounded `f32` config thresholds (`default_margin`, `min_tentative_p`, `corroboration_alpha`, `tag_threshold`) cleanly before JSON serialization (preventing `0.20000000298023224` float noise), fixed the reactive `$effect` typing loop in `AskPanel`, and switched margin inputs to `step="0.01"` + `novalidate` with clean submit clamping.

### Upgrade Notes
- **100% SQLite & PostgreSQL Schema v9 compatible** — existing `.db` files and PostgreSQL databases open directly without any migration.

---

## Release v0.2.0 (2026-12-08) — Native Google Gemini Decisions (`gemini-decision-1`), Multi-Provider Ecosystem, Verbatim Source Spans, Traversal & Deterministic Version Diffs

Release range: `v0.1.0..develop` (`774cf15`, `402a838`, `590bbad`, `3899888`, `8a1ea14`, `45ccf60`, `4cb9c02`).

### Native Google Gemini Decisions API & Multi-Provider Ecosystem (`3899888`, `8a1ea14`, `45ccf60`, `590bbad`, `402a838`)
- **Pure Calibrated Decision-Model Judge Architecture:** Removed slow, uncalibrated chat-LLM-as-Judge and focused Epistia's Judge strictly on calibrated zero-output-token decision models:
  - **Google Gemini Decisions API (`provider: gemini`, `gemini-decision-1`):** native `x-goog-api-key` authentication, string-serialized `input`, Gemini `noul` formatting, and transparent lossless aliasing for composite question IDs and choice keys (`[A-Za-z0-9_-]{1,64}`), verified live end-to-end (~200–330 ms per call, `0` output tokens).
  - **System One Jev** (hosted / OpenRouter Decisions API) and **open-weights Kev** running locally on Ollama.
- **Native Cloud & Local Provider Support:**
  - **Anthropic Claude (`provider: anthropic`):** native `/v1/messages` client (`x-api-key`, `anthropic-version: 2023-06-01`) + `/v1/models` discovery in Studio.
  - **Voyage AI Embeddings (`provider: voyage`):** native `output_dimension` support (`voyage-3.5`, `voyage-3-large`, `voyage-code-3`, `voyage-law-2`).
  - **Google Gemini OpenAI-compat (`/v1beta/openai`):** smart URL path handling + `models/` prefix stripping for `gemini-embedding-001`, `gemini-embedding-2`, `gemini-3.5-flash-lite`, `gemini-3.8-flash`, and Gemini 4 models.
  - **OpenRouter & `store.postgres`:** full OpenRouter `/api/v1` + Decisions support and `${ENV_VAR}` expansion on `store.postgres`.
  - **Epistia Studio Settings:** added 1-click **Google Gemini All-in-One** preset (`gemini-embedding-001` + `gemini-decision-1` + `gemini-3.5-flash-lite` on one `${GEMINI_API_KEY}`) and `gemini` protocol selector.

### Domain-Agnostic Neuro-Symbolic Queries, Traversal & Deterministic Version Diffs (`4cb9c02`)
- **Verbatim Source Citations (`include_source_spans: true` / `--source-spans`):** Optional 0-LLM / 0-Judge hydration of `AskResult.source_spans: Vec<SourceCitation>` from `edge_evidence` quotes and exact `mention`+`source` UTF-8 character windows across every query plan (capped via `max_spans_per_item`).
- **Zero-Router `QueryPlan::EvidencePack` (`fast` vs. `verified`):** Single structured call combining hybrid/text recall, bounded 1–2 hop graph expansion, `props`/`layers`/`as_of` filtering, verbatim `source_spans`, and optional Judge relevance gating with honest `none_relevant` abstention.
- **Deterministic Graph Traversal (`SymbolicKind::Traverse`):** 0-LLM / 0-Judge BFS traversal (`neighborhood`, `reachable`, `path_between`) supporting `start_ids`/`start_slugs`, `target_ids`/`target_slugs`, `direction`, `rel_labels`, `layers`, `stop_layers`, `as_of`, `include_tentative`, and hard `max_nodes`/`max_edges` safety caps on both SQLite and PostgreSQL.
- **Layer-vs-Layer Conflict Audit (`QueryPlan::CrossLayerContradictions`):** Audits candidate `source_layers` against authoritative `reference_layers` (respecting `as_of`, edge pairs and claim overlap), automatically skips broad non-exclusive relations unless explicitly whitelisted in `rel_labels`, and runs read-only by default (`record: false`).
- **Bounded-Parallel Claim Batches (`QueryPlan::BatchAtomicClaims`) & `props` Filters:** Evaluates up to 200 atomic positive claims (plain strings or `{"id","claim"}` objects) with bounded concurrency and clean per-claim subgraph context; adds `props: Vec<PropCondition>` filtering to `UniversalCheck` and `ListMatching`.
- **Declarative Batch Invariants (`SymbolicKind::CheckInvariants`):** Evaluates a list of `InvariantRule`s (`kinds`, `layers`, `slug_prefix`, `props`, `require_relation`, `require_props`) in one deterministic 0-LLM / 0-Judge pass with per-rule violation reports.
- **Deterministic Bi-Temporal Version Sync (`Epistia::diff_upsert_source` + `DiffReport`):** 0-LLM / 0-Judge structured source versioning in `epistia` core — SHA-256 no-op on identical payloads, 0 embedder calls on unchanged or props-only nodes, relation reuse, automatic bi-temporal supersession (`status = 'superseded'`, `valid_until = effective_at`) of removed/changed sole-source edges, and a structured `DiffReport` (`affected_node_ids`, `added_edge_ids`, `superseded_edge_ids`).
- **MCP (`epistia_ask`) & CLI (`epistia-ask`):** Exposed `include_source_spans`, `max_spans_per_item`, and all 11 `QueryPlan` variants.

### Documentation Rewrite (`774cf15`, `3899888`, `8a1ea14`)
- Rewrote [README.md](README.md), [GUIDE.md](GUIDE.md), all 7 crate READMEs, and `docs/*.md` for clear human-first onboarding, adding [docs/getting-started.md](docs/getting-started.md), [docs/knowledge-graph.md](docs/knowledge-graph.md), [docs/providers.md](docs/providers.md), and [docs/configuration.md](docs/configuration.md) (complete annotated YAML schema, 7 copy-paste recipes, and all environment variables).

### Upgrade Notes
- **100% SQLite & PostgreSQL Schema v9 compatible** — existing `.db` files and PostgreSQL databases upgrade seamlessly without any data migration.
- **Chat-LLM Judge removed:** If any config previously used `judge.provider: openai`, switch to `provider: gemini` (`gemini-decision-1`), `provider: systemone` (System One Jev), or local `kev` on Ollama.

---

## Release v0.1.0 (2026-12-07) — Epistia Public Launch Readiness, PostgreSQL + `pgvector`, Studio Settings & Universal Judge

Release range: `4bb9593..develop` (`0063400`, `ceec082`, `beea5ac`).

### Full Rebrand to **Epistia** (`beea5ac`)
- Renamed the project, workspace crates, binaries, Rust facade (`Epistia`), environment variables (`EPISTIA_*`), config files (`epistia.yaml` / `epistia.toml`), MCP tools (`epistia_*`), MCP resources (`epistia://...`), and **Epistia Studio** UI cleanly to **Epistia** (`https://github.com/epistemic-engine/epistia`).
- Added [docs/why-epistia.md](docs/why-epistia.md) explaining the *epistēmē* vs. *doxa* philosophy and naming conventions.
- Existing SQLite `.db` files remain **100% binary-compatible** (no SQLite table or column names changed).

### PostgreSQL 17 + `pgvector` Backend (`PostgresStore`, `ceec082`)
- Added a full native async **`PostgresStore`** behind optional Cargo feature `postgres` (`epistia`, `epistia-view`, `epistia-mcp`), implementing all **127 `GraphStore`** and **17 `AppStore`** methods on top of `tokio-postgres`, `deadpool-postgres`, and `pgvector`.
- **Schema v9 PostgreSQL DDL (`epistia/src/store/postgres/schema.sql`):** idempotent bootstrap with `CREATE EXTENSION IF NOT EXISTS vector`, generated language-neutral `'simple'` `tsvector` + GIN full-text index, lazy `node_vec` with `pgvector` HNSW cosine index, native `JSONB` `node.props` + GIN, partial unique slug index (`WHERE slug IS NOT NULL AND deleted_at IS NULL`), PL/pgSQL integrity triggers, and isolated `app_*` tables (`FOR UPDATE` monotonic thread `seq`, RFC 7396 `patch_message_meta`, atomic Undo/Redo).
- Configured seamlessly via `Epistia::builder().postgres(dsn)`, `EPISTIA_POSTGRES`, or `store.postgres` in YAML.
- Added shared behavioral parity suite (`epistia/tests/store_parity.rs`) verified live against both SQLite and `pgvector/pgvector:pg17`, wired into GitHub Actions CI (`postgres` job).

### Multilingual Ingest, Epistia Studio Settings & Open-Source Polish (`0063400`)
- **Epistia Studio Settings UI & Live Connection Tester:**
  - Added `GET /api/config` (never echoes plaintext secrets or PostgreSQL passwords; preserves `${ENV_VAR}` references), `--allow-debug`-gated `POST /api/config` (atomic YAML write + live hot-reload), and `POST /api/config/test` (live connectivity probe + `/v1/models` & `/api/tags` discovery for Embedder, Judge — System One Jev / open Kev on Ollama — LLM, Docling, and PostgreSQL + `pgvector`).
  - Added interactive `SettingsPanel.svelte` with 1-click presets (*Local Ollama + Kev (Zero-Key)* and *System One Jev + OpenRouter Cloud*).
- **1-Command Studio Demo (`epistia-view --demo`):** Boots an in-memory multi-layer graph pre-populated with bi-temporal edges, corroboration, isolated `AppStore` documents/threads/audit history, and Trash items.
- **Multilingual Ingest & Search:** Expanded `detect_document_language` to 15 auto-detected languages (9 European Latin-script + Japanese, Chinese, Korean, Russian, Ukrainian, Arabic), added `--language` / `IngestOpts.language`, language detection in operational memory notes, and multilingual FTS stopwords.
- **Open-Source Hygiene, Documentation & CI/CD:**
  - Removed all hardcoded LAN/homelab defaults (now standard `http://127.0.0.1:11434` / `qwen3:8b`).
  - Added Apache-2.0 `LICENSE`, `CONTRIBUTING.md`, `SECURITY.md`, GitHub issue templates, `.github/workflows/ci.yml` (Studio build, Rust check/test/quickstart/rustdoc, PostgreSQL 17 + `pgvector` parity), and `.github/workflows/release.yml` (cross-platform release tarballs).
  - Wrote dedicated `README.md` guides for all 7 crates and 6 deep-dive docs under `docs/` (`why-epistia.md`, `architecture.md`, `epistemics.md`, `ingestion-and-languages.md`, `mcp-setup.md`, `studio-api.md`).

### Upgrade & Migration Notes
- **Breaking rename:** Update Cargo dependencies (`epistia`), Rust imports (`epistia::Epistia`), binaries (`epistia-*`), env vars (`EPISTIA_*`), config filenames (`epistia.yaml`), and MCP tool/resource names (`epistia_*`, `epistia://`).
- **Existing SQLite `.db` files:** Open directly with `epistia` — no data migration needed.
- **Enabling PostgreSQL:** Build with `--features postgres` (e.g., `cargo build --release --workspace --features epistia/postgres,epistia-view/postgres,epistia-mcp/postgres`).
