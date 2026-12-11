# `epistia-ingest` — Graph-Aware Incremental Markdown Ingestion

`epistia-ingest` absorbs Markdown documents and free-text operational memory notes into an Epistia knowledge graph without fragmenting knowledge into an isolated RAG chunk store.

## Pipeline Overview

1. **Deterministic Intake & Structure-First CSV/JSON/XML (`structured/`):** `detect_input_kind` routes `.csv`, `.tsv`, `.json`, and `.xml` directly to `ingest_structured` (0 LLM calls, bypassing Docling) backed by `Epistia::diff_upsert_source` — preserving typed columns, European/ISO decimals, provisional markers (`2026*`), preamble/footnotes, JSON paths, XML XPaths/attributes, and `id`/`idref` links in `layer = "base"` + `node.props` (auto-grouping dimension tables into `record_group` nodes and overflowing tables `> max_graph_records` to `epistia::app`). Optional Layer-2 `--evaluate dataset|auto` runs 1 compact dataset overview + footnote caveats for tabular data, or Judge-triaged selective extraction for `narrative` XML/JSON sections.
2. **Table-Safe Logical Reading Units (`units.rs`):** Short Markdown documents are read in a single pass; long papers/books are split on `#`/`##` heading boundaries (with optional embedding-guided semantic boundary refinement). Oversized Markdown tables split strictly on row/group boundaries while repeating the exact table header + separator on every continuation part and propagating table footnotes via `prev_context`.
3. **Automatic Language Detection & Fidelity:** Zero-dependency detection covers **9 European Latin-script languages** (English, Dutch, German, French, Spanish, Italian, Portuguese, Polish, Swedish) plus **6 non-Latin Unicode scripts** (Japanese, Chinese, Korean, Russian, Ukrainian, Arabic) — or pin an explicit language with `--language <lang>`.
4. **3-Track Graph-Context Selector (`context.rs`):** Before each unit is extracted, Epistia pulls relevant existing nodes and 1-hop edges via lexical label scan, multi-anchor hybrid recall, and previous-unit working memory so each section and document builds cleanly on what is already known.
5. **Quote-Anchored Provenance & Atomic Persistence:** Extracted claims carry verbatim quotes matched back to exact character spans in the source document (`mention` spans + `edge.evidence`).
6. **Post-Ingest Verification & Sensemaking:** Optional `--entail` (judge verification against source spans), `--check-contradictions`, `--link-variants`, `--cluster-relations`, and `--build-summaries` (verified 2-level Louvain community summaries overlay).
7. **Optional 3-Tier Epistemic Triage & Per-Node Materialization (`triage.rs`, `materialize.rs`):** Eager ingestion remains the default; callers working on large corpora can optionally partition `base` nodes into `eager` / `deferred` (`Gate::BelowMargin`) / `out_of_scope` via `triage_nodes_with_progress` (`TriageMode::{Lazy, Conservative, Eager}`), promote nodes at 0 LLM/embedder cost via `promote_nodes`, and deepen any mix of text nodes and structured roots on isolated per-node URIs (`epistia://materialize/{target_layer}/{node_id}`) via `materialize_nodes_with_progress` with SHA-256 skip, `derived_from` provenance, and surgical P1/P4 entailment.

## CLI Usage

```bash
# Deterministic 0-LLM structured ingest for CSV, TSV, JSON, or XML
epistia-ingest ./graph.db ./rates.csv --namespace stats --reference-date 2026-01-01

# Structured ingest + selective Layer-2 semantic evaluation (dataset overview / narrative XML)
epistia-ingest ./graph.db ./regulation.xml --evaluate auto --semantic-layer knowledge --entail

# Ingest a single Markdown file or directory incrementally
epistia-ingest ./graph.db ./docs/ --namespace project --entail --check-contradictions

# Incremental v1 -> v2 document update (diffs sections, supersedes removed/changed edges)
epistia-ingest ./graph.db ./spec-v2.md --update --entail

# Force explicit extraction language (default: auto-detect)
epistia-ingest ./graph.db ./document.md --language nl --passes 2

# Absorb a single operational memory note
epistia-ingest ./graph.db --note "Primary DB migrated to PG-17 starting today." --entail

# Build or incrementally refresh the 2-level Louvain 'summaries' overlay layer
epistia-ingest ./graph.db --build-summaries
```

## Library Usage

```rust
use epistia::Epistia;
use epistia_ingest::{build_llm, ingest_document, IngestOpts, LlmConfig};

let c = Epistia::configured().await?;
let (cfg, fb, cd) = LlmConfig::load_with_fallback(Some(std::path::Path::new("./graph.db")), c.active_profile());
let llm = build_llm(cfg, fb, cd)?;

let mut opts = IngestOpts::default();
opts.language = Some("auto".into());
opts.layer = "base".into();

let report = ingest_document(&c, llm.as_ref(), "file://spec.md", "Spec", "# Spec\n...", &opts).await?;
```

See [docs/ingestion-and-languages.md](../docs/ingestion-and-languages.md) for the full language & format support matrix.
