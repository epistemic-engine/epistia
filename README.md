# Epistia

[![CI](https://github.com/epistemic-engine/epistia/actions/workflows/ci.yml/badge.svg)](https://github.com/epistemic-engine/epistia/actions/workflows/ci.yml)
[![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25090813.svg)](https://doi.org/10.5281/zenodo.25090813)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE)

**Epistia** is a local-first **verified-claim knowledge graph and application-state engine** written in Rust.

> **About this project:** Epistia is a personal project I built as a reusable foundation for my own AI applications — including the built-in **MCP server** for long-term agent memory, legal/policy and document analysis tools, and custom domain apps. It is open-source (Apache-2.0) and shared in case others find the engine, architecture, or ideas useful, while keeping in mind that it is maintained by one person and continues to evolve around real projects.

Rather than trying to be a general-purpose consumer chat memory or a drop-in GraphRAG replacement, Epistia is designed as a **structured layer for verified claims**: every assertion can carry an explicit status, exact source character spans, a verification probability, an auditable decision record, two time axes, and overlay layer isolation — all in **one portable SQLite file** (or an optional **PostgreSQL 17 + `pgvector`** server).

Most importantly, Epistia is built to **say "I'm not sure" instead of hallucinating**: it separates *verification* from *text generation*, distinguishes *"not proven in the graph"* from *"explicitly refuted"*, and tracks conflicting sources openly instead of silently overwriting them.

---

## Try It in 10 Seconds

Launch **Epistia Studio** with a built-in interactive demo graph (no API keys, no external database, no setup required):

```bash
cargo build --release -p epistia-view
./target/release/epistia-view --demo
# Open http://127.0.0.1:8090 in your browser
```

Explore multi-layer graphs, time-travel snapshots, source citations, isolated App State (Documents, Chat Threads, Audit Undo/Redo, Trash), and live provider settings right in your browser:

![Epistia Studio — Interactive Multi-Layer Knowledge Graph & Inspector](./docs/images/studio-explore.png)

<details>
<summary>More Epistia Studio screenshots (Isolated App State &amp; Undo/Redo · Live Provider Settings)</summary>

#### Isolated App State, Audit Timeline & Transactional Undo/Redo
![Epistia Studio — Isolated App State, Audit Log & Undo/Redo](./docs/images/studio-app-state.png)

#### Live Provider Settings (Ollama + Kev, Google Gemini, OpenRouter, Anthropic, PostgreSQL + pgvector)
![Epistia Studio — Live Server & Provider Settings](./docs/images/studio-settings.png)

</details>

---

## The Problem: Why Not Just Vector RAG or a Plain Graph DB?

| Problem in Typical AI Systems | What Usually Happens | How Epistia Handles It |
|---|---|---|
| **Missing evidence** | Vector search always returns top-k chunks; the LLM invents a confident "yes" or "no". | Returns explicit verdicts: `no_evidence`, `open_world_unproven`, or `none_relevant`. |
| **Contradictory documents** | One chunk randomly wins the similarity score; the conflict disappears silently. | Detects and records contradictions explicitly (`conflicting`), surfacing both sides and their sources. |
| **Facts that change over time** | Old and new versions mix in the vector index, or old facts are overwritten and lost. | Every fact has real-world validity (`valid_from` / `valid_until`). Query what is true *today* or `as_of` any past date. |
| **LLM-invented relationships** | Extracted graph edges are blindly trusted even when the text doesn't support them. | Every extracted edge starts `proposed` and is verified against exact verbatim source spans before promotion. |
| **Messy app state vs. knowledge** | Chat logs, UI drafts, and audit logs pollute search results and embeddings. | Dedicated `app_*` tables (`epistia::app`) keep app documents, chat threads, and Undo/Redo strictly isolated from graph search. |
| **Heavy infrastructure** | Requires Neo4j + a vector DB + a relational DB + sync scripts. | Single embedded SQLite file by default (full-text + vectors + graph + app state), or one PostgreSQL + `pgvector` database. |

---

## What Makes Epistia Different

### 1. Verification Separated from Text Generation
In Epistia, a generative LLM may *propose* entities, draft summaries, or translate a user's question into a query — but it is **never** the source of truth. Verification is performed by a separate, calibrated single-forward-pass **decision model** (`0` generated output tokens) — **Google's `gemini-decision-1`** (free tier via Google AI Studio), **System One's Jev** (OpenRouter), or an open-weights local alternative such as **Kev** (from HuggingFace, running on local **Ollama**). It scores claims against verbatim source text, always includes an explicit `"none of the above"` option, enforces a confidence margin gate, and logs every decision with its probability and input snapshot so any verdict can be audited and replayed later.

> **Important nuance:** In Epistia, `confirmed` means **supported by the cited source text** — not automatically *objectively true*. A flawed document can still entail a claim; source authority is modeled explicitly by separating authoritative documents (e.g., a `readonly` statutory or reference layer) from commentary or draft overlay layers.

### 2. Honest Uncertainty & Open-World Semantics
If the graph contains no evidence that *"Server A runs Redis"*, that does **not** prove Server A doesn't run Redis — it only means the graph doesn't know. Epistia distinguishes clearly between:
- **`confident` / `supported`** — supported by cited evidence above the confidence margin
- **`refuted` / `counterexample_found`** — directly contradicted by cited evidence
- **`open_world_unproven` / `no_evidence` / `none_relevant`** — not proven in the known graph
- **`uncertain`** — evidence is too weak or split too closely between candidates
- **`conflicting`** — two cited sources actively contradict each other

Tentative (borderline) edges participate with reduced weight during graph traversal and automatically cap the certainty of any conclusion that depends on them.

### 3. Verifiable Provenance & Multi-Source Corroboration
Facts are anchored to exact character spans in their source documents. When multiple independent sources support the same relationship (even using synonymous relation phrasing), Epistia attaches each source's evidence independently and combines them mathematically via damped log-odds — strengthening well-corroborated facts while never inflating weak or negative evidence.

### 4. Stackable Overlay Layers & Strict Visibility Isolation
Every node and edge belongs to a named **layer** (default: `base`). You can stack interpretation layers, domain rules, draft proposals, or verified community summaries on top of untouched source documents, with first-class cross-layer edges and optional `readonly` protection.

Because layer filtering is enforced directly at the SQL query level, you can also guarantee strict **information barriers** — for example, a *"four-eyes"* validation workflow where an independent reviewer or test-generation agent can read source documents and domain specs while being physically unable to see the implementation or rules layer.

### 5. Full Bi-Temporal Truth (`as_of` × `known_at`) & Incremental Document Updates
Both nodes and edges track two independent time axes: **real-world validity** (`[valid_from, valid_until)` via `as_of`) and **append-only transaction/system history** (`node_version` & `edge_history` via `known_at`).
- Ask `as_of: "2024-06-01"` to inspect what we *currently* know was true on that date (including retroactively entered facts), or add `known_at: "2024-06-01T12:00:00Z"` to reconstruct exactly what the system knew *at that moment*.
- When updating a document (`v1 → v2`), Epistia diffs sections by heading: unchanged sections are skipped (**zero LLM calls**), removed or altered facts are closed with a `valid_until` timestamp (`superseded`) instead of deleted, and new facts take effect cleanly from the new effective date.

### 6. Knowledge Graph + Isolated App State in One Engine (Schema v10 — SQLite or PostgreSQL)
- **Zero-config local mode:** One portable `.db` file bundling SQLite + multilingual FTS5 (`unicode61 remove_diacritics 2`) + `sqlite-vec` vector search + a traveling `<name>.db.yaml` provider config.
- **Multi-user server mode (`--features postgres`):** Drop-in **PostgreSQL 17 + `pgvector`** backend implementing the exact same `GraphStore` and `AppStore` traits (native `tsvector` + GIN, `pgvector` HNSW, `JSONB` property queries, full Schema v10 parity).
- **Clean structured metadata (`node.props` & qualified `edge.props`):** Store IDs, statuses, dates, and edge qualifiers (dataset, metric, scope) strictly outside the prose `body`, full-text index, and embeddings — updating metadata triggers **zero embedder calls**.
- **Reversible entity aliasing (`node_alias`):** Cross-document deduplication links source-specific nodes to a canonical node without rewriting raw edges, so any merge can be reversed cleanly via `unalias_node`.
- **Built-in application backbone (`epistia::app`):** Structured app documents, persistent AI chat threads, first-class soft-delete/Trash, atomic multi-op batches (`apply_batch`), and an append-only audit log with transactional **Undo/Redo** — completely isolated from graph recall and reasoning.

### 7. Structured, Graph & Summary Querying (Offline-Safe)
`epistia-ask` combines hybrid search (BM25 + vector cosine), multi-hop graph walks, Personalized PageRank, exact SQL checks (counts, shared targets, missing relations, structured property filters, and lightweight graph completeness invariants), counterexample searches, and hierarchical **Louvain community summaries** verified sentence-by-sentence by the judge.

And if you run **completely offline** without an LLM, embedder, or judge, Epistia still works cleanly as a fast local knowledge graph, full-text search, traversal, and SQL engine.

---

## Where Epistia Fits Best (and Honest Trade-Offs)

Epistia is strongest in domains where **being confidently wrong is costly** and **traceability matters**:
- **Legal, regulatory, and policy analysis** (separating authoritative statutes in a `readonly` base layer from interpretations, rules, and impact trails)
- **Compliance and audit workflows** (exact quote spans, replayable judge decisions, and full bi-temporal history)
- **Technical and scientific literature synthesis** (surfacing conflicting findings and scope nuances rather than averaging them away)
- **Operational agent memory via MCP** (where *"I don't know"* and *"these two notes conflict"* are far more useful than a confident guess)

**Honest limitations to keep in mind:**
- **Not a consumer chat-memory benchmark chase:** For casual conversational chat memory, simpler tools like Mem0 or Zep prioritize speed and low ceremony. Epistia trades some simplicity for strict provenance, explicit abstention, and auditability.
- **Verification cannot fix missed extraction or retrieval:** Epistia prevents false certainty on what it retrieves, but recall quality still depends on good document ingestion and search.
- **Domain calibration matters:** Default thresholds (`margin = 0.20`, `alpha = 0.70`) are sensible engineering defaults, not universal guarantees — measure calibration on a small domain sample when deploying to specialized corpora (such as legislation).
- **Small decision-model ecosystem:** Calibrated single-pass verification currently relies on a narrow class of models (`gemini-decision-1`, System One Jev, local Kev on Ollama). Without a judge configured, Epistia still runs cleanly as a deterministic bi-temporal knowledge graph and SQL/FTS5 store.
- **Flexible relations over formal OWL:** Relations are free-text nodes with synonym clustering and deterministic `check_invariants` rules rather than a formal RDF/OWL ontology reasoner.

---

## Inside the Knowledge Graph

At its core, Epistia models knowledge with five clean primitives:

```mermaid
flowchart LR
    subgraph L2["Overlay Layer: analysis / rules (writable)"]
        R1["Rule: Tax Rate 2026\nprops: {status: draft}"]
    end
    subgraph L1["Base Layer: source documents (readonly)"]
        S1["Policy Document v2\n(verbatim source spans)"]
        E1["Solar Credit"]
        E2["15% Rate"]
    end
    subgraph APP["Isolated App State (never in graph search)"]
        D1["Documents & Threads"]
        A1["Audit Log + Undo/Redo"]
    end

    R1 -- "derived_from (cross-layer)" --> E1
    E1 -- "has_rate [valid_from: 2026-01-01]\nconfirmed · 2 sources" --> E2
    E1 -. "mentioned_in [chars 142..210]" .-> S1
```

1. **Nodes** (`UUIDv7` + optional unique `slug` + prose `body` + structured `props` JSON + bi-temporal `valid_from`/`valid_until` & `node_version` history): represent topics, claims, documents, or custom domain types — plus first-class `relation` nodes and reversible `node_alias` links.
2. **Edges** (probabilistic, qualified & bi-temporal): connect any two nodes via a `relation` node, carrying structured `edge.props`, a 5-state lifecycle status (`proposed`, `tentative`, `confirmed`, `rejected`, `superseded`), validity window (`valid_from` / `valid_until`), append-only `edge_history`, and per-source evidence rows (`edge_evidence`).
3. **Layers**: partition nodes and edges into stackable planes (`base`, `summaries`, or any custom layers) with optional `readonly` protection and SQL-level visibility scoping.
4. **Sources & Decisions**: store raw document provenance (`source` + character-offset `mention` spans) and replayable judge records (`decision`) so every score can be explained on demand.
5. **App State (`epistia::app`)**: stores application documents, chat threads, and atomic Undo/Redo audit snapshots in separate `app_*` tables inside the same database.

> Read the full deep-dive with concrete walkthroughs in **[docs/knowledge-graph.md](./docs/knowledge-graph.md)**.

---

## Three Ways to Use Epistia

### 1. Persistent Memory for AI Agents (MCP Server)
Give Claude Code, Claude Desktop, Cursor, or Antigravity honest, verifiable long-term memory across projects:

```bash
cargo build --release -p epistia-mcp
claude mcp add epistia -- ./target/release/epistia-mcp --db-dir ~/.epistia
```

Agents automatically get **13 annotated tools** (`epistia_briefing`, `epistia_state`, `epistia_ingest`, `epistia_recall`, `epistia_remember`, `epistia_ask`, `epistia_check_claim`, `epistia_reason`, `epistia_explain_uncertainty`, `epistia_resolve`, `epistia_layers`, `epistia_workspace`, `epistia_open_view`), **4 MCP Prompts** (`briefing`, `record_adr`, `preflight_refactor`, `session_handoff`), stateless per-call `db`/`namespace` routing, Streamable HTTP (`--http`), and built-in self-documenting MCP guides (`epistia://guide`).
See **[docs/mcp-setup.md](./docs/mcp-setup.md)**.

### 2. Document & Structured Data Knowledge Base + Visual Inspector (CLI + Studio)
Convert PDFs/DOCX/HTML to Markdown, ingest structured CSV/TSV/JSON/XML datasets losslessly (0 LLM calls), update documents incrementally with conflict detection, query with time-travel, and inspect visually:

```bash
# Convert a PDF and ingest into a local knowledge graph (table-safe Markdown splitting)
epistia-convert report.pdf -o report.md
epistia-ingest knowledge.db report.md --entail --check-contradictions

# Ingest structured CSV/TSV/JSON/XML deterministically (0 LLM calls; optional --evaluate dataset|auto)
epistia-ingest knowledge.db metrics.csv --evaluate dataset

# Later: ingest v2 — skips unchanged sections, closes outdated facts bi-temporally
epistia-ingest knowledge.db report-v2.md --update --reference-date 2026-01-01 --entail

# Ask a question (or inspect visually in Epistia Studio)
epistia-ask knowledge.db --narrate "Which services changed between 2025 and 2026?"
epistia-view knowledge.db --allow-debug
```

### 3. Embedded Engine in Your Own Application (Rust, Python SDK, or HTTP API)
Embed Epistia directly in Rust (~10 lines, zero external daemon), use the zero-dependency **Python SDK** (`python/`), or drive it over HTTP via `epistia-view`:

```python
from epistia import Edge, Epistia, Node, PropFilter

with Epistia("./knowledge.db", namespace="demo") as kg:
    kg.remember(
        nodes=[Node("topic", "PostgreSQL", "Primary relational database for billing.", props={"port": 5432})],
        source_uri="docs/arch.md",
    )
    pack = kg.evidence_pack("billing database", mode="fast", include_source_spans=True)
    nodes = kg.query_nodes(kind="topic", props=[PropFilter("port", "eq", 5432)])
```

```rust
use epistia::{Epistia, Node, RecallOpts};

#[tokio::main]
async fn main() -> epistia::Result<()> {
    // Local SQLite file (or .postgres("postgres://...") with --features postgres)
    let db = Epistia::open("./knowledge.db")?;

    let id = db
        .add_node(
            Node::new("topic", "PostgreSQL", "Primary relational database for billing.")
                .slug("db-postgres")
                .props(serde_json::json!({ "port": 5432, "tier": "production" })),
        )
        .await?;

    let hits = db.recall("billing database", RecallOpts::text_only(5)).await?;
    assert_eq!(hits[0].id, id);
    Ok(())
}
```

Explore the **[Python SDK (`python/README.md`)](./python/README.md)** (zero external dependencies, local persistent stdio + remote Streamable HTTP MCP, runnable examples in `python/examples/`), the full runnable Rust cookbook in **[examples/README.md](./examples/README.md)** (6 offline examples covering overlay layers & bi-temporal time-travel, isolated `epistia::app` Undo/Redo & chat threads, 0-LLM CSV/JSON/XML ingest, neuro-symbolic `epistia-ask` & Open-World queries, 3-tier lazy materialization, and embedding Epistia Studio inside Axum), the standalone ~10-line [examples/quickstart](./examples/quickstart), or the HTTP API reference in **[docs/studio-api.md](./docs/studio-api.md)**.

---

## Documentation Map

Start here depending on what you want to do:

| Guide | What You Will Learn |
|---|---|
| **[Getting Started](./docs/getting-started.md)** | Step-by-step walkthrough: Studio demo, first graph, Ollama/cloud setup, PostgreSQL |
| **[Providers & Models](./docs/providers.md)** | OpenAI, Google Gemini, Anthropic Claude, Voyage AI, OpenRouter, Ollama & Kev/Jev |
| **[YAML Configuration](./docs/configuration.md)** | Complete annotated YAML schema, merge order, copy-paste examples & env vars (for humans & AI agents) |
| **[Core Knowledge Graph](./docs/knowledge-graph.md)** | Deep-dive into nodes, edges, layers, time-travel, corroboration, impact analysis & app state |
| **[Epistemic Reasoning & Judges](./docs/epistemics.md)** | How verification, margin gates, Open-World answers, and System One vs. LLM judges work |
| **[Why Epistia?](./docs/why-epistia.md)** | Philosophy behind *epistēmē* vs. *doxa* and design principles |
| **[MCP Setup Guide](./docs/mcp-setup.md)** | Connect Epistia to Claude Code, Claude Desktop, Cursor, or Antigravity |
| **[Ingestion & Languages](./docs/ingestion-and-languages.md)** | Incremental `v1 → v2` updates, operational memory, and 15 supported natural languages |
| **[Architecture & Storage](./docs/architecture.md)** | SQLite vs. PostgreSQL 17 + `pgvector`, `GraphStore` vs. `AppStore`, config precedence |
| **[Python SDK](./python/README.md)** | Zero-dependency Python 3.10+ client (`pip install -e python/`), local stdio & Streamable HTTP MCP |
| **[Studio HTTP API](./docs/studio-api.md)** | Full REST API reference for Python, TypeScript, and non-Rust clients |
| **[Operational Reference (GUIDE.md)](./GUIDE.md)** | Complete capability/prerequisite matrix, query plans, and operational guardrails |

---

## Workspace Modules (7 Crates, 6 Binaries)

| Crate | Binary | Role | README |
|---|---|---|---|
| `epistia` | *(library)* | Core graph engine (`SqliteStore` + optional `PostgresStore`), hybrid search, traversal, Louvain, judges, `epistia::app` | [epistia/README.md](./epistia/README.md) |
| `epistia-ingest` | `epistia-ingest` | Structure-First CSV/JSON/XML ingest, optional 3-tier lazy triage & per-node materialization, table-safe Markdown ingestion, `v1 → v2` diff updates, dual-mode memory, verified community summaries | [ingestion/README.md](./ingestion/README.md) |
| `epistia-ask` | `epistia-ask` | Neuro-symbolic query router & executor (11 typed query plans, verbatim source spans, `EvidencePack` parent context & lazy candidate surfacing, optional narration) | [ask/README.md](./ask/README.md) |
| `epistia-mcp` | `epistia-mcp` | Model Context Protocol (MCP) stdio server managing multi-project memory databases | [mcp/README.md](./mcp/README.md) |
| `epistia-view` | `epistia-view` | **Epistia Studio** — embeddable HTTP REST API & Svelte 5 visual graph/settings inspector | [view/README.md](./view/README.md) |
| `epistia-manage` | `epistia-manage` | Read-only graph diagnostics, relation tag clustering, and recall/MRR quality checks | [manage/README.md](./manage/README.md) |
| `epistia-convert` | `epistia-convert` | PDF, DOCX, and HTML to Markdown converter (Docling Serve + pure-Rust HTML fallback) | [convert/README.md](./convert/README.md) |

---

## Build & Test

```bash
# Run all offline tests across all 7 workspace crates (bundled SQLite + sqlite-vec)
cargo test --workspace

# Run the Python SDK end-to-end test suite (100% offline, stdio + Streamable HTTP)
cargo build -p epistia-mcp
PYTHONPATH=python/src python3 -m unittest discover -s python/tests -v

# Build all release binaries (default SQLite only)
cargo build --release --workspace

# Build with optional PostgreSQL 17 + pgvector support enabled
cargo build --release --workspace --features epistia/postgres,epistia-view/postgres,epistia-mcp/postgres
```

---

## Research Preprint & Citation

Epistia's architectural separation between language generation and calibrated decision models — along with empirical evaluations across decision models, generative chat judges, and local NLI cross-encoders on **Epistia-DecisionEval-v1.0**, **SciFact Dev**, **LoCoMo-Adversarial**, and a 5-paper end-to-end case study — is documented in the accompanying preprint:

- **Preprint (Zenodo, v2):** [https://doi.org/10.5281/zenodo.25150985](https://doi.org/10.5281/zenodo.25150985) (concept DOI for latest version: [10.5281/zenodo.25090813](https://doi.org/10.5281/zenodo.25090813); v1 archived at [10.5281/zenodo.25090814](https://doi.org/10.5281/zenodo.25090814))
- **Manuscript & Reproducibility:** [`paper/main.pdf`](./paper/main.pdf) · [`paper/README.md`](./paper/README.md) · [`benchmarks/`](./benchmarks/)

```bibtex
@misc{tenbosch2026epistia,
  author       = {ten Bosch, Friso},
  title        = {Calibrated Decision Models for Edge Verification, Retrieval, and Open-World Claim Evaluation in Knowledge Graphs},
  year         = {2026},
  month        = dec,
  version      = {v2},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25150985},
  url          = {https://doi.org/10.5281/zenodo.25150985}
}
```

---

Licensed under the [Apache License 2.0](./LICENSE). Contributions are welcome — see [CONTRIBUTING.md](./CONTRIBUTING.md).
