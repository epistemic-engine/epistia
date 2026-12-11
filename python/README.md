# Epistia Python SDK

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

A zero-dependency, typed Python client for [**Epistia**](https://github.com/epistemic-engine/epistia) — the epistemic knowledge graph engine with calibrated decision-model verification, Open-World abstention, bi-temporal overlay layers, lossless structured ingest, and isolated `epistia::app` state.

## Why This Architecture?

The Python SDK talks directly to the compiled Rust `epistia-mcp` engine over a persistent **stdio JSON-RPC 2.0** pipe (sub-millisecond IPC, zero ports, zero native wheel compilation headaches) or connects to a shared remote **`epistia-mcp --http HOST:PORT`** server via Streamable HTTP MCP (`2025-03-26`, with optional Bearer token authentication and SSE progress streaming).

- **Zero external Python runtime dependencies** (pure Python 3.10+ stdlib, PEP 561 `py.typed`).
- **100% offline-capable** for structured graph storage, FTS5 recall, lossless CSV/TSV/JSON/XML ingest, deterministic SQL `query_nodes`, N-hop `traverse`, `check_invariants`, overlay layers, and isolated `epistia::app` handoffs/docs/Undo.
- **Full epistemic parity** when a calibrated decision model (Jev, Gemini Decision, Perplexity, Microsoft, Liquid, or local Kev 9B via Ollama) and/or LLM is configured in `<db>.yaml`: verified `evidence_pack`, 2-question `negated_claim`, `batch_atomic_claims`, `cross_layer_contradictions`, and decision-gated `synthesize_answer=True` (0 generator-LLM calls on abstention).

## Installation

### 1. Install the Epistia Rust engine (`epistia-mcp`)

From the repository root:

```bash
cargo build --release -p epistia-mcp
# Optionally copy to ~/.local/bin (or set EPISTIA_MCP_BIN=/path/to/epistia-mcp):
cp target/release/epistia-mcp ~/.local/bin/
```

### 2. Install the Python package

```bash
pip install -e python/
```

Or run directly from source without installing:

```bash
PYTHONPATH=python/src python3 python/examples/01_quickstart.py
```

## Quickstart

```python
from epistia import Edge, Epistia, Node, PropFilter

with Epistia("project.db", namespace="architecture") as kg:
    # Store structured nodes & bi-temporal edges with verbatim provenance (0 LLM calls)
    kg.remember(
        nodes=[
            Node("service", "Billing API", "Generates invoices and reconciles webhooks.", props={"tier": "critical"}),
            Node("datastore", "PostgreSQL 17", "Primary relational store with pgvector."),
        ],
        edges=[
            Edge(
                src="Billing API",
                rel_label="persists_to",
                dst="PostgreSQL 17",
                valid_from="2025-06-01",
            )
        ],
        source_uri="docs/architecture.md",
        source_text="The Billing API persists all invoices to PostgreSQL 17.",
    )

    # Zero-router EvidencePack with verbatim source spans & node metadata
    pack = kg.evidence_pack("Billing API PostgreSQL", mode="fast", include_source_spans=True)
    print(pack.status, len(pack.seeds), len(pack.source_spans))

    # Decision-gated grounded synthesis: 0 LLM calls when evidence is missing or below margin
    res = kg.evidence_pack("Quantum Flux Capacitor", mode="fast", synthesize_answer=True)
    assert res.synthesis_gated is True
    assert res.synthesized_answer is None

    # Deterministic 0-LLM SQL metadata query
    critical = kg.query_nodes(kind="service", props=[PropFilter("tier", "eq", "critical")])
    print([n["label"] for n in critical.nodes])

    # Isolated session handoff (zero graph pollution) + <5 ms session briefing
    kg.save_handoff("Verified billing persistence layer", next_steps=["Audit failover policy"])
    brief = kg.briefing("Billing API")
    print(brief["latest_handoff"]["summary"])
```

## Connecting to a Shared HTTP Server

Run one `epistia-mcp` daemon for multiple Python scripts, web services, or parallel agent workers:

```bash
epistia-mcp --db-dir ~/.epistia --http 127.0.0.1:8091 --token my-secret-token
```

Connect from Python:

```python
from epistia import Epistia

with Epistia.connect("http://127.0.0.1:8091/mcp", token="my-secret-token") as kg:
    brief = kg.briefing("database migration", db="homelab")
    print(brief)
```

Pass `on_progress=lambda evt: print(evt)` to `Epistia(...)` or `Epistia.connect(...)` to receive live MCP `notifications/progress` events during long ingest/materialization runs.

## API Overview

| Category | Methods |
|---|---|
| **Lifecycle & Workspace** | `Epistia(db, namespace=...)`, `Epistia.connect(url, token=...)`, `briefing()`, `workspace()`, `open_view()` |
| **Write & Ingest** | `remember(nodes, edges, ...)`, `remember_text(text, reference_date=...)`, `ingest_file()`, `ingest_content()` |
| **Retrieval & Verification** | `recall()`, `check_claim()`, `reason()`, `ask(plan=...)`, `explain_uncertainty()` |
| **Zero-Router QueryPlans** | `evidence_pack(..., synthesize_answer=...)`, `negated_claim()`, `batch_atomic_claims()`, `list_matching()`, `global_summary()`, `cross_layer_contradictions()` |
| **Deterministic 0-LLM SQL/BFS** | `query_nodes(..., props=[PropFilter(...)])`, `traverse()`, `check_invariants()` |
| **Overlay Layers & Curation** | `layers()`, `resolve()`, `update_node(merge_props=...)` |
| **Isolated App-State** | `state()`, `save_handoff()`, `get_handoff()`, `put_doc()`, `get_doc()`, `undo()`, `redo()` |
| **Escape Hatch** | `list_tools()`, `call_tool(name, arguments)` |

## Binary Discovery Order

`find_epistia_binary()` checks in order:
1. Explicit `binary="/path/to/epistia-mcp"` argument
2. `EPISTIA_MCP_BIN` environment variable
3. `epistia-mcp` on `PATH`
4. `~/.local/bin/epistia-mcp` and `~/.cargo/bin/epistia-mcp`
5. Workspace builds in `./target/release/epistia-mcp` and `./target/debug/epistia-mcp`

## Running Examples & Tests

```bash
# Build the Rust engine binary once
cargo build -p epistia-mcp

# Run all unit & end-to-end tests (100% offline, stdio + live Streamable HTTP + SSE)
PYTHONPATH=python/src python3 -m unittest discover -s python/tests -v

# Run standalone examples
PYTHONPATH=python/src python3 python/examples/01_quickstart.py
PYTHONPATH=python/src python3 python/examples/02_structured_csv.py
```
