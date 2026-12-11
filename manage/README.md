# `epistia-manage` — Graph Lifecycle, Tagging & Quality Measurement

`epistia-manage` provides offline-first maintenance, relation vocabulary governance, usage-based forgetting diagnostics, and recall/MRR evaluation gates for Epistia databases.

## Capabilities

- **`report` (read-only, 0 model calls):** detects near-duplicate relation clusters (cosine similarity), reports relation tag coverage, and ranks nodes by recall/traversal/judge usage.
- **`tags` / `induce`:** near-line judge-gated relation tag assignment and canonical tag induction (`kind = 'label'`) for tag-aware SQL & Ask queries.
- **`measure`:** computes Recall@K and MRR against golden query sets so schema, chunking, or embedding changes are backed by evidence.
- **`forget` / usage diagnostics:** surfaces stale or unused nodes/edges with configurable decay parameters without destructive silent deletion.

## CLI Usage

```bash
# Read-only diagnostics (clusters, tag coverage, top usage)
epistia-manage ./graph.db report

# Assign canonical tags to untagged relation nodes
epistia-manage ./graph.db tags

# Evaluate recall & MRR against a benchmark file
epistia-manage ./graph.db measure --queries ./eval.jsonl
```
