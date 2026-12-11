# `epistia-ask` — Neuro-Symbolic Query Router & Open-World Reasoning

`epistia-ask` translates natural-language questions (or direct structured JSON plans) into deterministic SQL graph checks and atomic judge calls — enforcing strict **Open-World semantics** so missing evidence is never fabricated as false or certain.

## Supported Query Plans (`QueryPlan`)

| Plan Kind | Use Case | How It Executes |
|---|---|---|
| `evidence_pack` | Zero-router evidence subgraph + verbatim source spans | `fast`: 0 LLM / 0 Judge recall + k-hop expand; `verified`: Judge-filtered with `none_relevant` |
| `atomic_claim` | Verify one positive statement (`"Service A depends on DB-1"`) | Hybrid recall + binary entailment check |
| `batch_atomic_claims` | Verify up to 200 atomic positive claims in one call | Bounded-parallel focused claim checks (`concurrency` default 4) |
| `choice_question` | Single-winner lookup (`"Which server hosts Postgres?"`) | Hybrid/PPR retrieval + choice judge with explicit `"none"` option |
| `list_matching` | Plural / multi-answer lists (`"Which services use Redis?"`) | Candidate recall (+ optional `props` filter) + per-candidate positive verification |
| `global_summary` | Corpus-wide themes (`"What are the main themes?"`) | Reads verified 2-level Louvain `summaries` overlay layer |
| `negated_claim` | Explicit negation (`"Does Server X not run Redis?"`) | Positive core check → `open_world_unproven`, `supported`, or `refuted` |
| `universal_check` | Universal check (`"Do all VMs expose SSH?"`) | Per-member check (+ optional `props` filter) → `supported_within_known_graph` or `counterexample_found` |
| `counterexample_search` | Negative existential (`"Nothing uses legacy auth"`) | Searches for concrete counterexamples → `counterexample_found` or `open_world_unproven` |
| `cross_layer_contradictions` | Audit candidate layer(s) vs. authoritative reference layer(s) | Smart pair/claim filtering (skips broad non-exclusive relations) + calibrated Judge conflict check |
| `symbolic_check` | Deterministic SQL & traversal (`shared_targets`, `relation_counts`, `missing_relation`, `query_nodes`, `traverse`, `check_invariants`) | 0 LLM / 0 Judge deterministic SQL & BFS traversal + batch invariant rules |

Pass `--source-spans` (or `include_source_spans: true`) on any query plan to attach verbatim `edge_evidence` quotes and `mention`+`source` character slices in `AskResult.source_spans`. On `evidence_pack`, pass `surface_unmaterialized: true` (opt-in; default `false`) to surface strong recalled `deferred`/`pending` `base` hits under `data.unmaterialized_candidates`, and filter out parked items with `props: [{ path: "triage_tier", op: "ne", value: "out_of_scope" }]` (or `op: "not_in"`).

## Honest Epistemic Verdicts

Every query returns a structured `AskResult` separating the formal verdict from optional natural-language narration:
- `confident` / `supported` / `supported_within_known_graph`
- `open_world_unproven` / `none_relevant` / `no_evidence`
- `uncertain` (with candidate probabilities and `p_none`)
- `conflicting` / `refuted` / `counterexample_found`

## CLI Usage

```bash
# Free-text question with optional natural-language narration
epistia-ask ./graph.db "Which services depend on PostgreSQL?" --narrate

# Bi-temporal point-in-time query
epistia-ask ./graph.db "Where did billing run?" --as-of 2025-03-01 --json

# Layer-filtered global corpus summary
epistia-ask ./graph.db "Summarize the architecture themes" --layers base,summaries --narrate
```

See [docs/epistemics.md](../docs/epistemics.md) for how verification, margins, and Open-World semantics work.
