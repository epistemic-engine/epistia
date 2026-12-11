# Full-Corpus 5-Paper Meta-Evaluation (`20-Test Bench`)

This directory contains the 20-query end-to-end Open-World evaluation suite ([`bench_20_tests.py`](bench_20_tests.py)) reported in **Table 4** of the Epistia preprint (*Full-Corpus Meta-Evaluation Across Four End-to-End Builds on the 5 Canonical GraphRAG/Memory Papers*).

## Corpus

The five source papers (212 KB Markdown converted from the arXiv PDFs):
1. `arXiv:2404.16130` — GraphRAG (Edge et al., 2024)
2. `arXiv:2405.14831` — HippoRAG (Gutiérrez et al., 2024)
3. `arXiv:2410.05779` — LightRAG (Guo et al., 2024)
4. `arXiv:2501.13956` — Zep / Graphiti (Rasmussen et al., 2025)
5. `arXiv:2504.19413` — Mem0 / Mem0g (Chhikara et al., 2025)

## Query Categories (`T01`–`T20`)

| Group | IDs | What is Tested |
|---|---|---|
| **A. Choice (Unique)** | `T01`–`T04` | Unique-winner retrieval choice (`GraphRAG`, `HippoRAG`, `LightRAG`, `Mem0`) |
| **B. Honest Uncertainty** | `T05`–`T08` | Absent technologies (`Quantum Annealing`, `Apache Cassandra`) and multi-winner overlap (`LOCOMO`, `GPT-4o-mini`) |
| **C. Atomic Claims** | `T09`–`T12` | Grounded positive claims vs. adversarial cross-paper swaps (`HippoRAG + Neo4j`, `GraphRAG + PPR`) |
| **D. Multilingual Open-World** | `T13`–`T16` | Free-text Dutch negated questions separating `refuted` counterexamples from `open_world_unproven` absences |
| **E. Symbolic & Quantifiers** | `T17`–`T20` | Deterministic 0-LLM SQL checks (`shared_targets`, `missing_relation`, ~3 ms) and batched existential/universal checks |

## Running Against a Built Graph

```bash
# 1. Ingest the 5 papers with epistia-ingest into a SQLite database (namespace: graphrag)
# 2. Run the 20-query end-to-end suite:
python3 benchmarks/meta_eval_5papers/bench_20_tests.py \
  --db path/to/graphrag5.db \
  --namespace graphrag \
  --out results_bench20.json
```
