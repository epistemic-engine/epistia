# Epistia-DecisionEval-v1.0 Benchmark

Source-grounded 120-item (+ 25 ablation items = 145 evaluations per model) benchmark evaluating **7 single-forward-pass calibrated decision models** (6 cloud + 1 local 9B Ollama) against **2 native Chat LLM-as-Judge baselines** (`deepseek-chat` and `gemini-3.5-flash-lite`; 9 models / 1,305 total evaluations) on Knowledge Graph verification, retrieval-time candidate selection, Open-World negation, and contradiction detection.

Every source excerpt is verbatim from the 5 canonical GraphRAG & AI-Memory papers:
- Edge et al. (2024), *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (`arXiv:2404.16130`)
- Gutierrez et al. (2024), *HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models* (`arXiv:2405.14831`)
- Guo et al. (2024), *LightRAG: Simple and Fast Retrieval-Augmented Generation* (`arXiv:2410.05779`)
- Rasmussen et al. (2025), *Zep: A Temporal Knowledge Graph Architecture for Agent Memory* (`arXiv:2501.13956`)
- Chhikara et al. (2025), *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory* (`arXiv:2504.19413`)

## Reproducing the Benchmark

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
export GEMINI_API_KEY="..."
export DEEPSEEK_API_KEY="sk-..."
export OLLAMA_URL="http://127.0.0.1:11434"   # optional local kev:9b-nvfp4

# 1. Rebuild dataset.json (already checked in)
python3 benchmarks/decision_eval/build_dataset.py

# 2. Run all 9 models (or a subset via --models jev,liquid,perplexity --tasks task3a)
python3 benchmarks/decision_eval/run_benchmark.py --models all

# 3. Compute accuracy, ECE, Brier, Risk-Coverage, and ablation tables
python3 benchmarks/decision_eval/analyze_results.py
```

Raw per-model predictions are archived under `results/*.json`, and aggregated summary metrics live in `summary.json`.
