# Public Large-Scale Validation: SciFact ($N=300$) & LoCoMo-Adversarial ($N=892$)

Reproducible scripts and archived predictions validating Epistia's decision-model operators on two large public benchmarks:

1. **SciFact Dev (`claims_dev.jsonl`, Wadden et al., EMNLP 2020; $N=300$: 124 `SUPPORT`, 64 `CONTRADICT`, 112 `NOT_ENOUGH_INFO`)**
   - Script: [`run_scifact.py`](run_scifact.py)
   - Summary: [`scifact/summary.json`](scifact/summary.json)
   - Evaluates Epistia's zero-shot single-pass 2-question Open-World decomposition (`positive` + `explicit_refutation`, $m=0.20$) across 5 decision models (4 cloud + local `Kev 9B`) and 2 native Chat LLM-as-Judge baselines (`DeepSeek Chat`, `Gemini 3.5 Flash-Lite`).

2. **LoCoMo-Adversarial (`locomo10.json`, Maharana et al., ACL 2024; $N=892$: all 446 Category-5 adversarial unanswerable questions omitted by Mem0 + 446 stratified Category 1–4 answerable questions, seed 42)**
   - Abstention & Calibration script: [`run_locomo.py`](run_locomo.py) → [`locomo/summary.json`](locomo/summary.json)
   - End-to-End Decision-Gated QA (`J`-score) script: [`run_locomo_qa.py`](run_locomo_qa.py) → [`locomo/qa_summary.json`](locomo/qa_summary.json)
   - Uses Epistia-style BM25 + local `qwen3-embedding:4b` RRF hybrid retrieval (`top_k=8` + $\pm 1$ turn span-context window; `Recall@8+win = 79.1%`) across all 10 conversations (5,882 turns).

## Reproducing

```bash
# Download official datasets
mkdir -p /tmp/public_bench/locomo /tmp/public_bench/scifact
curl -fsSL https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json \
  -o /tmp/public_bench/locomo/locomo10.json
curl -fsSL https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz \
  -o /tmp/public_bench/scifact/data.tar.gz
tar -xzf /tmp/public_bench/scifact/data.tar.gz -C /tmp/public_bench/scifact

# Run SciFact (N=300) and LoCoMo-Adversarial (N=892) + End-to-End QA
python3 benchmarks/public_eval/run_scifact.py
python3 benchmarks/public_eval/run_locomo.py
python3 benchmarks/public_eval/run_locomo_qa.py
```
