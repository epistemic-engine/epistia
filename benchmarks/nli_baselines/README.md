# NLI Cross-Encoder Baselines (paper v2)

Local, deterministic CPU baselines addressing the comparison between single-forward-pass decision models
and classic NLI / fact-verification cross-encoders:

| Slug | Model | Head | Tasks |
|---|---|---|---|
| `deberta_nli` | [`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) | 3-way NLI | Task 1, 3A, 3B, SciFact |
| `minicheck_roberta` | [`lytang/MiniCheck-RoBERTa-Large`](https://huggingface.co/lytang/MiniCheck-RoBERTa-Large) | binary (sentence-level) | Task 1, 3A, SciFact |
| `minicheck_deberta` | [`lytang/MiniCheck-DeBERTa-v3-Large`](https://huggingface.co/lytang/MiniCheck-DeBERTa-v3-Large) | binary (sentence-level) | Task 1, 3A, SciFact |

**Protocol details:**
- **Task 1 context parity:** Primary scores (`task1_edge_entailment`) prepend `Source paper: <Title> (<arXiv>)` to the quote (matching the `source_paper` field given to API models without leaking `candidate_edge`). Bare-quote scores (`task1_bare_quote`) are also saved as a controlled context-grounding ablation.
- **3-way NLI chunking (`deberta_nli`):** Long premises (SciFact abstracts) are split into sentence-aligned chunks <= 400 tokens; we select the single chunk with maximum non-neutrality (`1 - P(neutral)`) so `(P(entail), P(neutral), P(contra))` always lies on the simplex (`p_positive + p_explicit_refutation <= 1.0`).
- **MiniCheck document chunking (`minicheck_*`):** Splits long grounding documents into sentence-aligned chunks <= 400 tokens and takes the maximum score across chunks (SciFact claims are already single sentences; 1-sentence document splitting drops binary accuracy on multi-sentence biomedical abstracts from 81.0% to 74.0%). Because binary checkers have no contradiction head, `p_explicit_refutation` is evaluated via `"It is not the case that <claim>"` only to test 3-way emulation; binary `SUPPORT`-vs-rest accuracy is reported alongside 3-way metrics.
- **Unsupported tasks:** NLI cross-encoders cannot express Task 2 (multi-candidate `choice` + `none`) or LoCoMo-Adversarial (~1,300-token multi-turn QA answerability); binary checkers cannot express Task 3B.

## Reproduce

```bash
# SciFact data (see ../public_eval/README.md)
mkdir -p /tmp/public_bench/scifact
curl -fsSL https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz -o /tmp/public_bench/scifact/data.tar.gz
tar -xzf /tmp/public_bench/scifact/data.tar.gz -C /tmp/public_bench/scifact

# CPU-only environment
uv venv /tmp/nli_venv --python 3.12
uv pip install --python /tmp/nli_venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python /tmp/nli_venv/bin/python transformers sentencepiece protobuf tiktoken

/tmp/nli_venv/bin/python benchmarks/nli_baselines/run_nli_baselines.py --threads 24

# Tables + statistics
python3 paper/gen_figures_and_tables.py
python3 paper/compute_stats.py
```

Raw per-item predictions are stored in `results/<slug>.json`.
