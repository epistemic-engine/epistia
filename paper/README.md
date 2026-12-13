# Epistia Preprint: Calibrated Decision Models for Knowledge Graphs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25090813.svg)](https://doi.org/10.5281/zenodo.25090813)

**Title:** *Calibrated Decision Models for Edge Verification, Retrieval, and Open-World Claim Evaluation in Knowledge Graphs*  
**Author:** Friso ten Bosch ([ORCID: 0009-0009-7092-2557](https://orcid.org/0009-0009-7092-2557))  
**Concept DOI (all versions):** [10.5281/zenodo.25090813](https://doi.org/10.5281/zenodo.25090813)

| Version | Status | Files |
|---|---|---|
| **v2** (this directory) | Working draft, not yet uploaded to Zenodo | [`main.tex`](main.tex), [`main.pdf`](main.pdf) |
| **v1** | Published 2026-12-11 — [10.5281/zenodo.25090814](https://doi.org/10.5281/zenodo.25090814) | frozen in [`v1/`](v1/) |

## What changed in v2

- **NLI cross-encoder baselines** (DeBERTa-v3-L NLI, MiniCheck-RoBERTa-L, MiniCheck-DeBERTa-L) on Task 1 (with source-paper context parity + bare-quote ablation), 3A, 3B and SciFact (simplex-consistent 3-way chunks + binary `SUPPORT` reporting) — see [`../benchmarks/nli_baselines/`](../benchmarks/nli_baselines/).
- **Statistics:** Wilson score 95% CIs for binomial proportions, 10,000-resample percentile bootstrap CIs for AUROC/Brier/Macro-F1, exact item-/model-level sign tests for Task 2 (avoiding pseudoreplication), and exact McNemar tests with Holm–Bonferroni adjustment for Task 3A ([`compute_stats.py`](compute_stats.py)).
- **Aligned weak-link equation** (Eq. 3 matches the tentative-only product rule in `epistia/src/reason.rs`).
- **Explicit disclosure** of development vs. evaluation data, confounders in the full-corpus case study, and generator/judge overlap in the LoCoMo QA experiment.
- **Shorter abstract** (1,694 plain chars, arXiv-compliant) framing the thesis around calibration, selective coverage, operator flexibility, and cost gating.

## Contents

- `main.tex` — LaTeX manuscript (v2).
- `references.bib` — BibTeX entries (pre-compiled into `main.bbl` for arXiv).
- `gen_figures_and_tables.py` — Generates all tables and PGFPlots figures in `generated/` from the raw benchmark results (`../benchmarks/decision_eval/`, `../benchmarks/public_eval/`, `../benchmarks/nli_baselines/`).
- `compute_stats.py` — Bootstrap CIs and paired tests → `generated/stats.json`, `generated/tab_stats.tex`, `generated/tab_ci_models.tex`.
- `generated/` — Auto-generated LaTeX tables and figures.
- `../benchmarks/meta_eval_5papers/` — 20-query suite and component ablation (development case study, Table 4).
- `v1/` — Frozen v1 sources and PDF exactly as published on Zenodo.

## Rebuilding from Scratch

```bash
# 1. (Optional) Re-run the local NLI baselines (CPU, ~10 min) — see ../benchmarks/nli_baselines/README.md
# 2. Regenerate tables, figures and statistics
python3 paper/gen_figures_and_tables.py
python3 paper/compute_stats.py

# 3. Compile with Tectonic
cd paper && tectonic main.tex
```

## Submitting

- **arXiv (`cs.AI`, cross-list `cs.CL`, `cs.DB`):** upload `arxiv_submission.tar.gz` (contains `main.tex`, `main.bbl`, `references.bib`, `generated/*.tex`).
- **Zenodo:** upload v2 as a *new version* of the existing record so it shares the concept DOI `10.5281/zenodo.25090813`.
