# Epistia Preprint: Calibrated Decision Models for Knowledge Graphs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25090814.svg)](https://doi.org/10.5281/zenodo.25090814)

**Title:** *Calibrated Decision Models for Edge Verification, Retrieval, and Open-World Claim Evaluation in Knowledge Graphs*  
**Author:** Friso ten Bosch ([ORCID: 0009-0009-7092-2557](https://orcid.org/0009-0009-7092-2557))  
**Published Preprint (Zenodo v1):** [https://doi.org/10.5281/zenodo.25090814](https://doi.org/10.5281/zenodo.25090814) (Concept DOI: [10.5281/zenodo.25090813](https://doi.org/10.5281/zenodo.25090813))  
**Compiled PDF:** [`main.pdf`](main.pdf) (12 pages, two-column)  
**arXiv Upload Bundle:** [`arxiv_submission.tar.gz`](arxiv_submission.tar.gz)

## Contents

- `main.tex` — LaTeX manuscript (standard `article` two-column + `tikz` / `pgfplots` / `booktabs` / `hyperref`).
- `references.bib` — 23 BibTeX entries (all cited; pre-compiled into `main.bbl` for arXiv).
- `gen_figures_and_tables.py` — Deterministically generates all LaTeX tables and native PGFPlots figures in `generated/` directly from [`../benchmarks/decision_eval/summary.json`](../benchmarks/decision_eval/summary.json), [`../benchmarks/public_eval/`](../benchmarks/public_eval/) (`scifact/summary.json`, `locomo/summary.json`, `locomo/qa_summary.json`), and raw `results/*.json`.
- `generated/` — Auto-generated LaTeX tables (`tab_task1.tex`, `tab_task2.tex`, `tab_task3.tex`, `tab_public_eval.tex`) and vector figures (`fig_pareto_corrob.tex`, `fig_choice_ablation.tex`, `fig_open_world.tex`).
- `../benchmarks/meta_eval_5papers/` — End-to-end 20-query Open-World meta-evaluation benchmark (`bench_20_tests.py`) and 4-way component ablation (`run_component_ablation.py`) reported in Table 4 and Section 5.4.
- `main.pdf` — Ready-to-read compiled preprint.
- `arxiv_submission.tar.gz` — Self-contained arXiv source package (`main.tex`, `main.bbl`, `references.bib`, `generated/*.tex`).

## Rebuilding from Scratch

```bash
# 1. (Optional) Regenerate tables & PGFPlots figures from benchmark results
python3 paper/gen_figures_and_tables.py

# 2. Compile PDF with Tectonic (recommended — single command, handles BibTeX automatically)
cd paper && tectonic main.tex

# Or with standard TeX Live:
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Submitting to arXiv / Zenodo

- **arXiv (`cs.AI`, cross-list `cs.CL`, `cs.DB`):** Upload [`arxiv_submission.tar.gz`](arxiv_submission.tar.gz) directly. Because `main.bbl` is included and all figures are native TikZ/PGFPlots vector code, arXiv compiles cleanly without external image assets or BibTeX execution issues.
- **Zenodo (published):** [https://doi.org/10.5281/zenodo.25090814](https://doi.org/10.5281/zenodo.25090814) (concept DOI: [10.5281/zenodo.25090813](https://doi.org/10.5281/zenodo.25090813)).
