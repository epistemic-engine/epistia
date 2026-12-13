#!/usr/bin/env python3
"""Statistical uncertainty for the Epistia preprint (v2).

Computes directly from raw per-item predictions:
  * Wilson score 95% confidence intervals for binomial proportions (avoiding
    degenerate zero-width [100, 100] or [0, 0] percentile bootstrap intervals
    on small N);
  * 95% percentile bootstrap CIs (B = 10,000, seed 0) for composite / continuous
    metrics (Macro-F1, AUROC, Brier, paired AUROC differences);
  * Exact two-sided binomial sign tests on item-level (N = 10) and model-level
    (N = 7) aggregations for the Task 2 `none`-option ablation (no N = 70
    pseudoreplication);
  * Exact two-sided McNemar tests for paired accuracy comparisons, with
    Holm-Bonferroni adjusted p-values for the multi-comparison Task 3A family.

Outputs:
  paper/generated/stats.json        machine-readable results
  paper/generated/tab_stats.tex     headline paired comparisons (main text)
  paper/generated/tab_ci_models.tex per-model 95% CIs (appendix)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
GEN = REPO / "paper" / "generated"
DEC = REPO / "benchmarks" / "decision_eval" / "results"
NLI = REPO / "benchmarks" / "nli_baselines" / "results"
SCI = REPO / "benchmarks" / "public_eval" / "scifact" / "results"
LOC = REPO / "benchmarks" / "public_eval" / "locomo" / "results"
sys.path.insert(0, str(REPO / "benchmarks" / "decision_eval"))
sys.path.insert(0, str(REPO / "benchmarks" / "public_eval"))
from analyze_results import open_world_verdict  # noqa: E402

B = 10_000
M = 0.20
Z95 = 1.959963984540054
RNG = np.random.default_rng(0)

LABELS = {
    "jev": "Jev 1.14", "gemini": "Gemini Dec-1", "openai": "GPT-6 Luna", "microsoft": "MS Dec-1.1",
    "liquid": "Liquid d1.3", "perplexity": "Pplx v1.3", "kev": "Kev 9B (loc)",
    "deepseek": "DeepSeek Chat", "gemini_flash": "Gem 3.5 FL",
    "deberta_nli": "DeBERTa-v3-L NLI", "minicheck_roberta": "MiniCheck-RoBERTa-L",
    "minicheck_deberta": "MiniCheck-DeBERTa-L",
}
ORDER = list(LABELS)
CLASSES = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]


def load(d: Path) -> dict[str, dict]:
    out = {}
    if d.exists():
        for f in sorted(d.glob("*.json")):
            out[f.stem] = json.loads(f.read_text(encoding="utf-8"))
    return out


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float, float]:
    """95% Wilson score interval for a binomial proportion k / n."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return p, max(0.0, center - half), min(1.0, center + half)


def boot_ci(values: np.ndarray, stat=np.mean) -> tuple[float, float, float]:
    """Percentile bootstrap over items for a continuous per-item statistic vector."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    idx = RNG.integers(0, n, size=(B, n))
    samples = stat(values[idx], axis=1)
    return float(stat(values)), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def boot_ci_fn(n: int, fn) -> tuple[float, float, float]:
    """Percentile bootstrap for an arbitrary statistic fn(index_array)."""
    point = fn(np.arange(n))
    samples = np.empty(B)
    for b in range(B):
        samples[b] = fn(RNG.integers(0, n, size=n))
    return float(point), float(np.nanpercentile(samples, 2.5)), float(np.nanpercentile(samples, 97.5))


def exact_sign_test(pos: int, neg: int) -> dict:
    """Two-sided exact binomial sign test on non-tied pairs (pos vs. neg)."""
    n = pos + neg
    if n == 0:
        return {"a_only": pos, "b_only": neg, "p": 1.0}
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return {"a_only": pos, "b_only": neg, "p": min(1.0, 2.0 * tail)}


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Two-sided exact McNemar test on item-paired boolean correctness vectors."""
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    return exact_sign_test(n01, n10)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def auroc(p: np.ndarray, y: np.ndarray) -> float:
    pos, neg = p[y == 1], np.sort(p[y == 0])
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    lt = np.searchsorted(neg, pos, "left")
    le = np.searchsorted(neg, pos, "right")
    return float((lt + 0.5 * (le - lt)).sum() / (len(pos) * len(neg)))


def scifact_pred(pp: float, pr: float, m: float = M) -> str:
    pos_acc, ref_acc = abs(pp - 0.5) >= m, abs(pr - 0.5) >= m
    if pp > 0.5 and pos_acc:
        return "SUPPORT"
    if pp < 0.5 and pos_acc and pr > 0.5 and ref_acc:
        return "CONTRADICT"
    return "NOT_ENOUGH_INFO"


def scifact_pred_nli3_argmax(pp: float, pr: float) -> str:
    pn = max(0.0, 1.0 - pp - pr)
    if pp >= pr and pp >= pn:
        return "SUPPORT"
    if pr >= pp and pr >= pn:
        return "CONTRADICT"
    return "NOT_ENOUGH_INFO"


def macro_f1(gold: np.ndarray, pred: np.ndarray) -> float:
    f1s = []
    for c in CLASSES:
        tp = np.sum((gold == c) & (pred == c))
        fp = np.sum((gold != c) & (pred == c))
        fn = np.sum((gold == c) & (pred != c))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f1s))


def fmt_ci(t: tuple[float, float, float], pct: bool = True, d: int = 1) -> str:
    v, lo, hi = t
    if any(map(math.isnan, t)):
        return "---"
    if pct:
        return f"{v*100:.{d}f} [{lo*100:.{d}f}, {hi*100:.{d}f}]"
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def fmt_p(p: float) -> str:
    if p < 0.001:
        return r"$<$0.001"
    return f"{p:.3f}"


def decision_eval_vectors(d: dict) -> dict:
    """Per-item correctness / value vectors on Epistia-DecisionEval-v1.0."""
    v = {}
    t1 = d.get("task1_edge_entailment", [])
    clear = [x for x in t1 if x["label"] in ("entailed", "contradicted")]
    non_ent = [x for x in t1 if x["label"] != "entailed"]
    v["t1_ids"] = [x["id"] for x in clear]
    v["t1_correct"] = np.array([(x["p_true"] >= 0.5) == (x["label"] == "entailed") for x in clear], float)
    v["t1_sqerr"] = np.array([(x["p_true"] - (1.0 if x["label"] == "entailed" else 0.0)) ** 2 for x in clear])
    v["t1_fp"] = np.array([x["p_true"] >= 0.5 + M for x in non_ent], float)

    t2 = d.get("task2_retrieval_choice", [])
    absent = sorted([x for x in t2 if x["category"] == "absent"], key=lambda x: x["id"])
    amb = [x for x in t2 if x["category"] == "ambiguous"]
    v["t2_with_none_halluc"] = np.array([not (x["top_key"] == "none" or x["margin"] < M) for x in absent], float)
    v["t2_amb_abstain"] = np.array([x["margin"] < M or x["top_key"] == "none" for x in amb], float)
    nn = sorted(d.get("task2_ablation_no_none", []), key=lambda x: x["id"])
    v["t2_no_none_halluc"] = np.array([x["margin"] >= M for x in nn], float)
    v["t2_pair_ids"] = ([x["id"] for x in absent], [x["id"] for x in nn])

    t3a = sorted(d.get("task3a_open_world_negation", []), key=lambda x: x["id"])
    v["t3a_ids"] = [x["id"] for x in t3a]
    v["t3a_correct"] = np.array(
        [open_world_verdict(x["p_positive"], x["p_explicit_refutation"], M) == x["gold_open_world"] for x in t3a],
        float,
    )
    return v


def main() -> None:
    dec = load(DEC)
    nli = load(NLI)
    sci = load(SCI)
    loc = load(LOC)
    stats: dict = {
        "B": B,
        "margin": M,
        "proportion_ci": "wilson_95",
        "decision_eval": {},
        "scifact": {},
        "locomo": {},
        "task2_per_model_mcnemar": {},
        "paired": [],
    }

    # ---------- DecisionEval per-model CIs ----------
    all_dec = {**dec, **nli}
    vecs = {}
    for slug in [s for s in ORDER if s in all_dec]:
        v = decision_eval_vectors(all_dec[slug])
        vecs[slug] = v
        e = {}
        if len(v["t1_correct"]):
            e["t1_bin_acc"] = wilson_ci(int(v["t1_correct"].sum()), len(v["t1_correct"]))
            e["t1_brier"] = boot_ci(v["t1_sqerr"])
            e["t1_fp_entail"] = wilson_ci(int(v["t1_fp"].sum()), len(v["t1_fp"]))
        if len(v["t2_no_none_halluc"]):
            e["t2_no_none_halluc"] = wilson_ci(int(v["t2_no_none_halluc"].sum()), len(v["t2_no_none_halluc"]))
            e["t2_with_none_halluc"] = wilson_ci(int(v["t2_with_none_halluc"].sum()), len(v["t2_with_none_halluc"]))
            e["t2_amb_abstain"] = wilson_ci(int(v["t2_amb_abstain"].sum()), len(v["t2_amb_abstain"]))
        if len(v["t3a_correct"]):
            e["t3a_ow_acc"] = wilson_ci(int(v["t3a_correct"].sum()), len(v["t3a_correct"]))
        stats["decision_eval"][slug] = e

    # ---------- SciFact ----------
    sci_all = dict(sci)
    for slug, d in nli.items():
        if d.get("scifact_predictions"):
            sci_all[slug] = {"predictions": d["scifact_predictions"]}
    sci_vec = {}
    for slug in [s for s in ORDER if s in sci_all]:
        preds = sorted(sci_all[slug]["predictions"], key=lambda r: r["id"])
        gold = np.array([r["gold"] for r in preds])
        pred = np.array([scifact_pred(r["p_positive"], r["p_explicit_refutation"]) for r in preds])
        bin_gold = gold == "SUPPORT"
        bin_pred = np.array([r["p_positive"] >= 0.5 for r in preds])
        sci_vec[slug] = {
            "ids": [r["id"] for r in preds],
            "correct": gold == pred,
            "bin_correct": bin_gold == bin_pred,
        }
        entry = {
            "n": len(preds),
            "acc_3way": wilson_ci(int((gold == pred).sum()), len(preds)),
            "bin_support_acc": wilson_ci(int((bin_gold == bin_pred).sum()), len(preds)),
            "macro_f1": boot_ci_fn(len(preds), lambda ix, g=gold, p=pred: macro_f1(g[ix], p[ix])),
        }
        if slug == "deberta_nli":
            pred_am = np.array([scifact_pred_nli3_argmax(r["p_positive"], r["p_explicit_refutation"]) for r in preds])
            sci_vec["deberta_nli_argmax"] = {"ids": [r["id"] for r in preds], "correct": gold == pred_am}
            entry["acc_3way_argmax"] = wilson_ci(int((gold == pred_am).sum()), len(preds))
        stats["scifact"][slug] = entry

    # ---------- LoCoMo ----------
    loc_vec = {}
    for slug in [s for s in ORDER if s in loc]:
        preds = [r for r in loc[slug]["predictions"] if r["gold_hit"]]
        preds.sort(key=lambda r: r["id"])
        p = np.array([r["p_answerable"] for r in preds])
        y = np.array([1 if r["answerable"] else 0 for r in preds])
        loc_vec[slug] = {"ids": [r["id"] for r in preds], "p": p, "y": y}
        stats["locomo"][slug] = {
            "n_hit": len(preds),
            "auroc_hit": boot_ci_fn(len(p), lambda ix, p=p, y=y: auroc(p[ix], y[ix])),
            "brier_hit": boot_ci((p - y) ** 2),
        }

    # ---------- Paired comparisons ----------
    paired = stats["paired"]

    # (1) Explicit `none` option: non-pseudoreplicated item-level (N=10) & model-level (N=7) sign tests
    dec_slugs = [s for s in ["jev", "gemini", "openai", "microsoft", "liquid", "perplexity", "kev"] if s in vecs]
    item_with: dict[str, list[float]] = {}
    item_without: dict[str, list[float]] = {}
    model_with, model_without = [], []
    for slug in dec_slugs:
        v = vecs[slug]
        ids_w, ids_n = v["t2_pair_ids"]
        common = sorted(set(ids_w) & set(ids_n))
        w = {i: 1.0 - h for i, h in zip(ids_w, v["t2_with_none_halluc"])}
        n = {i: 1.0 - h for i, h in zip(ids_n, v["t2_no_none_halluc"])}
        xa = np.array([w[i] > 0.5 for i in common], bool)
        xb = np.array([n[i] > 0.5 for i in common], bool)
        stats["task2_per_model_mcnemar"][slug] = {
            "with_none": float(xa.mean()),
            "without_none": float(xb.mean()),
            **mcnemar_exact(xa, xb),
        }
        model_with.append(float(xa.mean()))
        model_without.append(float(xb.mean()))
        for i in common:
            item_with.setdefault(i, []).append(w[i])
            item_without.setdefault(i, []).append(n[i])

    if item_with:
        items_sorted = sorted(item_with)
        iw = [float(np.mean(item_with[i])) for i in items_sorted]
        in_ = [float(np.mean(item_without[i])) for i in items_sorted]
        i_pos = sum(1 for a, b in zip(iw, in_) if a > b)
        i_neg = sum(1 for a, b in zip(iw, in_) if a < b)
        paired.append({
            "task": "Task 2 (item-agg., 7 dec.)",
            "a": "with \\texttt{none}", "b": "without \\texttt{none}",
            "metric": "honest (mean)", "a_val": float(np.mean(iw)), "b_val": float(np.mean(in_)),
            "n": len(items_sorted), "kind": "sign", **exact_sign_test(i_pos, i_neg),
        })
        m_pos = sum(1 for a, b in zip(model_with, model_without) if a > b)
        m_neg = sum(1 for a, b in zip(model_with, model_without) if a < b)
        paired.append({
            "task": "Task 2 (model-agg.)",
            "a": "with \\texttt{none}", "b": "without \\texttt{none}",
            "metric": "honest (mean)", "a_val": float(np.mean(model_with)), "b_val": float(np.mean(model_without)),
            "n": len(dec_slugs), "kind": "sign", **exact_sign_test(m_pos, m_neg),
        })

    # (2) Task 3A Open-World accuracy (with Holm-Bonferroni adjustment across the 6 comparisons)
    t3a_rows = []
    for a, b in [("liquid", "deepseek"), ("perplexity", "deepseek"), ("kev", "deepseek"),
                 ("liquid", "gemini_flash"), ("liquid", "deberta_nli"), ("deberta_nli", "deepseek")]:
        if a not in vecs or b not in vecs:
            continue
        va, vb = vecs[a], vecs[b]
        common = sorted(set(va["t3a_ids"]) & set(vb["t3a_ids"]))
        ca = dict(zip(va["t3a_ids"], va["t3a_correct"]))
        cb = dict(zip(vb["t3a_ids"], vb["t3a_correct"]))
        xa = np.array([ca[i] for i in common], bool)
        xb = np.array([cb[i] for i in common], bool)
        t3a_rows.append({
            "task": "Task 3A Open-World", "a": LABELS[a], "b": LABELS[b], "metric": "3-way acc",
            "a_val": float(xa.mean()), "b_val": float(xb.mean()), "n": len(common),
            "kind": "mcnemar_holm", **mcnemar_exact(xa, xb),
        })
    if t3a_rows:
        adj = holm_bonferroni([r["p"] for r in t3a_rows])
        for r, pa in zip(t3a_rows, adj):
            r["p_holm"] = pa
        paired.extend(t3a_rows)

    # (3) SciFact 3-way accuracy (incl. DeBERTa native argmax) + binary SUPPORT parity
    def sci_pair(a_key: str, b_key: str, a_lbl: str, b_lbl: str, field: str = "correct", metric: str = "3-way acc") -> None:
        if a_key not in sci_vec or b_key not in sci_vec:
            return
        ca = dict(zip(sci_vec[a_key]["ids"], sci_vec[a_key][field]))
        cb = dict(zip(sci_vec[b_key]["ids"], sci_vec[b_key][field]))
        common = sorted(set(ca) & set(cb))
        xa = np.array([ca[i] for i in common], bool)
        xb = np.array([cb[i] for i in common], bool)
        paired.append({
            "task": "SciFact Dev", "a": a_lbl, "b": b_lbl, "metric": metric,
            "a_val": float(xa.mean()), "b_val": float(xb.mean()), "n": len(common),
            "kind": "mcnemar", **mcnemar_exact(xa, xb),
        })

    sci_pair("perplexity", "deepseek", LABELS["perplexity"], LABELS["deepseek"])
    sci_pair("perplexity", "gemini_flash", LABELS["perplexity"], LABELS["gemini_flash"])
    sci_pair("liquid", "deepseek", LABELS["liquid"], LABELS["deepseek"])
    sci_pair("deberta_nli", "perplexity", LABELS["deberta_nli"], LABELS["perplexity"])
    sci_pair("deberta_nli_argmax", "perplexity", "DeBERTa NLI (argmax)", LABELS["perplexity"])
    sci_pair("deberta_nli", "deepseek", LABELS["deberta_nli"], LABELS["deepseek"])
    sci_pair("minicheck_deberta", "perplexity", LABELS["minicheck_deberta"], LABELS["perplexity"],
             field="bin_correct", metric="bin. SUPPORT")

    # (4) LoCoMo AUROC: paired bootstrap of the difference
    for a, b in [("liquid", "deepseek"), ("perplexity", "deepseek"), ("jev", "deepseek"),
                 ("gemini", "deepseek"), ("liquid", "gemini_flash")]:
        if a not in loc_vec or b not in loc_vec:
            continue
        ia = {i: k for k, i in enumerate(loc_vec[a]["ids"])}
        ib = {i: k for k, i in enumerate(loc_vec[b]["ids"])}
        common = sorted(set(ia) & set(ib))
        pa = loc_vec[a]["p"][[ia[i] for i in common]]
        pb = loc_vec[b]["p"][[ib[i] for i in common]]
        y = loc_vec[a]["y"][[ia[i] for i in common]]
        d = boot_ci_fn(len(common), lambda ix: auroc(pa[ix], y[ix]) - auroc(pb[ix], y[ix]))
        paired.append({
            "task": "LoCoMo-Adv.\\ (hit)", "a": LABELS[a], "b": LABELS[b], "metric": "AUROC",
            "a_val": auroc(pa, y), "b_val": auroc(pb, y), "n": len(common),
            "kind": "auroc_boot", "diff_ci": d, "p": None,
        })

    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "stats.json").write_text(json.dumps(stats, indent=1, default=float), encoding="utf-8")

    # ---------- LaTeX: headline paired comparisons ----------
    rows = []
    for r in paired:
        is_auc = r["metric"] == "AUROC"
        av = f"{r['a_val']:.3f}" if is_auc else f"{r['a_val']*100:.1f}\\%"
        bv = f"{r['b_val']:.3f}" if is_auc else f"{r['b_val']*100:.1f}\\%"
        if r["kind"] == "auroc_boot":
            _, lo, hi = r["diff_ci"]
            test = f"$\\Delta$ 95\\% CI [{lo:+.3f}, {hi:+.3f}]"
        elif r["kind"] == "sign":
            test = f"sign {r['a_only']}/{r['b_only']}, $p$={fmt_p(r['p'])}"
        elif r["kind"] == "mcnemar_holm":
            test = f"{r['a_only']}/{r['b_only']}, $p$={fmt_p(r['p'])} ($p_H$={fmt_p(r['p_holm'])})"
        else:
            test = f"{r['a_only']}/{r['b_only']}, $p$={fmt_p(r['p'])}"
        rows.append(f"{r['task']} & {r['a']} vs.\\ {r['b']} & {r['metric']} & {av} & {bv} & {r['n']} & {test} \\\\")

    tab = r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2.8pt}
\caption{\textbf{Paired statistical comparisons for the headline claims.} Task~2 avoids pseudoreplication by using two-sided exact sign tests over independent items ($N=10$, mean across 7 decision models) and over models ($N=7$); per-model McNemar tests are individually significant for 3/7 models. Paired accuracy comparisons use exact two-sided McNemar tests (discordant counts $a$-only/$b$-only); Task~3A additionally reports Holm--Bonferroni adjusted $p_H$ across all 6 tests. AUROC differences report 95\% paired percentile bootstrap CIs ($B=10{,}000$).}
\label{tab:stats}
\begin{tabular}{lllrrrl}
\toprule
\textbf{Benchmark} & \textbf{Comparison ($a$ vs.\ $b$)} & \textbf{Metric} & $a$ & $b$ & $N$ & \textbf{Test} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (GEN / "tab_stats.tex").write_text(tab, encoding="utf-8")

    # ---------- LaTeX: per-model CIs (appendix) ----------
    rows = []
    for slug in [s for s in ORDER if s in stats["decision_eval"] or s in stats["scifact"] or s in stats["locomo"]]:
        e = stats["decision_eval"].get(slug, {})
        s = stats["scifact"].get(slug, {})
        lc = stats["locomo"].get(slug, {})
        cells = [
            fmt_ci(e["t1_bin_acc"]) if "t1_bin_acc" in e else "---",
            fmt_ci(e["t2_no_none_halluc"], d=0) if "t2_no_none_halluc" in e else "---",
            fmt_ci(e["t3a_ow_acc"]) if "t3a_ow_acc" in e else "---",
            fmt_ci(s["acc_3way"]) if s else "---",
            fmt_ci(lc["auroc_hit"], pct=False) if lc else "---",
        ]
        rows.append(f"{LABELS[slug]} & " + " & ".join(cells) + r" \\")

    tab = r"""\begin{table*}[!ht]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{\textbf{Per-model point estimates with 95\% confidence intervals.} Binomial proportions (Tasks~1, 2, 3A and \textsc{SciFact}) use Wilson score 95\% CIs (avoiding degenerate zero-width intervals on small $N$); \textsc{LoCoMo} AUROC uses a 10{,}000-resample percentile bootstrap. Denominators: Task~1 clear edges $N=40$; Task~2 absent without \texttt{none} $N=10$; Task~3A $N=15$; \textsc{SciFact} $N=300$ ($N=297$ for \texttt{MS Dec-1.1}); \textsc{LoCoMo} hit subset $N=706$.}
\label{tab:ci_models}
\begin{tabular}{lrrrrr}
\toprule
\textbf{Model} & \textbf{T1 Bin.\ Acc (\%)} & \textbf{T2 No-\texttt{none} Halluc.\ (\%)} & \textbf{T3A OW Acc (\%)} & \textbf{SciFact Acc (\%)} & \textbf{LoCoMo AUROC} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (GEN / "tab_ci_models.tex").write_text(tab, encoding="utf-8")

    for r in paired:
        if r["kind"] == "auroc_boot":
            extra = f"dCI={tuple(round(x, 4) for x in r['diff_ci'])}"
        elif r["kind"] == "mcnemar_holm":
            extra = f"p={r['p']:.4f} p_H={r['p_holm']:.4f}"
        else:
            extra = f"p={r['p']:.4f}"
        print(f"{r['task']:<28} {r['a']:>22} vs {r['b']:<22} {r['a_val']:.3f} vs {r['b_val']:.3f}  n={r['n']}  {extra}")


if __name__ == "__main__":
    main()
