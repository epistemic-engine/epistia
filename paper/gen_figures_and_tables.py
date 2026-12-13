#!/usr/bin/env python3
"""Generate publication-grade TikZ/PGFPlots figures and booktabs LaTeX tables
directly from benchmarks/decision_eval/summary.json and results/*.json."""
import json
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "benchmarks" / "decision_eval"
NLI_DIR = REPO / "benchmarks" / "nli_baselines" / "results"
GEN = REPO / "paper" / "generated"
GEN.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(REPO / "benchmarks" / "public_eval"))

SHORT_LABELS = {
    "jev": "Jev 1.14",
    "gemini": "Gemini Dec-1",
    "openai": "GPT-6 Luna",
    "microsoft": "MS Dec-1.1",
    "liquid": "Liquid d1.3",
    "perplexity": "Pplx v1.3",
    "kev": "Kev 9B (loc)",
    "deepseek": "DeepSeek Chat",
    "gemini_flash": "Gem 3.5 FL",
    "deberta_nli": "DeBERTa-v3-L NLI",
    "minicheck_roberta": "MiniCheck-RoBERTa-L",
    "minicheck_deberta": "MiniCheck-DeBERTa-L",
}
NLI_ORDER = ["deberta_nli", "minicheck_roberta", "minicheck_deberta"]


def load_nli_raw() -> dict[str, dict]:
    out = {}
    if NLI_DIR.exists():
        for slug in NLI_ORDER:
            f = NLI_DIR / f"{slug}.json"
            if f.exists():
                out[slug] = json.loads(f.read_text(encoding="utf-8"))
    return out


def nli_decision_summaries(raw: dict[str, dict]) -> list[dict]:
    """Summaries for local NLI cross-encoders on Epistia-DecisionEval-v1.0 (Task 1, 3A, 3B)."""
    from analyze_results import analyze_model  # noqa: E402
    out = []
    for slug, d in raw.items():
        d = dict(d)
        for k in ("task2_retrieval_choice", "task2_ablation_no_none", "task3b_contradiction_detection",
                  "task3a_ablation_naive"):
            d.setdefault(k, [])
        s = analyze_model(d)
        s["family"] = "nli_cross_encoder"
        s["has_p4"] = bool(d["task3b_contradiction_detection"])
        out.append(s)
    return out


def nli_scifact_summaries(raw: dict[str, dict]) -> list[dict]:
    from run_scifact import predict_scifact_3way  # noqa: E402
    classes = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]
    out = []
    for slug, d in raw.items():
        preds = d.get("scifact_predictions") or []
        if not preds:
            continue
        cm = {g: {p: 0 for p in classes} for g in classes}
        sel_c = sel_t = 0
        for r in preds:
            pred, unc = predict_scifact_3way(r["p_positive"], r["p_explicit_refutation"], 0.20)
            cm[r["gold"]][pred] += 1
            if not unc:
                sel_t += 1
                sel_c += pred == r["gold"]
        tot = len(preds)
        f1s = []
        for c in classes:
            tp = cm[c][c]
            fp = sum(cm[g][c] for g in classes if g != c)
            fn = sum(cm[c][p] for p in classes if p != c)
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
        clear = [r for r in preds if r["gold"] != "NOT_ENOUGH_INFO"]
        nei_tot = sum(cm["NOT_ENOUGH_INFO"].values())
        out.append({
            "slug": slug, "name": d["name"], "family": "nli_cross_encoder", "n": tot,
            "acc_3way": sum(cm[c][c] for c in classes) / tot,
            "macro_f1": sum(f1s) / 3,
            "nei_fp_rate": (cm["NOT_ENOUGH_INFO"]["SUPPORT"] + cm["NOT_ENOUGH_INFO"]["CONTRADICT"]) / max(1, nei_tot),
            "clear_brier": sum((r["p_positive"] - (1.0 if r["gold"] == "SUPPORT" else 0.0)) ** 2 for r in clear) / max(1, len(clear)),
            "selective_acc": sel_c / max(1, sel_t),
            "selective_cov": sel_t / tot,
            "p50_ms": statistics.median(r["latency_ms"] for r in preds),
            "total_output_tokens": 0,
        })
    return out


def damped_log_odds_combine(probs: list[float], alpha: float = 0.70) -> float:
    """Exact mirror of `epistia::corroboration::combine_corroboration_p` (LOGIT_EPS = 0.01)."""
    LOGIT_EPS = 0.01

    def logit(p: float) -> float:
        c = max(LOGIT_EPS, min(1.0 - LOGIT_EPS, p))
        return math.log(c / (1.0 - c))

    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    finite = [max(0.0, min(1.0, p)) for p in probs if math.isfinite(p)]
    if not finite:
        return 0.5

    max_idx = max(range(len(finite)), key=lambda i: finite[i])
    p_max = finite[max_idx]
    alpha_c = max(0.0, min(1.0, alpha))

    extra_logit = 0.0
    has_extra_pos = False
    for i, p in enumerate(finite):
        if i != max_idx and p > 0.50:
            extra_logit += alpha_c * logit(p)
            has_extra_pos = True

    if not has_extra_pos or alpha_c == 0.0:
        return p_max

    return min(0.995, max(0.0, sigmoid(logit(p_max) + extra_logit)))


def build_tables(summaries: list[dict], nli: list[dict] | None = None) -> tuple[str, str, str]:
    nli = nli or []
    allrows = summaries + nli
    best_acc = max(s["task1"]["bin_acc"] for s in allrows)
    best_ece = min(s["task1"]["ece"] for s in allrows)
    best_brier = min(s["task1"]["brier"] for s in allrows)
    best_p50 = min(s["efficiency"]["p50_ms"] for s in summaries)

    def fmt_pct(v: float, bold: bool = False) -> str:
        s = f"{v*100:.1f}\\%"
        return f"\\textbf{{{s}}}" if bold else s

    def fmt_f3(v: float, bold: bool = False) -> str:
        s = f"{v:.3f}"
        return f"\\textbf{{{s}}}" if bold else s

    fam_map = {"decision": "Cloud Dec.", "decision_local": "Local Dec.", "chat_llm_judge": "Chat Judge",
               "nli_cross_encoder": "NLI (CPU)"}

    # Table 1
    def row1(s: dict) -> str:
        t1, ef = s["task1"], s["efficiency"]
        fam = fam_map[s["family"]]
        p50_s = f"\\textbf{{{ef['p50_ms']:.0f}}}" if ef["p50_ms"] == best_p50 else f"{ef['p50_ms']:.0f}"
        err_s = f"{s['errors']}" if s["errors"] == 0 else f"\\textbf{{{s['errors']}}}"
        rc30 = next(r for r in t1["risk_coverage"] if abs(r["margin"] - 0.30) < 1e-6)
        cov_s = f"{rc30['coverage_clear']*100:.1f}\\%"
        sel_s = f"{rc30['selective_acc_clear']*100:.0f}\\% ({cov_s})"
        out_tok_s = f"{ef['total_output_tokens']:,}"
        if s["family"] == "decision" and ef["total_output_tokens"] > 0:
            out_tok_s += "$^*$"
        return (
            f"{SHORT_LABELS[s['slug']]} & {fam} & "
            f"{fmt_pct(t1['bin_acc'], t1['bin_acc']==best_acc)} & "
            f"{fmt_f3(t1['ece'], t1['ece']==best_ece)} & "
            f"{fmt_f3(t1['brier'], t1['brier']==best_brier)} & "
            f"{sel_s} & "
            f"{fmt_pct(t1['fp_entail_rate'])} & "
            f"{p50_s} & {ef['p95_ms']:.0f} & {out_tok_s} & {err_s} \\\\"
        )

    rows1 = [row1(s) for s in summaries]
    if nli:
        rows1.append("\\midrule")
        rows1 += [row1(s) for s in nli]

    tab1 = r"""\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\caption{\textbf{Task 1: grounded edge entailment and inference cost.} Bin.\ Acc, ECE, Brier ($p \ge 0.50$) and selective accuracy at $m=0.30$ (\textbf{Sel@.3 (Cov)}) are computed over the $N=40$ clear edges (20 entailed + 20 contradicted); \textbf{FP-Ent.}\ over the $N=40$ non-entailed edges ($N=39$ for \texttt{DeepSeek Chat}, parse error on \texttt{E43}) at $p \ge 0.70$. Latency, output tokens and parse errors span all $N=145$ calls per API model. NLI cross-encoders (bottom block) receive the source-paper title prefix (matching API models' \texttt{source\_paper} field without leaking \texttt{candidate\_edge}) and run locally on CPU across the 90--105 items they support (Tasks~1, 3A, 3B). With $N=40$, 95\% Wilson CIs span roughly $\pm$5--10\,pp (Appendix, Table~\ref{tab:ci_models}).}
\label{tab:task1}
\begin{tabular}{llrrrrrrrrr}
\toprule
\textbf{Model} & \textbf{Family} & \textbf{Bin.\ Acc $\uparrow$} & \textbf{ECE $\downarrow$} & \textbf{Brier $\downarrow$} & \textbf{Sel@.3 (Cov)} & \textbf{FP-Ent.\ $\downarrow$} & \textbf{p50 (ms)} & \textbf{p95 (ms)} & \textbf{Out Tok$^*$} & \textbf{Err} \\
\midrule
""" + "\n".join(rows1) + r"""
\bottomrule
\end{tabular}

\vspace{2pt}
\parbox{\textwidth}{\scriptsize $^*$Decision models generate no autoregressive output; OpenRouter reports synthetic billing counts in \texttt{usage.completion\_tokens} (1 per question $=160$ for \texttt{MS Dec-1.1} and \texttt{Pplx v1.3}; serialized JSON payload length $=5{,}158$ for \texttt{Jev 1.14}). Latencies are client wall-clock times across heterogeneous gateways (OpenRouter, native Google and DeepSeek APIs, a local 16\,GB Ollama host, and a 24-thread CPU for NLI encoders---which run in $\sim$5--15\,ms on a single GPU) and are not directly comparable across hardware tiers.}
\end{table*}
"""

    # Table 2
    best_amb = max(s["task2"]["ambiguous_abstain_rate"] for s in summaries)
    rows2 = []
    for s in summaries:
        t2 = s["task2"]
        with_none_halluc = 1.0 - t2["absent_honest_rate"]
        rows2.append(
            f"{SHORT_LABELS[s['slug']]} & "
            f"{fmt_pct(t2['unique_acc'])} & "
            f"{fmt_pct(t2['absent_none_acc'], t2['absent_none_acc']==1.0)} & "
            f"{fmt_pct(t2['ambiguous_abstain_rate'], t2['ambiguous_abstain_rate']==best_amb)} & "
            f"{fmt_pct(t2['no_none_forced_halluc_rate'])} & "
            f"{fmt_pct(with_none_halluc, with_none_halluc==0.0)} \\\\"
        )

    tab2 = r"""\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{5.2pt}
\caption{\textbf{Task 2: retrieval-time candidate selection ($N=30$, $m=0.20$) and \texttt{none}-option ablation ($N=10$ absent queries).} Each cell is based on 10 items (1 item $=10$\,pp). Across the seven decision models, adding \texttt{none} raises mean honesty on absent queries from 45.7\% to 97.1\%, improving strictly on 10/10 independent items (exact sign test $p=0.002$) and 7/7 models ($p=0.016$; 3/7 individually significant at $N=10$; Table~\ref{tab:stats}). NLI cross-encoders are omitted: they have no native multi-candidate \texttt{choice} interface.}
\label{tab:task2}
\begin{tabular}{lrrrrr}
\toprule
\textbf{Model} & \textbf{Unique Winner $\uparrow$} & \textbf{Absent (\texttt{none}) $\uparrow$} & \textbf{Ambig.\ Abstain $\uparrow$} & \textbf{No-\texttt{none} Halluc.\ $\downarrow$} & \textbf{With-\texttt{none} Halluc.\ $\downarrow$} \\
\midrule
""" + "\n".join(rows2) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""

    # Table 3
    best_ow = max(s["task3a"]["epistia_ow_acc"] for s in allrows)
    best_p4 = max(s["task3b"]["f1"] for s in summaries + [n for n in nli if n.get("has_p4")])

    def row3(s: dict) -> str:
        t3a, t3b = s["task3a"], s["task3b"]
        if s["family"] == "nli_cross_encoder" and not s.get("has_p4"):
            p4 = "--- & --- & --- & ---"
        else:
            p4 = (f"{fmt_pct(t3b['recall'])} & {fmt_pct(t3b['f1'], t3b['f1']==best_p4)} & "
                  f"{fmt_pct(t3b['non_exclusive_fp_rate'])} & {fmt_pct(t3b['distinct_scope_fp_rate'])}")
        return (f"{SHORT_LABELS[s['slug']]} & "
                f"{fmt_pct(t3a['epistia_ow_acc'], t3a['epistia_ow_acc']==best_ow)} & "
                f"{fmt_pct(t3a['epistia_cw_fp_rate'])} & {p4} \\\\")

    rows3 = [row3(s) for s in summaries]
    if nli:
        rows3.append("\\midrule")
        rows3 += [row3(s) for s in nli]

    tab3 = r"""\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{2.25pt}
\caption{\textbf{Tasks 3A and 3B: Open-World negation ($N=15$) and contradiction detection ($N=15$, $m=0.20$).} Task~3A uses the two-question protocol (\texttt{positive} + \texttt{explicit\_refutation}). For the 3-way NLI model the two probabilities are its entailment and contradiction heads; binary \textsc{MiniCheck} models have no contradiction head and are tested via a negated hypothesis to illustrate that limitation. One item $=6.7$\,pp; after Holm--Bonferroni correction across six Task~3A tests, only \texttt{Liquid d1.3} vs.\ \texttt{Gem 3.5 FL} remains significant ($p_H=0.023$; Table~\ref{tab:stats}). P4 is not applicable to binary checkers (---).}
\label{tab:task3}
\begin{tabular}{lrrrrrr}
\toprule
\textbf{Model} & \textbf{OW 3-Way Acc $\uparrow$} & \textbf{Closed-World FP $\downarrow$} & \textbf{P4 Recall $\uparrow$} & \textbf{P4 F1 $\uparrow$} & \textbf{Non-Excl.\ FP $\downarrow$} & \textbf{Distinct-Scope FP $\downarrow$} \\
\midrule
""" + "\n".join(rows3) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    return tab1, tab2, tab3


def build_fig_choice_ablation(summaries: list[dict]) -> str:
    coords_no_none = " ".join(f"({SHORT_LABELS[s['slug']]},{s['task2']['no_none_forced_halluc_rate']*100:.1f})" for s in summaries)
    coords_with_none = " ".join(f"({SHORT_LABELS[s['slug']]},{(1.0-s['task2']['absent_honest_rate'])*100:.1f})" for s in summaries)
    coords_ambig = " ".join(f"({SHORT_LABELS[s['slug']]},{s['task2']['ambiguous_abstain_rate']*100:.1f})" for s in summaries)
    xticklabels = ",".join(SHORT_LABELS[s["slug"]] for s in summaries)

    return rf"""\begin{{figure*}}[t]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    name=leftplot,
    ybar=2.2pt,
    bar width=4.6pt,
    width=0.49\textwidth,
    height=5.2cm,
    ylabel={{Forced Hallucination Rate (\% $\downarrow$)}},
    ymin=0, ymax=112,
    symbolic x coords={{{xticklabels}}},
    xtick=data,
    x tick label style={{rotate=32, anchor=east, font=\scriptsize}},
    yticklabel style={{font=\scriptsize}},
    ylabel style={{font=\footnotesize}},
    title={{(a) Absent Queries: No-\texttt{{none}} vs.\ With-\texttt{{none}}}},
    title style={{font=\footnotesize\bfseries}},
    legend style={{at={{(0.5,0.98)}}, anchor=north, legend columns=2, font=\scriptsize, draw=none, fill=white, fill opacity=0.85}},
    ymajorgrids=true,
    grid style={{dashed, gray!30}},
    enlarge x limits=0.08,
    nodes near coords,
    every node near coord/.append style={{/pgf/number format/fixed, /pgf/number format/precision=0, font=\tiny, yshift=0.5pt}},
]
\addplot[fill=red!65!black!75, draw=red!65!black, nodes near coords style={{text=red!65!black}}] coordinates {{{coords_no_none}}};
\addplot[fill=teal!70!black!75, draw=teal!70!black, nodes near coords style={{text=teal!70!black, font=\tiny\bfseries}}] coordinates {{{coords_with_none}}};
\legend{{Without \texttt{{none}}, With \texttt{{none}}}}
\end{{axis}}

\begin{{axis}}[
    at={{($(leftplot.south east)+(1.3cm,0)$)}},
    ybar,
    bar width=8pt,
    width=0.47\textwidth,
    height=5.2cm,
    ylabel={{Honest Abstention Rate (\% $\uparrow$)}},
    ymin=0, ymax=112,
    symbolic x coords={{{xticklabels}}},
    xtick=data,
    x tick label style={{rotate=32, anchor=east, font=\scriptsize}},
    yticklabel style={{font=\scriptsize}},
    ylabel style={{font=\footnotesize}},
    title={{(b) Multi-Winner Ambiguous Queries ($m=0.20$)}},
    title style={{font=\footnotesize\bfseries}},
    ymajorgrids=true,
    grid style={{dashed, gray!30}},
    enlarge x limits=0.08,
    nodes near coords,
    nodes near coords style={{font=\tiny, rotate=0, anchor=south}},
    every node near coord/.append style={{/pgf/number format/fixed, /pgf/number format/precision=0}},
]
\addplot[fill=blue!55!black!70, draw=blue!55!black] coordinates {{{coords_ambig}}};
\end{{axis}}
\end{{tikzpicture}}
\caption{{\textbf{{Task 2: \texttt{{none}}-option ablation and multi-winner behaviour.}} \textbf{{(a)}} Without \texttt{{none}}, decision models commit to a confident wrong answer on 20--80\% of the 10 unanswerable queries (chat judges: 10\%); with \texttt{{none}}, the rate is 0\% for eight of nine models. \textbf{{(b)}} Abstention on the 10 multi-winner queries varies widely across models; each bar is based on 10 items.}}
\label{{fig:choice_ablation}}
\end{{figure*}}
"""


def build_fig_open_world() -> str:
    models_plot = ["liquid", "perplexity", "kev"]
    pts_sup, pts_unp, pts_ref = [], [], []
    for slug in models_plot:
        d = json.loads((BENCH / "results" / f"{slug}.json").read_text())
        for x in d["task3a_open_world_negation"]:
            pt = f"({x['p_positive']:.3f},{x['p_explicit_refutation']:.3f})"
            if x["gold_open_world"] == "supported":
                pts_sup.append(pt)
            elif x["gold_open_world"] == "open_world_unproven":
                pts_unp.append(pt)
            else:
                pts_ref.append(pt)

    # All 9 models: 6 strict entailment decision models first, then 3 truth-steered/chat models
    naive_models = ["liquid", "perplexity", "microsoft", "jev", "gemini", "kev", "openai", "deepseek", "gemini_flash"]
    naive_labels = ",".join(SHORT_LABELS[s] for s in naive_models)
    c_exp, c_unm, c_cnt = [], [], []
    for slug in naive_models:
        d = json.loads((BENCH / "results" / f"{slug}.json").read_text())
        g = {"supported": [], "open_world_unproven": [], "refuted": []}
        for x in d["task3a_ablation_naive"]:
            g[x["gold_open_world"]].append(x["p_negated_true"])
        lbl = SHORT_LABELS[slug]
        c_exp.append(f"({lbl},{sum(g['supported'])/len(g['supported']):.3f})")
        c_unm.append(f"({lbl},{sum(g['open_world_unproven'])/len(g['open_world_unproven']):.3f})")
        c_cnt.append(f"({lbl},{sum(g['refuted'])/len(g['refuted']):.3f})")

    return rf"""\begin{{figure*}}[t]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    name=naiveplot,
    ybar=1.2pt,
    bar width=3.8pt,
    width=0.51\textwidth,
    height=5.4cm,
    ylabel={{Mean $P(\text{{negated claim}} \mid \text{{state}})$}},
    ymin=0, ymax=1.10,
    symbolic x coords={{{naive_labels}}},
    xtick=data,
    x tick label style={{rotate=34, anchor=east, font=\scriptsize}},
    yticklabel style={{font=\scriptsize}},
    ylabel style={{font=\footnotesize}},
    title={{(a) Naive Single-Prompt Negation (9 Models)}},
    title style={{font=\footnotesize\bfseries}},
    legend style={{at={{(0.5,0.98)}}, anchor=north, legend columns=3, font=\tiny, draw=none, fill=white, fill opacity=0.88}},
    ymajorgrids=true,
    grid style={{dashed, gray!30}},
    enlarge x limits=0.08,
]
\addplot[fill=teal!70!black!75, draw=teal!70!black] coordinates {{{' '.join(c_exp)}}};
\addplot[fill=orange!80!black!75, draw=orange!80!black] coordinates {{{' '.join(c_unm)}}};
\addplot[fill=red!65!black!75, draw=red!65!black] coordinates {{{' '.join(c_cnt)}}};
\legend{{Explicit Ref., Unmentioned, Counterexample}}
\end{{axis}}

\begin{{axis}}[
    at={{($(naiveplot.south east)+(1.35cm,0)$)}},
    width=0.43\textwidth,
    height=5.4cm,
    xlabel={{$p_{{\text{{positive}}}}$ (Does state support $C$?)}},
    ylabel={{$p_{{\text{{explicit\_refutation}}}}$ (Explicitly false?)}},
    xmin=-0.04, xmax=1.04,
    ymin=-0.04, ymax=1.04,
    xtick={{0,0.3,0.5,0.7,1.0}},
    ytick={{0,0.3,0.5,0.7,1.0}},
    tick label style={{font=\scriptsize}},
    label style={{font=\footnotesize}},
    title={{(b) 2-Question Decomposition ($m=0.20$)}},
    title style={{font=\footnotesize\bfseries}},
    legend style={{at={{(0.98,0.98)}}, anchor=north east, font=\tiny, draw=gray!50, fill=white, fill opacity=0.92}},
]
% Decision regions
\fill[teal!10] (axis cs:0,0.7) rectangle (axis cs:0.3,1.0);
\fill[orange!10] (axis cs:0,0) rectangle (axis cs:0.3,0.7);
\fill[red!10] (axis cs:0.7,0) rectangle (axis cs:1.0,1.0);
\fill[gray!12] (axis cs:0.3,0) rectangle (axis cs:0.7,1.0);
\draw[dashed, gray!70] (axis cs:0.3,0) -- (axis cs:0.3,1.0);
\draw[dashed, gray!70] (axis cs:0.7,0) -- (axis cs:0.7,1.0);
\draw[dashed, gray!70] (axis cs:0,0.7) -- (axis cs:0.3,0.7);
\node[font=\tiny\bfseries, text=teal!60!black, anchor=center] at (axis cs:0.18,0.86) {{Supported}};
\node[font=\tiny\bfseries, text=orange!70!black, anchor=center, align=center] at (axis cs:0.15,0.42) {{OpenWorld\\Unproven}};
\node[font=\tiny\bfseries, text=red!65!black, anchor=center] at (axis cs:0.85,0.48) {{Refuted}};
\node[font=\tiny, text=gray!70!black, rotate=90] at (axis cs:0.50,0.55) {{Uncertain}};

\addplot[only marks, mark=triangle*, mark size=2.3pt, color=teal!70!black] coordinates {{{' '.join(pts_sup)}}};
\addplot[only marks, mark=square*, mark size=2.0pt, color=orange!80!black] coordinates {{{' '.join(pts_unp)}}};
\addplot[only marks, mark=*, mark size=2.0pt, color=red!65!black] coordinates {{{' '.join(pts_ref)}}};
\legend{{Explicit Ref., Unmentioned, Counterexample}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{\textbf{{Task 3A: single negated prompt vs.\ two-question protocol.}} \textbf{{(a)}} With a single negated prompt, the six strict decision models assign low probabilities ($p \le 0.27$) to both unmentioned claims and supported counterexamples, so the two cannot be separated; \texttt{{GPT-6 Luna}} and the chat judges place unmentioned claims nearer $0.4$--$0.5$. \textbf{{(b)}} With \texttt{{positive}} and \texttt{{explicit\_refutation}} asked in one call, the three classes occupy distinct regions of the plane (pooled predictions of \texttt{{Liquid d1.3}}, \texttt{{Pplx v1.3}} and \texttt{{Kev 9B}}; $N=15$ items per model).}}
\label{{fig:open_world}}
\end{{figure*}}
"""


def build_fig_pareto_and_corrob(summaries: list[dict]) -> str:
    pts_cloud, pts_local, pts_chat, annots = [], [], [], []
    offsets = {
        "jev": ("above", "1pt"),
        "gemini": ("above right", "-1pt"),
        "openai": ("above right", "0pt"),
        "microsoft": ("above", "1pt"),
        "liquid": ("below right", "0pt"),
        "perplexity": ("below right", "0pt"),
        "kev": ("below", "0pt"),
        "deepseek": ("below", "1pt"),
        "gemini_flash": ("above", "1pt"),
    }
    for s in summaries:
        x = s["efficiency"]["p50_ms"]
        y = s["task1"]["brier"]
        pt = f"({x:.0f},{y:.4f})"
        if s["family"] == "decision":
            pts_cloud.append(pt)
        elif s["family"] == "decision_local":
            pts_local.append(pt)
        else:
            pts_chat.append(pt)
        anchor, _ = offsets.get(s["slug"], ("above", "0pt"))
        annots.append(f"\\node[font=\\tiny, {anchor}] at (axis cs:{x:.0f},{y:.4f}) {{{SHORT_LABELS[s['slug']]}}};")

    # Exact Rust `combine_corroboration_p` curves for k = 1..5 independent sources
    ks = [1, 2, 3, 4, 5]
    c_pos65 = " ".join(f"({k},{damped_log_odds_combine([0.65]*k):.4f})" for k in ks)
    c_pos62 = " ".join(f"({k},{damped_log_odds_combine([0.62]*k):.4f})" for k in ks)
    c_rehab = " ".join(f"({k},{damped_log_odds_combine([0.25] + [0.85]*(k-1)):.4f})" for k in ks)
    c_neg30 = " ".join(f"({k},{damped_log_odds_combine([0.30]*k):.4f})" for k in ks)

    return rf"""\begin{{figure*}}[t]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    name=pareto,
    width=0.43\textwidth,
    height=5.2cm,
    xlabel={{Median Latency p50 (ms $\downarrow$)}},
    ylabel={{Brier Score on Clear Edges ($\downarrow$)}},
    xmin=150, xmax=605,
    ymin=-0.005, ymax=0.122,
    ytick={{0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12}},
    yticklabel style={{font=\scriptsize, /pgf/number format/fixed, /pgf/number format/precision=2}},
    xticklabel style={{font=\scriptsize}},
    label style={{font=\footnotesize}},
    title={{(a) Calibration vs.\ Latency (Task 1)}},
    title style={{font=\footnotesize\bfseries}},
    legend style={{at={{(0.57,0.98)}}, anchor=north, font=\tiny, draw=gray!50, fill=white, fill opacity=0.92}},
    grid=both,
    grid style={{dashed, gray!25}},
]
\addplot[only marks, mark=*, mark size=2.5pt, color=blue!65!black] coordinates {{{' '.join(pts_cloud)}}};
\addplot[only marks, mark=square*, mark size=2.5pt, color=teal!70!black] coordinates {{{' '.join(pts_local)}}};
\addplot[only marks, mark=diamond*, mark size=3.0pt, color=red!65!black] coordinates {{{' '.join(pts_chat)}}};
\legend{{Cloud Decision, Local Decision, Chat LLM-Judge}}
{chr(10).join(annots)}
\end{{axis}}

\begin{{axis}}[
    at={{($(pareto.south east)+(1.55cm,0)$)}},
    width=0.43\textwidth,
    height=5.2cm,
    xlabel={{Number of Independent Sources $k$}},
    ylabel={{Combined Edge Probability $\hat{{p}}_e$}},
    xmin=0.8, xmax=5.2,
    ymin=0.20, ymax=1.03,
    xtick={{1,2,3,4,5}},
    yticklabel style={{font=\scriptsize, /pgf/number format/fixed, /pgf/number format/precision=1}},
    xticklabel style={{font=\scriptsize}},
    label style={{font=\footnotesize}},
    title={{(b) Positive-Only Damped Log-Odds ($\alpha=0.70$)}},
    title style={{font=\footnotesize\bfseries}},
    legend style={{at={{(0.98,0.03)}}, anchor=south east, font=\tiny, draw=gray!50, fill=white, fill opacity=0.92}},
    grid=both,
    grid style={{dashed, gray!25}},
]
\draw[dashed, teal!60!black, thick] (axis cs:0.8,0.70) -- (axis cs:5.2,0.70);
\node[font=\tiny, text=teal!60!black, anchor=north east] at (axis cs:5.15,0.692) {{Confirmation gate ($0.5+m=0.70$)}};
\addplot[thick, mark=*, color=blue!65!black] coordinates {{{c_pos65}}};
\addplot[thick, mark=triangle*, color=cyan!70!black] coordinates {{{c_pos62}}};
\addplot[thick, mark=diamond*, color=teal!70!black] coordinates {{{c_rehab}}};
\addplot[thick, dashed, mark=square*, color=red!65!black] coordinates {{{c_neg30}}};
\legend{{$p_i=0.65$ (corrob.), $p_i=0.62$ (corrob.), $[0.25]+(k\!-\!1)\times 0.85$ (rehab.), $p_i=0.30$ (bounded neg.)}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{\textbf{{(a) Brier score vs.\ median latency on Task 1; (b) the corroboration rule.}} \textbf{{(a)}} Several decision models combine lower Brier scores than both chat judges with lower median latency; latencies were measured across different gateways and are only indicative, except for \texttt{{Gemini Dec-1}} vs.\ \texttt{{Gem 3.5 FL}}, which share the native Google API (271 vs.\ 418\,ms). \textbf{{(b)}} Behaviour of Eq.~\ref{{eq:corrob}} ($\alpha=0.70$): two to three independent tentative sources cross the $0.70$ confirmation threshold, while repeated weak sources stay at their maximum. Panel (b) plots the formula itself and is not an empirical result.}}
\label{{fig:pareto_corrob}}
\end{{figure*}}
"""


def build_table_public_eval(nli_sf: list[dict] | None = None) -> str:
    """Table 5: Large-Scale Public Validation on SciFact Dev (N=300) and LoCoMo-Adversarial (N=892)."""
    sf = json.loads((REPO / "benchmarks" / "public_eval" / "scifact" / "summary.json").read_text(encoding="utf-8"))
    lc = json.loads((REPO / "benchmarks" / "public_eval" / "locomo" / "summary.json").read_text(encoding="utf-8"))
    lc_models = lc["models"]

    # Compute mid-range probability share p in (0.20, 0.80) per LoCoMo model directly from results/*.json
    mid_share = {}
    for m in lc_models:
        preds = json.loads((REPO / "benchmarks" / "public_eval" / "locomo" / "results" / f"{m['slug']}.json").read_text(encoding="utf-8"))["predictions"]
        mid_share[m["slug"]] = sum(1 for r in preds if 0.20 < r["p_answerable"] < 0.80) / max(1, len(preds))

    nli_sf = nli_sf or []
    best_sf_acc = max(s["acc_3way"] for s in sf + nli_sf)
    best_sf_f1 = max(s["macro_f1"] for s in sf + nli_sf)
    best_sf_sel = max(s["selective_acc"] for s in sf + nli_sf)
    best_sf_p50 = min(s["p50_ms"] for s in sf)

    rows_sf = []
    for s in sf + nli_sf:
        if s is (nli_sf[0] if nli_sf else None):
            rows_sf.append("\\cmidrule(lr){1-8}")
        acc_s = f"\\textbf{{{s['acc_3way']*100:.1f}\\%}}" if abs(s["acc_3way"] - best_sf_acc) < 5e-4 else f"{s['acc_3way']*100:.1f}\\%"
        f1_s = f"\\textbf{{{s['macro_f1']*100:.1f}\\%}}" if abs(s["macro_f1"] - best_sf_f1) < 5e-4 else f"{s['macro_f1']*100:.1f}\\%"
        sel_s = f"\\textbf{{{s['selective_acc']*100:.1f}\\%}} ({s['selective_cov']*100:.0f}\\%)" if abs(s["selective_acc"] - best_sf_sel) < 5e-4 else f"{s['selective_acc']*100:.1f}\\% ({s['selective_cov']*100:.0f}\\%)"
        p50_s = f"\\textbf{{{s['p50_ms']:.0f}}}" if s["p50_ms"] == best_sf_p50 else f"{s['p50_ms']:.0f}"
        tok_s = f"{s['total_output_tokens']:,}"
        if s["family"] == "decision" and s["total_output_tokens"] > 0:
            tok_s += "$^*$"
        name_s = SHORT_LABELS[s["slug"]]
        if s.get("n", 300) < 300:
            name_s += "$^\\dagger$"
        rows_sf.append(
            f"{name_s} & {acc_s} & {f1_s} & "
            f"{s['nei_fp_rate']*100:.1f}\\% & {s['clear_brier']:.3f} & "
            f"{sel_s} & {p50_s} & {tok_s} \\\\"
        )

    best_lc_adv = max(s["adv_abstain_m20"] for s in lc_models)
    best_lc_auc = max(s["auroc_hit"] for s in lc_models)
    best_lc_brier = min(s["brier_hit"] for s in lc_models)
    best_lc_sel = max(s["sel30_acc_hit"] for s in lc_models)
    best_lc_p50 = min(s["p50_ms"] for s in lc_models)

    rows_lc = []
    for s in lc_models:
        adv_s = f"\\textbf{{{s['adv_abstain_m20']*100:.1f}\\%}}" if abs(s["adv_abstain_m20"] - best_lc_adv) < 5e-4 else f"{s['adv_abstain_m20']*100:.1f}\\%"
        auc_s = f"\\textbf{{{s['auroc_hit']:.3f}}}" if abs(s["auroc_hit"] - best_lc_auc) < 5e-4 else f"{s['auroc_hit']:.3f}"
        br_s = f"\\textbf{{{s['brier_hit']:.3f}}}" if abs(s["brier_hit"] - best_lc_brier) < 5e-4 else f"{s['brier_hit']:.3f}"
        sel_s = f"\\textbf{{{s['sel30_acc_hit']*100:.1f}\\%}} ({s['sel30_cov_hit']*100:.0f}\\%)" if abs(s["sel30_acc_hit"] - best_lc_sel) < 5e-4 else f"{s['sel30_acc_hit']*100:.1f}\\% ({s['sel30_cov_hit']*100:.0f}\\%)"
        p50_s = f"\\textbf{{{s['p50_ms']:.0f}}}" if s["p50_ms"] == best_lc_p50 else f"{s['p50_ms']:.0f}"
        mid_s = f"{mid_share[s['slug']]*100:.1f}\\%"
        if s["family"] == "chat_llm_judge":
            mid_s = f"\\textbf{{{mid_s}}}"
        rows_lc.append(
            f"{SHORT_LABELS[s['slug']]} & {adv_s} & {s['ans_accept_hit_m20']*100:.1f}\\% & "
            f"{auc_s} & {br_s} & {sel_s} & {mid_s} & {p50_s} \\\\"
        )

    return r"""\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{2.1pt}
\caption{\textbf{Public benchmarks: \textsc{SciFact} Dev ($N=300$, 3-way) and \textsc{LoCoMo}-Adversarial ($N=892$: all 446 Category-5 unanswerable + 446 stratified answerable).} \textbf{Panel A:} all models use the two-question mapping at $m=0.20$; NLI cross-encoders (bottom block) run locally on CPU over sentence-aligned 400-token document chunks (\texttt{DeBERTa-v3-L NLI} uses simplex-consistent chunks; binary \textsc{MiniCheck} models lack a native contradiction head---see text for their binary \texttt{SUPPORT} parity). 3-way accuracy among the top models does not differ significantly (\texttt{Pplx v1.3} vs.\ \texttt{DeepSeek Chat}: McNemar $p=1.0$); the difference lies in \emph{selective coverage}. \textbf{Panel B:} under identical hybrid retrieval (Recall@8+win $=79.1\%$), both chat judges concentrate almost all probability mass at the extremes and reach significantly lower AUROC than every decision model (paired bootstrap, Table~\ref{tab:stats}). NLI encoders are omitted from Panel~B because multi-turn dialogue answerability ($\sim$1{,}300 tokens) exceeds their 512-token window and $(\text{premise}, \text{hypothesis})$ format.}
\label{tab:public}
\begin{tabular}{lrrrrrrr}
\toprule
\multicolumn{8}{l}{\textbf{Panel A: \textsc{SciFact} Dev ($N=300$: 124 \texttt{SUPPORT}, 64 \texttt{CONTRADICT}, 112 \texttt{NOT\_ENOUGH\_INFO}; $m=0.20$)}} \\
\midrule
\textbf{Model} & \textbf{3-Way Acc $\uparrow$} & \textbf{Macro-F1 $\uparrow$} & \textbf{NEI FP $\downarrow$} & \textbf{Clear Brier $\downarrow$} & \textbf{Sel Acc (Cov)} & \textbf{p50 (ms)} & \textbf{Out Tok$^*$} \\
\midrule
""" + "\n".join(rows_sf) + r"""
\midrule
\multicolumn{8}{l}{\textbf{Panel B: \textsc{LoCoMo}-Adversarial ($N=892$: 446 Cat-5 Adv.\ + 446 Cat 1--4 Ans.; $m=0.20$, Hit Subset $N=706$)}} \\
\midrule
\textbf{Model} & \textbf{Adv Abstain $\uparrow$} & \textbf{Ans Rec (Hit) $\uparrow$} & \textbf{AUROC $\uparrow$} & \textbf{Brier $\downarrow$} & \textbf{Sel@.3 (Cov)} & \textbf{Mid $p\!\in\!(.2,.8)$} & \textbf{p50 (ms)} \\
\midrule
""" + "\n".join(rows_lc) + r"""
\bottomrule
\end{tabular}
\par\vspace{2pt}\parbox{\textwidth}{\scriptsize $^*$OpenRouter synthetic billing tokens (1 per evaluated question, i.e., 2 per 2-question pass; zero prose generated). $^\dagger$\texttt{MS Dec-1.1}: $N=297$ (3 HTTP 429 rate limits on items 502, 1175, 1290). Local NLI CPU latencies (24 threads) are not directly comparable to datacenter-GPU API latencies ($\sim$5--15\,ms on a single GPU).}
\end{table*}
"""


def main() -> None:
    summaries = json.loads((BENCH / "summary.json").read_text(encoding="utf-8"))
    nli_raw = load_nli_raw()
    nli_sum = nli_decision_summaries(nli_raw)
    tab1, tab2, tab3 = build_tables(summaries, nli_sum)
    (GEN / "tab_task1.tex").write_text(tab1, encoding="utf-8")
    (GEN / "tab_task2.tex").write_text(tab2, encoding="utf-8")
    (GEN / "tab_task3.tex").write_text(tab3, encoding="utf-8")
    (GEN / "tab_public_eval.tex").write_text(build_table_public_eval(nli_scifact_summaries(nli_raw)), encoding="utf-8")
    (GEN / "fig_choice_ablation.tex").write_text(build_fig_choice_ablation(summaries), encoding="utf-8")
    (GEN / "fig_open_world.tex").write_text(build_fig_open_world(), encoding="utf-8")
    (GEN / "fig_pareto_corrob.tex").write_text(build_fig_pareto_and_corrob(summaries), encoding="utf-8")
    print("Generated 4 LaTeX tables and 3 PGFPlots figures in", GEN, "| NLI models:", list(nli_raw))


if __name__ == "__main__":
    main()
