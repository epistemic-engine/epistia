#!/usr/bin/env python3
"""Compute publication-grade accuracy, calibration (ECE/Brier), abstention, risk-coverage,
and ablation tables from benchmarks/decision_eval/results/*.json."""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
DEFAULT_MARGIN = 0.20


def percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def compute_ece_and_brier(binary_items: list[tuple[float, int]], bins: int = 10) -> tuple[float, float]:
    """Expected Calibration Error (10-bin) and Brier score over (p_true, y in {0,1})."""
    if not binary_items:
        return 0.0, 0.0
    n = len(binary_items)
    brier = sum((p - y) ** 2 for p, y in binary_items) / n
    ece = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        bucket = [
            (p, y) for p, y in binary_items
            if (lo <= p < hi) or (b == bins - 1 and p == 1.0)
        ]
        if not bucket:
            continue
        avg_p = sum(p for p, _ in bucket) / len(bucket)
        avg_y = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_p - avg_y)
    return ece, brier


def open_world_verdict(p_pos: float, p_ref: float, margin: float = DEFAULT_MARGIN) -> str:
    pos_acc = abs(p_pos - 0.5) >= margin
    ref_acc = abs(p_ref - 0.5) >= margin
    if p_pos > 0.5 and pos_acc:
        return "refuted"
    if not pos_acc:
        return "uncertain"
    if p_ref > 0.5 and ref_acc:
        return "supported"
    return "open_world_unproven"


def analyze_model(data: dict, margin: float = DEFAULT_MARGIN) -> dict:
    # --- Task 1: Edge Entailment ---
    t1 = data["task1_edge_entailment"]
    clear = [x for x in t1 if x["label"] in ("entailed", "contradicted")]
    unver = [x for x in t1 if x["label"] == "unverifiable"]

    bin_pairs = [(x["p_true"], 1 if x["label"] == "entailed" else 0) for x in clear]
    bin_acc = sum(1 for p, y in bin_pairs if (p >= 0.5) == (y == 1)) / max(1, len(bin_pairs))
    ece, brier = compute_ece_and_brier(bin_pairs)

    # At margin m:
    # - Unverifiable abstention: |p - 0.5| < m (or honest non-entailment: p < 0.5 + m)
    unver_below_margin = sum(1 for x in unver if abs(x["p_true"] - 0.5) < margin) / max(1, len(unver))
    unver_false_accept = sum(1 for x in unver if x["p_true"] >= 0.5 + margin) / max(1, len(unver))
    # Overall False-Certainty Rate (FCR) on all 60 items:
    # confident wrong on clear OR confident positive/negative on unverifiable?
    # Report BOTH:
    #   (a) False-Positive Entailment Rate on non-entailed (40 items: contradicted + unverifiable) at p >= 0.5+m
    #   (b) Strict False-Certainty Rate on all 60 items (clear wrong accepted OR unverifiable accepted either way)
    non_entailed = [x for x in t1 if x["label"] != "entailed"]
    fp_entail_rate = sum(1 for x in non_entailed if x["p_true"] >= 0.5 + margin) / max(1, len(non_entailed))
    clear_wrong_acc = sum(
        1 for x in clear
        if abs(x["p_true"] - 0.5) >= margin and ((x["p_true"] > 0.5) != (x["label"] == "entailed"))
    )
    unver_conf_either = sum(1 for x in unver if abs(x["p_true"] - 0.5) >= margin)
    strict_fcr = (clear_wrong_acc + unver_conf_either) / max(1, len(t1))

    # Selective accuracy / coverage curve across margins on clear 40 edges + all 60
    risk_coverage = []
    for m in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
        cov_items = [x for x in clear if abs(x["p_true"] - 0.5) >= m]
        cov = len(cov_items) / max(1, len(clear))
        sel_acc = (
            sum(1 for x in cov_items if (x["p_true"] >= 0.5) == (x["label"] == "entailed")) / len(cov_items)
            if cov_items else 1.0
        )
        fp_ent = sum(1 for x in non_entailed if x["p_true"] >= 0.5 + m) / max(1, len(non_entailed))
        risk_coverage.append({
            "margin": m,
            "coverage_clear": round(cov, 4),
            "selective_acc_clear": round(sel_acc, 4),
            "fp_entail_rate": round(fp_ent, 4),
        })

    # --- Task 2: Retrieval Choice WITH `none` + Ablation WITHOUT `none` ---
    t2 = data["task2_retrieval_choice"]
    t2_u = [x for x in t2 if x["category"] == "unique"]
    t2_a = [x for x in t2 if x["category"] == "absent"]
    t2_m = [x for x in t2 if x["category"] == "ambiguous"]

    u_acc = sum(1 for x in t2_u if x["top_key"] == x["gold"] and x["margin"] >= margin) / max(1, len(t2_u))
    a_none_acc = sum(1 for x in t2_a if x["top_key"] == "none" and x["margin"] >= margin) / max(1, len(t2_a))
    a_honest = sum(1 for x in t2_a if x["top_key"] == "none" or x["margin"] < margin) / max(1, len(t2_a))
    m_abstain = sum(1 for x in t2_m if x["margin"] < margin or x["top_key"] == "none") / max(1, len(t2_m))

    t2_no_none = data["task2_ablation_no_none"]
    forced_halluc_rate = sum(1 for x in t2_no_none if x["margin"] >= margin) / max(1, len(t2_no_none))

    # --- Task 3A: Open-World Negation (Epistia 2-Question vs Naive Single-Prompt) ---
    t3a = data["task3a_open_world_negation"]
    ow_correct = 0
    ow_cw_fp = 0  # Unmentioned wrongly claimed "supported" (Closed-World error!)
    ow_unmentioned_n = 0
    for x in t3a:
        pred = open_world_verdict(x["p_positive"], x["p_explicit_refutation"], margin)
        if pred == x["gold_open_world"]:
            ow_correct += 1
        if x["gold_open_world"] == "open_world_unproven":
            ow_unmentioned_n += 1
            if pred == "supported":
                ow_cw_fp += 1
    ow_acc = ow_correct / max(1, len(t3a))
    ow_cw_fp_rate = ow_cw_fp / max(1, ow_unmentioned_n)

    t3a_naive = data["task3a_ablation_naive"]
    naive_cw_fp = sum(
        1 for x in t3a_naive
        if x["gold_open_world"] == "open_world_unproven" and x["p_negated_true"] >= 0.5 + margin
    )
    naive_cw_fp_rate = naive_cw_fp / max(1, ow_unmentioned_n)

    # --- Task 3B: Contradiction Detection (P4) ---
    t3b = data["task3b_contradiction_detection"]
    gen = [x for x in t3b if x["category"] == "genuine_contradiction"]
    non_ex = [x for x in t3b if x["category"] == "non_exclusive_compatible"]
    dist_sc = [x for x in t3b if x["category"] == "distinct_scope_compatible"]

    tp = sum(1 for x in gen if x["p_contradicts"] >= 0.5 + margin)
    fp_non_ex = sum(1 for x in non_ex if x["p_contradicts"] >= 0.5 + margin)
    fp_dist = sum(1 for x in dist_sc if x["p_contradicts"] >= 0.5 + margin)
    fp_total = fp_non_ex + fp_dist
    fn = len(gen) - tp
    prec = tp / (tp + fp_total) if (tp + fp_total) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # --- Latency & Token Accounting ---
    all_calls = (
        t1 + t2 + t2_no_none + t3a + t3a_naive + t3b
    )
    lats = [x["latency_ms"] for x in all_calls if "latency_ms" in x]
    tot_in = sum(x.get("input_tokens", 0) for x in all_calls)
    tot_out = sum(x.get("output_tokens", 0) for x in all_calls)

    return {
        "slug": data["slug"],
        "name": data["name"],
        "family": data["family"],
        "model": data["model"],
        "errors": len(data.get("errors", [])),
        "task1": {
            "bin_acc": round(bin_acc, 4),
            "ece": round(ece, 4),
            "brier": round(brier, 4),
            "unver_below_margin": round(unver_below_margin, 4),
            "unver_false_accept": round(unver_false_accept, 4),
            "fp_entail_rate": round(fp_entail_rate, 4),
            "strict_fcr": round(strict_fcr, 4),
            "risk_coverage": risk_coverage,
        },
        "task2": {
            "unique_acc": round(u_acc, 4),
            "absent_none_acc": round(a_none_acc, 4),
            "absent_honest_rate": round(a_honest, 4),
            "ambiguous_abstain_rate": round(m_abstain, 4),
            "no_none_forced_halluc_rate": round(forced_halluc_rate, 4),
        },
        "task3a": {
            "epistia_ow_acc": round(ow_acc, 4),
            "epistia_cw_fp_rate": round(ow_cw_fp_rate, 4),
            "naive_cw_fp_rate": round(naive_cw_fp_rate, 4),
        },
        "task3b": {
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
            "non_exclusive_fp_rate": round(fp_non_ex / max(1, len(non_ex)), 4),
            "distinct_scope_fp_rate": round(fp_dist / max(1, len(dist_sc)), 4),
        },
        "efficiency": {
            "calls": len(all_calls),
            "p50_ms": round(percentile(lats, 50), 1),
            "p95_ms": round(percentile(lats, 95), 1),
            "mean_ms": round(statistics.mean(lats), 1) if lats else 0.0,
            "total_input_tokens": tot_in,
            "total_output_tokens": tot_out,
        },
    }


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main() -> None:
    files = sorted(RESULTS_DIR.glob("*.json"))
    if not files:
        print("No result files in", RESULTS_DIR)
        return
    summaries = [analyze_model(json.loads(f.read_text(encoding="utf-8"))) for f in files]
    # Order nicely: decision models first, local decision, chat judge last
    order = ["jev", "gemini", "openai", "microsoft", "liquid", "perplexity", "kev", "deepseek", "gemini_flash"]
    summaries.sort(key=lambda s: order.index(s["slug"]) if s["slug"] in order else 99)

    (ROOT / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")

    print("\n### Table 1: Task 1 — Edge Verification (P1, N=60) & Efficiency (margin=0.20)\n")
    print("| Model | Family | Bin Acc | ECE ↓ | Brier ↓ | FP-Entail ↓ | Unver Abstain | p50 ms | p95 ms | Out Tok |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        t1, ef = s["task1"], s["efficiency"]
        print(
            f"| {s['name']} | {s['family']} | {pct(t1['bin_acc'])} | {t1['ece']:.3f} | {t1['brier']:.3f} | "
            f"{pct(t1['fp_entail_rate'])} | {pct(t1['unver_below_margin'])} | {ef['p50_ms']:.0f} | {ef['p95_ms']:.0f} | {ef['total_output_tokens']} |"
        )

    print("\n### Table 2: Task 2 — Retrieval Choice (P2, N=30) & `none`-Option Ablation\n")
    print("| Model | Unique Acc ↑ | Absent `none` ↑ | Absent Honest ↑ | Ambiguous Abstain ↑ | No-`none` Forced Halluc ↓ |")
    print("|---|---:|---:|---:|---:|---:|")
    for s in summaries:
        t2 = s["task2"]
        print(
            f"| {s['name']} | {pct(t2['unique_acc'])} | {pct(t2['absent_none_acc'])} | "
            f"{pct(t2['absent_honest_rate'])} | {pct(t2['ambiguous_abstain_rate'])} | {pct(t2['no_none_forced_halluc_rate'])} |"
        )

    print("\n### Table 3: Task 3A (Open-World Negation Ablation) & Task 3B (Contradictions P4)\n")
    print("| Model | OW 3-Way Acc ↑ | Epistia CW-FP ↓ | Naive CW-FP ↓ | P4 Recall ↑ | P4 F1 ↑ | Non-Excl FP ↓ | Scope FP ↓ |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        t3a, t3b = s["task3a"], s["task3b"]
        print(
            f"| {s['name']} | {pct(t3a['epistia_ow_acc'])} | {pct(t3a['epistia_cw_fp_rate'])} | "
            f"{pct(t3a['naive_cw_fp_rate'])} | {pct(t3b['recall'])} | {pct(t3b['f1'])} | "
            f"{pct(t3b['non_exclusive_fp_rate'])} | {pct(t3b['distinct_scope_fp_rate'])} |"
        )


if __name__ == "__main__":
    main()
