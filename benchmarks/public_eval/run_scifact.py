#!/usr/bin/env python3
"""Run Epistia's 2-question single-pass Open-World decomposition on the official
SciFact dev set (Wadden et al., EMNLP 2020; N = 300: 124 SUPPORT, 64 CONTRADICT,
112 NOT_ENOUGH_INFO) across Decision Models and Chat LLM-as-Judge baselines.

Reuses the exact API clients from `benchmarks/decision_eval/run_benchmark.py`.
"""
import argparse
import concurrent.futures
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "benchmarks" / "decision_eval"))
import run_benchmark as rb  # noqa: E402

OUT_DIR = REPO / "benchmarks" / "public_eval" / "scifact"
RESULTS_DIR = OUT_DIR / "results"
DEFAULT_DATA_DIR = Path("/tmp/public_bench/scifact/data")
DEFAULT_MARGIN = 0.20


def load_scifact(data_dir: Path) -> list[dict]:
    corpus = {}
    for line in (data_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            corpus[d["doc_id"]] = d

    items = []
    for line in (data_dir / "claims_dev.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cl = json.loads(line)
        ev = cl.get("evidence", {})
        if not ev:
            gold = "NOT_ENOUGH_INFO"
        else:
            lbls = {e["label"] for doc_evs in ev.values() for e in doc_evs}
            gold = "SUPPORT" if "SUPPORT" in lbls else "CONTRADICT"

        docs_text = []
        for doc_id in cl["cited_doc_ids"]:
            d = corpus[doc_id]
            body = " ".join(s.strip() for s in d["abstract"])
            docs_text.append(f"[{doc_id}] {d['title'].strip()}\n{body}")
        abstract_text = "\n\n".join(docs_text)[:7500]
        items.append({
            "id": cl["id"],
            "claim": cl["claim"],
            "gold": gold,
            "cited_doc_ids": cl["cited_doc_ids"],
            "abstract": abstract_text,
        })
    return items


def predict_scifact_3way(p_pos: float, p_ref: float, margin: float = DEFAULT_MARGIN) -> tuple[str, bool]:
    """Map Epistia's 2-question (positive, explicit_refutation) outputs to SciFact 3-way labels.
    Returns (predicted_label, is_uncertain_margin)."""
    pos_acc = abs(p_pos - 0.5) >= margin
    ref_acc = abs(p_ref - 0.5) >= margin
    if p_pos > 0.5 and pos_acc:
        return "SUPPORT", False
    if p_pos < 0.5 and pos_acc and p_ref > 0.5 and ref_acc:
        return "CONTRADICT", False
    if not pos_acc or (p_pos < 0.5 and not ref_acc and p_ref > 0.5):
        return "NOT_ENOUGH_INFO", True
    return "NOT_ENOUGH_INFO", False


def eval_one(spec: dict, api_key: str | None, item: dict) -> dict:
    state = {"scientific_abstract": item["abstract"]}
    qs = {
        "positive": {
            "type": "noul",
            "instructions": (
                f"Judging ONLY from scientific_abstract alone (no outside knowledge), "
                f"does the abstract SUPPORT the scientific claim: \"{item['claim']}\"?"
            ),
        },
        "explicit_refutation": {
            "type": "noul",
            "instructions": (
                f"Judging ONLY from scientific_abstract alone, is there an EXPLICIT statement or "
                f"finding that REFUTES / CONTRADICTS \"{item['claim']}\" "
                f"(rather than merely not mentioning or not testing it)?"
            ),
        },
    }
    res = rb.eval_call(spec, state, qs, api_key)
    p_pos = rb.extract_noul_p(res["answers"]["positive"])
    p_ref = rb.extract_noul_p(res["answers"]["explicit_refutation"])
    return {
        "id": item["id"],
        "gold": item["gold"],
        "p_positive": p_pos,
        "p_explicit_refutation": p_ref,
        "latency_ms": res["latency_ms"],
        "input_tokens": res["input_tokens"],
        "output_tokens": res["output_tokens"],
    }


def run_model(slug: str, items: list[dict], workers: int = 6, force: bool = False) -> Path:
    spec = rb.MODEL_REGISTRY[slug]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{slug}.json"
    if out_path.exists() and not force:
        print(f"[SKIP] scifact/{slug}: already exists", flush=True)
        return out_path

    api_key = os.environ.get(spec["env_key"]) if spec["env_key"] else None
    if spec["env_key"] and not api_key:
        raise RuntimeError(f"Missing env var {spec['env_key']} for {slug}")

    # Local Ollama is single-GPU; keep concurrency at 1
    eff_workers = 1 if spec["family"] == "decision_local" else workers
    print(f"\n=== SciFact (N={len(items)}): {spec['name']} (workers={eff_workers}) ===", flush=True)
    t0 = time.time()
    rows = []
    errors = []

    if eff_workers == 1:
        for idx, item in enumerate(items, 1):
            try:
                rows.append(eval_one(spec, api_key, item))
            except Exception as e:
                errors.append({"id": item["id"], "error": str(e)})
            if idx % 50 == 0 or idx == len(items):
                print(f"  [{slug}] {idx}/{len(items)} (errors={len(errors)}, elapsed={time.time()-t0:.1f}s)", flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as ex:
            futs = {ex.submit(eval_one, spec, api_key, it): it for it in items}
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                it = futs[fut]
                done += 1
                try:
                    rows.append(fut.result())
                except Exception as e:
                    errors.append({"id": it["id"], "error": str(e)})
                if done % 60 == 0 or done == len(items):
                    print(f"  [{slug}] {done}/{len(items)} (errors={len(errors)}, elapsed={time.time()-t0:.1f}s)", flush=True)

    rows.sort(key=lambda r: r["id"])
    out = {
        "slug": slug,
        "name": spec["name"],
        "family": spec["family"],
        "model": spec["model"],
        "dataset": "SciFact-dev",
        "elapsed_s": round(time.time() - t0, 2),
        "errors": errors,
        "predictions": rows,
    }
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] scifact/{slug}: {len(rows)}/{len(items)} in {out['elapsed_s']}s (errors={len(errors)})", flush=True)
    return out_path


def analyze_all(margin: float = DEFAULT_MARGIN) -> None:
    files = sorted(RESULTS_DIR.glob("*.json"))
    if not files:
        return
    summaries = []
    classes = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]

    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        preds = d["predictions"]
        if not preds:
            continue
        cm = {g: {p: 0 for p in classes} for g in classes}
        unc_count = 0
        # Also evaluate pure thresholded 3-way (arg-max style without forcing margin -> NEI) & selective accuracy
        sel_correct = 0
        sel_total = 0
        for r in preds:
            pred, is_unc = predict_scifact_3way(r["p_positive"], r["p_explicit_refutation"], margin)
            cm[r["gold"]][pred] += 1
            if is_unc:
                unc_count += 1
            else:
                sel_total += 1
                if pred == r["gold"]:
                    sel_correct += 1

        total = len(preds)
        acc = sum(cm[c][c] for c in classes) / total
        per_class = {}
        f1s = []
        for c in classes:
            tp = cm[c][c]
            fp = sum(cm[g][c] for g in classes if g != c)
            fn = sum(cm[c][p] for p in classes if p != c)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            per_class[c] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
            f1s.append(f1)
        macro_f1 = sum(f1s) / 3.0

        # NEI false-certainty rate: NEI wrongly labeled SUPPORT or CONTRADICT
        nei_tot = sum(cm["NOT_ENOUGH_INFO"].values())
        nei_fp = (cm["NOT_ENOUGH_INFO"]["SUPPORT"] + cm["NOT_ENOUGH_INFO"]["CONTRADICT"]) / max(1, nei_tot)
        # Support/Contradict binary accuracy on clear non-NEI items
        clear = [r for r in preds if r["gold"] in ("SUPPORT", "CONTRADICT")]
        clear_bin_acc = sum(
            1 for r in clear if (r["p_positive"] >= 0.5) == (r["gold"] == "SUPPORT")
        ) / max(1, len(clear))
        clear_brier = sum(
            (r["p_positive"] - (1.0 if r["gold"] == "SUPPORT" else 0.0)) ** 2 for r in clear
        ) / max(1, len(clear))

        lats = sorted(r["latency_ms"] for r in preds)
        p50 = lats[len(lats) // 2]
        tot_out = sum(r.get("output_tokens", 0) for r in preds)
        summaries.append({
            "slug": d["slug"],
            "name": d["name"],
            "family": d["family"],
            "n": total,
            "errors": len(d.get("errors", [])),
            "acc_3way": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "per_class": per_class,
            "nei_fp_rate": round(nei_fp, 4),
            "clear_bin_acc": round(clear_bin_acc, 4),
            "clear_brier": round(clear_brier, 4),
            "selective_acc": round(sel_correct / max(1, sel_total), 4),
            "selective_cov": round(sel_total / max(1, total), 4),
            "p50_ms": p50,
            "total_output_tokens": tot_out,
        })

    order = ["jev", "gemini", "microsoft", "liquid", "perplexity", "kev", "deepseek", "gemini_flash"]
    summaries.sort(key=lambda s: order.index(s["slug"]) if s["slug"] in order else 99)
    (OUT_DIR / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")

    print("\n### SciFact Dev (N=300, m=0.20) — Epistia 2-Question Open-World Decomposition\n")
    print("| Model | 3-Way Acc | Macro-F1 | SUP F1 | CON F1 | NEI F1 | NEI FP ↓ | Clear Brier ↓ | Sel Acc (Cov) | p50 ms | Out Tok | Err |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        pc = s["per_class"]
        print(
            f"| {s['name']} | {s['acc_3way']*100:.1f}% | {s['macro_f1']*100:.1f}% | "
            f"{pc['SUPPORT']['f1']*100:.1f}% | {pc['CONTRADICT']['f1']*100:.1f}% | {pc['NOT_ENOUGH_INFO']['f1']*100:.1f}% | "
            f"{s['nei_fp_rate']*100:.1f}% | {s['clear_brier']:.3f} | "
            f"{s['selective_acc']*100:.1f}% ({s['selective_cov']*100:.0f}%) | "
            f"{s['p50_ms']} | {s['total_output_tokens']} | {s['errors']} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--models", default="liquid,perplexity,gemini,microsoft,kev,deepseek,gemini_flash")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    if not args.analyze_only:
        items = load_scifact(args.data_dir)
        for slug in [m.strip() for m in args.models.split(",") if m.strip()]:
            run_model(slug, items, workers=args.workers, force=args.force)
    analyze_all()


if __name__ == "__main__":
    main()
