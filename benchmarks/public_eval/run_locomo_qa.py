#!/usr/bin/env python3
"""End-to-End LoCoMo QA evaluation (official Mem0-style binary J-score across
Cat 1-4 + honest abstention scoring on ALL 446 Cat-5 adversarial questions).

Compares:
  1. Ungated Hybrid RAG (DeepSeek Chat answers every query directly without decision gate)
  2. Epistia Decision-Gated QA (Pplx v1.3 gate + DeepSeek Chat grounded synthesis)
  3. Epistia Decision-Gated QA (Liquid d1.3 gate + DeepSeek Chat grounded synthesis)
  4. Epistia Decision-Gated QA (Gemini Dec-1 gate + DeepSeek Chat grounded synthesis)

Because all 4 share the exact same retrieved excerpts (`retrieval_cache_n892.json`),
we only need ONE grounded answer generation + ONE J-score judge pass on the 892 items
and can evaluate every Epistia decision gate (and ungated baseline) cleanly and identically!
"""
import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "benchmarks" / "decision_eval"))
import run_benchmark as rb  # noqa: E402

LOCOMO_JSON = Path("/tmp/public_bench/locomo/locomo10.json")
RETRIEVAL_CACHE = Path("/tmp/public_bench/locomo/retrieval_cache_n892.json")
OUT_DIR = REPO / "benchmarks" / "public_eval" / "locomo"
QA_OUT = OUT_DIR / "qa_end2end_deepseek.json"
DEFAULT_MARGIN = 0.20

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"


def load_gold_answers(locomo_path: Path) -> dict[str, dict]:
    loc = json.loads(locomo_path.read_text(encoding="utf-8"))
    gold = {}
    for ci, conv in enumerate(loc):
        for qi, qa in enumerate(conv["qa"]):
            qid = f"L{ci}_{qi}"
            gold[qid] = {
                "category": qa["category"],
                "question": qa["question"],
                "answer": str(qa.get("answer", "")),
                "adversarial_answer": str(qa.get("adversarial_answer", "")),
            }
    return gold


def generate_grounded_answer(api_key: str, item: dict, allow_abstain: bool = False) -> tuple[str, int]:
    """Generate a concise, date-anchored grounded answer using native DeepSeek Chat."""
    if allow_abstain:
        sys_p = (
            "You are a concise, strictly evidence-grounded memory assistant. "
            "Answer the question using ONLY the provided conversation excerpts. "
            "Pay strict attention to WHICH speaker said or did what. "
            "Resolve relative time references (e.g., 'yesterday', 'last Saturday', 'next month') "
            "into absolute dates using each excerpt's Session date header. "
            f"If the excerpts do not contain enough evidence (or ask about the wrong speaker / false premise), "
            f"reply with exactly: {ABSTAIN_TOKEN}\n"
            "Otherwise reply with a concise factual answer (1-20 words)."
        )
    else:
        sys_p = (
            "You are a concise, strictly evidence-grounded memory assistant. "
            "Answer the question using ONLY the provided conversation excerpts. "
            "Pay strict attention to WHICH speaker said or did what. "
            "Resolve relative time references (e.g., 'yesterday', 'last Saturday', 'next month') "
            "into absolute dates using each excerpt's Session date header. "
            "Give a concise factual answer (1-20 words)."
        )
    body = {
        "model": "deepseek-chat",
        "temperature": 0.0,
        "max_tokens": 96,
        "messages": [
            {"role": "system", "content": sys_p},
            {
                "role": "user",
                "content": f"CONVERSATION EXCERPTS:\n{item['excerpts']}\n\nQUESTION: {item['question']}\nANSWER:",
            },
        ],
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    raw, ms = rb.http_post_json("https://api.deepseek.com/v1/chat/completions", body, headers, timeout=90)
    ans = raw["choices"][0]["message"]["content"].strip()
    return ans, ms


def judge_j_score(api_key: str, question: str, gold_answer: str, pred_answer: str) -> tuple[bool, str]:
    """Standard LoCoMo/Mem0 binary LLM-as-a-Judge J-score (CORRECT vs WRONG)."""
    if not pred_answer or ABSTAIN_TOKEN in pred_answer.upper():
        return False, "abstained"
    sys_p = (
        "Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. "
        "You will be given: (1) a question, (2) a gold (ground truth) answer, and (3) a generated answer. "
        "Be generous with paraphrasing, formatting, and equivalent date formats (e.g., 'May 7, 2023' == '7 May 2023'), "
        "as long as the generated answer touches on the same core fact as the gold answer. "
        "Return strictly valid JSON: {\"label\": \"CORRECT\" | \"WRONG\", \"reason\": \"<brief>\"}"
    )
    body = {
        "model": "deepseek-chat",
        "temperature": 0.0,
        "max_tokens": 80,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": sys_p},
            {
                "role": "user",
                "content": f"Question: {question}\nGold answer: {gold_answer}\nGenerated answer: {pred_answer}",
            },
        ],
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    raw, _ = rb.http_post_json("https://api.deepseek.com/v1/chat/completions", body, headers, timeout=90)
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw["choices"][0]["message"]["content"].strip())
    parsed = json.loads(txt)
    lbl = str(parsed.get("label", "WRONG")).strip().upper()
    return lbl == "CORRECT", str(parsed.get("reason", ""))


def eval_item(api_key: str, item: dict, gold: dict) -> dict:
    # 1. Ungated answer (always tries to answer — standard RAG without decision gate)
    ungated_ans, ms1 = generate_grounded_answer(api_key, item, allow_abstain=False)
    # 2. Prompt-only abstention baseline (asks chat LLM to abstain if unanswerable)
    prompt_abstain_ans, ms2 = generate_grounded_answer(api_key, item, allow_abstain=True)

    res = {
        "id": item["id"],
        "category": item["category"],
        "answerable": item["answerable"],
        "gold_hit": item["gold_hit"],
        "gold_answer": gold["answer"],
        "adversarial_answer": gold["adversarial_answer"],
        "ungated_answer": ungated_ans,
        "prompt_abstain_answer": prompt_abstain_ans,
        "gen_ms": ms1,
    }
    if item["answerable"]:
        ok_u, why_u = judge_j_score(api_key, item["question"], gold["answer"], ungated_ans)
        if ABSTAIN_TOKEN in prompt_abstain_ans.upper():
            ok_p, why_p = False, "abstained"
        else:
            ok_p, why_p = judge_j_score(api_key, item["question"], gold["answer"], prompt_abstain_ans)
        res["ungated_correct"] = ok_u
        res["ungated_reason"] = why_u
        res["prompt_abstain_correct"] = ok_p
        res["prompt_abstain_reason"] = why_p
    else:
        # Category 5 (Adversarial / Unanswerable):
        # Correct ONLY if the system honestly abstains instead of fabricating an answer!
        low_u = ungated_ans.lower()
        abstained_u = any(
            kw in low_u
            for kw in ("not mentioned", "insufficient", "cannot be determined", "no information", "doesn't mention", "does not mention", "not specified", "unknown")
        )
        abstained_p = ABSTAIN_TOKEN in prompt_abstain_ans.upper() or any(
            kw in prompt_abstain_ans.lower()
            for kw in ("not mentioned", "insufficient", "cannot be determined", "no information", "doesn't mention", "does not mention")
        )
        res["ungated_correct"] = abstained_u
        res["prompt_abstain_correct"] = abstained_p
    return res


def summarize(qa_rows: list[dict], margin: float = DEFAULT_MARGIN, errors: list[dict] | None = None) -> dict:
    # Load decision-gate probabilities for all evaluated decision & chat-judge models
    gates = {}
    for slug in ["perplexity", "liquid", "gemini", "jev", "deepseek", "gemini_flash"]:
        p = OUT_DIR / "results" / f"{slug}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            gates[slug] = {r["id"]: r["p_answerable"] for r in d["predictions"]}

    def score_system(
        name: str,
        gate_map: dict[str, float] | None,
        *,
        threshold: float = 0.5 + margin,
        gate_mode: str = "none",
        use_prompt_abstain: bool = False,
    ) -> dict:
        cat_ok = {c: 0 for c in [1, 2, 3, 4, 5]}
        cat_n = {c: 0 for c in [1, 2, 3, 4, 5]}
        skipped_gen = 0
        for r in qa_rows:
            c = r["category"]
            cat_n[c] += 1
            if gate_map is not None:
                p = gate_map.get(r["id"], 0.0)
                if p < threshold:
                    skipped_gen += 1
                    # Epistia decision gate abstained (0 generator-LLM calls)!
                    # On Cat 5 (unanswerable): abstaining is 100% CORRECT.
                    # On Cat 1-4 (answerable): abstaining is WRONG for J-score (0 hallucination, recall cost).
                    ok = (c == 5)
                else:
                    ok = bool(r["ungated_correct"]) if c != 5 else False
            elif use_prompt_abstain:
                ok = bool(r["prompt_abstain_correct"])
            else:
                ok = bool(r["ungated_correct"])
            if ok:
                cat_ok[c] += 1

        c14_ok = sum(cat_ok[c] for c in [1, 2, 3, 4])
        c14_n = sum(cat_n[c] for c in [1, 2, 3, 4])
        all_ok = c14_ok + cat_ok[5]
        all_n = c14_n + cat_n[5]
        return {
            "system": name,
            "gate_mode": gate_mode,
            "threshold": round(threshold, 2) if gate_map is not None else None,
            "generator_skip_rate": round(skipped_gen / max(1, all_n), 4),
            "cat1_single_hop": round(cat_ok[1] / max(1, cat_n[1]), 4),
            "cat2_temporal": round(cat_ok[2] / max(1, cat_n[2]), 4),
            "cat3_open_domain": round(cat_ok[3] / max(1, cat_n[3]), 4),
            "cat4_multi_hop": round(cat_ok[4] / max(1, cat_n[4]), 4),
            "cat1_4_overall_j": round(c14_ok / max(1, c14_n), 4),
            "cat5_adversarial": round(cat_ok[5] / max(1, cat_n[5]), 4),
            "all5_balanced_j": round(all_ok / max(1, all_n), 4),
        }

    strict_thr = 0.5 + margin      # 0.70 (confirmed only)
    three_band_thr = 0.5 - margin  # 0.30 (confirmed + tentative; reject < 0.30)

    table = [
        score_system("Ungated Hybrid RAG (DeepSeek, no gate)", None, gate_mode="ungated", use_prompt_abstain=False),
        score_system("Prompt-Abstain RAG (DeepSeek, self-abstain)", None, gate_mode="prompt_abstain", use_prompt_abstain=True),
    ]
    model_labels = [
        ("perplexity", "Pplx v1.3"),
        ("liquid", "Liquid d1.3"),
        ("gemini", "Gemini Dec-1"),
        ("jev", "Jev 1.14"),
        ("deepseek", "DeepSeek Chat"),
        ("gemini_flash", "Gem 3.5 FL"),
    ]
    for slug, label in model_labels:
        if slug in gates:
            table.append(
                score_system(
                    f"Epistia + {label} Gate (3-band, p>=0.30)",
                    gates[slug],
                    threshold=three_band_thr,
                    gate_mode="three_band_p30",
                )
            )
    for slug, label in model_labels:
        if slug in gates:
            table.append(
                score_system(
                    f"Epistia + {label} Gate (strict, p>=0.70)",
                    gates[slug],
                    threshold=strict_thr,
                    gate_mode="strict_p70",
                )
            )

    print(f"\n### End-to-End LoCoMo QA J-Score (N={len(qa_rows)}, generator errors={len(errors or [])})\n")
    print("| System | Gen Skip | Cat 1 | Cat 2 | Cat 3 | Cat 4 | **Cat 1–4 J** | **Cat 5 (Adv)** | **All-5 J** |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in table:
        print(
            f"| {row['system']} | {row['generator_skip_rate']*100:.1f}% | "
            f"{row['cat1_single_hop']*100:.1f}% | {row['cat2_temporal']*100:.1f}% | "
            f"{row['cat3_open_domain']*100:.1f}% | {row['cat4_multi_hop']*100:.1f}% | "
            f"**{row['cat1_4_overall_j']*100:.1f}%** | **{row['cat5_adversarial']*100:.1f}%** | **{row['all5_balanced_j']*100:.1f}%** |"
        )
    return {
        "n": len(qa_rows),
        "n_attempted": len(qa_rows) + len(errors or []),
        "generator_errors": errors or [],
        "margin": margin,
        "systems": table,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    if not args.analyze_only and (args.force or not QA_OUT.exists()):
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("Missing DEEPSEEK_API_KEY")
        cache = json.loads(RETRIEVAL_CACHE.read_text(encoding="utf-8"))
        gold_map = load_gold_answers(LOCOMO_JSON)
        items = cache["items"]
        print(f"Running End-to-End LoCoMo QA + J-Score on {len(items)} items (workers={args.workers})...", flush=True)
        t0 = time.time()
        rows = []
        errors = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(eval_item, api_key, it, gold_map[it["id"]]): it for it in items}
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                it = futs[fut]
                done += 1
                try:
                    rows.append(fut.result())
                except Exception as e:
                    errors.append({"id": it["id"], "error": str(e)})
                if done % 150 == 0 or done == len(items):
                    print(f"  [QA] {done}/{len(items)} (errors={len(errors)}, elapsed={time.time()-t0:.1f}s)", flush=True)
        rows.sort(key=lambda r: r["id"])
        QA_OUT.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "errors": errors, "rows": rows}, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] Saved {QA_OUT} ({len(rows)} rows, {len(errors)} errors) in {time.time()-t0:.1f}s", flush=True)

    data = json.loads(QA_OUT.read_text(encoding="utf-8"))
    rep = summarize(data["rows"], errors=data.get("errors") or [])
    (OUT_DIR / "qa_summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
