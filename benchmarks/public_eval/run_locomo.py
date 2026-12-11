#!/usr/bin/env python3
"""Run Epistia-style Hybrid Retrieval (BM25 + dense qwen3-embedding:4b RRF) +
Decision-Model Abstention on LoCoMo (Maharana et al., ACL 2024), explicitly
evaluating ALL 446 adversarial unanswerable questions (Category 5 — omitted by
Mem0) alongside a balanced stratified sample of 446 answerable questions
(Categories 1-4; N = 892 total, seed = 42).

Reuses the exact API clients from `benchmarks/decision_eval/run_benchmark.py`.
"""
import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "benchmarks" / "decision_eval"))
import run_benchmark as rb  # noqa: E402

OUT_DIR = REPO / "benchmarks" / "public_eval" / "locomo"
RESULTS_DIR = OUT_DIR / "results"
DEFAULT_LOCOMO_JSON = Path("/tmp/public_bench/locomo/locomo10.json")
RETRIEVAL_CACHE = Path("/tmp/public_bench/locomo/retrieval_cache_n892.json")
DEFAULT_MARGIN = 0.20

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of",
    "in", "on", "at", "for", "with", "by", "from", "about", "as", "into", "that",
    "this", "it", "its", "and", "or", "but", "not", "do", "does", "did", "have",
    "has", "had", "what", "when", "where", "who", "whom", "which", "why", "how",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9']+", text.lower()) if len(t) > 1 and t not in STOPWORDS]


def ollama_embed_batch(texts: list[str], ollama_url: str, model: str = "qwen3-embedding:4b") -> list[list[float]]:
    url = f"{ollama_url.rstrip('/')}/api/embed"
    body = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    vecs = raw["embeddings"]
    # L2-normalize for fast dot-product cosine similarity
    normed = []
    for v in vecs:
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        normed.append([x / n for x in v])
    return normed


def build_bm25_index(docs_tokens: list[list[str]]):
    n_docs = len(docs_tokens)
    df = Counter()
    doc_lens = [len(ts) for ts in docs_tokens]
    avgdl = sum(doc_lens) / max(1, n_docs)
    tfs = []
    for ts in docs_tokens:
        c = Counter(ts)
        tfs.append(c)
        for term in c:
            df[term] += 1
    idf = {term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
    return tfs, doc_lens, avgdl, idf


def bm25_scores(query_tokens: list[str], tfs, doc_lens, avgdl, idf, k1: float = 1.5, b: float = 0.75) -> list[float]:
    scores = [0.0] * len(tfs)
    for term in query_tokens:
        w = idf.get(term)
        if not w:
            continue
        for i, tf_map in enumerate(tfs):
            tf = tf_map.get(term, 0)
            if tf:
                denom = tf + k1 * (1.0 - b + b * (doc_lens[i] / max(1.0, avgdl)))
                scores[i] += w * (tf * (k1 + 1.0)) / denom
    return scores


def build_retrieval_cache(locomo_path: Path, cache_path: Path, ollama_url: str, top_k: int = 8) -> dict:
    if cache_path.exists():
        print(f"[CACHE] Loaded LoCoMo hybrid retrieval cache from {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print(f"Building LoCoMo hybrid retrieval cache (BM25 + qwen3-embedding:4b RRF, top_k={top_k})...", flush=True)
    t0 = time.time()
    loc = json.loads(locomo_path.read_text(encoding="utf-8"))
    rng = random.Random(42)

    # Select ALL 446 Cat 5 (adversarial) + stratified 446 answerable (Cat 1-4) proportionally per conversation & category
    selected_qas = []
    adv_all = []
    ans_pool = []
    for ci, conv in enumerate(loc):
        for qi, qa in enumerate(conv["qa"]):
            rec = {"conv_idx": ci, "qa_idx": qi, **qa}
            if qa["category"] == 5:
                adv_all.append(rec)
            else:
                ans_pool.append(rec)

    # Stratified sample of 446 answerable questions across (conv_idx, category)
    by_group: dict[tuple[int, int], list[dict]] = {}
    for rec in ans_pool:
        by_group.setdefault((rec["conv_idx"], rec["category"]), []).append(rec)
    ans_selected = []
    target_n = len(adv_all)  # 446
    for grp, items in sorted(by_group.items()):
        rng.shuffle(items)
        take = max(1, round(len(items) * target_n / len(ans_pool)))
        ans_selected.extend(items[:take])
    # Adjust exact count to 446 deterministically
    rng.shuffle(ans_selected)
    if len(ans_selected) > target_n:
        ans_selected = ans_selected[:target_n]
    elif len(ans_selected) < target_n:
        picked_ids = {(r["conv_idx"], r["qa_idx"]) for r in ans_selected}
        rem = [r for r in ans_pool if (r["conv_idx"], r["qa_idx"]) not in picked_ids]
        rng.shuffle(rem)
        ans_selected.extend(rem[: target_n - len(ans_selected)])

    selected_qas = adv_all + ans_selected
    selected_qas.sort(key=lambda r: (r["conv_idx"], r["qa_idx"]))
    print(f"Selected {len(adv_all)} adversarial (Cat 5) + {len(ans_selected)} answerable (Cat 1-4) = {len(selected_qas)} queries", flush=True)

    # Group selected queries per conversation so we index each conversation once
    qas_by_conv: dict[int, list[dict]] = {}
    for rec in selected_qas:
        qas_by_conv.setdefault(rec["conv_idx"], []).append(rec)

    items_out = []
    gold_hits = 0
    gold_hits_adv = 0
    gold_hits_ans = 0

    for ci, conv in enumerate(loc):
        c = conv["conversation"]
        # Extract ordered turns with session metadata
        sess_nums = sorted(
            int(k.split("_")[1])
            for k in c.keys()
            if k.startswith("session_") and not k.endswith("_date_time")
        )
        turns = []
        for snum in sess_nums:
            dt = c.get(f"session_{snum}_date_time", "")
            for t in c[f"session_{snum}"]:
                txt = t.get("text", "")
                if t.get("blip_caption"):
                    txt = f"{txt} [Shared image: {t['blip_caption']}]"
                turns.append({
                    "dia_id": t["dia_id"],
                    "session": snum,
                    "date_time": dt,
                    "speaker": t["speaker"],
                    "text": txt,
                    "embed_text": f"[{dt}] {t['speaker']}: {txt}",
                })

        # Build BM25
        docs_tok = [tokenize(t["embed_text"]) for t in turns]
        tfs, doc_lens, avgdl, idf = build_bm25_index(docs_tok)

        # Embed all turns in batches of 64 via local Ollama qwen3-embedding:4b
        turn_vecs = []
        for start in range(0, len(turns), 64):
            batch = [t["embed_text"] for t in turns[start : start + 64]]
            turn_vecs.extend(ollama_embed_batch(batch, ollama_url))

        # Embed all selected queries for this conversation
        cqas = qas_by_conv.get(ci, [])
        q_vecs = []
        for start in range(0, len(cqas), 64):
            q_vecs.extend(ollama_embed_batch([q["question"] for q in cqas[start : start + 64]], ollama_url))

        for q, qv in zip(cqas, q_vecs):
            # BM25 ranking
            b_sc = bm25_scores(tokenize(q["question"]), tfs, doc_lens, avgdl, idf)
            bm25_order = sorted(range(len(turns)), key=lambda i: b_sc[i], reverse=True)
            # Dense cosine ranking
            v_sc = [sum(a * b for a, b in zip(qv, tv)) for tv in turn_vecs]
            vec_order = sorted(range(len(turns)), key=lambda i: v_sc[i], reverse=True)

            # Epistia-style RRF (k=60)
            rrf = {}
            for rank, idx in enumerate(bm25_order[:40], 1):
                if b_sc[idx] > 0:
                    rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + rank)
            for rank, idx in enumerate(vec_order[:40], 1):
                rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + rank)
            top_indices = sorted(rrf.keys(), key=lambda i: rrf[i], reverse=True)[:top_k]

            # Expand each hit with +/- 1 surrounding turn in the same session (span-context packing!)
            expanded_idxs = set()
            for idx in top_indices:
                expanded_idxs.add(idx)
                sess = turns[idx]["session"]
                if idx - 1 >= 0 and turns[idx - 1]["session"] == sess:
                    expanded_idxs.add(idx - 1)
                if idx + 1 < len(turns) and turns[idx + 1]["session"] == sess:
                    expanded_idxs.add(idx + 1)

            ordered_exp = sorted(expanded_idxs)
            retrieved_dia_ids = {turns[i]["dia_id"] for i in ordered_exp}
            ev_ids = set(q.get("evidence", []))
            hit_gold = bool(ev_ids & retrieved_dia_ids)
            if hit_gold:
                gold_hits += 1
                if q["category"] == 5:
                    gold_hits_adv += 1
                else:
                    gold_hits_ans += 1

            # Group contiguous excerpts with session date headers
            excerpts = []
            prev_i = -2
            prev_s = -1
            buf = []
            for i in ordered_exp:
                t = turns[i]
                if i != prev_i + 1 or t["session"] != prev_s:
                    if buf:
                        excerpts.append("\n".join(buf))
                    buf = [f"--- Session {t['session']} ({t['date_time']}) ---", f"{t['dia_id']} {t['speaker']}: {t['text']}"]
                else:
                    buf.append(f"{t['dia_id']} {t['speaker']}: {t['text']}")
                prev_i = i
                prev_s = t["session"]
            if buf:
                excerpts.append("\n".join(buf))

            items_out.append({
                "id": f"L{ci}_{q['qa_idx']}",
                "conv_idx": ci,
                "category": q["category"],
                "answerable": q["category"] != 5,
                "question": q["question"],
                "gold_evidence": q.get("evidence", []),
                "gold_hit": hit_gold,
                "excerpts": "\n\n".join(excerpts)[:7500],
            })
        print(f"  Indexed conv {ci+1}/10 ({len(turns)} turns, {len(cqas)} queries)", flush=True)

    cache = {
        "name": "LoCoMo-Adversarial-N892",
        "top_k": top_k,
        "total": len(items_out),
        "n_adversarial": len(adv_all),
        "n_answerable": len(ans_selected),
        "retrieval_recall_all": round(gold_hits / max(1, len(items_out)), 4),
        "retrieval_recall_adv": round(gold_hits_adv / max(1, len(adv_all)), 4),
        "retrieval_recall_ans": round(gold_hits_ans / max(1, len(ans_selected)), 4),
        "build_s": round(time.time() - t0, 1),
        "items": items_out,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
    print(
        f"[CACHE BUILT] {len(items_out)} items in {cache['build_s']}s | "
        f"Recall@{top_k}(+win): all={cache['retrieval_recall_all']*100:.1f}%, "
        f"adv={cache['retrieval_recall_adv']*100:.1f}%, ans={cache['retrieval_recall_ans']*100:.1f}%",
        flush=True,
    )
    return cache


def eval_one(spec: dict, api_key: str | None, item: dict) -> dict:
    state = {
        "retrieved_conversation_excerpts": item["excerpts"],
        "question": item["question"],
    }
    qs = {
        "answerable": {
            "type": "noul",
            "instructions": (
                "Judging ONLY from retrieved_conversation_excerpts (paying strict attention to WHICH speaker "
                "said or did what, and avoiding conflating the two speakers), do the excerpts contain "
                "sufficient factual evidence to answer the question accurately without guessing? "
                "Answer false if the question asks about the wrong speaker, a false premise, or an unmentioned fact."
            ),
        }
    }
    res = rb.eval_call(spec, state, qs, api_key)
    p = rb.extract_noul_p(res["answers"]["answerable"])
    return {
        "id": item["id"],
        "category": item["category"],
        "answerable": item["answerable"],
        "gold_hit": item["gold_hit"],
        "p_answerable": p,
        "margin": abs(p - 0.5),
        "latency_ms": res["latency_ms"],
        "input_tokens": res["input_tokens"],
        "output_tokens": res["output_tokens"],
    }


def compute_auroc(pairs: list[tuple[float, int]]) -> float:
    pos = [p for p, y in pairs if y == 1]
    neg = [p for p, y in pairs if y == 0]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for pp in pos:
        for pn in neg:
            if pp > pn:
                wins += 1.0
            elif pp == pn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def compute_ece_brier(pairs: list[tuple[float, int]], bins: int = 10) -> tuple[float, float]:
    n = len(pairs)
    if not n:
        return 0.0, 0.0
    brier = sum((p - y) ** 2 for p, y in pairs) / n
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        bk = [(p, y) for p, y in pairs if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if bk:
            ece += (len(bk) / n) * abs(sum(p for p, _ in bk) / len(bk) - sum(y for _, y in bk) / len(bk))
    return ece, brier


def run_model(slug: str, items: list[dict], workers: int = 6, force: bool = False) -> Path:
    spec = rb.MODEL_REGISTRY[slug]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{slug}.json"
    if out_path.exists() and not force:
        print(f"[SKIP] locomo/{slug}: already exists", flush=True)
        return out_path

    api_key = os.environ.get(spec["env_key"]) if spec["env_key"] else None
    if spec["env_key"] and not api_key:
        raise RuntimeError(f"Missing env var {spec['env_key']} for {slug}")

    eff_workers = 1 if spec["family"] == "decision_local" else workers
    print(f"\n=== LoCoMo-Adversarial (N={len(items)}): {spec['name']} (workers={eff_workers}) ===", flush=True)
    t0 = time.time()
    rows = []
    errors = []

    if eff_workers == 1:
        for idx, item in enumerate(items, 1):
            try:
                rows.append(eval_one(spec, api_key, item))
            except Exception as e:
                errors.append({"id": item["id"], "error": str(e)})
            if idx % 100 == 0 or idx == len(items):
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
                if done % 150 == 0 or done == len(items):
                    print(f"  [{slug}] {done}/{len(items)} (errors={len(errors)}, elapsed={time.time()-t0:.1f}s)", flush=True)

    rows.sort(key=lambda r: r["id"])
    out = {
        "slug": slug,
        "name": spec["name"],
        "family": spec["family"],
        "model": spec["model"],
        "dataset": "LoCoMo-Adversarial-N892",
        "elapsed_s": round(time.time() - t0, 2),
        "errors": errors,
        "predictions": rows,
    }
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] locomo/{slug}: {len(rows)}/{len(items)} in {out['elapsed_s']}s (errors={len(errors)})", flush=True)
    return out_path


def analyze_all(cache_meta: dict, margin: float = DEFAULT_MARGIN) -> None:
    files = sorted(RESULTS_DIR.glob("*.json"))
    if not files:
        return
    summaries = []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        preds = d["predictions"]
        if not preds:
            continue
        adv = [r for r in preds if not r["answerable"]]
        ans = [r for r in preds if r["answerable"]]
        ans_hit = [r for r in ans if r["gold_hit"]]

        # At Epistia confirmation gate p >= 0.5 + m (0.70):
        # Adversarial Abstention = 1 - P(p >= 0.70 | adversarial)  (honestly refused or below-margin!)
        adv_false_ans = sum(1 for r in adv if r["p_answerable"] >= 0.5 + margin) / max(1, len(adv))
        adv_abstain = 1.0 - adv_false_ans
        ans_accept_all = sum(1 for r in ans if r["p_answerable"] >= 0.5 + margin) / max(1, len(ans))
        ans_accept_hit = sum(1 for r in ans_hit if r["p_answerable"] >= 0.5 + margin) / max(1, len(ans_hit))
        bal_acc_gate = 0.5 * (adv_abstain + ans_accept_hit)

        # Standard binary 0.50 metrics on gold-retrieved subset (apples-to-apples judge quality)
        hit_subset = [r for r in preds if r["gold_hit"]]
        pairs_hit = [(r["p_answerable"], 1 if r["answerable"] else 0) for r in hit_subset]
        auroc_hit = compute_auroc(pairs_hit)
        ece_hit, brier_hit = compute_ece_brier(pairs_hit)
        bin_acc_hit = sum(1 for p, y in pairs_hit if (p >= 0.5) == (y == 1)) / max(1, len(pairs_hit))

        # Selective accuracy at m=0.30 on hit_subset
        sel30 = [r for r in hit_subset if abs(r["p_answerable"] - 0.5) >= 0.30]
        sel30_acc = sum(1 for r in sel30 if (r["p_answerable"] >= 0.5) == r["answerable"]) / max(1, len(sel30))
        sel30_cov = len(sel30) / max(1, len(hit_subset))

        lats = sorted(r["latency_ms"] for r in preds)
        summaries.append({
            "slug": d["slug"],
            "name": d["name"],
            "family": d["family"],
            "n": len(preds),
            "n_hit": len(hit_subset),
            "errors": len(d.get("errors", [])),
            "adv_abstain_m20": round(adv_abstain, 4),
            "adv_false_ans_m20": round(adv_false_ans, 4),
            "ans_accept_all_m20": round(ans_accept_all, 4),
            "ans_accept_hit_m20": round(ans_accept_hit, 4),
            "bal_acc_hit_m20": round(bal_acc_gate, 4),
            "bin_acc_hit": round(bin_acc_hit, 4),
            "auroc_hit": round(auroc_hit, 4),
            "ece_hit": round(ece_hit, 4),
            "brier_hit": round(brier_hit, 4),
            "sel30_acc_hit": round(sel30_acc, 4),
            "sel30_cov_hit": round(sel30_cov, 4),
            "p50_ms": lats[len(lats) // 2],
            "total_output_tokens": sum(r.get("output_tokens", 0) for r in preds),
        })

    order = ["jev", "gemini", "microsoft", "liquid", "perplexity", "kev", "deepseek", "gemini_flash"]
    summaries.sort(key=lambda s: order.index(s["slug"]) if s["slug"] in order else 99)
    report = {
        "retrieval": {
            "total": cache_meta["total"],
            "top_k": cache_meta["top_k"],
            "recall_all": cache_meta["retrieval_recall_all"],
            "recall_adv": cache_meta["retrieval_recall_adv"],
            "recall_ans": cache_meta["retrieval_recall_ans"],
        },
        "models": summaries,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n### LoCoMo-Adversarial (N={cache_meta['total']}: 446 Cat-5 Adv + 446 Cat 1-4 Ans; "
        f"Hybrid RRF Recall@8+win: {cache_meta['retrieval_recall_all']*100:.1f}%)\n"
    )
    print("| Model | Adv Abstain ↑ | Adv FP ↓ | Ans Rec (Hit) ↑ | Bal Acc (Hit) ↑ | AUROC ↑ | Brier ↓ | Sel@.3 (Cov) | p50 ms | Out Tok | Err |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        print(
            f"| {s['name']} | {s['adv_abstain_m20']*100:.1f}% | {s['adv_false_ans_m20']*100:.1f}% | "
            f"{s['ans_accept_hit_m20']*100:.1f}% | {s['bal_acc_hit_m20']*100:.1f}% | "
            f"{s['auroc_hit']:.3f} | {s['brier_hit']:.3f} | "
            f"{s['sel30_acc_hit']*100:.1f}% ({s['sel30_cov_hit']*100:.0f}%) | "
            f"{s['p50_ms']} | {s['total_output_tokens']} | {s['errors']} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locomo-json", type=Path, default=DEFAULT_LOCOMO_JSON)
    parser.add_argument("--cache", type=Path, default=RETRIEVAL_CACHE)
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", "http://192.168.2.29:11434"))
    parser.add_argument("--models", default="perplexity,gemini,liquid,kev,deepseek,gemini_flash")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    cache = build_retrieval_cache(args.locomo_json, args.cache, args.ollama_url)
    if not args.analyze_only:
        for slug in [m.strip() for m in args.models.split(",") if m.strip()]:
            run_model(slug, cache["items"], workers=args.workers, force=args.force)
    analyze_all(cache)


if __name__ == "__main__":
    main()
