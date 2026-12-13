#!/usr/bin/env python3
"""Local NLI / fact-checking cross-encoder baselines for the Epistia preprint (v2).

Evaluates openly available fact-verification cross-encoders on the same items used
for decision models and Chat LLM-as-Judge baselines:

* Epistia-DecisionEval-v1.0 Task 1 (edge entailment, N=60):
    - `task1_edge_entailment`: with document-source prefix (parity with API models
      receiving `source_paper`, without leaking `candidate_edge`).
    - `task1_bare_quote`: bare excerpt only (ablation matching bare-quote strictness).
* Task 3A Open-World negation (N=15) -- 2-question protocol and naive negation ablation
* Task 3B contradiction detection (N=15, 3-way NLI model only)
* SciFact Dev (N=300, 3-way + binary SUPPORT-vs-rest)

Models (all local CPU, deterministic, float32):
  deberta_nli       MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli (3-way NLI)
  minicheck_roberta lytang/MiniCheck-RoBERTa-Large  (binary sentence-level grounding)
  minicheck_deberta lytang/MiniCheck-DeBERTa-v3-Large (binary sentence-level grounding)

Chunking and probability aggregation:
  * 3-way NLI (`deberta_nli`): sentence-aligned chunks <= 400 tokens; selects the
    single chunk with highest non-neutral mass (1 - P(neutral)) so that
    (P(entail), P(neutral), P(contra)) always lies on the probability simplex
    (p_positive + p_explicit_refutation <= 1.0).
  * Binary MiniCheck (`minicheck_*`): sentence-aligned document chunks <= 400 tokens
    with max P(supported) across chunks (SciFact claims are already single sentences).
    Because binary checkers have no contradiction head, `p_explicit_refutation` is
    evaluated via the negated hypothesis "It is not the case that <claim>" purely to
    test whether binary checkers can emulate 3-way Open-World negation; binary
    SUPPORT-vs-rest metrics are also reported separately.

Usage:
  /tmp/nli_venv/bin/python benchmarks/nli_baselines/run_nli_baselines.py --threads 24
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO = Path(__file__).resolve().parent.parent.parent
DATASET = REPO / "benchmarks" / "decision_eval" / "dataset.json"
OUT_DIR = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(REPO / "benchmarks" / "public_eval"))

PAPER_NAMES = {
    "arXiv:2404.16130": "GraphRAG (Edge et al., 2024)",
    "arXiv:2405.14831": "HippoRAG (Gutierrez et al., 2024)",
    "arXiv:2410.05779": "LightRAG (Guo et al., 2024)",
    "arXiv:2501.13956": "Zep / Graphiti (Rasmussen et al., 2025)",
    "arXiv:2504.19413": "Mem0 / Mem0g (Chhikara et al., 2025)",
}

MODELS = {
    "deberta_nli": {
        "hf": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        "name": "DeBERTa-v3-L NLI",
        "kind": "nli3",
    },
    "minicheck_roberta": {
        "hf": "lytang/MiniCheck-RoBERTa-Large",
        "name": "MiniCheck-RoBERTa-L",
        "kind": "binary",
    },
    "minicheck_deberta": {
        "hf": "lytang/MiniCheck-DeBERTa-v3-Large",
        "name": "MiniCheck-DeBERTa-L",
        "kind": "binary",
    },
}

MAX_LEN = 512
CHUNK_TOKENS = 400


def negate(claim: str) -> str:
    c = claim.strip().rstrip(".")
    return f"It is not the case that {c[0].lower() + c[1:] if c else c}."


def split_sentences(text: str) -> list[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    return sents or [text.strip()]


class CrossEncoder:
    def __init__(self, slug: str):
        spec = MODELS[slug]
        self.slug = slug
        self.spec = spec
        self.tok = AutoTokenizer.from_pretrained(spec["hf"])
        self.model = AutoModelForSequenceClassification.from_pretrained(
            spec["hf"], dtype=torch.float32
        ).eval()
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.id2label = id2label
        if spec["kind"] == "nli3":
            self.idx_ent = next(i for i, lbl in id2label.items() if lbl.startswith("entail"))
            self.idx_neu = next(i for i, lbl in id2label.items() if lbl.startswith("neut"))
            self.idx_con = next(i for i, lbl in id2label.items() if lbl.startswith("contra"))
        else:
            # MiniCheck sequence classifiers: label 1 = supported
            self.idx_sup = 1

    def chunks(self, premise: str, sentence_level: bool = False) -> list[str]:
        if sentence_level:
            # Official MiniCheck sentence-level chunking (also include title if present on line 1)
            lines = [ln.strip() for ln in premise.splitlines() if ln.strip()]
            sents: list[str] = []
            for ln in lines:
                sents.extend(split_sentences(ln))
            # Filter tiny header-only fragments like "[1234]" and keep meaningful sentences
            clean = [s for s in sents if len(s) >= 12]
            return clean or [premise]

        ids = self.tok(premise, add_special_tokens=False)["input_ids"]
        if len(ids) <= CHUNK_TOKENS:
            return [premise]
        sents = split_sentences(premise)
        out, cur, cur_len = [], [], 0
        for s in sents:
            n = len(self.tok(s, add_special_tokens=False)["input_ids"])
            if cur and cur_len + n > CHUNK_TOKENS:
                out.append(" ".join(cur))
                cur, cur_len = [], 0
            cur.append(s)
            cur_len += n
        if cur:
            out.append(" ".join(cur))
        return out or [premise]

    @torch.inference_mode()
    def probs(self, premise: str, hypothesis: str, sentence_level: bool = False) -> list[list[float]]:
        parts = self.chunks(premise, sentence_level=sentence_level)
        enc = self.tok(
            parts,
            [hypothesis] * len(parts),
            truncation="only_first",
            max_length=MAX_LEN,
            padding=True,
            return_tensors="pt",
        )
        logits = self.model(**enc).logits
        return torch.softmax(logits, dim=-1).tolist()

    def p_entail(
        self, premise: str, hypothesis: str, sentence_level: bool = False
    ) -> tuple[float, float]:
        """Returns (p_positive, p_contradiction-or-nan).

        For 3-way NLI over multiple chunks, picks the single chunk with maximum
        non-neutrality (1 - p_neutral) so that p_positive + p_contradiction <= 1.0.
        """
        pr = self.probs(premise, hypothesis, sentence_level=sentence_level)
        if self.spec["kind"] == "nli3":
            best = max(pr, key=lambda p: 1.0 - p[self.idx_neu])
            return best[self.idx_ent], best[self.idx_con]
        return max(p[self.idx_sup] for p in pr), float("nan")

    def two_question(
        self, premise: str, claim: str, sentence_level: bool = False
    ) -> tuple[float, float]:
        p_pos, p_con = self.p_entail(premise, claim, sentence_level=sentence_level)
        if self.spec["kind"] == "nli3":
            return p_pos, p_con
        p_ref, _ = self.p_entail(premise, negate(claim), sentence_level=sentence_level)
        return p_pos, p_ref


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    r = fn(*a, **kw)
    return r, int((time.perf_counter() - t0) * 1000)


def format_task1_premise(item: dict) -> str:
    paper_name = PAPER_NAMES.get(item["paper"], item["paper"])
    return f"Source paper: {paper_name} ({item['paper']}).\n{item['quote']}"


def run_decision_eval(enc: CrossEncoder, ds: dict) -> dict:
    out = {
        "task1_edge_entailment": [],
        "task1_bare_quote": [],
        "task3a_open_world_negation": [],
        "task3a_ablation_naive": [],
        "task3b_contradiction_detection": [],
    }
    for it in ds["task1_edge_entailment"]:
        # Primary: source-paper context prefix (parity with API models' source_paper field)
        premise_ctx = format_task1_premise(it)
        (p_ctx, _), ms_ctx = timed(enc.p_entail, premise_ctx, it["claim"])
        out["task1_edge_entailment"].append({
            "id": it["id"], "label": it["label"], "p_true": p_ctx,
            "margin": abs(p_ctx - 0.5), "latency_ms": ms_ctx,
        })
        # Ablation: bare quote without source paper context
        (p_bare, _), ms_bare = timed(enc.p_entail, it["quote"], it["claim"])
        out["task1_bare_quote"].append({
            "id": it["id"], "label": it["label"], "p_true": p_bare,
            "margin": abs(p_bare - 0.5), "latency_ms": ms_bare,
        })

    for it in ds["task3a_open_world_negation"]:
        (pp, pr), ms = timed(enc.two_question, it["quote"], it["positive_claim"])
        out["task3a_open_world_negation"].append({
            "id": it["id"], "gold_open_world": it["gold_open_world"],
            "p_positive": pp, "p_explicit_refutation": pr, "latency_ms": ms,
        })
        (pn, _), ms = timed(enc.p_entail, it["quote"], it["negated_claim"])
        out["task3a_ablation_naive"].append({
            "id": it["id"], "gold_open_world": it["gold_open_world"],
            "p_negated_true": pn, "latency_ms": ms,
        })

    if enc.spec["kind"] == "nli3":
        for it in ds["task3b_contradiction_detection"]:
            t0 = time.perf_counter()
            _, c1 = enc.p_entail(it["claim_a"], it["claim_b"])
            _, c2 = enc.p_entail(it["claim_b"], it["claim_a"])
            ms = int((time.perf_counter() - t0) * 1000)
            p = max(c1, c2)
            out["task3b_contradiction_detection"].append({
                "id": it["id"], "category": it["category"], "gold": it["gold"],
                "p_contradicts": p, "margin": abs(p - 0.5), "latency_ms": ms,
            })
    return out


def run_scifact(enc: CrossEncoder, data_dir: Path) -> list[dict]:
    import run_scifact as rs  # noqa: E402
    items = rs.load_scifact(data_dir)
    # Sentence-aligned document chunks <= 400 tokens (matching MiniCheck's document chunking;
    # SciFact claims are already single sentences).
    preds = []
    for i, it in enumerate(items, 1):
        (pp, pr), ms = timed(enc.two_question, it["abstract"], it["claim"], sentence_level=False)
        preds.append({
            "id": it["id"], "gold": it["gold"], "p_positive": pp,
            "p_explicit_refutation": pr, "latency_ms": ms, "output_tokens": 0,
        })
        if i % 50 == 0:
            print(f"  [{enc.slug}] SciFact {i}/{len(items)}", flush=True)
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--scifact-dir", type=Path, default=Path("/tmp/public_bench/scifact/data"))
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--skip-scifact", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    ds = json.loads(DATASET.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for slug in args.models:
        t0 = time.time()
        print(f"[{slug}] loading {MODELS[slug]['hf']}", flush=True)
        enc = CrossEncoder(slug)
        res = {
            "slug": slug, "name": MODELS[slug]["name"], "family": "nli_cross_encoder",
            "model": MODELS[slug]["hf"], "kind": MODELS[slug]["kind"],
            "protocol": "local_cpu_transformers", "threads": args.threads,
            "task1_context_parity": True,
            "scifact_chunk_tokens": CHUNK_TOKENS,
            "dataset": "Epistia-DecisionEval-v1.0 + SciFact Dev",
        }
        res.update(run_decision_eval(enc, ds))
        print(f"  [{slug}] DecisionEval done ({time.time() - t0:.0f}s)", flush=True)
        if not args.skip_scifact:
            res["scifact_predictions"] = run_scifact(enc, args.scifact_dir)
        lats = [x["latency_ms"] for x in res.get("scifact_predictions", [])]
        res["elapsed_s"] = round(time.time() - t0, 1)
        if lats:
            res["scifact_p50_ms"] = statistics.median(lats)
        (OUT_DIR / f"{slug}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"[{slug}] wrote {OUT_DIR / (slug + '.json')} in {res['elapsed_s']}s", flush=True)
        del enc


if __name__ == "__main__":
    main()
