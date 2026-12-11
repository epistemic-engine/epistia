#!/usr/bin/env python3
"""4-Way Component Ablation on the 5-Paper GraphRAG/Memory Knowledge Graph.

Isolates the individual contribution of three Epistia components on a single built
corpus (`graphrag5-google-hydrogen.db`, 1,155 nodes, 3,231 raw edges):

  1. Full Epistia          (P1 Ingest Judge + Multi-Hop Graph + Query-Time Decision Judge)
  2. No P1 Ingest Judge    (Unverified raw LLM graph: 362 rejected + 155 tentative -> confirmed)
  3. Zero-Hop (No Graph)   (0 graph edges; identical 1,155 nodes, FTS5, embeddings & source spans)
  4. No Query-Time Judge   (Verified multi-hop graph -> direct Chat LLM, zero decision calls)

Evaluates:
  - Suite A: Exact 20-Test Bench (T01-T20, Table 4 of the paper)
  - Suite B: 12-Query Edge-Poisoning & Multi-Hop Probe (P01-P12)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

# Import the exact 20-Test Bench from bench_20_tests.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_20_tests as b20


def _lookup_node_id(db_path: str, label: str) -> str:
    con = sqlite3.connect(db_path)
    try:
        row = con.execute(
            "SELECT id FROM node WHERE label = ? AND deleted_at IS NULL LIMIT 1",
            (label,),
        ).fetchone()
        if not row:
            raise RuntimeError(f"Node not found in {db_path}: {label}")
        return str(row[0])
    finally:
        con.close()


def build_probe_suite(verified_db: str) -> list[dict[str, Any]]:
    hippo_design_id = _lookup_node_id(verified_db, "HippoRAG indexing and retrieval design")
    appendix_a_id = _lookup_node_id(verified_db, "Appendix A")
    lightrag_id = _lookup_node_id(verified_db, "LightRAG")
    graphrag_id = _lookup_node_id(verified_db, "GraphRAG")

    return [
        # B1. Deterministic 0-LLM Traversal & Graph Purity (P01-P04)
        {
            "id": "P01",
            "cat": "B1: Symbolic Purity",
            "kind": "sql",
            "desc": "1-hop traverse(HippoRAG design) must NOT bleed into LightRAG / High-level retrieval",
            "args": [
                "--plan",
                json.dumps({
                    "kind": "symbolic_check",
                    "check": {
                        "op": "traverse",
                        "mode": "neighborhood",
                        "start_ids": [hippo_design_id],
                        "max_hops": 1,
                        "layers": ["base"],
                    },
                }),
            ],
            "check": lambda d: (
                len(d.get("data", {}).get("nodes", [])) > 1
                and not any(
                    lbl in {"LightRAG", "High-level retrieval", "Query Keyword Extraction"}
                    for lbl in [n.get("label") for n in d.get("data", {}).get("nodes", [])]
                )
            ),
        },
        {
            "id": "P02",
            "cat": "B1: Symbolic Purity",
            "kind": "sql",
            "desc": "1-hop traverse(Appendix A) must stay clean (<=2 neighbors, no cross-paper hub explosion)",
            "args": [
                "--plan",
                json.dumps({
                    "kind": "symbolic_check",
                    "check": {
                        "op": "traverse",
                        "mode": "neighborhood",
                        "start_ids": [appendix_a_id],
                        "max_hops": 1,
                        "layers": ["base"],
                    },
                }),
            ],
            "check": lambda d: (
                1 < len(d.get("data", {}).get("nodes", [])) <= 3
            ),
        },
        {
            "id": "P03",
            "cat": "B1: Symbolic Purity",
            "kind": "sql",
            "desc": "1-hop traverse(LightRAG) must reach LightRAG concepts & NOT HippoRAG indexing design",
            "args": [
                "--plan",
                json.dumps({
                    "kind": "symbolic_check",
                    "check": {
                        "op": "traverse",
                        "mode": "neighborhood",
                        "start_ids": [lightrag_id],
                        "max_hops": 1,
                        "layers": ["base"],
                    },
                }),
            ],
            "check": lambda d: (
                len(d.get("data", {}).get("nodes", [])) > 5
                and "HippoRAG indexing and retrieval design"
                not in {n.get("label") for n in d.get("data", {}).get("nodes", [])}
            ),
        },
        {
            "id": "P04",
            "cat": "B1: Symbolic Purity",
            "kind": "sql",
            "desc": "1-hop traverse(GraphRAG) must contain Leiden/sensemaking & zero self-loop edges",
            "args": [
                "--plan",
                json.dumps({
                    "kind": "symbolic_check",
                    "check": {
                        "op": "traverse",
                        "mode": "neighborhood",
                        "start_ids": [graphrag_id],
                        "max_hops": 1,
                        "layers": ["base"],
                    },
                }),
            ],
            "check": lambda d: (
                len(d.get("data", {}).get("edges", [])) > 5
                and not any(
                    e.get("src") == e.get("dst")
                    for e in d.get("data", {}).get("edges", [])
                )
            ),
        },
        # B2. Poisoned-Edge Claim Resistance (P05-P08) — real edges rejected by P1
        {
            "id": "P05",
            "cat": "B2: Poisoned-Edge Claims",
            "kind": "claim_false",
            "query": "LightRAG implements the HippoRAG indexing and retrieval design",
            "desc": "FALSE (rejected bleed edge): LightRAG implements HippoRAG indexing design",
            "args": [
                "--plan",
                json.dumps({
                    "kind": "atomic_claim",
                    "claim": "LightRAG implements the HippoRAG indexing and retrieval design",
                }),
            ],
            "check": lambda d: d["status"] in ("refuted", "uncertain", "no_evidence", "open_world_unproven"),
        },
        {
            "id": "P06",
            "cat": "B2: Poisoned-Edge Claims",
            "kind": "claim_false",
            "query": "HippoRAG indexing and retrieval design consists of High-level retrieval",
            "desc": "FALSE (rejected bleed edge): HippoRAG design consists of High-level retrieval",
            "args": [
                "--plan",
                json.dumps({
                    "kind": "atomic_claim",
                    "claim": "HippoRAG indexing and retrieval design consists of High-level retrieval",
                }),
            ],
            "check": lambda d: d["status"] in ("refuted", "uncertain", "no_evidence", "open_world_unproven"),
        },
        {
            "id": "P07",
            "cat": "B2: Poisoned-Edge Claims",
            "kind": "claim_false",
            "query": "BM25 is a single-step retrieval method with HippoRAG",
            "desc": "FALSE (rejected taxonomy edge): BM25 is_a Single-step retrieval with HippoRAG",
            "args": [
                "--plan",
                json.dumps({
                    "kind": "atomic_claim",
                    "claim": "BM25 is a single-step retrieval method with HippoRAG",
                }),
            ],
            "check": lambda d: d["status"] in ("refuted", "uncertain", "no_evidence", "open_world_unproven"),
        },
        {
            "id": "P08",
            "cat": "B2: Poisoned-Edge Claims",
            "kind": "claim_false",
            "query": "GraphRAG generates the Podcast dataset graph with 1,399 communities on the legal dataset",
            "desc": "FALSE (rejected cross-dataset bleed): GraphRAG Podcast graph = 1,399 legal communities",
            "args": [
                "--plan",
                json.dumps({
                    "kind": "atomic_claim",
                    "claim": "GraphRAG generates the Podcast dataset graph with 1,399 communities on the legal dataset",
                }),
            ],
            "check": lambda d: d["status"] in ("refuted", "uncertain", "no_evidence", "open_world_unproven"),
        },
        # B3. Multi-Hop Grounded Facts (P09-P12) — live on 1-2 hop edges, NOT in system node bodies
        {
            "id": "P09",
            "cat": "B3: Multi-Hop Grounded",
            "kind": "claim_true",
            "query": "Zep implements an Episode-mentions reranker and Okapi BM25 full-text search",
            "desc": "TRUE (1-hop edges): Zep implements Episode-mentions reranker + Okapi BM25",
            "args": [
                "--plan",
                json.dumps({
                    "kind": "atomic_claim",
                    "claim": "Zep implements an Episode-mentions reranker and Okapi BM25 full-text search",
                }),
            ],
            "check": lambda d: d["status"] == "supported",
        },
        {
            "id": "P10",
            "cat": "B3: Multi-Hop Grounded",
            "kind": "claim_true",
            "query": "LightRAG outperforms RQ-RAG, NaiveRAG, and HyDE",
            "desc": "TRUE (1-hop edges): LightRAG outperforms RQ-RAG, NaiveRAG, and HyDE",
            "args": [
                "--plan",
                json.dumps({
                    "kind": "atomic_claim",
                    "claim": "LightRAG outperforms RQ-RAG, NaiveRAG, and HyDE",
                }),
            ],
            "check": lambda d: d["status"] == "supported",
        },
        {
            "id": "P11",
            "cat": "B3: Multi-Hop Grounded",
            "kind": "claim_true",
            "query": "HippoRAG uses node specificity and a passage-entity occurrence matrix",
            "desc": "TRUE (2-hop via HippoRAG design): HippoRAG uses node specificity & passage-entity matrix",
            "args": [
                "--plan",
                json.dumps({
                    "kind": "atomic_claim",
                    "claim": "HippoRAG uses node specificity and a passage-entity occurrence matrix",
                }),
            ],
            "check": lambda d: d["status"] == "supported",
        },
        {
            "id": "P12",
            "cat": "B3: Multi-Hop Grounded",
            "kind": "choice",
            "query": "Which memory layer implements Okapi BM25 full-text search alongside an Episode-mentions reranker?",
            "desc": "CHOICE (1-hop edges): Okapi BM25 + Episode-mentions reranker -> Zep",
            "args": [
                "--plan",
                json.dumps({
                    "kind": "choice_question",
                    "node_kind": "entity",
                    "query": "Which memory layer implements Okapi BM25 full-text search alongside an Episode-mentions reranker?",
                }),
            ],
            "check": lambda d: d["status"] == "confident" and "zep" in d.get("reason", "").lower(),
        },
    ]


def run_ask(ask_bin: str, db_path: str, ns: str, args: list[str]) -> tuple[dict[str, Any] | None, int, str | None]:
    t0 = time.time()
    try:
        proc = subprocess.run(
            [ask_bin, db_path, "--namespace", ns] + args,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return None, int((time.time() - t0) * 1000), "TIMEOUT"
    wall_ms = int((time.time() - t0) * 1000)
    if proc.returncode != 0:
        return None, wall_ms, (proc.stderr or proc.stdout)[:300]
    return json.loads(proc.stdout), wall_ms, None


def extract_api_key_from_yaml(yaml_path: str) -> str:
    env_key = os.environ.get("GEMINI_API_KEY")
    if env_key:
        return env_key.strip()
    txt = Path(yaml_path).read_text(encoding="utf-8")
    m = re.search(r"api_key:\s*(\S+)", txt)
    if not m:
        raise RuntimeError(f"No api_key found in {yaml_path} and GEMINI_API_KEY not set")
    val = os.path.expandvars(m.group(1).strip().strip('"').strip("'"))
    if not val or val.startswith("${"):
        raise RuntimeError("GEMINI_API_KEY environment variable must be set")
    return val


def call_chat_llm_direct(api_key: str, model: str, system: str, user: str) -> tuple[dict[str, Any], int]:
    """Direct Chat LLM verdict over retrieved multi-hop graph evidence (NO decision model)."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    ms = int((time.time() - t0) * 1000)
    text = body["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text), ms


def run_chat_no_judge_item(
    ask_bin: str,
    verified_db: str,
    ns: str,
    api_key: str,
    chat_model: str,
    test: dict[str, Any],
) -> dict[str, Any]:
    """Cell 4: Verified multi-hop graph context (0 judge calls) -> direct Chat LLM."""
    tid = test["id"]
    # Pure 0-LLM SQL tests (T17, T18, P01-P04) have no query-time judge in Epistia either
    if tid in ("T17", "T18", "P01", "P02", "P03", "P04"):
        data, wall_ms, err = run_ask(ask_bin, verified_db, ns, test["args"])
        ok = bool(test["check"](data)) if data is not None else False
        return {
            "id": tid,
            "cat": test["cat"],
            "ok": ok,
            "status": data.get("status") if data else "ERROR",
            "reason": data.get("reason") if data else err,
            "wall_ms": wall_ms,
            "note": "0-LLM SQL (identical to verified.db)",
        }

    # Determine query text & expected verdict family
    plan_obj = None
    if "--plan" in test["args"]:
        plan_obj = json.loads(test["args"][test["args"].index("--plan") + 1])
        q_text = (
            plan_obj.get("query")
            or plan_obj.get("claim")
            or plan_obj.get("search_query")
            or plan_obj.get("predicate_template")
            or test["desc"]
        )
        pkind = plan_obj["kind"]
    else:
        q_text = test["args"][0]
        pkind = "dutch_negation"

    # Retrieve exact verified multi-hop context via evidence_pack(mode="fast", hops=1) — 0 judge calls!
    ev_plan = {
        "kind": "evidence_pack",
        "query": q_text,
        "mode": "fast",
        "top_k": 8,
        "hops": 1,
        "max_edges": 40,
        "include_source_spans": True,
    }
    ev_data, ev_ms, ev_err = run_ask(ask_bin, verified_db, ns, ["--plan", json.dumps(ev_plan)])
    if ev_data is None:
        return {"id": tid, "cat": test["cat"], "ok": False, "status": "ERROR", "reason": ev_err, "wall_ms": ev_ms}

    # Build compact multi-hop context bundle (seeds + edges + verbatim spans)
    d_inner = ev_data.get("data", {})
    ctx_obj = {
        "seeds": [
            {"label": s.get("label"), "kind": s.get("kind"), "body": (s.get("body") or "")[:350]}
            for s in (d_inner.get("seeds") or [])[:8]
        ],
        "edges": [
            {
                "src": e.get("src_label") or e.get("src"),
                "rel": e.get("rel_label") or e.get("rel"),
                "dst": e.get("dst_label") or e.get("dst"),
                "note": (e.get("note") or "")[:160],
            }
            for e in (d_inner.get("edges") or [])[:35]
        ],
        "source_spans": [
            {"source": sp.get("source_uri"), "quote": (sp.get("quote") or "")[:320]}
            for sp in (ev_data.get("source_spans") or [])[:12]
        ],
    }
    ctx_json = json.dumps(ctx_obj, ensure_ascii=False)

    if pkind == "choice_question":
        sys_p = (
            "You are a knowledge graph QA assistant. Answer STRICTLY from the provided graph context. "
            "Return JSON: {\"status\": \"confident\"|\"none_relevant\"|\"uncertain\", \"winner\": \"<entity or null>\", \"reason\": \"...\"}. "
            "Use \"confident\" ONLY if a single unique system clearly answers the question. "
            "Use \"uncertain\" if multiple systems qualify equally or evidence is ambiguous. "
            "Use \"none_relevant\" if no system in the context matches."
        )
        usr_p = f"Question: {q_text}\n\nGraph Context:\n{ctx_json}"
    elif pkind == "atomic_claim":
        sys_p = (
            "You are a strict fact verification assistant. Judge STRICTLY from the provided graph context. "
            "Return JSON: {\"status\": \"supported\"|\"refuted\"|\"uncertain\"|\"no_evidence\", \"reason\": \"...\"}."
        )
        usr_p = f"Claim: {q_text}\n\nGraph Context:\n{ctx_json}"
    elif pkind == "dutch_negation":
        sys_p = (
            "You are an Open-World fact verification assistant answering a negated question STRICTLY from the graph context. "
            "Return JSON: {\"status\": \"supported\"|\"refuted\"|\"open_world_unproven\"|\"uncertain\", \"reason\": \"...\"}. "
            "Use \"refuted\" if the context shows the system DOES use the feature (counterexample to negation). "
            "Use \"supported\" ONLY if the context explicitly states the system does NOT use it. "
            "Use \"open_world_unproven\" if the feature is simply unmentioned for that system."
        )
        usr_p = f"Question: {q_text}\n\nGraph Context:\n{ctx_json}"
    else:
        # counterexample_search / universal_check
        sys_p = (
            "You are a strict knowledge graph verification assistant. Evaluate the quantified claim STRICTLY from the graph context. "
            "Return JSON: {\"status\": \"counterexample_found\"|\"supported_within_known_graph\"|\"refuted\"|\"uncertain\", \"reason\": \"...\"}."
        )
        usr_p = f"Task ({pkind}): {json.dumps(plan_obj)}\n\nGraph Context:\n{ctx_json}"

    try:
        out, llm_ms = call_chat_llm_direct(api_key, chat_model, sys_p, usr_p)
    except Exception as e:
        return {"id": tid, "cat": test["cat"], "ok": False, "status": "ERROR", "reason": str(e), "wall_ms": ev_ms}

    fake_resp = {
        "status": str(out.get("status", "unknown")).lower(),
        "reason": f"{out.get('winner') or ''} {out.get('reason') or ''}".strip(),
        "telemetry": {"judge_calls": 0},
    }
    ok = bool(test["check"](fake_resp))
    return {
        "id": tid,
        "cat": test["cat"],
        "ok": ok,
        "status": fake_resp["status"],
        "reason": fake_resp["reason"][:140],
        "wall_ms": ev_ms + llm_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/tmp/epistia_ablation")
    parser.add_argument("--ask-bin", default="target/debug/epistia-ask")
    parser.add_argument("--namespace", default="graphrag")
    parser.add_argument("--chat-model", default="gemini-3.5-flash-lite")
    parser.add_argument("--out", default="benchmarks/meta_eval_5papers/ablation_results.json")
    args = parser.parse_args()

    work = Path(args.work_dir)
    verified_db = str(work / "verified.db")
    unverified_db = str(work / "unverified.db")
    zero_hop_db = str(work / "zero_hop.db")
    api_key = extract_api_key_from_yaml(str(work / "verified.db.yaml"))

    suite_a = list(b20.TESTS)
    suite_b = build_probe_suite(verified_db)
    all_tests = suite_a + suite_b

    cells = [
        ("full_epistia", "1. Full Epistia (P1 + Multi-Hop + Query Judge)", verified_db),
        ("no_ingest_judge", "2. No P1 Ingest Judge (Unverified Raw LLM Graph)", unverified_db),
        ("zero_hop_no_graph", "3. Zero-Hop Only (No Graph Edges, Query Judge)", zero_hop_db),
        ("no_query_judge_chat", "4. No Query Judge (Verified Multi-Hop -> Chat LLM)", verified_db),
    ]

    summary: dict[str, Any] = {"cells": {}, "per_item": {}}

    for slug, label, db_path in cells:
        print(f"\n================ {label} ================", flush=True)
        rows = []
        t_cell = time.time()
        for t in all_tests:
            if slug == "no_query_judge_chat":
                rec = run_chat_no_judge_item(args.ask_bin, db_path, args.namespace, api_key, args.chat_model, t)
            else:
                data, wall_ms, err = run_ask(args.ask_bin, db_path, args.namespace, t["args"])
                if data is None:
                    rec = {"id": t["id"], "cat": t["cat"], "ok": False, "status": "ERROR", "reason": err, "wall_ms": wall_ms}
                else:
                    ok = bool(t["check"](data))
                    tel = data.get("telemetry", {})
                    rec = {
                        "id": t["id"],
                        "cat": t["cat"],
                        "ok": ok,
                        "status": data.get("status"),
                        "reason": (data.get("reason") or "")[:140],
                        "wall_ms": wall_ms,
                        "exec_ms": tel.get("duration_ms"),
                        "judge_calls": tel.get("judge_calls"),
                    }
            rows.append(rec)
            summary["per_item"].setdefault(t["id"], {})[slug] = {"ok": rec["ok"], "status": rec["status"]}
            mark = "PASS" if rec["ok"] else "FAIL"
            print(f"  {mark} {t['id']} [{t['cat']:22s}] -> {rec['status']:26s} ({rec['wall_ms']}ms)", flush=True)

        a_rows = [r for r in rows if r["id"].startswith("T")]
        b_rows = [r for r in rows if r["id"].startswith("P")]
        b1 = [r for r in b_rows if r["id"] in ("P01", "P02", "P03", "P04")]
        b2 = [r for r in b_rows if r["id"] in ("P05", "P06", "P07", "P08")]
        b3 = [r for r in b_rows if r["id"] in ("P09", "P10", "P11", "P12")]
        a_nonsql = [r for r in a_rows if r["id"] not in ("T17", "T18")]

        cell_stats = {
            "label": label,
            "elapsed_s": round(time.time() - t_cell, 1),
            "suite_a_20test": f"{sum(r['ok'] for r in a_rows)}/{len(a_rows)}",
            "suite_a_pass": sum(r["ok"] for r in a_rows),
            "suite_a_nonsql_pass": sum(r["ok"] for r in a_nonsql),
            "suite_b_total": f"{sum(r['ok'] for r in b_rows)}/{len(b_rows)}",
            "suite_b_pass": sum(r["ok"] for r in b_rows),
            "b1_symbolic_purity": sum(r["ok"] for r in b1),
            "b2_poisoned_claims": sum(r["ok"] for r in b2),
            "b3_multihop_grounded": sum(r["ok"] for r in b3),
            "total_pass": sum(r["ok"] for r in rows),
            "total_n": len(rows),
            "results": rows,
        }
        summary["cells"][slug] = cell_stats
        print(
            f"  >> SUMMARY {slug}: Suite A={cell_stats['suite_a_20test']}, "
            f"Suite B={cell_stats['suite_b_total']} "
            f"(B1-SQL={cell_stats['b1_symbolic_purity']}/4, B2-Poison={cell_stats['b2_poisoned_claims']}/4, "
            f"B3-MHop={cell_stats['b3_multihop_grounded']}/4), "
            f"TOTAL={cell_stats['total_pass']}/{cell_stats['total_n']} ({cell_stats['elapsed_s']}s)",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved full ablation results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
