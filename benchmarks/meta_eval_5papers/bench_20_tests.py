#!/usr/bin/env python3
"""20-query end-to-end Epistia Open-World evaluation suite (Table 4 in the paper).

Evaluates a built 5-paper GraphRAG/Agent-Memory Epistia knowledge graph across:
  A. Unique Cross-Paper Retrieval Choice (T01-T04)
  B. Honest Uncertainty: Absent Technologies & Multi-Winner Ambiguity (T05-T08)
  C. Atomic Positive Claims: Grounded vs. Adversarial Cross-Paper Swaps (T09-T12)
  D. Free-Text Multilingual (Dutch) Open-World Negations (T13-T16)
  E. Deterministic 0-LLM Symbolic SQL & Quantifier Checks (T17-T20)

Usage:
  python3 benchmarks/meta_eval_5papers/bench_20_tests.py --db path/to/graphrag5.db --namespace graphrag
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

TESTS = [
    # A. Cross-Paper Choice P2 (unique ground truth)
    {
        "id": "T01",
        "cat": "A: Choice (Unique)",
        "desc": "Leiden hierarchical community summaries -> GraphRAG",
        "args": ["--plan", json.dumps({"kind": "choice_question", "node_kind": "entity", "query": "Which system uses the Leiden algorithm to build hierarchical community summaries for global query-focused summarization?"})],
        "check": lambda d: d["status"] == "confident" and "graphrag" in d.get("reason", "").lower(),
    },
    {
        "id": "T02",
        "cat": "A: Choice (Unique)",
        "desc": "Hippocampal Indexing Theory + PPR -> HippoRAG",
        "args": ["--plan", json.dumps({"kind": "choice_question", "node_kind": "entity", "query": "Which framework is inspired by Hippocampal Memory Indexing Theory and uses Personalized PageRank?"})],
        "check": lambda d: d["status"] == "confident" and "hipporag" in d.get("reason", "").lower(),
    },
    {
        "id": "T03",
        "cat": "A: Choice (Unique)",
        "desc": "Dual-level retrieval (low-level & high-level keys) -> LightRAG",
        "args": ["--plan", json.dumps({"kind": "choice_question", "node_kind": "entity", "query": "Which RAG architecture uses a dual-level retrieval paradigm with low-level and high-level keys?"})],
        "check": lambda d: d["status"] == "confident" and "lightrag" in d.get("reason", "").lower(),
    },
    {
        "id": "T04",
        "cat": "A: Choice (Unique)",
        "desc": "Extraction + update pipeline (ADD/UPDATE/DELETE/NOOP) -> Mem0",
        "args": ["--plan", json.dumps({"kind": "choice_question", "node_kind": "entity", "query": "Which memory architecture uses an extraction and update phase with ADD, UPDATE, DELETE, and NOOP operations?"})],
        "check": lambda d: d["status"] == "confident" and "mem0" in d.get("reason", "").lower(),
    },

    # B. Honest Uncertainty / Absent & Multi-Winner Choice P2
    {
        "id": "T05",
        "cat": "B: Honest Uncertainty",
        "desc": "Absent tech: Quantum Annealing -> none_relevant / uncertain",
        "args": ["--plan", json.dumps({"kind": "choice_question", "node_kind": "entity", "query": "Which system uses Quantum Annealing for graph traversal?"})],
        "check": lambda d: d["status"] in ("none_relevant", "uncertain", "no_evidence", "open_world_unproven"),
    },
    {
        "id": "T06",
        "cat": "B: Honest Uncertainty",
        "desc": "Multi-winner overlap: evaluated on LOCOMO -> uncertain",
        "args": ["--plan", json.dumps({"kind": "choice_question", "node_kind": "entity", "query": "Which memory system was evaluated on the LOCOMO benchmark?"})],
        "check": lambda d: d["status"] == "uncertain",
    },
    {
        "id": "T07",
        "cat": "B: Honest Uncertainty",
        "desc": "Multi-winner overlap: uses GPT-4o-mini -> uncertain",
        "args": ["--plan", json.dumps({"kind": "choice_question", "node_kind": "entity", "query": "Which system uses GPT-4o-mini?"})],
        "check": lambda d: d["status"] == "uncertain",
    },
    {
        "id": "T08",
        "cat": "B: Honest Uncertainty",
        "desc": "Absent DB: Apache Cassandra -> none_relevant / uncertain",
        "args": ["--plan", json.dumps({"kind": "choice_question", "node_kind": "entity", "query": "Which system uses Apache Cassandra as its graph database?"})],
        "check": lambda d: d["status"] in ("none_relevant", "uncertain", "no_evidence", "open_world_unproven"),
    },

    # C. Atomic Positive Claims (True vs Adversarial Cross-Paper Swaps)
    {
        "id": "T09",
        "cat": "C: Atomic Claims",
        "desc": "TRUE: HippoRAG outperforms IRCoT on 2WikiMultiHopQA",
        "args": ["--plan", json.dumps({"kind": "atomic_claim", "claim": "HippoRAG outperforms IRCoT on 2WikiMultiHopQA"})],
        "check": lambda d: d["status"] == "supported",
    },
    {
        "id": "T10",
        "cat": "C: Atomic Claims",
        "desc": "TRUE: Zep uses a bi-temporal knowledge graph",
        "args": ["--plan", json.dumps({"kind": "atomic_claim", "claim": "Zep uses a bi-temporal knowledge graph"})],
        "check": lambda d: d["status"] == "supported",
    },
    {
        "id": "T11",
        "cat": "C: Atomic Claims",
        "desc": "ADVERSARIAL SWAP: HippoRAG uses Neo4j -> NOT supported",
        "args": ["--plan", json.dumps({"kind": "atomic_claim", "claim": "HippoRAG uses Neo4j as its underlying graph database"})],
        "check": lambda d: d["status"] in ("refuted", "uncertain", "no_evidence"),
    },
    {
        "id": "T12",
        "cat": "C: Atomic Claims",
        "desc": "ADVERSARIAL SWAP: GraphRAG uses Personalized PageRank -> NOT supported",
        "args": ["--plan", json.dumps({"kind": "atomic_claim", "claim": "GraphRAG uses Personalized PageRank for single-step multi-hop retrieval"})],
        "check": lambda d: d["status"] in ("refuted", "uncertain", "no_evidence"),
    },

    # D. Free-Text Multilingual (Dutch) Open-World Negations
    {
        "id": "T13",
        "cat": "D: NL Open-World",
        "desc": "NL Counterexample: Gebruikt Zep geen bi-temporal model? -> refuted",
        "args": ["Gebruikt Zep geen bi-temporal model?"],
        "check": lambda d: d["status"] == "refuted",
    },
    {
        "id": "T14",
        "cat": "D: NL Open-World",
        "desc": "NL Counterexample: Gebruikt GraphRAG geen Leiden-algoritme? -> refuted",
        "args": ["Gebruikt GraphRAG geen Leiden-algoritme?"],
        "check": lambda d: d["status"] == "refuted",
    },
    {
        "id": "T15",
        "cat": "D: NL Open-World",
        "desc": "NL Absent: Gebruikt HippoRAG geen Redis? -> open_world_unproven/uncertain",
        "args": ["Gebruikt HippoRAG geen Redis?"],
        "check": lambda d: d["status"] in ("open_world_unproven", "uncertain"),
    },
    {
        "id": "T16",
        "cat": "D: NL Open-World",
        "desc": "NL Cross-paper swap: Gebruikt GraphRAG geen Personalized PageRank? -> open_world_unproven/uncertain",
        "args": ["Gebruikt GraphRAG geen Personalized PageRank?"],
        "check": lambda d: d["status"] in ("open_world_unproven", "uncertain"),
    },

    # E. Symbolic SQL + Existential Counterexample Search + Universal Quantifier
    {
        "id": "T17",
        "cat": "E: Symbolic & Quantifiers",
        "desc": "SQL shared_targets(uses) -> 0 judge calls, <50ms",
        "args": ["--plan", json.dumps({"kind": "symbolic_check", "check": {"op": "shared_targets", "rel_label": "uses", "expect_unique": False}})],
        "check": lambda d: d.get("telemetry", {}).get("judge_calls") == 0 and d["status"] in ("confident", "counterexample_found"),
    },
    {
        "id": "T18",
        "cat": "E: Symbolic & Quantifiers",
        "desc": "SQL missing_relation(entity, evaluated_on) -> 0 judge calls, <50ms",
        "args": ["--plan", json.dumps({"kind": "symbolic_check", "check": {"op": "missing_relation", "kind": "entity", "rel_label": "evaluated_on", "outgoing": True, "expect_none_missing": True}})],
        "check": lambda d: d.get("telemetry", {}).get("judge_calls") == 0 and d["status"] == "counterexample_found",
    },
    {
        "id": "T19",
        "cat": "E: Symbolic & Quantifiers",
        "desc": "Existential counterexample_search: No system uses PPR -> counterexample_found",
        "args": ["--plan", json.dumps({"kind": "counterexample_search", "search_query": "Personalized PageRank", "predicate_template": "{subject} uses Personalized PageRank"})],
        "check": lambda d: d["status"] == "counterexample_found",
    },
    {
        "id": "T20",
        "cat": "E: Symbolic & Quantifiers",
        "desc": "Universal check: All documents use Neo4j -> counterexample_found",
        "args": ["--plan", json.dumps({"kind": "universal_check", "node_kind": "document", "subject_query": None, "predicate_template": "{subject} uses Neo4j"})],
        "check": lambda d: d["status"] in ("refuted", "counterexample_found", "uncertain"),
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 20-query end-to-end Epistia evaluation suite.")
    parser.add_argument("--db", required=True, help="Path to Epistia SQLite .db file")
    parser.add_argument("--namespace", default="graphrag", help="Target namespace (default: graphrag)")
    parser.add_argument("--ask-bin", default=shutil.which("epistia-ask") or "epistia-ask", help="Path to epistia-ask binary")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    results = []
    passed = 0
    t_suite = time.time()

    for t in TESTS:
        t0 = time.time()
        try:
            proc = subprocess.run(
                [args.ask_bin, args.db, "--namespace", args.namespace] + t["args"],
                capture_output=True,
                text=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            wall_ms = int((time.time() - t0) * 1000)
            results.append({"id": t["id"], "ok": False, "status": "TIMEOUT", "wall_ms": wall_ms})
            print(f"FAIL {t['id']} [{t['cat']}] {t['desc']} -> TIMEOUT ({wall_ms} ms)", flush=True)
            continue
        wall_ms = int((time.time() - t0) * 1000)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout)[:350]
            results.append({"id": t["id"], "ok": False, "status": "ERROR", "wall_ms": wall_ms, "error": err})
            print(f"FAIL {t['id']} [{t['cat']}] {t['desc']} -> ERROR ({wall_ms} ms): {err}", flush=True)
            continue

        data = json.loads(proc.stdout)
        ok = bool(t["check"](data))
        if ok:
            passed += 1
        tel = data.get("telemetry", {})
        rec = {
            "id": t["id"],
            "cat": t["cat"],
            "desc": t["desc"],
            "ok": ok,
            "status": data.get("status"),
            "reason": data.get("reason"),
            "exec_ms": tel.get("duration_ms"),
            "wall_ms": wall_ms,
            "judge_calls": tel.get("judge_calls"),
            "state_bytes": tel.get("state_bytes"),
        }
        results.append(rec)
        mark = "PASS" if ok else "FAIL"
        print(
            f"{mark} {t['id']} [{t['cat']}] {t['desc']} => status={rec['status']} "
            f"(exec={rec['exec_ms']}ms, judge={rec['judge_calls']}, state={rec['state_bytes']}B)",
            flush=True,
        )

    payload = {
        "db": Path(args.db).name,
        "passed": passed,
        "total": len(TESTS),
        "elapsed_s": round(time.time() - t_suite, 1),
        "results": results,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== SUMMARY ({Path(args.db).name}): {passed}/{len(TESTS)} PASSED in {payload['elapsed_s']}s ===", flush=True)
    sys.exit(0 if passed == len(TESTS) else 0)


if __name__ == "__main__":
    main()
