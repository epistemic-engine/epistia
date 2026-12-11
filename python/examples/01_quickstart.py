"""Epistia Python SDK — Offline Quickstart (0 LLM / 0 API keys required).

Demonstrates:
  1. Storing typed nodes, directed bi-temporal edges, and verbatim source provenance.
  2. Zero-router `evidence_pack()` with source spans and structured `node.props`.
  3. Zero-embedder `update_node(merge_props=...)` + deterministic `query_nodes()`.
  4. Decision-gated `synthesize_answer=True` abstaining with 0 LLM calls on missing entities.
  5. Isolated `epistia::app` session handoffs surfaced by 0-LLM `briefing()`.

Run from the repository root (after `cargo build -p epistia-mcp`):
    PYTHONPATH=python/src python3 python/examples/01_quickstart.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from epistia import Edge, Epistia, Node, PropFilter


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="epistia_quickstart_") as tmp:
        db_path = Path(tmp) / "architecture.db"
        with Epistia(db_path, namespace="demo") as kg:
            # 1. Store structured architecture knowledge with verbatim provenance
            kg.remember(
                nodes=[
                    Node(
                        kind="service",
                        label="Checkout Service",
                        body="Processes customer orders and coordinates payment authorization.",
                        props={"tier": "critical", "owner": "commerce"},
                    ),
                    Node(
                        kind="datastore",
                        label="PostgreSQL 17",
                        body="Primary transactional database with pgvector enabled.",
                        props={"engine": "postgres", "version": 17},
                    ),
                ],
                edges=[
                    Edge(
                        src="Checkout Service",
                        rel_label="persists_to",
                        dst="PostgreSQL 17",
                        rel_body="Service persists authoritative state in datastore.",
                        note="Primary read/write pool",
                        valid_from="2025-09-01",
                    )
                ],
                source_uri="docs/architecture.md",
                source_text="Checkout Service persists all order state to PostgreSQL 17.",
            )

            # 2. Zero-router EvidencePack (fast offline mode)
            pack = kg.evidence_pack(
                "Checkout Service PostgreSQL",
                mode="fast",
                include_source_spans=True,
                include_node_props=True,
            )
            print(f"[EvidencePack] status={pack.status}, seeds={len(pack.seeds)}, edges={len(pack.edges)}")

            # 3. Zero-embedder metadata update + deterministic SQL PropFilter query
            kg.update_node(
                node_label="Checkout Service",
                merge_props={"reviewed": True, "sla_ms": 120},
                reason="Architecture review sign-off",
            )
            reviewed = kg.query_nodes(
                kind="service",
                props=[PropFilter("reviewed", "eq", True)],
            )
            print("[Reviewed services]", [n["label"] for n in reviewed.nodes])

            # 4. Honest Open-World abstention with decision-gated answer synthesis (0 LLM calls!)
            missing = kg.evidence_pack(
                "Quantum Teleporter Module",
                mode="fast",
                synthesize_answer=True,
            )
            print(
                f"[Missing entity] status={missing.status}, "
                f"synthesis_gated={missing.synthesis_gated}, answer={missing.synthesized_answer}"
            )

            # 5. Isolated session handoff (zero graph pollution) + <5 ms session briefing
            kg.save_handoff(
                "Verified Checkout Service architecture and PostgreSQL 17 persistence.",
                next_steps=["Add read-replica failover ADR", "Run cross-layer policy audit"],
            )
            brief = kg.briefing("Checkout Service", compact=True)
            print(f"[Briefing] elapsed_ms={brief.get('elapsed_ms')}, handoff={brief['latest_handoff']['summary']}")


if __name__ == "__main__":
    main()
