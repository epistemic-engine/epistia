"""Epistia Python SDK — Lossless Structured CSV Ingest & Declarative Invariants (0 LLM).

Demonstrates:
  1. Ingesting a European-formatted CSV with footnotes (`2026*`, decimal commas) into `base`
     with 0 LLM calls and automatic dimension grouping (`record_group` nodes).
  2. Querying exact grouped records deterministically via `query_nodes()`.
  3. Traversing from a record group back to its parent dataset via `traverse()`.
  4. Enforcing declarative graph completeness rules via `check_invariants()`.

Run from the repository root (after `cargo build -p epistia-mcp`):
    PYTHONPATH=python/src python3 python/examples/02_structured_csv.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from epistia import Epistia

SAMPLE_CSV = """Region;Year;Rate
North;2025;12,5
North;2026*;13,1
South;2025;10,0
South;2026*;10,4
West;2025;14,2
West;2026*;14,8
Source: Regional Statistics Office
* Provisional figures
"""


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="epistia_csv_") as tmp:
        db_path = Path(tmp) / "rates.db"
        with Epistia(db_path, namespace="stats") as kg:
            # 1. Lossless 0-LLM structured ingest into `base`
            res = kg.ingest_content(
                SAMPLE_CSV,
                filename="regional_rates.csv",
                title="Regional Rates 2025-2026",
                layer="base",
            )
            rep = res["report"]
            print(
                f"[Ingested CSV] format={rep['format']}, rows={rep['row_count']}, "
                f"grouped_by={rep['grouped_by']}, footnotes={rep['footnotes']}"
            )

            # 2. Deterministic SQL query for all record_group nodes
            groups = kg.query_nodes(kind="record_group", layers=["base"])
            print("[Groups]", [n["label"] for n in groups.nodes])

            # 3. Deterministic 1-hop BFS neighborhood from the first group
            first_id = groups.nodes[0]["id"]
            hood = kg.traverse(mode="neighborhood", start_ids=[first_id], max_hops=1, layers=["base"])
            print(f"[Traverse] {len(hood.nodes)} nodes, {len(hood.edges)} edges around {groups.nodes[0]['label']}")

            # 4. Declarative completeness invariant check (0 LLM, 0 ms SQL)
            inv = kg.check_invariants(
                rules=[
                    {
                        "id": "every_group_belongs_to_dataset",
                        "description": "Every record_group must link via part_of to its dataset node",
                        "kinds": ["record_group"],
                        "layers": ["base"],
                        "require_relation": {
                            "rel_labels": ["part_of"],
                            "direction": "out",
                            "target_layers": ["base"],
                            "target_kinds": ["dataset"],
                            "min_count": 1,
                        },
                    }
                ]
            )
            print(
                f"[Invariants] status={inv.status}, "
                f"passed={inv.data['rules_passed']}/{inv.data['rules_total']}, "
                f"violations={inv.data['total_violations']}"
            )


if __name__ == "__main__":
    main()
