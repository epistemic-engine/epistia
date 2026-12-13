"""End-to-end and unit tests for the Epistia Python SDK.

Runs 100% offline with 0 LLM / API keys against the real `epistia-mcp` Rust binary.
"""
from __future__ import annotations

import os
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from epistia import (
    AskResult,
    BinaryNotFoundError,
    Edge,
    Epistia,
    EpistiaError,
    Node,
    PropFilter,
)
from epistia.transport import HttpTransport, find_epistia_binary


def _resolve_test_binary() -> str:
    """Prefer the freshly built workspace `epistia-mcp` binary when running tests inside the repo."""
    env_bin = os.environ.get("EPISTIA_MCP_BIN")
    if env_bin:
        return find_epistia_binary(env_bin)
    repo_root = Path(__file__).resolve().parents[2]
    for profile in ("debug", "release"):
        cand = repo_root / "target" / profile / "epistia-mcp"
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return find_epistia_binary()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestEpistiaSdkEndToEnd(unittest.TestCase):
    """Live integration tests against a temporary SQLite DB and real `epistia-mcp` binary."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="epistia_py_test_")
        self.db_path = Path(self._tmp.name) / "test.db"
        self.bin_path = _resolve_test_binary()
        self.kg = Epistia(self.db_path, namespace="sdk_test", binary=self.bin_path)

    def tearDown(self) -> None:
        self.kg.close()
        self._tmp.cleanup()

    def test_list_tools_and_workspace_status(self) -> None:
        tools = self.kg.list_tools()
        names = {t["name"] for t in tools}
        self.assertIn("epistia_remember", names)
        self.assertIn("epistia_ask", names)
        self.assertIn("epistia_ingest", names)
        self.assertIn("epistia_state", names)

        ws = self.kg.workspace("status")
        self.assertEqual(ws.get("active_namespace"), "sdk_test")

    def test_remember_recall_evidence_pack_and_update_node(self) -> None:
        res = self.kg.remember(
            nodes=[
                Node(
                    kind="service",
                    label="Billing API",
                    body="Handles monthly invoice generation and Stripe webhook reconciliation.",
                    props={"tier": "critical", "owner": "payments"},
                ),
                Node(
                    kind="datastore",
                    label="PostgreSQL 17",
                    body="Primary relational ledger store with pgvector extension enabled.",
                    props={"engine": "postgres", "version": 17},
                ),
            ],
            edges=[
                Edge(
                    src="Billing API",
                    rel_label="persists_to",
                    dst="PostgreSQL 17",
                    rel_body="Service persists authoritative records in datastore.",
                    note="Read/write primary pool since 2025-06",
                    valid_from="2025-06-01",
                )
            ],
            source_uri="docs/architecture.md",
            source_text="The Billing API persists all invoices to PostgreSQL 17.",
        )
        self.assertGreaterEqual(len(res.get("nodes") or []), 2)

        # Text recall (0 LLM / 0 embedder)
        rec = self.kg.recall("PostgreSQL invoice", mode="text", hops=1)
        hits = rec.get("hits") or rec.get("nodes") or []
        self.assertTrue(len(hits) >= 1, f"Expected recall hits, got: {rec}")

        # Zero-router EvidencePack with source spans + node props
        pack = self.kg.evidence_pack(
            "Billing API PostgreSQL",
            mode="fast",
            include_source_spans=True,
            include_node_props=True,
        )
        self.assertIsInstance(pack, AskResult)
        self.assertGreaterEqual(len(pack.seeds), 1)
        self.assertFalse(pack.synthesis_gated)

        # Zero-embedder metadata update via RFC 7396 merge_props
        upd = self.kg.update_node(
            node_label="Billing API",
            merge_props={"reviewed": True, "sla_ms": 150},
            reason="Verified SLA during SDK test",
        )
        self.assertIn("node_id", upd)

        # Deterministic SQL query_nodes on merged props using PropFilter
        q = self.kg.query_nodes(
            kind="service",
            props=[PropFilter("reviewed", "eq", True)],
        )
        self.assertEqual(q.status, "confident")
        self.assertEqual(len(q.nodes), 1)
        self.assertEqual(q.nodes[0]["label"], "Billing API")

    def test_decision_gated_synthesis_skips_llm_on_no_evidence(self) -> None:
        pack = self.kg.evidence_pack(
            "quantum teleporter flux capacitor nonexistent entity xyz987",
            mode="fast",
            synthesize_answer=True,
        )
        self.assertEqual(pack.status, "no_evidence")
        self.assertTrue(pack.synthesis_gated, f"Expected synthesis_gated=True, got: {pack.data}")
        self.assertIsNone(pack.synthesized_answer)

    def test_lossless_csv_ingest_traverse_and_invariants(self) -> None:
        csv_data = (
            "Region;Year;Rate\n"
            "North;2025;12,5\n"
            "North;2026*;13,1\n"
            "South;2025;10,0\n"
            "South;2026*;10,4\n"
            "Source: Demo Stats\n"
        )
        ing = self.kg.ingest_content(
            csv_data,
            filename="regional_rates.csv",
            title="Regional Rates",
            layer="base",
        )
        self.assertEqual(ing.get("kind"), "structured")
        self.assertGreaterEqual((ing.get("report") or {}).get("nodes_created", 0), 3)

        # Query deterministic record_group nodes created by structured CSV ingest
        groups = self.kg.query_nodes(kind="record_group", layers=["base"])
        self.assertEqual(groups.status, "confident")
        self.assertEqual(len(groups.nodes), 2)
        group_ids = [n["id"] for n in groups.nodes]

        # Deterministic N-hop BFS traversal from group back to dataset root
        trav = self.kg.traverse(
            mode="neighborhood",
            start_ids=[group_ids[0]],
            max_hops=1,
            layers=["base"],
        )
        self.assertEqual(trav.status, "confident")
        self.assertGreaterEqual(len(trav.nodes), 2)

        # Declarative invariant check: every record_group links via part_of to its dataset
        inv = self.kg.check_invariants(
            rules=[
                {
                    "id": "group_links_to_dataset",
                    "description": "Every record_group must link via part_of to its dataset",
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
        self.assertEqual(inv.status, "supported_within_known_graph")
        self.assertEqual(inv.data.get("total_violations"), 0)
        self.assertEqual(inv.data.get("rules_passed"), 1)
        self.assertEqual(inv.data["rules"][0]["checked_nodes"], 2)

        # Negative invariant check proves violations are surfaced accurately
        inv_fail = self.kg.check_invariants(
            rules=[
                {
                    "id": "group_must_have_missing_rel",
                    "kinds": ["record_group"],
                    "layers": ["base"],
                    "require_relation": {
                        "rel_labels": ["approved_by"],
                        "direction": "out",
                        "min_count": 1,
                    },
                }
            ]
        )
        self.assertEqual(inv_fail.data.get("total_violations"), 2)
        self.assertEqual(inv_fail.data["rules"][0]["violation_count"], 2)

    def test_overlay_layers_and_isolated_app_state(self) -> None:
        # Overlay layer creation & listing
        up = self.kg.layers("upsert", name="review", description="Human review annotations")
        self.assertEqual(up.get("upserted"), "review")
        listed = self.kg.layers("list")
        layer_names = {item["name"] for item in (listed.get("layers") or [])}
        self.assertIn("review", layer_names)

        # Isolated session handoff (zero graph pollution)
        saved = self.kg.save_handoff(
            "Completed Python SDK smoke tests",
            next_steps=["Publish package", "Write docs"],
            open_questions=["Should we expose async wrapper?"],
        )
        self.assertTrue(saved.get("saved"))

        got = self.kg.get_handoff()
        self.assertIn("Completed Python SDK smoke tests", str(got))

        # Isolated scratchpad doc
        self.kg.put_doc("plan", "sdk-v1", "# SDK Plan\n- Ship zero-dep client", title="SDK Plan")
        doc = self.kg.get_doc("plan", "sdk-v1")
        self.assertIn("Ship zero-dep client", str(doc))

        # 0-LLM session briefing surfaces the handoff
        brief = self.kg.briefing("Python SDK", compact=True)
        self.assertIn("latest_handoff", brief)
        self.assertIn("Completed Python SDK smoke tests", str(brief["latest_handoff"]))

        # Audit log works cleanly
        audit = self.kg.state("audit_log", limit=10)
        self.assertIsInstance(audit, dict)

    def test_schema_v10_edge_props_node_alias_and_bitemporal_history(self) -> None:
        # 1. Qualified edge.props + multilingual diacritics
        res = self.kg.remember(
            nodes=[
                Node(
                    kind="topic",
                    label="Belastingplichtige",
                    body="Een coöperatie betaalt een éénmalige heffing.",
                ),
                Node(
                    kind="topic",
                    label="Belastingplichtige Alias",
                    body="Alternatieve vermelding van dezelfde coöperatie.",
                ),
                Node(
                    kind="topic",
                    label="Tarief 2025",
                    body="Standaard tarief voor belastingjaar 2025.",
                ),
            ],
            edges=[
                Edge(
                    src="Belastingplichtige",
                    rel_label="has_rate",
                    dst="Tarief 2025",
                    props={"dataset": "fiscal-2025", "scope": "domestic"},
                )
            ],
            source_uri="docs/fiscal.md",
            semantic_dedup=False,
        )
        nodes_by_label = {n["label"]: n["id"] for n in (res.get("nodes") or [])}
        canonical_id = nodes_by_label["Belastingplichtige"]
        alias_id = nodes_by_label["Belastingplichtige Alias"]

        # Multilingual FTS5 recall without diacritics
        rec_nl = self.kg.recall("cooperatie eenmalige", mode="text", hops=0)
        hits_nl = rec_nl.get("hits") or rec_nl.get("nodes") or []
        self.assertTrue(len(hits_nl) >= 1, f"Expected Dutch diacritic recall hits, got: {rec_nl}")

        # Query proposed edges by edge.props (default query_edges returns confirmed edges only)
        eq = self.kg.query_edges(
            rel_label="has_rate",
            statuses=["proposed"],
            props=[PropFilter("dataset", "eq", "fiscal-2025")],
        )
        self.assertEqual(eq.status, "confident")
        self.assertEqual(len(eq.edges), 1)
        edge_id = eq.edges[0]["id"]
        self.assertEqual(eq.edges[0]["props"]["scope"], "domestic")

        # Confirm edge & update edge props via RFC 7396 merge
        self.kg.resolve("confirm_edge", edge_id=edge_id, reason="Verified in SDK test")
        self.kg.update_edge(edge_id, merge_props={"verified_by": "sdk"})
        eq2 = self.kg.query_edges(props=[PropFilter("verified_by", "eq", "sdk")])
        self.assertEqual(eq2.status, "confident")
        self.assertEqual(len(eq2.edges), 1)

        # Edge history recorded the pre-update revision
        eh = self.kg.edge_history(edge_id)
        self.assertGreaterEqual(len(eh.get("versions") or []), 1)

        # Update node body -> check append-only node_history & known_at time-travel
        self.kg.update_node(
            node_id=canonical_id,
            body="Bijgewerkte beschrijving na wetswijziging 2026.",
        )
        nh = self.kg.node_history(canonical_id)
        versions = nh.get("versions") or []
        self.assertGreaterEqual(len(versions), 1)
        t_before_edit = versions[0]["tx_from"]
        q_past = self.kg.query_nodes(
            kind="topic",
            include_body=True,
            known_at=t_before_edit,
        )
        past_by_id = {n["id"]: n for n in q_past.nodes}
        self.assertIn("éénmalige", past_by_id[canonical_id]["body"])

        # Reversible node_alias + unalias_node
        al = self.kg.alias_node(alias_id, canonical_id)
        self.assertEqual(al.get("action"), "alias_node")
        unal = self.kg.unalias_node(alias_id)
        self.assertTrue(unal.get("removed"))

    def test_error_handling(self) -> None:
        with self.assertRaises(BinaryNotFoundError):
            find_epistia_binary("/nonexistent/path/to/epistia-mcp")

        with self.assertRaises(EpistiaError):
            self.kg.call_tool("epistia_nonexistent_tool", {})


class TestHttpTransport(unittest.TestCase):
    """Tests Streamable HTTP transport (plain JSON, SSE framing, and Bearer auth)."""

    def test_sse_parser_extracts_progress_and_final_response(self) -> None:
        progress_events: list[dict] = []
        t = object.__new__(HttpTransport)
        t._url = "http://127.0.0.1:0/mcp"
        t._on_progress = progress_events.append

        sse_raw = (
            'event: message\n'
            'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"progress":1,"total":2,"message":"step 1"}}\n\n'
            'event: message\n'
            'data: {"jsonrpc":"2.0","id":7,"result":{"ok":true}}\n\n'
        )
        msg = t._parse_response("text/event-stream; charset=utf-8", sse_raw, req_id=7)
        self.assertEqual(msg["result"], {"ok": True})
        self.assertEqual(len(progress_events), 1)
        self.assertEqual(progress_events[0]["message"], "step 1")

    def test_live_http_server_plain_and_sse_and_auth(self) -> None:
        bin_path = _resolve_test_binary()
        tmp = tempfile.TemporaryDirectory(prefix="epistia_http_test_")
        db_path = Path(tmp.name) / "http.db"
        port = _find_free_port()
        token = "test-secret-token"
        proc = subprocess.Popen(
            [
                bin_path,
                str(db_path),
                "--namespace",
                "http_ns",
                "--http",
                f"127.0.0.1:{port}",
                "--token",
                token,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            url = f"http://127.0.0.1:{port}/mcp"
            # Wait briefly for server socket to open
            ready = False
            for _ in range(40):
                if proc.poll() is not None:
                    break
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                        ready = True
                        break
                except OSError:
                    time.sleep(0.05)
            if not ready:
                err = (proc.stderr.read() if proc.stderr else "").strip()
                self.skipTest(f"Could not bind localhost HTTP server in this environment: {err}")

            # 1. Missing/wrong token should fail with HTTP 401
            with self.assertRaises(EpistiaError) as ctx:
                Epistia.connect(url, token="wrong-token")
            self.assertIn("401", str(ctx.exception))

            # 2. Valid token over plain JSON
            with Epistia.connect(url, token=token) as remote:
                remote.remember(
                    nodes=[Node("service", "Auth Gateway", "Validates Bearer JWT tokens.")],
                    source_uri="docs/auth.md",
                )
                pack = remote.evidence_pack("Bearer JWT", mode="fast")
                self.assertGreaterEqual(len(pack.seeds), 1)

            # 3. Valid token with on_progress (triggers text/event-stream SSE response!)
            seen_progress: list[dict] = []
            with Epistia.connect(url, token=token, on_progress=seen_progress.append) as remote_sse:
                ws = remote_sse.workspace("status")
                self.assertEqual(ws.get("active_namespace"), "http_ns")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.0)
            for pipe in (proc.stdout, proc.stderr):
                if pipe:
                    pipe.close()
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
