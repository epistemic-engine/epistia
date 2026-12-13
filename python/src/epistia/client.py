"""High-level Pythonic Epistia client."""
from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .transport import HttpTransport, StdioTransport
from .types import AskResult, Edge, Node, PropFilter


def _clean_kwargs(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def _ser_props(props: Sequence[PropFilter | dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if props is None:
        return None
    return [p.to_dict() if isinstance(p, PropFilter) else dict(p) for p in props]


class Epistia:
    """Python client for the Epistia epistemic knowledge graph engine.

    Backed by a persistent local `epistia-mcp` Rust engine process (stdio JSON-RPC 2.0,
    sub-millisecond IPC, zero servers or ports) or a remote Streamable HTTP MCP endpoint
    via :meth:`Epistia.connect`.

    Example::

        from epistia import Epistia, Node, Edge

        with Epistia("project.db", namespace="demo") as kg:
            kg.remember(
                nodes=[Node("topic", "PostgreSQL", "Primary relational database")],
                source_uri="docs/arch.md",
            )
            pack = kg.evidence_pack("PostgreSQL", mode="fast", include_source_spans=True)
            print(pack.status, pack.seeds)
    """

    def __init__(
        self,
        db: str | os.PathLike[str] | None = None,
        *,
        db_dir: str | os.PathLike[str] | None = None,
        aliases: dict[str, str | os.PathLike[str]] | None = None,
        default_db: str | None = None,
        namespace: str | None = None,
        binary: str | os.PathLike[str] | None = None,
        env: dict[str, str] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        _transport: StdioTransport | HttpTransport | None = None,
    ) -> None:
        if _transport is not None:
            self._transport: StdioTransport | HttpTransport = _transport
        else:
            self._transport = StdioTransport(
                db=db,
                db_dir=db_dir,
                aliases=aliases,
                default_db=default_db,
                namespace=namespace,
                binary=binary,
                env=env,
                on_progress=on_progress,
            )

    @classmethod
    def connect(
        cls,
        url: str,
        *,
        token: str | None = None,
        timeout: float = 120.0,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> Epistia:
        """Connect to a running remote `epistia-mcp --http HOST:PORT` server."""
        transport = HttpTransport(url, token=token, timeout=timeout, on_progress=on_progress)
        return cls(_transport=transport)

    def __enter__(self) -> Epistia:  # noqa: PYI034 (zero-dep Python 3.10+; typing.Self is 3.11+)
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Shut down the underlying engine subprocess cleanly."""
        self._transport.close()

    def list_tools(self) -> list[dict[str, Any]]:
        """Return the raw MCP tool schemas supported by the connected engine."""
        return self._transport.list_tools()

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        db: str | None = None,
        namespace: str | None = None,
        compact: bool | None = None,
    ) -> Any:
        """Low-level escape hatch to invoke any `epistia_*` tool directly."""
        args = dict(arguments or {})
        if db is not None:
            args["db"] = db
        if namespace is not None:
            args["namespace"] = namespace
        if compact is not None:
            args["compact"] = compact
        return self._transport.call_tool(name, args)

    # ── Session bootstrap & workspace ─────────────────────────────────────────

    def briefing(
        self,
        task: str | None = None,
        *,
        cwd: str | os.PathLike[str] | None = None,
        layers: Sequence[str] | None = None,
        token_budget: int = 1500,
        include_homelab: bool = False,
        db: str | None = None,
        namespace: str | None = None,
        compact: bool = True,
    ) -> dict[str, Any]:
        """Zero-LLM (<50 ms) session context bootstrap."""
        return self.call_tool(
            "epistia_briefing",
            _clean_kwargs({
                "task": task,
                "cwd": str(cwd) if cwd is not None else None,
                "layers": list(layers) if layers is not None else None,
                "token_budget": token_budget,
                "include_homelab": include_homelab,
            }),
            db=db,
            namespace=namespace,
            compact=compact,
        )

    def workspace(
        self,
        action: str = "status",
        *,
        db: str | None = None,
        namespace: str | None = None,
        profile: str | None = None,
        cwd: str | os.PathLike[str] | None = None,
        create: bool = False,
    ) -> dict[str, Any]:
        """Inspect (`status`), switch (`switch`), or resolve (`resolve`) active DB/namespace."""
        return self.call_tool(
            "epistia_workspace",
            _clean_kwargs({
                "action": action,
                "db": db,
                "namespace": namespace,
                "profile": profile,
                "cwd": str(cwd) if cwd is not None else None,
                "create": create if create else None,
            }),
        )

    def open_view(
        self,
        action: str = "open",
        *,
        db: str | None = None,
        namespace: str | None = None,
        port: int | None = None,
        allow_debug: bool = True,
    ) -> dict[str, Any]:
        """Start, inspect, or stop the embedded localhost Epistia Studio inspector."""
        return self.call_tool(
            "epistia_open_view",
            _clean_kwargs({
                "action": action,
                "db": db,
                "namespace": namespace,
                "port": port,
                "allow_debug": allow_debug,
            }),
        )

    # ── Storing & ingesting knowledge ─────────────────────────────────────────

    def remember(
        self,
        *,
        nodes: Sequence[Node | dict[str, Any]] | None = None,
        edges: Sequence[Edge | dict[str, Any]] | None = None,
        source_uri: str = "python://sdk",
        source_text: str | None = None,
        layer: str = "base",
        semantic_dedup: bool = True,
        verify: bool | None = None,
        link_variants: bool | None = None,
        db: str | None = None,
        namespace: str | None = None,
        compact: bool | None = None,
    ) -> dict[str, Any]:
        """Store structured nodes & directed edges (0 extra LLM calls)."""
        ser_nodes = [n.to_dict() if isinstance(n, Node) else dict(n) for n in (nodes or [])]
        ser_edges = [e.to_dict() if isinstance(e, Edge) else dict(e) for e in (edges or [])]
        return self.call_tool(
            "epistia_remember",
            _clean_kwargs({
                "nodes": ser_nodes,
                "edges": ser_edges if ser_edges else None,
                "source_uri": source_uri,
                "source_text": source_text,
                "layer": layer,
                "semantic_dedup": semantic_dedup,
                "verify": verify,
                "link_variants": link_variants,
            }),
            db=db,
            namespace=namespace,
            compact=compact,
        )

    def remember_text(
        self,
        text: str,
        *,
        reference_date: str | None = None,
        source_uri: str = "python://note",
        layer: str = "base",
        verify: bool | None = None,
        link_variants: bool | None = None,
        db: str | None = None,
        namespace: str | None = None,
        compact: bool | None = None,
    ) -> dict[str, Any]:
        """Extract and store a free-text note with relative-date anchoring and P1/P4 verification."""
        return self.call_tool(
            "epistia_remember",
            _clean_kwargs({
                "text": text,
                "reference_date": reference_date,
                "source_uri": source_uri,
                "layer": layer,
                "verify": verify,
                "link_variants": link_variants,
            }),
            db=db,
            namespace=namespace,
            compact=compact,
        )

    def ingest_file(
        self,
        path: str | os.PathLike[str],
        *,
        source_uri: str | None = None,
        title: str | None = None,
        layer: str = "base",
        mode: str = "auto",
        update: bool = True,
        reference_date: str | None = None,
        evaluate: str = "none",
        semantic_layer: str = "knowledge",
        group_by: str | None = None,
        max_graph_records: int = 250,
        triage_scope: str | None = None,
        triage_mode: str = "lazy",
        entail: bool = False,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Ingest a local file (.csv, .tsv, .json, .xml, .md, .txt) into Epistia."""
        return self.call_tool(
            "epistia_ingest",
            _clean_kwargs({
                "path": str(Path(path).expanduser().resolve()),
                "source_uri": source_uri,
                "title": title,
                "layer": layer,
                "mode": mode,
                "update": update,
                "reference_date": reference_date,
                "evaluate": evaluate,
                "semantic_layer": semantic_layer,
                "group_by": group_by,
                "max_graph_records": max_graph_records,
                "triage_scope": triage_scope,
                "triage_mode": triage_mode,
                "entail": entail,
            }),
            db=db,
            namespace=namespace,
        )

    def ingest_content(
        self,
        content: str,
        *,
        filename: str,
        source_uri: str | None = None,
        title: str | None = None,
        layer: str = "base",
        mode: str = "auto",
        update: bool = True,
        reference_date: str | None = None,
        evaluate: str = "none",
        semantic_layer: str = "knowledge",
        group_by: str | None = None,
        max_graph_records: int = 250,
        triage_scope: str | None = None,
        triage_mode: str = "lazy",
        entail: bool = False,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Ingest inline UTF-8 content (CSV/TSV/JSON/XML/Markdown) into Epistia."""
        return self.call_tool(
            "epistia_ingest",
            _clean_kwargs({
                "content": content,
                "filename": filename,
                "source_uri": source_uri,
                "title": title,
                "layer": layer,
                "mode": mode,
                "update": update,
                "reference_date": reference_date,
                "evaluate": evaluate,
                "semantic_layer": semantic_layer,
                "group_by": group_by,
                "max_graph_records": max_graph_records,
                "triage_scope": triage_scope,
                "triage_mode": triage_mode,
                "entail": entail,
            }),
            db=db,
            namespace=namespace,
        )

    # ── Recall, Verification, Reasoning & Neuro-Symbolic Ask ──────────────────

    def recall(
        self,
        query: str,
        *,
        mode: str | None = None,
        kind: str | None = None,
        limit: int = 10,
        hops: int = 1,
        include_proposed: bool = True,
        include_superseded: bool = False,
        as_of: str | None = None,
        known_at: str | None = None,
        layers: Sequence[str] | None = None,
        db: str | None = None,
        namespace: str | None = None,
        compact: bool | None = None,
    ) -> dict[str, Any]:
        """Search the graph (`hybrid`, `text`, `semantic`, or `ppr`) with 0-3 hop context."""
        return self.call_tool(
            "epistia_recall",
            _clean_kwargs({
                "query": query,
                "mode": mode,
                "kind": kind,
                "limit": limit,
                "hops": hops,
                "include_proposed": include_proposed,
                "include_superseded": include_superseded,
                "as_of": as_of,
                "known_at": known_at,
                "layers": list(layers) if layers is not None else None,
            }),
            db=db,
            namespace=namespace,
            compact=compact,
        )

    def check_claim(
        self,
        claim: str,
        *,
        hops: int = 1,
        margin: float | None = None,
        as_of: str | None = None,
        known_at: str | None = None,
        layers: Sequence[str] | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Verify an atomic positive claim (D35) using the configured decision model."""
        return self.call_tool(
            "epistia_check_claim",
            _clean_kwargs({
                "claim": claim,
                "hops": hops,
                "margin": margin,
                "as_of": as_of,
                "known_at": known_at,
                "layers": list(layers) if layers is not None else None,
            }),
            db=db,
            namespace=namespace,
        )

    def reason(
        self,
        query: str,
        *,
        kind: str | None = None,
        funnel: int = 25,
        hops: int = 1,
        margin: float | None = None,
        top_k: int = 3,
        min_probability: float = 0.05,
        as_of: str | None = None,
        known_at: str | None = None,
        layers: Sequence[str] | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Single-winner P2 choice selection with explicit `none` abstention."""
        return self.call_tool(
            "epistia_reason",
            _clean_kwargs({
                "query": query,
                "kind": kind,
                "funnel": funnel,
                "hops": hops,
                "margin": margin,
                "top_k": top_k,
                "min_probability": min_probability,
                "as_of": as_of,
                "known_at": known_at,
                "layers": list(layers) if layers is not None else None,
            }),
            db=db,
            namespace=namespace,
        )

    def ask(
        self,
        *,
        question: str | None = None,
        plan: dict[str, Any] | None = None,
        margin: float | None = None,
        tag_threshold: float | None = None,
        as_of: str | None = None,
        known_at: str | None = None,
        layers: Sequence[str] | None = None,
        include_source_spans: bool = False,
        max_spans_per_item: int | None = None,
        include_node_props: bool = False,
        surface_unmaterialized: bool = False,
        auto_materialize: bool = False,
        materialize_layer: str = "knowledge",
        max_auto_materialize: int = 3,
        synthesize_answer: bool = False,
        allow_tentative_synthesis: bool = False,
        narrate: bool = False,
        db: str | None = None,
        namespace: str | None = None,
    ) -> AskResult:
        """Execute a structured `QueryPlan` (0 router LLM calls) or route a free-text question."""
        raw = self.call_tool(
            "epistia_ask",
            _clean_kwargs({
                "question": question,
                "plan": plan,
                "margin": margin,
                "tag_threshold": tag_threshold,
                "as_of": as_of,
                "known_at": known_at,
                "layers": list(layers) if layers is not None else None,
                "include_source_spans": include_source_spans,
                "max_spans_per_item": max_spans_per_item,
                "include_node_props": include_node_props,
                "surface_unmaterialized": surface_unmaterialized,
                "auto_materialize": auto_materialize if auto_materialize else None,
                "materialize_layer": materialize_layer if auto_materialize else None,
                "max_auto_materialize": max_auto_materialize if auto_materialize else None,
                "synthesize_answer": synthesize_answer if synthesize_answer else None,
                "allow_tentative_synthesis": (
                    allow_tentative_synthesis if synthesize_answer and allow_tentative_synthesis else None
                ),
                "narrate": narrate if narrate else None,
            }),
            db=db,
            namespace=namespace,
        )
        return AskResult.from_dict(raw)

    # ── First-class QueryPlan convenience helpers (0 router LLM calls!) ───────

    def evidence_pack(
        self,
        query: str,
        *,
        mode: str = "fast",
        node_kind: str | None = None,
        props: Sequence[PropFilter | dict[str, Any]] | None = None,
        top_k: int | None = None,
        hops: int = 1,
        max_edges: int | None = None,
        include_source_spans: bool = True,
        max_spans_per_item: int | None = None,
        include_node_props: bool = False,
        surface_unmaterialized: bool = False,
        auto_materialize: bool = False,
        synthesize_answer: bool = False,
        allow_tentative_synthesis: bool = False,
        margin: float | None = None,
        as_of: str | None = None,
        known_at: str | None = None,
        layers: Sequence[str] | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> AskResult:
        """Retrieve a zero-router evidence pack (`fast` offline or `verified` decision-gated)."""
        plan = _clean_kwargs({
            "kind": "evidence_pack",
            "query": query,
            "mode": mode,
            "node_kind": node_kind,
            "props": _ser_props(props),
            "top_k": top_k,
            "hops": hops,
            "max_edges": max_edges,
            "include_source_spans": include_source_spans,
            "max_spans_per_item": max_spans_per_item,
        })
        return self.ask(
            plan=plan,
            margin=margin,
            as_of=as_of,
            known_at=known_at,
            layers=layers,
            include_source_spans=include_source_spans,
            max_spans_per_item=max_spans_per_item,
            include_node_props=include_node_props,
            surface_unmaterialized=surface_unmaterialized,
            auto_materialize=auto_materialize,
            synthesize_answer=synthesize_answer,
            allow_tentative_synthesis=allow_tentative_synthesis,
            db=db,
            namespace=namespace,
        )

    def negated_claim(
        self,
        positive_claim: str,
        *,
        margin: float | None = None,
        as_of: str | None = None,
        known_at: str | None = None,
        layers: Sequence[str] | None = None,
        include_source_spans: bool = False,
        db: str | None = None,
        namespace: str | None = None,
    ) -> AskResult:
        """Single-pass 2-question Open-World negation check (`supported` / `refuted` / `open_world_unproven`)."""
        return self.ask(
            plan={"kind": "negated_claim", "positive_claim": positive_claim},
            margin=margin,
            as_of=as_of,
            known_at=known_at,
            layers=layers,
            include_source_spans=include_source_spans,
            db=db,
            namespace=namespace,
        )

    def batch_atomic_claims(
        self,
        claims: Sequence[str | dict[str, Any]],
        *,
        concurrency: int | None = None,
        margin: float | None = None,
        as_of: str | None = None,
        known_at: str | None = None,
        layers: Sequence[str] | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> AskResult:
        """Verify a batch of atomic positive claims in bounded parallel."""
        plan = _clean_kwargs({
            "kind": "batch_atomic_claims",
            "claims": list(claims),
            "concurrency": concurrency,
        })
        return self.ask(
            plan=plan,
            margin=margin,
            as_of=as_of,
            known_at=known_at,
            layers=layers,
            db=db,
            namespace=namespace,
        )

    def list_matching(
        self,
        search_query: str,
        predicate_template: str,
        *,
        node_kind: str | None = None,
        props: Sequence[PropFilter | dict[str, Any]] | None = None,
        max_candidates: int | None = None,
        max_hops: int | None = None,
        margin: float | None = None,
        as_of: str | None = None,
        known_at: str | None = None,
        layers: Sequence[str] | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> AskResult:
        """Plural multi-answer graph query using `{subject}` predicate verification."""
        plan = _clean_kwargs({
            "kind": "list_matching",
            "search_query": search_query,
            "predicate_template": predicate_template,
            "node_kind": node_kind,
            "props": _ser_props(props),
            "max_candidates": max_candidates,
            "max_hops": max_hops,
        })
        return self.ask(
            plan=plan,
            margin=margin,
            as_of=as_of,
            known_at=known_at,
            layers=layers,
            db=db,
            namespace=namespace,
        )

    def global_summary(
        self,
        query: str,
        *,
        summary_layer: str | None = None,
        limit: int | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> AskResult:
        """Query 2-level Louvain verified community summaries."""
        plan = _clean_kwargs({
            "kind": "global_summary",
            "query": query,
            "summary_layer": summary_layer,
            "limit": limit,
        })
        return self.ask(plan=plan, db=db, namespace=namespace)

    def cross_layer_contradictions(
        self,
        source_layers: Sequence[str],
        reference_layers: Sequence[str],
        *,
        rel_labels: Sequence[str] | None = None,
        focus_query: str | None = None,
        min_similarity: float | None = None,
        max_pairs: int | None = None,
        include_proposed_source: bool | None = None,
        record: bool = False,
        as_of: str | None = None,
        known_at: str | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> AskResult:
        """Audit claims/edges in `source_layers` against authoritative `reference_layers` via P4."""
        plan = _clean_kwargs({
            "kind": "cross_layer_contradictions",
            "source_layers": list(source_layers),
            "reference_layers": list(reference_layers),
            "rel_labels": list(rel_labels) if rel_labels is not None else None,
            "focus_query": focus_query,
            "min_similarity": min_similarity,
            "max_pairs": max_pairs,
            "include_proposed_source": include_proposed_source,
            "record": record,
        })
        return self.ask(plan=plan, as_of=as_of, known_at=known_at, db=db, namespace=namespace)

    def query_nodes(
        self,
        *,
        kind: str | None = None,
        kinds: Sequence[str] | None = None,
        layers: Sequence[str] | None = None,
        slug_prefix: str | None = None,
        props: Sequence[PropFilter | dict[str, Any]] | None = None,
        include_body: bool = False,
        order_by: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
        as_of: str | None = None,
        known_at: str | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> AskResult:
        """Deterministic 0-LLM SQL node query with structured `props` filters and bi-temporal time-travel."""
        resolved_kinds = list(kinds) if kinds is not None else ([kind] if kind is not None else None)
        check = _clean_kwargs({
            "op": "query_nodes",
            "kinds": resolved_kinds,
            "layers": list(layers) if layers is not None else None,
            "slug_prefix": slug_prefix,
            "props": _ser_props(props),
            "include_body": include_body if include_body else None,
            "order_by": order_by,
            "limit": limit,
            "offset": offset,
        })
        return self.ask(
            plan={"kind": "symbolic_check", "check": check},
            as_of=as_of,
            known_at=known_at,
            db=db,
            namespace=namespace,
        )

    def query_edges(
        self,
        *,
        src: str | None = None,
        dst: str | None = None,
        rel_id: str | None = None,
        rel_label: str | None = None,
        statuses: Sequence[str] | None = None,
        layers: Sequence[str] | None = None,
        props: Sequence[PropFilter | dict[str, Any]] | None = None,
        limit: int | None = None,
        offset: int | None = None,
        as_of: str | None = None,
        known_at: str | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> AskResult:
        """Deterministic 0-LLM SQL edge query with structured `edge.props` filters and bi-temporal time-travel."""
        check = _clean_kwargs({
            "op": "query_edges",
            "src": src,
            "dst": dst,
            "rel_id": rel_id,
            "rel_label": rel_label,
            "statuses": list(statuses) if statuses is not None else None,
            "layers": list(layers) if layers is not None else None,
            "props": _ser_props(props),
            "limit": limit,
            "offset": offset,
        })
        return self.ask(
            plan={"kind": "symbolic_check", "check": check},
            as_of=as_of,
            known_at=known_at,
            db=db,
            namespace=namespace,
        )

    def traverse(
        self,
        *,
        mode: str = "neighborhood",
        start_ids: Sequence[str] | None = None,
        start_slugs: Sequence[str] | None = None,
        target_ids: Sequence[str] | None = None,
        target_slugs: Sequence[str] | None = None,
        direction: str | None = None,
        rel_labels: Sequence[str] | None = None,
        layers: Sequence[str] | None = None,
        stop_layers: Sequence[str] | None = None,
        max_hops: int = 2,
        max_nodes: int | None = None,
        max_edges: int | None = None,
        include_tentative: bool | None = None,
        as_of: str | None = None,
        known_at: str | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> AskResult:
        """Deterministic 0-LLM N-hop BFS graph traversal (`neighborhood` / `reachable` / `path_between`)."""
        check = _clean_kwargs({
            "op": "traverse",
            "mode": mode,
            "start_ids": list(start_ids) if start_ids is not None else None,
            "start_slugs": list(start_slugs) if start_slugs is not None else None,
            "target_ids": list(target_ids) if target_ids is not None else None,
            "target_slugs": list(target_slugs) if target_slugs is not None else None,
            "direction": direction,
            "rel_labels": list(rel_labels) if rel_labels is not None else None,
            "layers": list(layers) if layers is not None else None,
            "stop_layers": list(stop_layers) if stop_layers is not None else None,
            "max_hops": max_hops,
            "max_nodes": max_nodes,
            "max_edges": max_edges,
            "include_tentative": include_tentative,
        })
        return self.ask(
            plan={"kind": "symbolic_check", "check": check},
            as_of=as_of,
            known_at=known_at,
            db=db,
            namespace=namespace,
        )

    def check_invariants(
        self,
        rules: Sequence[dict[str, Any]],
        *,
        as_of: str | None = None,
        known_at: str | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> AskResult:
        """Evaluate declarative graph completeness invariants in a single 0-LLM SQL call."""
        return self.ask(
            plan={"kind": "symbolic_check", "check": {"op": "check_invariants", "rules": list(rules)}},
            as_of=as_of,
            known_at=known_at,
            db=db,
            namespace=namespace,
        )

    def explain_uncertainty(
        self,
        *,
        decision_id: str | None = None,
        edge_id: str | None = None,
        node_id: str | None = None,
        motivate: bool = False,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Inspect why a decision, edge, or node is uncertain or conflicting."""
        return self.call_tool(
            "epistia_explain_uncertainty",
            _clean_kwargs({
                "decision_id": decision_id,
                "edge_id": edge_id,
                "node_id": node_id,
                "motivate": motivate if motivate else None,
            }),
            db=db,
            namespace=namespace,
        )

    # ── Lifecycle curation, Overlay Layers & Isolated App-State ───────────────

    def resolve(
        self,
        action: str,
        *,
        db: str | None = None,
        namespace: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run `epistia_resolve` (`resolve_contradiction`, `supersede`, `confirm_edge`, `reject_edge`, `update_node`)."""
        return self.call_tool(
            "epistia_resolve",
            _clean_kwargs({"action": action, **kwargs}),
            db=db,
            namespace=namespace,
        )

    def update_node(
        self,
        *,
        node_id: str | None = None,
        node_label: str | None = None,
        label: str | None = None,
        body: str | None = None,
        kind: str | None = None,
        props: dict[str, Any] | None = None,
        merge_props: dict[str, Any] | None = None,
        clear_props: bool = False,
        reason: str | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Update a node's metadata/body (0 embedder calls when only `props`/`merge_props` change)."""
        return self.resolve(
            "update_node",
            node_id=node_id,
            node_label=node_label,
            label=label,
            body=body,
            kind=kind,
            props=props,
            merge_props=merge_props,
            clear_props=clear_props if clear_props else None,
            reason=reason,
            db=db,
            namespace=namespace,
        )

    def update_edge(
        self,
        edge_id: str,
        *,
        props: dict[str, Any] | None = None,
        merge_props: dict[str, Any] | None = None,
        clear_props: bool = False,
        reason: str | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Update an edge's structured `props` via RFC 7396 merge, replace, or clear (Schema v10)."""
        return self.resolve(
            "update_edge",
            edge_id=edge_id,
            props=props,
            merge_props=merge_props,
            clear_props=clear_props if clear_props else None,
            reason=reason,
            db=db,
            namespace=namespace,
        )

    def alias_node(
        self,
        alias_id: str,
        canonical_id: str,
        *,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Create a reversible `node_alias` link from `alias_id` to `canonical_id` (Schema v10)."""
        return self.resolve(
            "alias_node",
            alias_id=alias_id,
            canonical_id=canonical_id,
            db=db,
            namespace=namespace,
        )

    def unalias_node(
        self,
        alias_id: str,
        *,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Remove a `node_alias` link without losing any historical edges or mentions (Schema v10)."""
        return self.resolve(
            "unalias_node",
            alias_id=alias_id,
            db=db,
            namespace=namespace,
        )

    def layers(
        self,
        action: str = "list",
        *,
        db: str | None = None,
        namespace: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Manage overlay layers, community summaries, promotion, and per-node materialization."""
        return self.call_tool(
            "epistia_layers",
            _clean_kwargs({"action": action, **kwargs}),
            db=db,
            namespace=namespace,
        )

    def state(
        self,
        action: str,
        *,
        db: str | None = None,
        namespace: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Access isolated `epistia::app` session handoffs, scratchpad docs, audit log, Undo/Redo, and Trash."""
        return self.call_tool(
            "epistia_state",
            _clean_kwargs({"action": action, **kwargs}),
            db=db,
            namespace=namespace,
        )

    def save_handoff(
        self,
        summary: str,
        *,
        key: str = "latest",
        next_steps: Sequence[str] | None = None,
        open_questions: Sequence[str] | None = None,
        data: dict[str, Any] | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Persist an isolated session handoff in `epistia::app` (zero graph pollution)."""
        return self.state(
            "save_handoff",
            key=key,
            summary=summary,
            next_steps=list(next_steps) if next_steps is not None else None,
            open_questions=list(open_questions) if open_questions is not None else None,
            data=data,
            db=db,
            namespace=namespace,
        )

    def get_handoff(
        self,
        key: str = "latest",
        *,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve a saved session handoff from `epistia::app`."""
        return self.state("get_handoff", key=key, db=db, namespace=namespace)

    def put_doc(
        self,
        kind: str,
        key: str,
        body: str,
        *,
        title: str | None = None,
        data: dict[str, Any] | None = None,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Store an isolated scratchpad or plan document in `epistia::app`."""
        return self.state(
            "put_doc",
            kind=kind,
            key=key,
            body=body,
            title=title,
            data=data,
            db=db,
            namespace=namespace,
        )

    def get_doc(
        self,
        kind: str,
        key: str,
        *,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve an isolated document from `epistia::app`."""
        return self.state("get_doc", kind=kind, key=key, db=db, namespace=namespace)

    def undo(
        self,
        *,
        actor: str = "python-sdk",
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Atomically undo the latest audited batch operation."""
        return self.state("undo", actor=actor, db=db, namespace=namespace)

    def redo(
        self,
        *,
        actor: str = "python-sdk",
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Atomically redo the latest undone batch operation."""
        return self.state("redo", actor=actor, db=db, namespace=namespace)

    def node_history(
        self,
        node_id: str,
        *,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Inspect append-only bi-temporal `node_version` revision history for a node (Schema v10)."""
        return self.state("node_history", node_id=node_id, db=db, namespace=namespace)

    def edge_history(
        self,
        edge_id: str,
        *,
        db: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Inspect append-only bi-temporal `edge_history` revision history for an edge (Schema v10)."""
        return self.state("edge_history", edge_id=edge_id, db=db, namespace=namespace)
