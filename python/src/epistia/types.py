"""Typed data structures and exceptions for the Epistia Python SDK."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class EpistiaError(RuntimeError):
    """Raised when an Epistia engine operation or transport call fails."""


class BinaryNotFoundError(EpistiaError):
    """Raised when the `epistia-mcp` engine binary cannot be located."""


@dataclass(slots=True)
class Node:
    """A content node to store or update in Epistia's knowledge graph."""

    kind: str
    label: str
    body: str
    layer: str | None = None
    props: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "kind": self.kind,
            "label": self.label,
            "body": self.body,
        }
        if self.layer is not None:
            d["layer"] = self.layer
        if self.props is not None:
            d["props"] = self.props
        return d


@dataclass(slots=True)
class Edge:
    """A directed relation referencing source and target node labels."""

    src: str
    rel_label: str
    dst: str
    rel_body: str | None = None
    note: str | None = None
    valid_from: str | None = None
    valid_until: str | None = None
    layer: str | None = None
    props: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "src": self.src,
            "rel_label": self.rel_label,
            "dst": self.dst,
        }
        if self.rel_body is not None:
            d["rel_body"] = self.rel_body
        if self.note is not None:
            d["note"] = self.note
        if self.valid_from is not None:
            d["valid_from"] = self.valid_from
        if self.valid_until is not None:
            d["valid_until"] = self.valid_until
        if self.layer is not None:
            d["layer"] = self.layer
        if self.props is not None:
            d["props"] = self.props
        return d


@dataclass(slots=True)
class PropFilter:
    """Structured metadata filter condition on `node.props` or `edge.props` (0-LLM SQL evaluation).

    Supported operators (`op`): `"eq"`, `"ne"`, `"missing_or_eq"`, `"in"`, `"not_in"`,
    `"gt"`, `"gte"`, `"lt"`, `"lte"`, `"missing_or_gt"`, `"missing_or_lte"`, `"exists"`.
    """

    path: str
    op: str = "eq"
    value: Any = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"path": self.path, "op": self.op}
        if self.value is not None:
            d["value"] = self.value
        return d


@dataclass(slots=True)
class AskResult:
    """Structured result returned by `epistia_ask` and its convenience wrappers."""

    status: str
    reason: str
    namespace: str
    plan: dict[str, Any]
    data: dict[str, Any]
    counterexamples: list[dict[str, Any]] = field(default_factory=list)
    subject_checks: list[dict[str, Any]] = field(default_factory=list)
    decision_ids: list[str] = field(default_factory=list)
    source_spans: list[dict[str, Any]] = field(default_factory=list)
    telemetry: dict[str, Any] = field(default_factory=dict)
    narration: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def synthesized_answer(self) -> str | None:
        val = self.data.get("synthesized_answer")
        return val if isinstance(val, str) else None

    @property
    def synthesis_gated(self) -> bool:
        return bool(self.data.get("synthesis_gated", False))

    @property
    def seeds(self) -> list[dict[str, Any]]:
        val = self.data.get("seeds")
        return val if isinstance(val, list) else []

    @property
    def nodes(self) -> list[dict[str, Any]]:
        val = self.data.get("nodes")
        return val if isinstance(val, list) else []

    @property
    def edges(self) -> list[dict[str, Any]]:
        val = self.data.get("edges")
        return val if isinstance(val, list) else []

    @property
    def unmaterialized_candidates(self) -> list[dict[str, Any]]:
        val = self.data.get("unmaterialized_candidates")
        return val if isinstance(val, list) else []

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AskResult:
        plan_val = payload.get("plan")
        data_val = payload.get("data")
        telemetry_val = payload.get("telemetry")
        return cls(
            status=str(payload.get("status", "unknown")),
            reason=str(payload.get("reason", "")),
            namespace=str(payload.get("namespace", "")),
            plan=plan_val if isinstance(plan_val, dict) else {},
            data=data_val if isinstance(data_val, dict) else {},
            counterexamples=payload.get("counterexamples") or [],
            subject_checks=payload.get("subject_checks") or [],
            decision_ids=payload.get("decision_ids") or [],
            source_spans=payload.get("source_spans") or [],
            telemetry=telemetry_val if isinstance(telemetry_val, dict) else {},
            narration=payload.get("narration"),
            raw=payload,
        )
