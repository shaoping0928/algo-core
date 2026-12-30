"""Lifecycle trigger and step-report contracts for the self interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Mapping

from .control import ControlReport
from .graph import GraphCommitReport
from .machine import ProgramResult
from .residual import ResidualReport
from .isa import _copy_value


_ALLOWED_REF_KINDS = frozenset({"core", "self", "attr", "residual"})


@dataclass(frozen=True)
class ProgramTrigger:
    """A bounded trigger that runs one capability once per real step.

    ``inputs`` supplies constant inputs; ``input_refs`` maps program input
    names to snapshot references (for example ``"self:world.norm"`` or
    ``"core:0"``) resolved against the frozen step snapshot.
    """

    capability_id: str
    version: str | None = None
    inputs: Mapping[str, Any] = field(default_factory=dict)
    input_refs: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.capability_id, str)
            or not self.capability_id
            or any(char.isspace() for char in self.capability_id)
        ):
            raise ValueError(
                "trigger capability_id must be a nonempty string without whitespace"
            )
        if self.version is not None and (
            not isinstance(self.version, str) or not self.version
        ):
            raise ValueError("trigger version must be a nonempty string or None")
        if not isinstance(self.inputs, Mapping):
            raise TypeError("trigger inputs must be a mapping")
        if not isinstance(self.input_refs, Mapping):
            raise TypeError("trigger input_refs must be a mapping")
        inputs = dict(self.inputs)
        refs = dict(self.input_refs)
        for name in list(inputs) + list(refs):
            if not isinstance(name, str) or not name:
                raise ValueError("trigger input names must be nonempty strings")
        overlap = set(inputs) & set(refs)
        if overlap:
            raise ValueError(
                f"trigger inputs and input_refs overlap: {sorted(overlap)}"
            )
        for name, ref in refs.items():
            if not isinstance(ref, str):
                raise TypeError(
                    f"trigger input ref {name!r} must be a string"
                )
            if ":" not in ref:
                raise ValueError(
                    f"trigger input ref {name!r} must be 'kind:name'"
                )
            kind = ref.split(":", 1)[0]
            if kind not in _ALLOWED_REF_KINDS:
                raise ValueError(
                    f"trigger input ref {name!r} has unsupported kind {kind!r}"
                )
            if any(char.isspace() for char in ref):
                raise ValueError(
                    f"trigger input ref {name!r} must not contain whitespace"
                )
        object.__setattr__(
            self, "inputs",
            {name: _copy_value(value) for name, value in inputs.items()},
        )
        object.__setattr__(self, "input_refs", refs)


@dataclass(frozen=True)
class InternalOperation:
    """One proposal and its disposition on this transition, in proposal order.

    A successful call need not have changed the component. Graph changes refer
    to the overlay only, with host writeback reported separately.
    """

    action: str
    status: str
    capability_id: str | None = None
    capability_version: str | None = None
    score: float | None = None
    cost: float = 0.0
    reason: str | None = None
    host_status: str | None = None
    host_reason: str | None = None
    src: str | None = None
    dst: str | None = None
    kind: str | None = None
    weight: float | None = None

    def __post_init__(self):
        if not isinstance(self.action, str) or not self.action:
            raise ValueError("operation requires a name")
        if self.status not in ("changed", "unchanged", "unverified", "unselected",
                               "shadow", "rejected", "failed"):
            raise ValueError("invalid operation status")
        for value in (self.capability_id, self.capability_version, self.reason,
                      self.host_status, self.host_reason, self.src, self.dst, self.kind):
            if value is not None and not isinstance(value, str):
                raise ValueError("operation metadata must be text")
        for value in (self.score, self.cost, self.weight):
            if value is not None and (type(value) not in (float, int) or not isfinite(value)):
                raise ValueError("invalid operation measurement")
        if self.cost is None or self.cost < 0:
            raise ValueError("operation cost must be nonnegative")

    @property
    def executed(self) -> bool:
        return self.status in ("changed", "unchanged", "unverified")


def _effect(changed):
    if type(changed) is not bool:
        return "unverified"
    return "changed" if changed else "unchanged"


def operation_records(proposals, updates, edits, control, graph):
    """Join receipts by index, never by name (duplicate actions may compete)."""
    receipts = {} if control is None else {
        r.proposal_index: r for r in control.receipts
    }
    for index, item in enumerate(proposals):
        r = receipts.get(index)
        status, cost, reason = "unselected", 0.0, None
        if r is not None:
            status, reason = r.status, r.reason or r.error
            if status in ("executed", "failed"):
                cost = r.action_cost
            if status == "executed":
                status = _effect(r.result.get("changed"))
        elif control is not None:
            reason = control.reason or "not_selected"
        yield InternalOperation(
            f"{item['component']}.{item['operation']}", status,
            item.get("capability_id"), item.get("capability_version"),
            score=item.get("score"), cost=cost, reason=reason,
        )
    for index, item in enumerate((*updates, *edits)):
        r = graph.receipts[index] if graph is not None else None
        op = r.op if r else item.get("op", "update")
        status = r.status if r else "unselected"
        if status == "applied":
            status = _effect(r.changed)
        yield InternalOperation(
            f"graph.{op}", status, item.get("capability_id"),
            item.get("capability_version"), reason=r.reason if r else None,
            host_status=r.host_status if r else None,
            host_reason=r.host_reason if r else None,
            src=item.get("src"), dst=item.get("dst"), kind=item.get("kind"),
            weight=r.weight if r else item.get("weight", item.get("candidate_weight")),
        )


@dataclass(frozen=True)
class StepReport:
    """Result of one ``SelfInterface.begin_step`` lifecycle phase."""

    clock: int
    state_version: int
    results: tuple[ProgramResult, ...] = ()
    failures: tuple[tuple[str, str], ...] = ()
    residuals: tuple[ResidualReport, ...] = ()
    issued_predictions: int = 0
    committed_attributes: int = 0
    staged_proposals: tuple[dict, ...] = ()
    staged_edge_updates: tuple[dict, ...] = ()
    staged_graph_edits: tuple[dict, ...] = ()
    settled_attributes: int = 0
    control_report: ControlReport | None = None
    graph_report: GraphCommitReport | None = None
    operations: tuple[InternalOperation, ...] = ()


__all__ = [
    "InternalOperation",
    "ProgramTrigger",
    "StepReport",
]
