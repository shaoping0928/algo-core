"""Lifecycle trigger and step-report contracts for the self interface."""
from __future__ import annotations

from dataclasses import dataclass, field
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


__all__ = [
    "ProgramTrigger",
    "StepReport",
]
