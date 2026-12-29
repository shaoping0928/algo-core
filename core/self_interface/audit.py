"""Bounded execution audit for ISA capability runs."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Mapping

from .isa import _copy_value
from .machine import ProgramResult


@dataclass(frozen=True)
class ProgramAuditEntry:
    """One observed capability execution attempt."""

    clock: int
    state_version: int
    capability_id: str
    capability_version: str
    authority: str
    status: str
    cost: float = 0.0
    fuel_used: int = 0
    outputs: Mapping[str, Any] = field(default_factory=dict)
    staged_predictions: int = 0
    staged_attributes: int = 0
    staged_proposals: int = 0
    staged_edge_updates: int = 0
    staged_graph_edits: int = 0
    error: str | None = None

    def __post_init__(self) -> None:
        for name in ("clock", "state_version"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not isinstance(self.capability_id, str) or not self.capability_id:
            raise ValueError("capability_id must be a nonempty string")
        if not isinstance(self.capability_version, str) or not self.capability_version:
            raise ValueError("capability_version must be a nonempty string")
        if not isinstance(self.authority, str) or not self.authority:
            raise ValueError("authority must be a nonempty string")
        if self.status not in ("ok", "error"):
            raise ValueError("status must be 'ok' or 'error'")
        if type(self.cost) not in (int, float) or not isfinite(float(self.cost)) or self.cost < 0:
            raise ValueError("cost must be finite and nonnegative")
        object.__setattr__(self, "cost", float(self.cost))
        if type(self.fuel_used) is not int or self.fuel_used < 0:
            raise ValueError("fuel_used must be a nonnegative integer")
        for name in (
            "staged_predictions", "staged_attributes", "staged_proposals",
            "staged_edge_updates", "staged_graph_edits",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not isinstance(self.outputs, Mapping):
            raise TypeError("outputs must be a mapping")
        object.__setattr__(
            self, "outputs",
            {key: _copy_value(value) for key, value in dict(self.outputs).items()},
        )
        if self.status == "error":
            if not isinstance(self.error, str) or not self.error:
                raise ValueError("error entries require a nonempty error message")
        elif self.error is not None:
            raise ValueError("successful entries must not carry an error")
        if not isinstance(self.error, (type(None), str)):
            raise TypeError("error must be a string or None")

    @classmethod
    def from_result(
        cls,
        snapshot_clock: int,
        snapshot_version: int,
        capability,
        result: ProgramResult,
    ) -> "ProgramAuditEntry":
        return cls(
            clock=snapshot_clock,
            state_version=snapshot_version,
            capability_id=capability.capability_id,
            capability_version=capability.version,
            authority=capability.authority,
            status="ok",
            cost=result.cost,
            fuel_used=result.fuel_used,
            outputs=dict(result.outputs),
            staged_predictions=len(result.staged_predictions),
            staged_attributes=len(result.staged_attributes),
            staged_proposals=len(result.staged_proposals),
            staged_edge_updates=len(result.staged_edge_updates),
            staged_graph_edits=len(result.staged_graph_edits),
        )

    @classmethod
    def from_error(
        cls,
        snapshot_clock: int,
        snapshot_version: int,
        capability,
        error: BaseException,
    ) -> "ProgramAuditEntry":
        return cls(
            clock=snapshot_clock,
            state_version=snapshot_version,
            capability_id=capability.capability_id,
            capability_version=capability.version,
            authority=capability.authority,
            status="error",
            error=f"{type(error).__name__}: {error}",
        )


class ProgramAuditLog:
    """Fixed-capacity deterministic audit trail (oldest entries evicted)."""

    def __init__(self, capacity: int = 256) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("audit capacity must be a positive integer")
        self.capacity = capacity
        self._entries: deque[ProgramAuditEntry] = deque(maxlen=capacity)

    def append(self, entry: ProgramAuditEntry) -> ProgramAuditEntry:
        if not isinstance(entry, ProgramAuditEntry):
            raise TypeError("entry must be a ProgramAuditEntry")
        self._entries.append(entry)
        return entry

    @property
    def entries(self) -> tuple[ProgramAuditEntry, ...]:
        return tuple(self._entries)

    @property
    def latest(self) -> ProgramAuditEntry | None:
        return self._entries[-1] if self._entries else None

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)


__all__ = [
    "ProgramAuditEntry",
    "ProgramAuditLog",
]
