"""Explicit shared scalar workspace slots for V4.

Slots are readable by rules as ordinary named variables and are written only
after settlement by active rules carrying explicit update bindings. Every write
has a source operation reference and step; no hidden mutable state is allowed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Dict, Mapping, Optional

from core.arch.provenance import OperationRef


@dataclass
class WorkspaceSlot:
    name: str
    value: float = 0.0
    version: int = 0
    updated_step: int = -1
    origin_ref: Optional[OperationRef] = None


@dataclass
class Workspace:
    max_slots: int = 32
    slots: Dict[str, WorkspaceSlot] = field(default_factory=dict)

    def declare(self, name: str, initial: float = 0.0) -> WorkspaceSlot:
        name = str(name)
        if not name or not isfinite(float(initial)):
            raise ValueError("workspace declarations require a name and finite initial value")
        if name in self.slots:
            return self.slots[name]
        if len(self.slots) >= self.max_slots:
            raise ValueError("workspace capacity exceeded")
        slot = WorkspaceSlot(name=name, value=float(initial))
        self.slots[name] = slot
        return slot

    def names(self):
        return tuple(self.slots.keys())

    def snapshot(self) -> Dict[str, float]:
        return {name: float(slot.value) for name, slot in self.slots.items()}

    def write(
        self,
        name: str,
        value: float,
        *,
        origin_ref: Optional[OperationRef],
        step: int,
    ) -> None:
        slot = self.slots.get(str(name))
        if slot is None:
            raise KeyError(f"undeclared workspace slot: {name}")
        value = float(value)
        if not isfinite(value):
            raise ValueError("workspace writes must be finite")
        slot.value = value
        slot.version += 1
        slot.updated_step = int(step)
        slot.origin_ref = origin_ref

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_slots": self.max_slots,
            "slots": [
                {
                    "name": slot.name,
                    "value": float(slot.value),
                    "version": int(slot.version),
                    "updated_step": int(slot.updated_step),
                    "origin_ref": slot.origin_ref,
                }
                for slot in self.slots.values()
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Workspace":
        ws = cls(max_slots=int(data.get("max_slots", 32)))
        for row in data.get("slots", ()):
            ws.slots[str(row["name"])] = WorkspaceSlot(
                name=str(row["name"]),
                value=float(row.get("value", 0.0)),
                version=int(row.get("version", 0)),
                updated_step=int(row.get("updated_step", -1)),
                origin_ref=row.get("origin_ref"),
            )
        return ws
