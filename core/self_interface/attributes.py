"""Bounded layered attribute store for ISA staged attribute emissions."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Any, Mapping, Sequence

import numpy as np

from .intrinsics import ATTRIBUTE_LAYERS
from .isa import _copy_value


def _finite_attribute(value, name: str) -> Any:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not bool")
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        if not isfinite(number):
            raise ValueError(f"{name} must be finite")
        return number
    if isinstance(value, (np.ndarray, list, tuple)):
        try:
            array = np.asarray(value, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be numeric") from exc
        if array.ndim != 1:
            raise ValueError(f"{name} must be a scalar or 1-D vector")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must be finite")
        return array.copy()
    raise ValueError(f"{name} must be numeric")


@dataclass(frozen=True)
class AttributeEntry:
    """One layered attribute value with provenance and settlement state."""

    layer: str
    key: str
    value: Any
    clock: int
    status: str = "pending"
    confidence: float | None = None
    source: str = "program"
    count: int = 1

    def __post_init__(self) -> None:
        if self.layer not in ATTRIBUTE_LAYERS:
            raise ValueError(f"unsupported attribute layer: {self.layer!r}")
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("attribute key must be a nonempty string")
        if type(self.clock) is not int or self.clock < 0:
            raise ValueError("attribute clock must be a nonnegative integer")
        if self.status not in ("pending", "settled", "expired"):
            raise ValueError(f"unsupported attribute status: {self.status!r}")
        if self.confidence is not None:
            if isinstance(self.confidence, (bool, np.bool_)):
                raise ValueError("attribute confidence must be numeric")
            try:
                confidence = float(self.confidence)
            except (TypeError, ValueError) as exc:
                raise ValueError("attribute confidence must be numeric") from exc
            if not isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError("attribute confidence must lie in [0, 1]")
            object.__setattr__(self, "confidence", confidence)
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("attribute source must be a nonempty string")
        if type(self.count) is not int or self.count < 1:
            raise ValueError("attribute count must be a positive integer")
        object.__setattr__(
            self, "value", _finite_attribute(self.value, "attribute value"),
        )

    @property
    def qualified_key(self) -> str:
        return f"{self.layer}:{self.key}"


class ProgramAttributeStore:
    """Fixed-capacity attribute store keyed by ``(layer, key)``."""

    def __init__(self, capacity: int = 256) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("attribute capacity must be a positive integer")
        self.capacity = capacity
        self._entries: dict[tuple[str, str], AttributeEntry] = {}

    @staticmethod
    def _evict_one(entries: dict[tuple[str, str], AttributeEntry]) -> None:
        key = min(
            entries,
            key=lambda item: (
                0 if entries[item].status == "settled" else 1,
                entries[item].clock,
                item[0],
                item[1],
            ),
        )
        del entries[key]

    def _prepare_commit(
        self, staged_attributes: Sequence[Mapping[str, Any]],
    ) -> tuple[dict[tuple[str, str], AttributeEntry], tuple[AttributeEntry, ...]]:
        if isinstance(staged_attributes, (str, bytes, Mapping)):
            raise TypeError("staged attributes must be a sequence")
        # Entries are immutable here. Simulate intra-batch overwrites and
        # evictions on a private index until every value has been checked.
        entries = self._entries.copy()
        committed: list[AttributeEntry] = []
        for index, staged in enumerate(staged_attributes):
            if not isinstance(staged, Mapping):
                raise TypeError(
                    f"staged attribute {index} must be a mapping"
                )
            for name in ("layer", "key", "value", "clock"):
                if name not in staged:
                    raise ValueError(
                        f"staged attribute {index} missing {name!r}"
                    )
            clock = staged["clock"]
            if type(clock) is not int or clock < 0:
                raise ValueError("staged attribute clock must be nonnegative int")
            layer = staged["layer"]
            key = staged["key"]
            if not isinstance(layer, str) or layer not in ATTRIBUTE_LAYERS:
                raise ValueError(f"unsupported attribute layer: {layer!r}")
            if not isinstance(key, str) or not key:
                raise ValueError("attribute key must be a nonempty string")
            previous = entries.get((layer, key))
            entry = AttributeEntry(
                layer=layer,
                key=key,
                value=staged["value"],
                clock=clock,
                status="pending",
                confidence=staged.get("confidence"),
                source=str(staged.get("source", "program")),
                count=(previous.count + 1 if previous is not None else 1),
            )
            if previous is None and len(entries) >= self.capacity:
                self._evict_one(entries)
            entries[(layer, key)] = entry
            committed.append(entry)
        return entries, tuple(committed)

    def validate_commit(
        self, staged_attributes: Sequence[Mapping[str, Any]],
    ) -> None:
        """Validate a batch without publishing values or evicting old entries."""
        self._prepare_commit(staged_attributes)

    def commit(
        self, staged_attributes: Sequence[Mapping[str, Any]],
    ) -> tuple[AttributeEntry, ...]:
        entries, committed = self._prepare_commit(staged_attributes)
        self._entries = entries
        return committed

    def settle_before(self, clock: int) -> int:
        if type(clock) is not int or clock < 0:
            raise ValueError("clock must be a nonnegative integer")
        changed = 0
        for key, entry in tuple(self._entries.items()):
            if entry.status == "pending" and entry.clock < clock:
                self._entries[key] = replace(entry, status="settled")
                changed += 1
        return changed

    def get(self, layer: str, key: str) -> AttributeEntry | None:
        return self._entries.get((layer, key))

    def value(self, layer: str, key: str, default=None):
        entry = self.get(layer, key)
        if entry is None:
            return default
        return _copy_value(entry.value)

    @property
    def entries(self) -> tuple[AttributeEntry, ...]:
        return tuple(
            self._entries[key] for key in sorted(self._entries)
        )

    def as_mapping(self) -> dict[str, Any]:
        return {
            entry.qualified_key: _copy_value(entry.value)
            for entry in self.entries
        }

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


__all__ = [
    "AttributeEntry",
    "ProgramAttributeStore",
]
