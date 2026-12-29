"""Bounded committed graph overlay for ISA edge updates and edge bindings.

Programs never mutate ``EdgeBank`` directly.  ``edge_update`` and
``bind_edge / unbind_edge`` produce staged edits; ``ProgramGraphStore.commit``
applies them only in explicit ``live`` control mode, keeps deterministic
bounded receipts, and exposes committed edges to snapshot construction.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable, Mapping

from .intrinsics import EdgeView, SnapshotView
from .isa import _copy_value


def _edge_part(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"edge {name} must be a nonempty string")
    return value


def _edge_part_valid(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and not any(char.isspace() for char in value)
    )


def _finite_weight(value: Any, name: str = "weight") -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be numeric")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


@dataclass(frozen=True)
class GraphEditReceipt:
    """One staged graph edit decision or application."""

    clock: int
    state_version: int
    op: str
    src: str
    dst: str
    kind: str
    mode: str
    status: str
    weight: float | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        for name in ("clock", "state_version"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.op not in ("update", "bind", "unbind"):
            raise ValueError(f"unsupported graph edit op: {self.op!r}")
        for name in ("src", "dst", "kind"):
            _edge_part(getattr(self, name), name)
        if self.mode not in ("shadow", "live"):
            raise ValueError("graph receipt mode must be shadow or live")
        if self.status not in ("applied", "shadow", "rejected"):
            raise ValueError(f"unsupported graph receipt status: {self.status!r}")
        if self.weight is not None:
            object.__setattr__(
                self, "weight", _finite_weight(self.weight, "weight"),
            )
        if self.status == "rejected":
            if not isinstance(self.reason, str) or not self.reason:
                raise ValueError("rejected graph receipts require a reason")
            if self.op in ("update", "bind") and self.weight is not None:
                pass
        elif self.reason is not None:
            raise ValueError("applied/shadow graph receipts cannot carry a reason")
        if self.op in ("update", "bind") and self.status != "rejected":
            if self.weight is None:
                raise ValueError("update/bind receipts require a weight")
        if self.op == "unbind" and self.weight is not None:
            raise ValueError("unbind receipts must not carry a weight")


@dataclass(frozen=True)
class GraphCommitReport:
    """Per-step graph commit summary."""

    mode: str
    considered: int = 0
    receipts: tuple[GraphEditReceipt, ...] = ()
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("off", "shadow", "live"):
            raise ValueError("graph report mode must be off, shadow or live")
        if type(self.considered) is not int or self.considered < 0:
            raise ValueError("considered must be a nonnegative integer")
        if any(not isinstance(item, GraphEditReceipt) for item in self.receipts):
            raise TypeError("receipts must contain GraphEditReceipt entries")
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("reason must be a string or None")


class ProgramGraphStore:
    """Bounded graph overlay merged over base EdgeView snapshots."""

    def __init__(
        self,
        capacity: int = 512,
        history_capacity: int = 256,
    ) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("graph capacity must be a positive integer")
        if type(history_capacity) is not int or history_capacity < 1:
            raise ValueError("graph history_capacity must be a positive integer")
        self.capacity = capacity
        self.history_capacity = history_capacity
        self._weights: dict[tuple[str, str, str], float] = {}
        self._blocked: set[tuple[str, str, str]] = set()
        self._touched: dict[tuple[str, str, str], int] = {}
        self._sequence = 0
        self._receipts: deque[GraphEditReceipt] = deque(
            maxlen=history_capacity,
        )

    @property
    def receipts(self) -> tuple[GraphEditReceipt, ...]:
        return tuple(self._receipts)

    @property
    def latest(self) -> GraphEditReceipt | None:
        return self._receipts[-1] if self._receipts else None

    def __len__(self) -> int:
        return len(self._weights) + len(self._blocked)

    def _evict_if_needed(self, incoming: set[tuple[str, str, str]]) -> None:
        needed = len(self) + len(incoming) - self.capacity
        if needed <= 0:
            return
        candidates = [
            key for key in set(self._weights) | set(self._blocked)
            if key not in incoming
        ]
        candidates.sort(
            key=lambda item: (
                self._touched.get(item, -1), item[0], item[1], item[2],
            ),
        )
        for key in candidates[:needed]:
            self._weights.pop(key, None)
            self._blocked.discard(key)
            self._touched.pop(key, None)

    def _store_weight(self, key: tuple[str, str, str], weight: float) -> None:
        if key not in self._weights and key not in self._blocked:
            self._evict_if_needed({key})
        self._blocked.discard(key)
        self._weights[key] = float(weight)
        self._touched[key] = self._sequence
        self._sequence += 1

    def _store_block(self, key: tuple[str, str, str]) -> None:
        if key not in self._weights and key not in self._blocked:
            self._evict_if_needed({key})
        self._weights.pop(key, None)
        self._blocked.add(key)
        self._touched[key] = self._sequence
        self._sequence += 1

    @staticmethod
    def _rejected(
        snapshot: SnapshotView,
        mode: str,
        op: str,
        src: str,
        dst: str,
        kind: str,
        *,
        weight: float | None,
        reason: str,
    ) -> GraphEditReceipt:
        return GraphEditReceipt(
            clock=snapshot.clock,
            state_version=snapshot.version,
            op=op,
            src=src,
            dst=dst,
            kind=kind,
            mode=mode,
            status="rejected",
            weight=weight,
            reason=reason,
        )

    def commit(
        self,
        edge_updates: Iterable[Mapping[str, Any]] = (),
        graph_edits: Iterable[Mapping[str, Any]] = (),
        *,
        snapshot: SnapshotView,
        mode: str = "off",
        max_edits: int | None = None,
    ) -> GraphCommitReport:
        if not isinstance(snapshot, SnapshotView):
            raise TypeError("snapshot must be a SnapshotView")
        if mode not in ("off", "shadow", "live"):
            raise ValueError("graph commit mode must be off, shadow or live")
        if max_edits is not None and (
            type(max_edits) is not int or max_edits < 1
        ):
            raise ValueError("max_edits must be a positive integer or None")
        for name, items in (
            ("edge_updates", edge_updates),
            ("graph_edits", graph_edits),
        ):
            if isinstance(items, (str, bytes, Mapping)):
                raise TypeError(f"{name} must be a sequence of mappings")
        try:
            updates = tuple(edge_updates)
            edits = tuple(graph_edits)
        except TypeError as exc:
            raise TypeError("edge updates/edits must be sequences") from exc
        records = tuple(("update", item) for item in updates) + tuple(
            ("edit", item) for item in edits
        )
        if mode == "off":
            return GraphCommitReport(
                mode="off", considered=len(records), reason="disabled",
            )

        receipts: list[GraphEditReceipt] = []

        def process(*, op: str, src: str, dst: str, kind: str,
                    weight: float | None, stale: bool,
                    valid_key: bool, limit_reached: bool) -> None:
            if stale:
                receipts.append(self._rejected(
                    snapshot, mode, op, src, dst, kind,
                    weight=weight, reason="stale_snapshot",
                ))
                return
            if not valid_key:
                receipts.append(self._rejected(
                    snapshot, mode, op, src, dst, kind,
                    weight=weight, reason="invalid_key",
                ))
                return
            if limit_reached:
                receipts.append(self._rejected(
                    snapshot, mode, op, src, dst, kind,
                    weight=weight, reason="step_capacity",
                ))
                return
            if mode == "shadow":
                receipts.append(GraphEditReceipt(
                    clock=snapshot.clock,
                    state_version=snapshot.version,
                    op=op,
                    src=src, dst=dst, kind=kind,
                    mode=mode,
                    status="shadow",
                    weight=weight,
                ))
                return
            key = (src, dst, kind)
            if op == "unbind":
                self._store_block(key)
            else:
                assert weight is not None
                self._store_weight(key, weight)
            receipts.append(GraphEditReceipt(
                clock=snapshot.clock,
                state_version=snapshot.version,
                op=op,
                src=src, dst=dst, kind=kind,
                mode=mode,
                status="applied",
                weight=weight,
            ))

        limit = max_edits
        processed = 0
        for record_kind, item in records:
            if not isinstance(item, Mapping):
                raise TypeError("staged graph edits must be mappings")
            if record_kind == "update":
                op = "update"
                src = item.get("src")
                dst = item.get("dst")
                kind = item.get("kind")
                weight = item.get("candidate_weight")
                if weight is None:
                    raise ValueError(
                        "edge update requires candidate_weight"
                    )
                weight = _finite_weight(weight, "candidate_weight")
            else:
                op = item.get("op")
                if op not in ("bind", "unbind"):
                    raise ValueError(f"unsupported staged graph edit op: {op!r}")
                src = item.get("src")
                dst = item.get("dst")
                kind = item.get("kind")
                weight = item.get("weight") if op == "bind" else None
                if weight is not None:
                    weight = _finite_weight(weight, "edge weight")
                elif op == "bind":
                    raise ValueError("bind edge edit requires a finite weight")
            if not isinstance(src, str) or not src:
                raise ValueError("edge src must be a nonempty string")
            if not isinstance(dst, str) or not dst:
                raise ValueError("edge dst must be a nonempty string")
            if not isinstance(kind, str) or not kind:
                raise ValueError("edge kind must be a nonempty string")
            valid_key = all(_edge_part_valid(part) for part in (src, dst, kind))
            stale = (
                item.get("clock") != snapshot.clock
                or item.get("state_version") != snapshot.version
            )
            limit_reached = limit is not None and processed >= limit
            if not stale and valid_key and not limit_reached:
                processed += 1
            process(
                op=op, src=src, dst=dst, kind=kind,
                weight=weight, stale=stale, valid_key=valid_key,
                limit_reached=limit_reached,
            )

        for receipt in receipts:
            self._receipts.append(receipt)
        return GraphCommitReport(
            mode=mode,
            considered=len(records),
            receipts=tuple(receipts),
        )

    def snapshot_edges(
        self, base_edges: Iterable[EdgeView] = (),
    ) -> tuple[EdgeView, ...]:
        """Merge committed overlay over base edges deterministically."""
        combined: dict[tuple[str, str, str], float] = {}
        for edge in base_edges:
            if not isinstance(edge, EdgeView):
                raise TypeError("base_edges must contain EdgeView entries")
            key = (edge.src, edge.dst, edge.kind)
            combined[key] = combined.get(key, 0.0) + float(edge.weight)
        for key in self._blocked:
            combined.pop(key, None)
        for key, weight in self._weights.items():
            combined[key] = float(weight)
        edges = [
            EdgeView(src, dst, kind, weight)
            for (src, dst, kind), weight in combined.items()
        ]
        edges.sort(
            key=lambda edge: (
                -abs(edge.weight), edge.src, edge.dst, edge.kind,
                edge.weight,
            )
        )
        return tuple(edges)

    def clear_edges(self) -> None:
        self._weights.clear()
        self._blocked.clear()
        self._touched.clear()
        self._sequence = 0

    def clear_receipts(self) -> None:
        self._receipts.clear()

    def reset(self) -> None:
        self.clear_edges()
        self.clear_receipts()


__all__ = [
    "GraphCommitReport",
    "GraphEditReceipt",
    "ProgramGraphStore",
]
