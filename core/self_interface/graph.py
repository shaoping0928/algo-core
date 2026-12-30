"""Bounded committed graph overlay for ISA edge updates and edge bindings.

Programs never mutate ``EdgeBank`` directly.  ``edge_update`` and
``bind_edge / unbind_edge`` produce staged edits; ``ProgramGraphStore.commit``
applies them only in explicit ``live`` control mode, keeps deterministic
bounded receipts, and exposes committed edges to snapshot construction.
"""
from __future__ import annotations

import operator
from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Iterable, Mapping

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


def _integer_node(value: str) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if str(parsed) == value else None


def _graph_key(src: str, dst: str, kind: str) -> tuple[str, str, str]:
    """Use the host's numeric association order, or lexical order for names."""
    if kind == "association":
        left, right = _integer_node(src), _integer_node(dst)
        reverse = src > dst if left is None or right is None else left > right
        if reverse:
            src, dst = dst, src
    return src, dst, kind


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
    """Decision on an overlay edit and, separately, its host writeback.

    ``changed`` describes the overlay weight or tombstone, excluding access
    timestamps. Host fields are unset when no writeback was attempted.
    """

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
    changed: bool | None = None
    host_status: str | None = None
    host_reason: str | None = None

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
        if self.changed is not None and type(self.changed) is not bool:
            raise TypeError("changed must be bool or None")
        if self.status != "applied" and (
            self.changed is not None or self.host_status is not None
        ):
            raise ValueError("only applied edits can report an effect")
        if self.host_status not in (None, "applied", "skipped"):
            raise ValueError("unsupported host writeback status")
        if self.host_status == "skipped":
            if not isinstance(self.host_reason, str) or not self.host_reason:
                raise ValueError("skipped host writebacks require a reason")
        elif self.host_reason is not None:
            raise ValueError("only skipped host writebacks can carry a reason")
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


@dataclass(frozen=True)
class GraphWritebackReceipt:
    """Result of mirroring one overlay key to the host EdgeBank."""

    op: str
    src: str
    dst: str
    kind: str
    status: str
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.op not in ("weight", "block"):
            raise ValueError("writeback op must be weight or block")
        for name in ("src", "dst", "kind"):
            _edge_part(getattr(self, name), name)
        if self.status not in ("applied", "skipped"):
            raise ValueError("writeback status must be applied or skipped")
        if self.status == "skipped":
            if not isinstance(self.reason, str) or not self.reason:
                raise ValueError("skipped writeback receipts require a reason")
        elif self.reason is not None:
            raise ValueError("applied writeback receipts cannot carry a reason")


@dataclass(frozen=True)
class GraphWritebackReport:
    """Summary of a ProgramGraphStore -> EdgeBank writeback pass."""

    applied: int = 0
    skipped: int = 0
    receipts: tuple[GraphWritebackReceipt, ...] = ()

    def __post_init__(self) -> None:
        if type(self.applied) is not int or self.applied < 0:
            raise ValueError("applied must be a nonnegative integer")
        if type(self.skipped) is not int or self.skipped < 0:
            raise ValueError("skipped must be a nonnegative integer")
        if any(
            not isinstance(item, GraphWritebackReceipt)
            for item in self.receipts
        ):
            raise TypeError(
                "receipts must contain GraphWritebackReceipt entries"
            )


class ProgramGraphStore:
    """Bounded graph overlay merged over base EdgeView snapshots.

    A store may be bound to a host ``EdgeBank``.  In that mode live commits
    are mirrored through EdgeBank's controlled explicit-edge API when keys are
    representable (integer node ids + known EdgeBank edge kinds); other keys
    remain overlay-only and are reported as skipped by ``writeback_to_edge_bank``.
    Clearing/resetting the store removes the overrides it applied to the host.
    """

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
        self._host_edge_bank = None
        self._node_resolver: Callable[[str], Any] | None = None
        self._host_applied: set[tuple[str, str, str]] = set()

    @property
    def host_bound(self) -> bool:
        return self._host_edge_bank is not None

    def _resolve_host_node(self, value: str):
        if self._node_resolver is not None:
            try:
                resolved = self._node_resolver(value)
            except Exception:
                return None
            if resolved is None or isinstance(resolved, (bool,)):
                return None
            try:
                return int(operator.index(resolved))
            except (TypeError, ValueError):
                return None
        return _integer_node(value)

    def _resolve_host_key(self, key):
        src, dst, kind = key
        from ..arch.edges import EDGE_KINDS
        if kind not in EDGE_KINDS:
            return None
        src_id = self._resolve_host_node(src)
        dst_id = self._resolve_host_node(dst)
        if src_id is None or dst_id is None:
            return None
        return src_id, dst_id, kind

    def _cleanup_host_key(self, key: tuple[str, str, str]) -> None:
        if self._host_edge_bank is None or key not in self._host_applied:
            return
        self._host_applied.discard(key)
        resolved = self._resolve_host_key(key)
        if resolved is None:
            return
        src_id, dst_id, kind = resolved
        host = self._host_edge_bank
        try:
            unblock = getattr(host, "unblock_edge", None)
            clear = getattr(host, "clear_explicit_edge", None)
            # Discard a hidden program-only edge before restoring observations.
            # Restoring it first could evict real evidence from a full bank.
            if callable(clear):
                clear(src_id, dst_id, kind)
            if callable(unblock):
                unblock(src_id, dst_id, kind)
        except Exception:
            pass

    def bind_edge_bank(
        self,
        edge_bank,
        *,
        node_resolver: Callable[[str], Any] | None = None,
        sync: bool = True,
    ) -> "GraphWritebackReport":
        if (
            not callable(getattr(edge_bank, "set_explicit_edge", None))
            or not callable(getattr(edge_bank, "block_explicit_edge", None))
        ):
            raise TypeError(
                "edge_bank must expose set_explicit_edge and block_explicit_edge"
            )
        if node_resolver is not None and not callable(node_resolver):
            raise TypeError("node_resolver must be callable or None")
        if (
            self._host_edge_bank is not None
            and self._host_edge_bank is not edge_bank
        ):
            raise RuntimeError("graph store is already bound to another edge bank")
        self._host_edge_bank = edge_bank
        self._node_resolver = node_resolver
        if sync:
            return self.writeback_to_edge_bank()
        return GraphWritebackReport()

    def unbind_edge_bank(self, *, cleanup: bool = False) -> None:
        if cleanup:
            for key in sorted(self._host_applied):
                self._cleanup_host_key(key)
        self._host_edge_bank = None
        self._node_resolver = None
        self._host_applied.clear()

    def _writeback_one(
        self,
        host,
        key: tuple[str, str, str],
        *,
        blocked: bool,
        track: bool,
    ) -> GraphWritebackReceipt:
        src, dst, kind = key
        op = "block" if blocked else "weight"
        from ..arch.edges import EDGE_KINDS
        if kind not in EDGE_KINDS:
            return GraphWritebackReceipt(
                op, src, dst, kind, "skipped", "unsupported_kind",
            )
        src_id = self._resolve_host_node(src)
        dst_id = self._resolve_host_node(dst)
        if src_id is None or dst_id is None:
            return GraphWritebackReceipt(
                op, src, dst, kind, "skipped", "unsupported_node",
            )
        try:
            if blocked:
                host.block_explicit_edge(src_id, dst_id, kind)
            else:
                host.set_explicit_edge(
                    src_id, dst_id, kind, float(self._weights[key]),
                )
        except Exception as exc:
            return GraphWritebackReceipt(
                op, src, dst, kind, "skipped",
                f"host_error:{type(exc).__name__}",
            )
        if track:
            self._host_applied.add(key)
        return GraphWritebackReceipt(op, src, dst, kind, "applied")

    def writeback_to_edge_bank(self, edge_bank=None) -> GraphWritebackReport:
        host = self._host_edge_bank if edge_bank is None else edge_bank
        if host is None:
            raise RuntimeError("no host edge bank is bound")
        if (
            not callable(getattr(host, "set_explicit_edge", None))
            or not callable(getattr(host, "block_explicit_edge", None))
        ):
            raise TypeError(
                "edge_bank must expose set_explicit_edge and block_explicit_edge"
            )
        track = host is self._host_edge_bank
        keys = sorted(set(self._weights) | set(self._blocked))
        receipts = []
        for key in keys:
            receipts.append(self._writeback_one(
                host, key,
                blocked=key in self._blocked,
                track=track,
            ))
        applied = sum(1 for item in receipts if item.status == "applied")
        skipped = len(receipts) - applied
        return GraphWritebackReport(
            applied=applied, skipped=skipped, receipts=tuple(receipts),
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
            self._cleanup_host_key(key)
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
        validate_only: bool = False,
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
            # Receipts keep the submitted endpoints for attribution.
            key = _graph_key(src, dst, kind)
            if op == "unbind":
                changed = key not in self._blocked
                self._store_block(key)
            else:
                assert weight is not None
                changed = self._weights.get(key) != weight
                self._store_weight(key, weight)
            host = None
            if self._host_edge_bank is not None:
                host = self._writeback_one(
                    self._host_edge_bank, key,
                    blocked=(op == "unbind"),
                    track=True,
                )
            receipts.append(GraphEditReceipt(
                clock=snapshot.clock,
                state_version=snapshot.version,
                op=op,
                src=src, dst=dst, kind=kind,
                mode=mode,
                status="applied",
                weight=weight,
                changed=changed,
                host_status=host.status if host is not None else None,
                host_reason=host.reason if host is not None else None,
            ))

        limit = max_edits
        processed = 0
        prepared = []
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
            prepared.append(dict(
                op=op, src=src, dst=dst, kind=kind,
                weight=weight, stale=stale, valid_key=valid_key,
                limit_reached=limit_reached,
            ))

        # Reject malformed batches before the first overlay or host mutation.
        if validate_only:
            return GraphCommitReport(mode=mode, considered=len(records))
        for record in prepared:
            process(**record)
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
            key = _graph_key(edge.src, edge.dst, edge.kind)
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
        for key in sorted(self._host_applied):
            self._cleanup_host_key(key)
        self._host_applied.clear()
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
    "GraphWritebackReceipt",
    "GraphWritebackReport",
    "ProgramGraphStore",
]
