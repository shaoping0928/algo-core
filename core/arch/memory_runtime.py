"""Unified internal-operation descriptors and bounded working-memory runtime.

The runtime owns one :class:`MemoryRegisterBank` and exposes every internal
read/write/synchronisation through a single execution path.  Both the fitted-Q
register path and the symbol-stream recall path use the same operation
representation and pre-decision :class:`RegisterObservation` snapshots.

Operations are structural (kind, target slots, cost) and carry no task value.
Policy targets are supplied by each host's self-supervised objective.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

import numpy as np

from .memory_nodes import MemoryGraph, MemoryNode
from .memory_registers import MemoryRegisterBank

if TYPE_CHECKING:
    from .self_observation import RegisterObservation

Components = tuple[tuple[int, int, float], ...]

OPERATION_KINDS = (
    "bypass", "read", "write", "merge", "load", "keep", "advance",
)
OPERATION_SCOPES = ("working", "store")


@dataclass(frozen=True)
class OperationCandidate:
    """One structural internal operation, independent of the backing path."""

    kind: str
    slots: tuple[int, ...] = ()
    cost: int = 1
    scope: str = "working"

    def __post_init__(self):
        if self.kind not in OPERATION_KINDS:
            raise ValueError(f"unknown internal operation: {self.kind!r}")
        if self.scope not in OPERATION_SCOPES:
            raise ValueError(f"unknown operation scope: {self.scope!r}")
        if isinstance(self.cost, bool) or not isinstance(self.cost, (int, np.integer)):
            raise ValueError("operation cost must be an integer")
        if int(self.cost) < 0:
            raise ValueError("operation cost must be nonnegative")
        if any(
            isinstance(slot, bool) or not isinstance(slot, (int, np.integer))
            or int(slot) < 0 for slot in self.slots
        ):
            raise ValueError("operation slots must be non-negative integers")
        slots = tuple(int(slot) for slot in self.slots)
        if len(set(slots)) != len(slots):
            raise ValueError("operation slots must be distinct")
        object.__setattr__(self, "cost", int(self.cost))
        object.__setattr__(self, "slots", slots)

    @classmethod
    def bypass(cls) -> "OperationCandidate":
        return cls("bypass", (), 0)

    @classmethod
    def read(cls, slot: int) -> "OperationCandidate":
        return cls("read", (int(slot),), 1)

    @classmethod
    def write(cls, slot: int | None = None) -> "OperationCandidate":
        return cls("write", () if slot is None else (int(slot),), 1)

    @classmethod
    def merge(cls, slot: int) -> "OperationCandidate":
        return cls("merge", (int(slot),), 2)

    @classmethod
    def load(cls) -> "OperationCandidate":
        return cls("load", (), 1)

    @classmethod
    def keep(cls) -> "OperationCandidate":
        return cls("keep", (), 1)

    @classmethod
    def advance(cls) -> "OperationCandidate":
        return cls("advance", (), 1)


@dataclass(frozen=True)
class OperationOutcome:
    """Uniform result of executing an :class:`OperationCandidate`."""

    operation: OperationCandidate
    slot: int | None = None
    content: Components = ()
    origin: tuple[int | None, int | None] | None = None
    written: bool = False
    derived: Components = ()
    evicted: int | None = None
    retained: tuple[int, ...] = ()
    loaded_slots: tuple[int, ...] = ()
    record: int | None = None
    records: tuple[int, ...] = ()


class MemoryRuntime:
    """One bounded register bank plus unified observation and execution.

    An optional :class:`MemoryGraph` persistent store can be attached to the
    same runtime. Store retrieval and persistent writes return the same
    ``OperationOutcome`` / ``OperationCandidate`` representation as working-set
    operations, using ``scope="store"``.
    """

    def __init__(
        self,
        capacity: int,
        *,
        policy: str = "lru",
        schema: str | None = None,
        bank: MemoryRegisterBank | None = None,
        store: MemoryGraph | None = None,
    ):
        if bank is None:
            self.bank = MemoryRegisterBank(slots=capacity, policy=policy)
        else:
            if len(bank.slots) != int(capacity):
                raise ValueError("runtime capacity does not match the bank")
            self.bank = bank
        if store is not None and not isinstance(store, MemoryGraph):
            raise TypeError("store must be a MemoryGraph")
        self.store = store
        self.schema = schema
        self.last_outcome: OperationOutcome | None = None

    @property
    def capacity(self) -> int:
        return len(self.bank.slots)

    def active_nodes(self) -> list[MemoryNode]:
        return self.bank.read()

    def retained(self) -> tuple[int, ...]:
        return tuple(int(node.id) for node in self.bank.read())

    def tick(self) -> None:
        self.bank.tick()

    def clear(self) -> None:
        self.bank.clear()

    def observe(
        self,
        query: Components = (),
        *,
        before,
        schema: str | None = None,
        hidden=None,
    ) -> RegisterObservation:
        from .self_observation import RegisterObservation

        return RegisterObservation.capture(
            self.bank,
            query,
            before=before,
            schema=self.schema if schema is None else schema,
            hidden=hidden,
        )

    def note(self, operation: OperationCandidate) -> OperationOutcome:
        outcome = OperationOutcome(operation, retained=self.retained())
        self.last_outcome = outcome
        return outcome

    def read(
        self,
        slot: int,
        *,
        operation: OperationCandidate | None = None,
    ) -> OperationOutcome:
        slot = int(slot)
        if slot < 0 or slot >= self.capacity:
            raise IndexError(slot)
        op = OperationCandidate.read(slot) if operation is None else operation
        node = self.bank.read(slot)
        if node is None:
            outcome = OperationOutcome(
                op, slot=slot, retained=self.retained(),
            )
        else:
            context = node.context
            outcome = OperationOutcome(
                op,
                slot=slot,
                content=context.nodes.observed,
                origin=(context.episode, context.step),
                retained=self.retained(),
            )
        self.last_outcome = outcome
        return outcome

    def write(
        self,
        node: MemoryNode,
        *,
        slot: int | None = None,
        operation: OperationCandidate | None = None,
    ) -> OperationOutcome:
        if not isinstance(node, MemoryNode):
            raise TypeError("runtime write expects a MemoryNode")
        target = None if slot is None else int(slot)
        if target is not None and (target < 0 or target >= self.capacity):
            raise IndexError(target)
        if operation is None:
            operation = OperationCandidate.write(target)
        if not node.active:
            outcome = OperationOutcome(
                operation, slot=target, written=False, retained=self.retained(),
            )
            self.last_outcome = outcome
            return outcome
        before = self.retained() if target is None else ()
        evicted = None
        if target is not None:
            existing = self.bank.slots[target]
            if existing.live() and existing.node is not None:
                evicted = int(existing.node.id)
            self.bank.invalidate(target)
        written_slot = self.bank.write(node)
        if written_slot is None:
            outcome = OperationOutcome(
                operation,
                slot=target,
                written=False,
                retained=self.retained(),
            )
        else:
            retained = self.retained()
            if evicted is None and target is None:
                missing = set(before) - set(retained)
                if len(missing) == 1:
                    evicted = int(next(iter(missing)))
            outcome = OperationOutcome(
                operation,
                slot=int(written_slot.id),
                written=True,
                derived=(node.context.nodes.observed
                         if operation.kind == "merge" else ()),
                evicted=evicted,
                retained=retained,
            )
        self.last_outcome = outcome
        return outcome

    def sync(
        self,
        nodes: Iterable[MemoryNode],
        *,
        operation: OperationCandidate | None = None,
        clear: bool = False,
    ) -> OperationOutcome:
        items = list(nodes)
        op = OperationCandidate.load() if operation is None else operation
        if clear:
            self.bank.clear()
            loaded = []
            for node in items:
                slot = self.bank.write(node)
                if slot is not None:
                    loaded.append(int(slot.id))
            loaded_slots = tuple(loaded)
        else:
            self.bank.sync(items)
            wanted = {int(node.id) for node in items}
            loaded_slots = tuple(
                int(slot.id) for slot in self.bank.active_slots
                if slot.node is not None and int(slot.node.id) in wanted
            )
        outcome = OperationOutcome(
            op, retained=self.retained(), loaded_slots=loaded_slots,
        )
        self.last_outcome = outcome
        return outcome

    def retrieve(
        self,
        key,
        *,
        space: str = "hidden",
        k: int = 4,
        context=None,
        before=None,
        min_support: float = 0.0,
        exclude: Iterable[int] = (),
        pinned: bool = False,
    ) -> OperationOutcome:
        """Load matching persistent-store records into the working set."""
        if self.store is None:
            raise ValueError("no persistent memory store is attached")
        loaded = self.bank.load(
            self.store, key, space=space, k=k, context=context,
            before=before, min_support=min_support, exclude=exclude,
            pinned=pinned,
        )
        slots = tuple(
            int(slot.id) for slot in loaded if slot.node is not None
        )
        records = tuple(
            int(slot.node.id) for slot in loaded if slot.node is not None
        )
        operation = OperationCandidate(
            "load", slots, 1, scope="store",
        )
        outcome = OperationOutcome(
            operation,
            retained=self.retained(),
            loaded_slots=slots,
            records=records,
        )
        self.last_outcome = outcome
        return outcome

    def remember(
        self,
        kind: str,
        key=None,
        value=None,
        *,
        parent: int | None = None,
        metadata=None,
        keys=None,
        context=None,
        stats=None,
        links=None,
        cache: bool = False,
    ) -> OperationOutcome:
        """Write one record to the persistent store, optionally caching it."""
        if self.store is None:
            raise ValueError("no persistent memory store is attached")
        node = self.store.add(
            kind, key, value, parent=parent, metadata=metadata,
            keys=keys, context=context, stats=stats, links=links,
        )
        slot = self.bank.write(node) if cache else None
        slot_id = None if slot is None else int(slot.id)
        operation = OperationCandidate(
            "write", () if slot_id is None else (slot_id,), 1,
            scope="store",
        )
        outcome = OperationOutcome(
            operation,
            slot=slot_id,
            content=node.context.nodes.observed,
            origin=(node.context.episode, node.context.step),
            written=slot_id is not None,
            record=int(node.id),
            retained=self.retained(),
            loaded_slots=() if slot_id is None else (slot_id,),
            records=(int(node.id),),
        )
        self.last_outcome = outcome
        return outcome

    def execute(
        self,
        operation: OperationCandidate,
        *,
        node: MemoryNode | None = None,
        nodes: Iterable[MemoryNode] | None = None,
        clear: bool = False,
    ) -> OperationOutcome:
        if not isinstance(operation, OperationCandidate):
            raise TypeError("execute expects an OperationCandidate")
        if operation.kind in ("bypass", "keep"):
            return self.note(operation)
        if operation.kind == "read":
            if len(operation.slots) != 1:
                raise ValueError("read requires one slot")
            return self.read(operation.slots[0], operation=operation)
        if operation.kind == "write":
            if len(operation.slots) > 1 or node is None:
                raise ValueError("write requires a node and at most one slot")
            target = operation.slots[0] if operation.slots else None
            return self.write(node, slot=target, operation=operation)
        if operation.kind == "merge":
            if len(operation.slots) != 1 or node is None:
                raise ValueError("merge requires a node and one slot")
            slot = operation.slots[0]
            existing = self.bank.slots[slot]
            operand = (
                existing.node
                if existing.live() and existing.node is not None
                and existing.node.active else None
            )
            read_outcome = self.read(
                slot, operation=OperationCandidate.read(slot),
            )
            if operand is None:
                outcome = OperationOutcome(
                    operation, slot=slot, retained=self.retained(),
                )
                self.last_outcome = outcome
                return outcome
            write_outcome = self.write(
                node, slot=slot, operation=operation,
            )
            outcome = OperationOutcome(
                operation,
                slot=write_outcome.slot,
                content=read_outcome.content,
                origin=read_outcome.origin,
                written=write_outcome.written,
                derived=node.context.nodes.observed,
                evicted=int(operand.id),
                retained=write_outcome.retained,
            )
            self.last_outcome = outcome
            return outcome
        if operation.kind in ("load", "advance"):
            return self.sync(
                () if nodes is None else nodes,
                operation=operation,
                clear=clear,
            )
        raise ValueError(f"unsupported internal operation: {operation.kind}")

    def available_candidates(
        self,
        view: RegisterObservation,
        *,
        budget: int | None = None,
        allow_bypass: bool = True,
        allow_write: bool = False,
        allow_merge: bool = False,
    ) -> tuple[OperationCandidate, ...]:
        """Enumerate slot-level operations visible in one observation."""
        from .self_observation import RegisterObservation

        if not isinstance(view, RegisterObservation):
            raise TypeError("candidates require a RegisterObservation")
        if budget is not None and (
            isinstance(budget, bool) or not isinstance(budget, (int, np.integer))
            or int(budget) < 0
        ):
            raise ValueError("budget must be a nonnegative integer")
        limit = None if budget is None else int(budget)
        result = []
        if allow_bypass:
            result.append(OperationCandidate.bypass())
        for binding in view.bindings:
            if limit is None or limit >= 1:
                result.append(OperationCandidate.read(binding.slot))
            if allow_merge and (limit is None or limit >= 2):
                result.append(OperationCandidate.merge(binding.slot))
        if allow_write and (limit is None or limit >= 1):
            if len(view.bindings) < self.capacity:
                result.append(OperationCandidate.write())
            else:
                for binding in view.bindings:
                    result.append(OperationCandidate.write(binding.slot))
        return tuple(result)
