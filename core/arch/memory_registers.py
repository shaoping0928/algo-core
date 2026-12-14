"""Small fixed-capacity register bank over memory nodes.

``MemoryGraph`` is the long-term, growable store.  ``MemoryRegisterBank`` is a
working set: a fixed number of slots that hold the few memory records needed
by the current context.  It is the memory analogue of a CPU register file or a
cache:

* fixed capacity, O(1) slot access;
* load selected nodes from a graph;
* write a node directly;
* tick ages for LRU eviction;
* query only the active slots.

It deliberately stores references to ``MemoryNode`` objects.  A register bank
is a view/working set, not a second persistent memory store.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .memory_nodes import (
    MemoryGraph, MemoryNode, is_before, matches_context,
)


@dataclass
class RegisterSlot:
    """One fixed register slot."""

    id: int
    node: Optional[MemoryNode] = None
    age: int = 0
    hits: int = 0
    last_used: int = 0
    pinned: bool = False
    active: bool = False

    def __post_init__(self) -> None:
        self.id = int(self.id)
        self.age = int(self.age)
        self.hits = int(self.hits)
        self.last_used = int(self.last_used)
        self.pinned = bool(self.pinned)
        self.active = bool(self.active and self.node is not None)


class MemoryRegisterBank:
    """Fixed-capacity working set over ``MemoryNode`` records.

    ``query`` mirrors the ``MemoryGraph.query`` interface so a
    ``MemoryReadout`` can read registers directly.  ``load`` is the only path
    that touches the long-term graph.
    """

    def __init__(self, slots: int = 8, policy: str = "lru") -> None:
        if policy not in ("lru", "support", "hits"):
            raise ValueError("policy must be 'lru', 'support' or 'hits'")
        self.slots = [
            RegisterSlot(id=index)
            for index in range(max(int(slots), 1))
        ]
        self.policy = str(policy)
        self.loads = 0
        self.evictions = 0
        self.hits = 0
        self.misses = 0
        self._clock = 0

    def _touch(self, slot: RegisterSlot) -> None:
        slot.last_used = self._clock
        self._clock += 1

    def __len__(self) -> int:
        return sum(int(slot.active) for slot in self.slots)

    @property
    def active_slots(self) -> List[RegisterSlot]:
        return [slot for slot in self.slots if slot.active]

    def _find(self, node_id: int) -> Optional[RegisterSlot]:
        for slot in self.slots:
            if slot.active and slot.node is not None and slot.node.id == int(node_id):
                return slot
        return None

    def _free(self) -> Optional[RegisterSlot]:
        for slot in self.slots:
            if not slot.active:
                return slot
        return None

    def _victim(self, exclude: Optional[RegisterSlot] = None):
        candidates = [
            slot for slot in self.slots
            if slot.active and not slot.pinned and slot is not exclude
        ]
        if not candidates:
            return None
        if self.policy == "lru":
            return min(candidates, key=lambda slot: slot.last_used)
        if self.policy == "hits":
            return min(candidates, key=lambda slot: slot.hits)
        return min(
            candidates,
            key=lambda slot: float(
                0.0 if slot.node is None else slot.node.stats.support
            ),
        )

    def _place(
        self, node: MemoryNode, *, pinned: bool = False,
    ) -> Optional[RegisterSlot]:
        existing = self._find(node.id)
        if existing is not None:
            existing.age = 0
            existing.hits += 1
            existing.pinned = bool(existing.pinned or pinned)
            self._touch(existing)
            return existing
        slot = self._free()
        if slot is None:
            slot = self._victim()
        if slot is None:
            return None
        if slot.active:
            self.evictions += 1
        slot.node = node
        slot.age = 0
        slot.hits = 0
        slot.pinned = bool(pinned)
        slot.active = True
        self._touch(slot)
        return slot

    def write(
        self, node: MemoryNode, *, pinned: bool = False,
    ) -> Optional[RegisterSlot]:
        """Write one node into a free or evicted slot."""
        return self._place(node, pinned=pinned)

    def load(
        self,
        graph: MemoryGraph,
        key,
        *,
        space: str = "hidden",
        k: int = 4,
        context=None,
        before=None,
        min_support: float = 0.0,
        pinned: bool = False,
    ) -> List[RegisterSlot]:
        """Load the top-k graph results into the working set."""
        hits = graph.query(
            key, space=space, k=k, context=context, before=before,
            min_support=min_support,
        )
        loaded_ids = set()
        for node, _ in hits:
            if self._place(node, pinned=pinned) is not None:
                loaded_ids.add(node.id)
        loaded = [
            slot for slot in self.active_slots
            if slot.node is not None and slot.node.id in loaded_ids
        ]
        self.loads += len(loaded)
        return loaded

    def get(self, node_id: int) -> MemoryNode:
        """Return the active node with ``node_id``, or raise ``KeyError``."""
        slot = self._find(int(node_id))
        if slot is None or slot.node is None:
            raise KeyError(node_id)
        return slot.node

    def read(self, slot_id: Optional[int] = None):
        """Return one slot/node, or all active nodes."""
        if slot_id is not None:
            index = int(slot_id)
            if index < 0 or index >= len(self.slots):
                raise IndexError(index)
            slot = self.slots[index]
            if slot.active and slot.node is not None:
                slot.hits += 1
                self._touch(slot)
                return slot.node
            self.misses += 1
            return None
        return [slot.node for slot in self.active_slots]

    def invalidate(
        self,
        slot_id: Optional[int] = None,
        *,
        node_id: Optional[int] = None,
    ) -> int:
        """Clear one slot, one node, or every slot when both are omitted."""
        removed = 0
        for slot in self.slots:
            if not slot.active:
                continue
            if slot_id is not None and slot.id != int(slot_id):
                continue
            if node_id is not None and (
                slot.node is None or slot.node.id != int(node_id)
            ):
                continue
            slot.node = None
            slot.active = False
            slot.pinned = False
            slot.age = 0
            slot.hits = 0
            slot.last_used = 0
            removed += 1
        return removed

    def clear(self) -> None:
        self.invalidate()

    def tick(self) -> None:
        """Advance the bank clock and age every active slot."""
        self._clock += 1
        for slot in self.active_slots:
            slot.age += 1

    @staticmethod
    def _normalize(key: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(key))
        if norm <= 1e-12:
            return np.zeros_like(key, dtype=float)
        return key / norm

    def query(
        self,
        key,
        *,
        space: str = "hidden",
        k: int = 5,
        kind: Optional[str] = None,
        level: Optional[int] = None,
        context=None,
        before=None,
        min_support: float = 0.0,
        exclude: Iterable[int] = (),
    ) -> List[Tuple[MemoryNode, float]]:
        """Score only the active register slots (same interface as the graph)."""
        if key is None:
            return []
        query = self._normalize(
            np.asarray(key, dtype=float).reshape(-1),
        )
        if query.size == 0:
            return []
        banned = {int(item) for item in exclude}
        scored = []
        for slot in self.active_slots:
            node = slot.node
            if node is None or node.id in banned:
                continue
            if kind is not None and node.kind != kind:
                continue
            if level is not None and node.context.level != int(level):
                continue
            if node.stats.support < float(min_support):
                continue
            if context and not matches_context(node.context, context):
                continue
            if before is not None and not is_before(node.context, before):
                continue
            candidate = node.keys.get(space)
            if candidate is None or candidate.size != query.size:
                continue
            score = float(query @ self._normalize(candidate))
            scored.append((node, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        result = scored[:max(int(k), 0)]
        for node, _ in result:
            slot = self._find(node.id)
            if slot is not None:
                slot.hits += 1
                self._touch(slot)
        if not result:
            self.misses += 1
        return result

    def summary(self) -> Dict[str, object]:
        return {
            "slots": len(self.slots),
            "active": len(self),
            "pinned": sum(int(slot.pinned) for slot in self.active_slots),
            "policy": self.policy,
            "loads": int(self.loads),
            "evictions": int(self.evictions),
            "hits": int(self.hits),
            "misses": int(self.misses),
            "nodes": [
                int(slot.node.id) for slot in self.active_slots
                if slot.node is not None
            ],
        }
