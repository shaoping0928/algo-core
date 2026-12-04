"""Node layout over the shared state vector.

A node is a single-valued state factor: at any time it has one value (or one
contiguous slice of ``φ``), not a bag of prototypes.  Nodes own disjoint slices
of the flat state vector; the state vector itself remains the single contract
every component reads.

A ``NodeRegion`` is a local region of one node's value space, used for local
statistics/readout.  It is deliberately not a node: regions never enter ``φ``
and never change the node identity.  Node-to-node relations belong in
``core/arch/edges.py`` (typed edges with support and weight), not in a
``NodeGroup`` entity.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from .types import Signal, State


@dataclass
class Node:
    """One single-valued state factor living on a contiguous slice of ``φ``."""

    id: int
    name: str
    kind: str
    start: int
    stop: int
    observed: bool
    value: float = 0.0
    pain: float = 0.0
    uncertainty: float = 0.0
    count: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("observed", "latent", "derived", "event"):
            raise ValueError("unknown node kind: %s" % self.kind)
        if int(self.start) < 0 or int(self.stop) <= int(self.start):
            raise ValueError("node slice must satisfy 0 <= start < stop")
        self.start = int(self.start)
        self.stop = int(self.stop)

    @property
    def dim(self) -> int:
        return self.stop - self.start

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)


@dataclass
class NodeRegion:
    """A local region inside one node's value space.

    Regions are statistics/readout cells: they never become additional state
    coordinates and never replace the node that owns them.
    """

    id: int
    node_id: int
    center: np.ndarray
    count: int = 0
    error: float = 0.0
    terminal: bool = False


class NodeRegions:
    """Bounded local regions inside fixed nodes, driven by node error.

    This is not node growth: the node count and ``φ`` dimension stay fixed.
    A later fixed-slot / set-based NodeBank can promote regions to separate
    single-valued nodes without changing this observation contract.
    """

    def __init__(
        self,
        node_bank,
        max_per_node: int = 8,
        max_terminal: int = 2,
        birth_distance: float = 0.5,
        birth_error: float = 0.05,
        min_count: int = 3,
        birth_cooldown: int = 4,
        error_rate: float = 0.2,
        seen_limit: int = 100_000,
    ):
        self.bank = node_bank
        self.max_per_node = max(int(max_per_node), 1)
        self.max_terminal = max(
            0, min(int(max_terminal), self.max_per_node)
        )
        self.birth_distance = float(birth_distance)
        self.birth_error = float(birth_error)
        self.min_count = max(int(min_count), 1)
        self.birth_cooldown = max(int(birth_cooldown), 1)
        self.error_rate = float(np.clip(error_rate, 0.0, 1.0))
        self.seen_limit = max(int(seen_limit), 0)
        self.regions: Dict[int, List[NodeRegion]] = {
            node.id: [] for node in node_bank.nodes
        }
        self._observations = {node.id: 0 for node in node_bank.nodes}
        self._last_birth = {node.id: -10 ** 9 for node in node_bank.nodes}
        self._seen = set()
        self._seen_order = deque()
        self._next_id = 0
        self.births = 0
        self.prunes = 0
        self.terminal_hits = 0
        self.terminal_protected = 0

    def _new_region(self, node_id: int, center: np.ndarray,
                    terminal: bool = False) -> NodeRegion:
        region = NodeRegion(
            id=self._next_id,
            node_id=int(node_id),
            center=np.asarray(center, dtype=float).copy(),
            terminal=bool(terminal),
        )
        self._next_id += 1
        self.regions[int(node_id)].append(region)
        self.births += 1
        return region

    def _terminal_count(self, node_id: int) -> int:
        return sum(
            int(item.terminal) for item in self.regions[int(node_id)]
        )

    def _prune(self, node_id: int, exclude=None) -> bool:
        regions = self.regions[int(node_id)]
        candidates = [
            item for item in regions
            if not item.terminal and item is not exclude
        ]
        mature = [
            item for item in candidates if item.count >= self.min_count
        ]
        if mature:
            candidates = mature
        if not candidates:
            return False
        victim = min(
            candidates,
            key=lambda item: float(item.count) / (1.0 + float(item.error)),
        )
        regions.remove(victim)
        self.prunes += 1
        return True

    def _birth_score(self, distance: float, error: float) -> float:
        distance_score = distance / max(self.birth_distance, 1e-6)
        error_score = error / max(self.birth_error, 1e-6)
        return 0.5 * distance_score + 0.5 * error_score

    def observe(self, state: State, node_error: np.ndarray,
                signal: Signal | None = None, key=None) -> None:
        if key is not None and self.seen_limit > 0:
            if key in self._seen:
                return
            self._seen.add(key)
            self._seen_order.append(key)
            while len(self._seen) > self.seen_limit:
                old = self._seen_order.popleft()
                self._seen.discard(old)
        errors = np.asarray(node_error, dtype=float).reshape(-1)
        if errors.size != len(self.bank.nodes):
            raise ValueError("node_error must have one entry per node")
        values = state.as_array()
        terminal = bool(
            signal is not None
            and (
                float(signal.pain) > 0.5
                or (bool(signal.done) and float(signal.dopamine) > 0.5)
            )
        )
        for node, error in zip(self.bank.nodes, errors):
            self._observations[node.id] += 1
            center = values[node.slice].copy()
            regions = self.regions[node.id]
            if not regions:
                self._new_region(
                    node.id,
                    center,
                    terminal=terminal and self.max_terminal > 0,
                )
                if terminal:
                    self.terminal_hits += 1
                continue
            nearest = min(
                regions,
                key=lambda item: float(np.linalg.norm(item.center - center)),
            )
            distance = float(np.linalg.norm(nearest.center - center))
            if terminal:
                self.terminal_hits += 1
                if (
                    not nearest.terminal
                    and self._terminal_count(node.id) < self.max_terminal
                ):
                    nearest.terminal = True
            nearest.center += (
                center - nearest.center
            ) / float(nearest.count + 1)
            nearest.count += 1
            nearest.error = (
                (1.0 - self.error_rate) * nearest.error
                + self.error_rate * float(error)
            )
            since_birth = (
                self._observations[node.id] - self._last_birth[node.id]
            )
            if (
                nearest.count < self.min_count
                or since_birth < self.birth_cooldown
                or self._birth_score(distance, float(error)) < 1.0
            ):
                continue
            if len(regions) >= self.max_per_node:
                if not self._prune(node.id, exclude=nearest):
                    self.terminal_protected += 1
                    continue
            self._new_region(
                node.id,
                center,
                terminal=(
                    terminal
                    and self._terminal_count(node.id) < self.max_terminal
                ),
            )
            self._last_birth[node.id] = self._observations[node.id]
            if terminal:
                self.terminal_hits += 1

    def summary(self) -> Dict[str, object]:
        return {
            "region_births": int(self.births),
            "region_prunes": int(self.prunes),
            "terminal_hits": int(self.terminal_hits),
            "terminal_protected": int(self.terminal_protected),
            "regions": {
                node_id: len(items)
                for node_id, items in self.regions.items()
            },
            "terminal_regions": sum(
                int(item.terminal)
                for items in self.regions.values()
                for item in items
            ),
            "max_per_node": int(self.max_per_node),
            "max_terminal": int(self.max_terminal),
            "seen": int(len(self._seen)),
        }


class NodeBank:
    """A fixed node layout plus node-aware state annotation.

    The bank validates that the slices are disjoint and cover the whole vector.
    A future ``SlotNodeBank`` can reuse the same ``annotate`` contract while
    changing the node set; components must never infer node semantics from the
    vector alone.
    """

    def __init__(
        self,
        nodes: Sequence[Node],
        region_growth: bool = False,
        max_per_node: int = 8,
        max_terminal: int = 2,
        birth_distance: float = 0.5,
        birth_error: float = 0.05,
        min_count: int = 3,
        birth_cooldown: int = 4,
    ):
        self.nodes: List[Node] = list(nodes)
        if not self.nodes:
            raise ValueError("NodeBank requires at least one node")
        self._validate_layout()
        self.dim = max(node.stop for node in self.nodes)
        self.node_ids = np.zeros(self.dim, dtype=int)
        self.observed_mask = np.zeros(self.dim, dtype=bool)
        for node in self.nodes:
            self.node_ids[node.slice] = node.id
            self.observed_mask[node.slice] = node.observed
        self.region_bank = (
            NodeRegions(
                self,
                max_per_node=max_per_node,
                max_terminal=max_terminal,
                birth_distance=birth_distance,
                birth_error=birth_error,
                min_count=min_count,
                birth_cooldown=birth_cooldown,
            )
            if region_growth
            else None
        )

    def _validate_layout(self) -> None:
        ordered = sorted(self.nodes, key=lambda node: node.start)
        cursor = 0
        seen = set()
        for node in ordered:
            if node.id in seen:
                raise ValueError("duplicate node id %s" % node.id)
            seen.add(node.id)
            if node.start != cursor:
                raise ValueError(
                    "node layout must cover [0, dim) without gaps or overlap"
                )
            cursor = node.stop
        if cursor != max(node.stop for node in self.nodes):
            raise ValueError("invalid node layout")

    def annotate(self, state: State) -> State:
        """Attach this bank's node ids and observed mask to a flat state."""
        if state.dim != self.dim:
            raise ValueError(
                "state dim %d does not match node bank dim %d"
                % (state.dim, self.dim)
            )
        return State(
            state.vector.copy(),
            info=dict(state.info),
            node_ids=self.node_ids.copy(),
            observed_mask=self.observed_mask.copy(),
        )

    def observe_regions(self, state: State, node_error: np.ndarray,
                        signal: Signal | None = None, key=None) -> None:
        if self.region_bank is not None:
            self.region_bank.observe(state, node_error, signal, key=key)

    def summary(self) -> Dict[str, object]:
        result = {
            "dim": self.dim,
            "nodes": len(self.nodes),
            "observed_dim": int(self.observed_mask.sum()),
            "latent_dim": int((~self.observed_mask).sum()),
            "layout": [
                dict(
                    id=node.id,
                    name=node.name,
                    kind=node.kind,
                    start=node.start,
                    stop=node.stop,
                    observed=node.observed,
                )
                for node in self.nodes
            ],
        }
        if self.region_bank is not None:
            result["regions"] = self.region_bank.summary()
        return result

    def node_for(self, coordinate: int) -> Node:
        coordinate = int(coordinate)
        if coordinate < 0 or coordinate >= self.dim:
            raise IndexError(coordinate)
        node_id = int(self.node_ids[coordinate])
        for node in self.nodes:
            if node.id == node_id:
                return node
        raise KeyError(node_id)

    def intensities(self, state: State) -> np.ndarray:
        """Per-node ``(pain, value)`` placeholders.

        P2.0 keeps the existing scalar value/planner path alive; this method
        establishes the read contract that P2.2/P2.3 will fill with node-level
        fields.
        """
        return np.asarray(
            [[float(node.pain), float(node.value)] for node in self.nodes],
            dtype=float,
        )

    def errors(self, predicted: State, actual: State) -> np.ndarray:
        """Mean absolute error per node between a prediction and a state."""
        if predicted.dim != self.dim or actual.dim != self.dim:
            raise ValueError("predicted and actual states must match node bank")
        values = np.zeros(len(self.nodes), dtype=float)
        for index, node in enumerate(self.nodes):
            delta = (
                actual.as_array()[node.slice]
                - predicted.as_array()[node.slice]
            )
            values[index] = float(np.mean(np.abs(delta)))
        return values
