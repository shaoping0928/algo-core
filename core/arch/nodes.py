"""Node layout over the shared state vector.

P2.0 uses a fixed node layout: every node owns a disjoint slice of the flat
``φ`` vector and declares whether that slice is observed or latent.  The state
vector itself is still the single contract every component reads; the node
bank only adds metadata and per-node diagnostics.  Adaptive birth/prune is a
later layer and must not replace this contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from .types import State


@dataclass
class Node:
    """One state factor living on a contiguous slice of ``φ``."""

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


class NodeBank:
    """A fixed node layout plus node-aware state annotation.

    The bank validates that the slices are disjoint and cover the whole vector.
    A future ``AdaptiveNodeBank`` can reuse the same ``annotate`` contract while
    changing the node set; components must never infer node semantics from the
    vector alone.
    """

    def __init__(self, nodes: Sequence[Node]):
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

    def summary(self) -> Dict[str, object]:
        return {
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
