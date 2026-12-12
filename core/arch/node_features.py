"""Features derived from nodes, local regions and typed edges.

The flat state vector is still the source of truth.  This feature map turns a
node-aware ``State`` into a fixed-width design matrix:

  - raw value coordinates of each node;
  - activation of the node's local regions (fixed slots);
  - aggregate support/weight/uncertainty/outcome of the node's outgoing edges;
  - a bias column.

The map is fixed-width even when regions are born/pruned, so it can feed the
existing ridge Q without changing the model dimension.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .features import RBFFeatureMap
from .types import State, StateTransition


class NodeFeatureMap:
    """Fixed-width feature map over a NodeBank and an optional EdgeBank."""

    def __init__(
        self,
        node_bank,
        edge_bank=None,
        include_values: bool = True,
        include_regions: bool = True,
        include_edges: bool = True,
        include_input_edges: bool = False,
        include_circuit: bool = False,
        include_rbf: bool = True,
        rbf_centers: int = 64,
        rbf_seed: int = 0,
        normalize: bool = True,
    ):
        self.node_bank = node_bank
        self.edge_bank = edge_bank
        self.include_values = bool(include_values)
        self.include_regions = bool(include_regions)
        self.include_edges = bool(include_edges)
        self.include_input_edges = bool(include_input_edges)
        self.include_circuit = bool(include_circuit)
        self.rbf = (
            RBFFeatureMap(n_centers=rbf_centers, seed=rbf_seed)
            if include_rbf
            else None
        )
        region_bank = getattr(node_bank, "region_bank", None)
        self.max_regions = (
            int(region_bank.max_per_node) if region_bank is not None else 0
        )
        self.edge_features = 7 if self.include_edges else 0
        self.normalize = bool(normalize)
        self._sigma = {
            node.id: 1.0 for node in self.feature_nodes
        }
        self._active_signature = None
        self._mean = None
        self._std = None
        self._edge_cache = {}

    @property
    def feature_nodes(self):
        return list(getattr(
            self.node_bank, "feature_nodes", self.node_bank.nodes,
        ))

    @property
    def input_nodes(self):
        return list(getattr(self.node_bank, "input_nodes", ()))

    @property
    def circuit_features(self) -> int:
        if (
            self.include_circuit
            and getattr(self.node_bank, "circuit_field", None) is not None
        ):
            return 4
        return 0

    @property
    def core_feature_indices(self) -> List[int]:
        """Indices of raw observed/feature node values in the output vector."""
        if not self.include_values:
            return []
        indices: List[int] = []
        cursor = 0
        for node in self.feature_nodes:
            if self.include_values:
                indices.extend(range(cursor, cursor + int(node.dim)))
                cursor += int(node.dim)
            if self.include_regions:
                cursor += self.max_regions
            cursor += self.edge_features
        return indices

    @property
    def node_feature_dim(self) -> int:
        total = int(sum(
            (int(node.dim) if self.include_values else 0)
            + (self.max_regions if self.include_regions else 0)
            + self.edge_features
            for node in self.feature_nodes
        ))
        total += len(self.feature_nodes) * self.circuit_features
        if self.include_input_edges and self.edge_features:
            total += len(self.input_nodes) * self.edge_features
        return total

    @property
    def dim(self) -> int:
        rbf_dim = int(self.rbf.dim) if self.rbf is not None else 0
        return int(self.node_feature_dim + rbf_dim + 1)

    def _fit_sigma(self) -> None:
        region_bank = getattr(self.node_bank, "region_bank", None)
        if region_bank is None:
            return
        for node in self.feature_nodes:
            regions = region_bank.regions.get(node.id, [])
            if len(regions) <= 1:
                self._sigma[node.id] = 1.0
                continue
            centers = np.asarray(
                [region.center for region in regions], dtype=float,
            )
            distances = (
                (centers[:, None, :] - centers[None, :, :]) ** 2
            ).sum(axis=-1)
            values = distances[np.triu_indices(len(centers), k=1)]
            width = float(np.sqrt(np.median(values)))
            self._sigma[node.id] = max(width, 1e-3)

    def _edge_stats(self, node: Node) -> List[float]:
        if (
            not getattr(node, "active", True)
            or self.edge_bank is None
            or not self.include_edges
        ):
            return [0.0] * self.edge_features
        cached = self._edge_cache.get(int(node.id))
        if cached is not None:
            return cached
        edges = self.edge_bank.edges_of(source=int(node.id))
        if not edges:
            cached = [0.0] * self.edge_features
            self._edge_cache[int(node.id)] = cached
            return cached
        support = float(sum(edge.support for edge in edges))
        weight = float(np.mean([edge.weight for edge in edges]))
        uncertainty = float(np.mean([edge.uncertainty for edge in edges]))
        pain = float(np.mean([
            float(edge.outcome.get("pain", 0.0)) for edge in edges
        ]))
        dopamine = float(np.mean([
            float(edge.outcome.get("dopamine", 0.0)) for edge in edges
        ]))
        delta = float(np.mean([
            float(np.mean(np.abs(edge.mean_delta)))
            if edge.mean_delta is not None else 0.0
            for edge in edges
        ]))
        cached = [
            float(len(edges)),
            float(np.log1p(support)),
            weight,
            uncertainty,
            pain,
            dopamine,
            delta,
        ]
        self._edge_cache[int(node.id)] = cached
        return cached

    def _node_block(self, state: State) -> np.ndarray:
        values = state.as_array()
        parts: List[float] = []
        region_bank = getattr(self.node_bank, "region_bank", None)
        for node in self.feature_nodes:
            local = values[node.slice]
            if not node.active:
                if self.include_values:
                    parts.extend([0.0] * int(node.dim))
                if self.include_regions:
                    parts.extend([0.0] * self.max_regions)
                parts.extend([0.0] * self.edge_features)
                continue
            if self.include_values:
                parts.extend(float(value) for value in local)
            if self.include_regions:
                regions = (
                    region_bank.regions.get(node.id, [])
                    if region_bank is not None else []
                )
                sigma = max(float(self._sigma[node.id]), 1e-6)
                for slot in range(self.max_regions):
                    if slot >= len(regions):
                        parts.append(0.0)
                        continue
                    distance = float(np.linalg.norm(
                        regions[slot].center - local
                    ))
                    parts.append(float(np.exp(-distance * distance
                                              / (2.0 * sigma * sigma))))
            parts.extend(self._edge_stats(node))
        if self.include_input_edges and self.edge_features:
            for inode in self.input_nodes:
                parts.extend(self._edge_stats(inode))
        if self.circuit_features:
            snap = state.info.get("circuit")
            if snap is not None and len(snap) == 4 * len(self.feature_nodes):
                parts.extend(
                    float(v) for v in np.asarray(snap, dtype=float).reshape(-1)
                )
            else:
                parts.extend(
                    float(v)
                    for v in self.node_bank.circuit_field.eval_batch(
                        values[None, :], self.feature_nodes,
                    )[0]
                )
        return np.asarray(parts, dtype=float)

    def _node_block_batch(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        n = len(states)
        region_bank = getattr(self.node_bank, "region_bank", None)
        parts = []
        for node in self.feature_nodes:
            local = states[:, node.slice]
            if not node.active:
                if self.include_values:
                    parts.append(np.zeros((n, int(node.dim)), dtype=float))
                if self.include_regions:
                    parts.append(np.zeros((n, self.max_regions), dtype=float))
                if self.edge_features:
                    parts.append(np.zeros((n, self.edge_features), dtype=float))
                continue
            if self.include_values:
                parts.append(np.asarray(local, dtype=float))
            if self.include_regions:
                regions = (
                    region_bank.regions.get(node.id, [])
                    if region_bank is not None else []
                )
                sigma = max(float(self._sigma[node.id]), 1e-6)
                block = np.zeros((n, self.max_regions), dtype=float)
                for slot in range(min(self.max_regions, len(regions))):
                    distance = np.linalg.norm(
                        local - np.asarray(regions[slot].center, dtype=float),
                        axis=1,
                    )
                    block[:, slot] = np.exp(
                        -(distance * distance) / (2.0 * sigma * sigma),
                    )
                parts.append(block)
            if self.edge_features:
                parts.append(np.tile(
                    np.asarray(self._edge_stats(node), dtype=float)[None, :],
                    (n, 1),
                ))
        if self.include_input_edges and self.edge_features:
            for inode in self.input_nodes:
                parts.append(np.tile(
                    np.asarray(self._edge_stats(inode), dtype=float)[None, :],
                    (n, 1),
                ))
        if self.circuit_features:
            parts.append(
                self.node_bank.circuit_field.eval_batch(
                    states, self.feature_nodes,
                )
            )
        if not parts:
            return np.zeros((n, 0), dtype=float)
        return np.concatenate(parts, axis=1)

    def _raw_batch(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        block = self._node_block_batch(states)
        if self.normalize and self._mean is not None:
            block = (block - self._mean) / self._std
        parts = [block]
        if self.rbf is not None and self.rbf.centers is not None:
            parts.append(self.rbf.transform(states))
        parts.append(np.ones((len(states), 1), dtype=float))
        return np.concatenate(parts, axis=1)

    def transform_batch(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states[None, :]
        return self._raw_batch(states)

    def _raw(self, state: State) -> np.ndarray:
        return self.transform_batch(state.as_array()[None])[0]

    def fit(self, transitions: Sequence[StateTransition]) -> None:
        signature = tuple(
            bool(node.active) for node in self.feature_nodes
        )
        if signature != self._active_signature:
            self._active_signature = signature
            if self.rbf is not None:
                self.rbf.centers = None
        self._edge_cache.clear()
        self._fit_sigma()
        rows = list(transitions)
        if not rows:
            return
        states = np.stack([
            row.state.as_array() for row in rows
        ] + [
            row.next_state.as_array() for row in rows
        ])
        if self.rbf is not None and self.rbf.centers is None:
            self.rbf.fit(states)
        if self.normalize:
            blocks = self._node_block_batch(states)
            self._mean = blocks.mean(axis=0)
            self._std = blocks.std(axis=0) + 1e-6

    def transform(self, state: State) -> np.ndarray:
        return self._raw(state)
