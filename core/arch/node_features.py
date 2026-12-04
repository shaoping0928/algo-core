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

    @property
    def feature_nodes(self):
        return list(getattr(
            self.node_bank, "feature_nodes", self.node_bank.nodes,
        ))

    @property
    def node_feature_dim(self) -> int:
        return int(sum(
            (int(node.dim) if self.include_values else 0)
            + (self.max_regions if self.include_regions else 0)
            + self.edge_features
            for node in self.feature_nodes
        ))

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
            not node.active
            or self.edge_bank is None
            or not self.include_edges
        ):
            return [0.0] * self.edge_features
        edges = self.edge_bank.edges_of(source=int(node.id))
        if not edges:
            return [0.0] * self.edge_features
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
        return [
            float(len(edges)),
            float(np.log1p(support)),
            weight,
            uncertainty,
            pain,
            dopamine,
            delta,
        ]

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
        return np.asarray(parts, dtype=float)

    def _raw(self, state: State) -> np.ndarray:
        block = self._node_block(state)
        if self.normalize and self._mean is not None:
            block = (block - self._mean) / self._std
        parts = [block]
        if self.rbf is not None and self.rbf.centers is not None:
            parts.append(self.rbf.transform(state.as_array()[None])[0])
        parts.append(np.asarray([1.0], dtype=float))
        return np.concatenate(parts, axis=0)

    def fit(self, transitions: Sequence[StateTransition]) -> None:
        signature = tuple(
            bool(node.active) for node in self.feature_nodes
        )
        if signature != self._active_signature:
            self._active_signature = signature
            if self.rbf is not None:
                self.rbf.centers = None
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
            blocks = np.stack([
                self._node_block(row.state) for row in rows
            ] + [
                self._node_block(row.next_state) for row in rows
            ])
            self._mean = blocks.mean(axis=0)
            self._std = blocks.std(axis=0) + 1e-6

    def transform(self, state: State) -> np.ndarray:
        return self._raw(state)
