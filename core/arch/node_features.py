"""Features derived from nodes, local regions and typed edges.

The flat state vector is still the source of truth.  This feature map turns a
node-aware ``State`` into a fixed-width design matrix:

  - raw value coordinates of each node;
  - activation of the node's local regions (fixed slots);
  - activation of related nodes and interactions along supported edges;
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
        return [node for node in getattr(self.node_bank, "input_nodes", ())
                if not getattr(node, "internal_only", False)]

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
        return total + getattr(self.node_bank, "concept_capacity", 0)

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

    def _edge_layout(self, nodes, training=None):
        """Freeze structural coefficients at fit, with no outcome labels."""
        sources = {node.id: i for i, node in enumerate(nodes) if node.active}
        targets = dict(sources)
        extra = self.input_nodes if self.include_input_edges else ()
        targets.update((node.id, len(nodes) + i) for i, node in enumerate(extra))
        shape = (len(nodes), len(nodes) + len(extra))
        association, directed = np.zeros(shape), np.zeros(shape)
        if self.edge_bank is not None:
            for src, dst, edge in self.edge_bank.directed_links():
                # No hypothetical value/pain input is available as a source.
                if src not in sources or dst not in targets:
                    continue
                matrix = association if edge.kind == "association" else directed
                matrix[sources[src], targets[dst]] += edge.sign * edge.weight
        for matrix in (association, directed):
            matrix /= np.maximum(1., np.abs(matrix).sum(axis=0))
        # Slot reductions and scale are shared between all planning branches.
        reduce = np.zeros((self.node_bank.dim, len(nodes)))
        for i, node in enumerate(nodes):
            if node.active:
                reduce[node.slice, i] = 1. / node.dim
        center, scale = 0., 1.
        if training is not None:
            drive = training @ reduce
            center = drive.mean(axis=0)
            scale = np.maximum(drive.std(axis=0), 1e-6)
        return reduce, center, scale, association, directed

    def _edge_block(self, states, nodes):
        """Read co-activation, mismatch and directed input at each state."""
        layout = self._edge_cache.get("layout")
        if layout is None:
            layout = self._edge_cache["layout"] = self._edge_layout(nodes)
        reduce, center, scale, association, directed = layout
        drive = np.tanh((states @ reduce - center) / scale)
        local = drive
        if self.include_input_edges:
            # Input nodes have no state coordinate. Only incoming activations
            # are observable for them.
            local = np.pad(drive, ((0, 0), (0, len(self.input_nodes))))
        related = drive @ association
        energy = (drive * drive) @ np.abs(association)
        product = local * related
        mismatch = local**2 * np.abs(association).sum(axis=0) - 2 * product + energy
        incoming = drive @ directed
        return np.stack((related, energy, product, mismatch, incoming,
                         local * incoming, (drive * drive) @ np.abs(directed)), axis=2)

    def _node_block(self, state: State) -> np.ndarray:
        return self._node_block_batch(state.as_array()[None], self.snapshot_batch([state]))[0]

    def snapshot_batch(self, states):
        if not self.circuit_features:
            return None
        snapshots = [state.info.get("circuit") for state in states]
        if all(s is None for s in snapshots):
            return None
        return np.stack([
            snap if snap is not None else self.node_bank.circuit_field.eval_batch(
                state.as_array()[None], self.feature_nodes,
            )[0]
            for state, snap in zip(states, snapshots)
        ])

    def _node_block_batch(self, states: np.ndarray, circuits=None) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        n = len(states)
        region_bank = getattr(self.node_bank, "region_bank", None)
        parts = []
        nodes = self.feature_nodes
        edges = self._edge_block(states, nodes) if self.edge_features else None
        for index, node in enumerate(nodes):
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
            if edges is not None:
                parts.append(edges[:, index, :])
        if self.include_input_edges and edges is not None:
            parts.append(edges[:, len(nodes):, :].reshape(n, len(self.input_nodes) * self.edge_features))
        if self.circuit_features:
            if circuits is None:
                circuits = self.node_bank.circuit_field.eval_batch(states, self.feature_nodes)
            circuits = np.asarray(circuits, dtype=float)
            if circuits.shape != (n, self.circuit_features * len(self.feature_nodes)):
                raise ValueError("invalid circuit snapshot layout")
            parts.append(circuits)
        if getattr(self.node_bank, "concept_capacity", 0):
            parts.append(self.node_bank.derived_columns(states))
        if not parts:
            return np.zeros((n, 0), dtype=float)
        return np.concatenate(parts, axis=1)

    def _raw_batch(self, states: np.ndarray, circuits=None) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        block = self._node_block_batch(states, circuits)
        if self.normalize and self._mean is not None:
            block = (block - self._mean) / self._std
        parts = [block]
        if self.rbf is not None and self.rbf.centers is not None:
            parts.append(self.rbf.transform(states))
        parts.append(np.ones((len(states), 1), dtype=float))
        return np.concatenate(parts, axis=1)

    def transform_batch(self, states: np.ndarray, *, circuits=None) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states[None, :]
        return self._raw_batch(states, circuits)

    def _raw(self, state: State) -> np.ndarray:
        return self.transform_batch(state.as_array()[None], circuits=self.snapshot_batch([state]))[0]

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
        if self.edge_features:
            self._edge_cache["layout"] = self._edge_layout(self.feature_nodes, states)
        if self.normalize:
            snapshots = self.snapshot_batch([r.state for r in rows] + [r.next_state for r in rows])
            blocks = self._node_block_batch(states, snapshots)
            self._mean = blocks.mean(axis=0)
            self._std = blocks.std(axis=0) + 1e-6

    def transform(self, state: State) -> np.ndarray:
        return self._raw(state)
