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
from contextlib import contextmanager
from copy import deepcopy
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
    active: bool = True

    def __post_init__(self) -> None:
        if self.kind not in ("observed", "latent", "derived", "event"):
            raise ValueError("unknown node kind: %s" % self.kind)
        if self.kind == "observed" and not self.observed:
            raise ValueError("kind='observed' requires observed=True")
        if self.kind == "latent" and self.observed:
            raise ValueError("kind='latent' requires observed=False")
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
    total: np.ndarray | None = None
    total_sq: np.ndarray | None = None
    recent: float = 0.0
    last_seen: int = 0
    terminal_count: int = 0
    protected: bool = False
    last_terminal: int = -1


INPUT_NODE_SOURCES = ("world", "internal")


@dataclass(frozen=True)
class InputNode:
    """A built-in node whose value is supplied at runtime, not encoded in φ.

    Input nodes are first-class graph nodes: they have stable ids and enter
    ``State.node_values``.  They deliberately do not own a contiguous slice of
    the flat state vector because their value is an input (pain from the world,
    value/risk from internal readouts), not an observable coordinate.
    """

    id: int
    name: str
    source: str = "internal"
    kind: str = "input"
    # Self-observations have their own action clock. They must never be
    # attributed to the environment action or widen its fitted features.
    internal_only: bool = False

    def __post_init__(self) -> None:
        if self.source not in INPUT_NODE_SOURCES:
            raise ValueError("unknown input node source: %s" % self.source)
        if int(self.id) >= 0:
            raise ValueError("input node ids must be negative")
        if not str(self.name):
            raise ValueError("input node name cannot be empty")
        object.__setattr__(self, "id", int(self.id))
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "kind", "input")


DEFAULT_INPUT_NODES = (
    InputNode(id=-1, name="pain", source="world"),
    InputNode(id=-2, name="value", source="internal"),
    InputNode(id=-3, name="risk", source="internal"),
)


@dataclass(frozen=True)
class DerivedConceptNode:
    """A read-only expression slot outside the physical state vector."""
    slot: int
    identity: str
    revision: str
    origin: str
    kind: str = "derived"


class _InputNodeSupport:
    """Shared registry/annotation logic for NodeBank and SlotNodeBank."""

    def _init_input_nodes(self, input_nodes=None) -> None:
        self.concept_capacity = 0
        self.derived_nodes = {}
        self.derived_graph = None
        self._concept_overflow = {}
        self._concept_turn = 0
        nodes = list(
            DEFAULT_INPUT_NODES if input_nodes is None else input_nodes
        )
        ids = {}
        for node in nodes:
            if not isinstance(node, InputNode):
                raise TypeError("input_nodes must contain InputNode instances")
            if node.name in ids:
                raise ValueError("duplicate input node name: %s" % node.name)
            if node.id in ids.values():
                raise ValueError("duplicate input node id: %d" % node.id)
            ids[node.name] = int(node.id)
        self.input_nodes: List[InputNode] = nodes
        self.input_ids: Dict[str, int] = ids

    @property
    def layout_ids(self):
        """Coordinate owners including inactive slots, independent of activation."""
        ids = np.empty(self.dim, dtype=int)
        for node in self.feature_nodes:
            ids[node.slice] = node.id
        return ids

    def register_concepts(self, graph, width, origin):
        """Register only observable roots. Never repurpose a fitted column."""
        from .conditional_transition import observable_concepts
        from .concepts import ConceptGraph, merge_roots

        if not self.concept_capacity:
            return
        # A full fitted readout must not block later frame/stage proposals.
        # Retain only the latest overflow per producer, with no inherited credit.
        if not hasattr(self, "_concept_overflow"):
            self._concept_overflow = {}
            self._concept_turn = 0
        self._concept_overflow.pop(origin, None)
        visible = observable_concepts(graph, width, known=self.derived_nodes)
        if visible is None:
            return
        remaining = self.concept_capacity - len(self.derived_nodes)
        fresh, overflow = visible.roots[:remaining], visible.roots[remaining:]
        if overflow:
            self._concept_overflow[origin] = ConceptGraph.restore(visible.snapshot(overflow))
            self._concept_turn += 1
        if not fresh:
            return
        # Publish a new graph so consumers of earlier versions stay frozen.
        merged = merge_roots(ConceptGraph(), self.derived_graph)
        merge_roots(merged, ConceptGraph.restore(visible.snapshot(fresh)))
        for key in fresh:
            self.derived_nodes[key] = DerivedConceptNode(
                len(self.derived_nodes), merged.nodes[key]["identity"], key, origin)
        self.derived_graph = merged

    def stage_concepts(self, graph, width):
        """Bounded competition for the next fit, detached from fitted columns."""
        from .conditional_transition import MAX_SHARED, observable_concepts
        from .concepts import ConceptGraph, merge_roots

        merged = merge_roots(ConceptGraph(), self.derived_graph)
        fixed = list(merged.roots)
        for extra in getattr(self, "_concept_overflow", {}).values():
            merge_roots(merged, extra)
        merge_roots(merged, observable_concepts(graph, width, known=set(merged.roots)))
        if not merged.roots:
            return None
        if len(merged.roots) > MAX_SHARED:
            # Rotate on registration only, never on reads or during a plan.
            def rotate(keys):
                index = self._concept_turn % len(keys) if keys else 0
                return keys[index:] + keys[:index]
            fresh = rotate(merged.roots[len(fixed):])
            retain = min(len(fixed), max(MAX_SHARED // 2, MAX_SHARED - len(fresh)))
            roots = rotate(fixed)[:retain] + fresh[:MAX_SHARED-retain]
            return ConceptGraph.restore(merged.snapshot(roots))
        return merged

    def derived_columns(self, states):
        block = np.zeros((len(states), self.concept_capacity))
        if self.derived_graph is not None:
            block[:, :len(self.derived_nodes)] = self.derived_graph.columns(states)
        return block

    def input_node_for(self, name: str) -> InputNode:
        name = str(name)
        if name not in self.input_ids:
            raise KeyError(name)
        return next(node for node in self.input_nodes if node.name == name)

    def register_inputs(self, names, *, internal_only=True):
        """Reserve host input IDs before creating reader layouts."""
        names = tuple(names)
        if len(set(names)) != len(names) or self.input_ids.keys() & set(names):
            raise ValueError("duplicate internal input name")
        first = min(self.input_ids.values(), default=0) - 1
        nodes = [
            InputNode(first - i, name, internal_only=bool(internal_only))
            for i, name in enumerate(names)
        ]
        self.input_nodes.extend(nodes)
        self.input_ids.update((node.name, node.id) for node in nodes)

    def register_internal_inputs(self, names):
        """Reserve isolated internal input IDs for detached readers."""
        self.register_inputs(names, internal_only=True)

    def register_shared_inputs(self, names):
        """Reserve input IDs that participate in the main node graph."""
        self.register_inputs(names, internal_only=False)

    def internal_input_layout(self, names):
        """Extend the input namespace for a detached reader, never a fitted column."""
        extra = tuple(names)
        first = min(self.input_ids.values(), default=0) - 1
        layout = _InputNodeSupport()
        layout._init_input_nodes([
            *self.input_nodes,
            *(InputNode(first - index, name, source="internal")
              for index, name in enumerate(extra)),
        ])
        return layout

    def annotate_inputs(self, state: State, values) -> State:
        """Return a state copy with built-in input-node values merged in."""
        if not self.input_nodes or not values:
            return state
        merged = dict(state.node_values)
        known = set(self.input_ids.values())
        for name, value in dict(values).items():
            if isinstance(name, str):
                node_id = self.input_ids.get(name)
            else:
                node_id = int(name)
                if node_id not in known:
                    node_id = self.input_ids.get(str(name))
            if node_id is None:
                continue
            merged[node_id] = float(value)
        return State(
            state.as_array().copy(),
            info=dict(state.info),
            node_ids=state.node_ids.copy(),
            observed_mask=state.observed_mask.copy(),
            node_values=merged,
        )

    def input_values(self, state: State) -> Dict[str, float]:
        return {
            node.name: float(state.node_values[node.id])
            for node in self.input_nodes
            if node.id in state.node_values
        }

    def input_summary(self) -> List[Dict[str, object]]:
        return [
            dict(
                id=int(node.id),
                name=node.name,
                source=node.source,
                kind=node.kind,
            )
            for node in self.input_nodes
        ]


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
        adaptive: bool = False,
        split_min_count: int = 0,
        split_spread: float = 0.0,
        merge_distance: float = 0.0,
        split_cooldown: int = 0,
        recency_decay: float = 0.99,
        terminal_min_hits: int = 2,
        terminal_min_rate: float = 0.2,
        terminal_ttl: int = 0,
        utility_prior: float = 0.1,
    ):
        self.bank = node_bank
        self.max_per_node = max(int(max_per_node), 1)
        self.max_terminal = max(
            0, min(int(max_terminal), self.max_per_node)
        )
        self.birth_distance = max(float(birth_distance), 1e-9)
        self.birth_error = max(float(birth_error), 1e-9)
        self.min_count = max(int(min_count), 1)
        self.birth_cooldown = max(int(birth_cooldown), 1)
        self.error_rate = float(np.clip(error_rate, 0.0, 1.0))
        self.seen_limit = max(int(seen_limit), 0)
        self.adaptive = bool(adaptive)
        self.split_min_count = (
            max(int(split_min_count), 2)
            if int(split_min_count) > 0
            else max(4 * self.min_count, 16)
        )
        self.split_spread = (
            max(float(split_spread), 1e-9)
            if float(split_spread) > 0.0
            else 0.5 * self.birth_distance
        )
        self.merge_distance = (
            max(float(merge_distance), 0.0)
            if float(merge_distance) > 0.0
            else 0.25 * self.birth_distance
        )
        self.split_cooldown = (
            max(int(split_cooldown), 1)
            if int(split_cooldown) > 0
            else self.birth_cooldown
        )
        self.recency_decay = float(
            np.clip(recency_decay, 1e-6, 1.0)
        )
        self.terminal_min_hits = max(int(terminal_min_hits), 1)
        self.terminal_min_rate = float(
            np.clip(terminal_min_rate, 0.0, 1.0)
        )
        self.terminal_ttl = (
            max(int(terminal_ttl), 1)
            if int(terminal_ttl) > 0
            else max(200, 20 * self.min_count)
        )
        self.utility_prior = max(float(utility_prior), 0.0)
        self.regions: Dict[int, List[NodeRegion]] = {
            node.id: [] for node in node_bank.nodes
        }
        self._observations = {node.id: 0 for node in node_bank.nodes}
        self._last_birth = {node.id: -10 ** 9 for node in node_bank.nodes}
        self._last_split = {node.id: -10 ** 9 for node in node_bank.nodes}
        self._seen = set()
        self._seen_order = deque()
        self._next_id = 0
        self.input_stats = {}
        self._init_input_stats()
        self.births = 0
        self.prunes = 0
        self.splits = 0
        self.merges = 0
        self.terminal_hits = 0
        self.terminal_protected = 0
        self.terminal_releases = 0

    def _input_nodes(self):
        return list(getattr(self.bank, "input_nodes", ()))

    def _init_input_stats(self) -> None:
        stats = getattr(self, "input_stats", None)
        if stats is None:
            stats = {}
        for node in self._input_nodes():
            stats.setdefault(int(node.id), {
                "count": 0,
                "sum": 0.0,
                "sum_sq": 0.0,
                "terminal_hits": 0,
                "recent": 0.0,
            })
        self.input_stats = stats

    def _observe_inputs(
        self, state: State, terminal: bool,
    ) -> None:
        """Keep internal annotations for diagnostics only."""
        self._init_input_stats()
        values = dict(getattr(state, "node_values", {}))
        for node in self._input_nodes():
            value = float(values.get(node.id, 0.0))
            item = self.input_stats[int(node.id)]
            item["count"] = int(item["count"]) + 1
            item["sum"] = float(item["sum"]) + value
            item["sum_sq"] = float(item["sum_sq"]) + value * value
            item["recent"] = 0.95 * float(item["recent"]) + value
            if terminal:
                item["terminal_hits"] = int(item["terminal_hits"]) + 1

    def input_summary(self) -> Dict[str, object]:
        self._init_input_stats()
        result = {}
        for node in self._input_nodes():
            item = self.input_stats[int(node.id)]
            count = int(item["count"])
            mean = float(item["sum"]) / count if count else 0.0
            variance = (
                float(item["sum_sq"]) / count - mean * mean
                if count else 0.0
            )
            result[node.name] = {
                "id": int(node.id),
                "source": node.source,
                "count": count,
                "mean": mean,
                "std": float(np.sqrt(max(variance, 0.0))),
                "recent": float(item["recent"]),
                "terminal_hits": int(item["terminal_hits"]),
            }
        return result

    def _new_region(self, node_id: int, center: np.ndarray,
                    terminal: bool = False,
                    seed: bool = False) -> NodeRegion:
        center = np.asarray(center, dtype=float).copy()
        count = 1 if seed else 0
        region = NodeRegion(
            id=self._next_id,
            node_id=int(node_id),
            center=center,
            count=count,
            terminal=bool(terminal),
            total=center.copy() if seed else None,
            total_sq=(center * center) if seed else None,
            recent=1.0 if seed else 0.0,
            last_seen=int(self._observations[int(node_id)]),
            terminal_count=1 if (seed and terminal) else 0,
            last_terminal=(
                int(self._observations[int(node_id)])
                if (seed and terminal) else -1
            ),
        )
        self._next_id += 1
        self.regions[int(node_id)].append(region)
        self.births += 1
        return region

    def _decayed_recent(self, region: NodeRegion, t: int) -> float:
        age = max(int(t) - int(region.last_seen), 0)
        return float(region.recent) * (self.recency_decay ** age)

    def _utility(self, region: NodeRegion, t: int) -> float:
        recent = self._decayed_recent(region, t)
        return (recent + self.utility_prior) * (1.0 + float(region.error))

    @staticmethod
    def _spread(region: NodeRegion) -> float:
        if (
            region.total is None
            or region.total_sq is None
            or region.count <= 1
        ):
            return 0.0
        mean = region.total / float(region.count)
        variance = (
            region.total_sq / float(region.count) - mean * mean
        )
        return float(np.sqrt(np.max(np.maximum(variance, 0.0))))

    def _best_split(self, node_id: int, t: int):
        if t - self._last_split[int(node_id)] < self.split_cooldown:
            return None
        best = None
        best_score = 0.0
        for region in self.regions[int(node_id)]:
            if region.protected or region.terminal:
                continue
            if region.count < self.split_min_count:
                continue
            spread = self._spread(region)
            if spread < self.split_spread:
                continue
            score = (
                float(np.sqrt(region.count)) * spread
                * (1.0 + float(region.error))
            )
            if score > best_score:
                best = region
                best_score = score
        return best

    def _split(self, node_id: int, region: NodeRegion, t: int) -> bool:
        if (
            region.total is None
            or region.total_sq is None
            or region.count < 2
        ):
            return False
        mean = region.total / float(region.count)
        variance = np.maximum(
            region.total_sq / float(region.count) - mean * mean,
            0.0,
        )
        axis = int(np.argmax(variance))
        spread = float(np.sqrt(max(float(variance[axis]), 0.0)))
        if spread <= 0.0:
            return False
        offset = np.zeros_like(mean)
        offset[axis] = 0.5 * spread
        left = mean - offset
        right = mean + offset
        left_count = max(int(region.count) // 2, 1)
        right_count = int(region.count) - left_count
        if right_count <= 0:
            return False
        recent = self._decayed_recent(region, t)
        region.center = left
        region.count = left_count
        region.total = left * float(left_count)
        region.total_sq = (
            variance + left * left
        ) * float(left_count)
        region.recent = max(recent * 0.5, 0.1)
        region.last_seen = int(t)
        region.terminal = False
        region.terminal_count = 0
        region.protected = False
        child = self._new_region(
            node_id, right, terminal=False, seed=False,
        )
        child.count = right_count
        child.total = right * float(right_count)
        child.total_sq = (
            variance + right * right
        ) * float(right_count)
        child.error = float(region.error)
        child.recent = max(recent * 0.5, 0.1)
        child.last_seen = int(t)
        self.splits += 1
        self._last_split[int(node_id)] = int(t)
        return True

    def _merge_regions(
        self, node_id: int, first: NodeRegion, second: NodeRegion, t: int,
    ) -> None:
        if first.protected:
            survivor, other = first, second
        elif second.protected:
            survivor, other = second, first
        else:
            survivor, other = (
                (first, second)
                if self._utility(first, t) >= self._utility(second, t)
                else (second, first)
            )
        survivor_count = int(survivor.count)
        other_count = int(other.count)
        total_count = survivor_count + other_count
        if total_count <= 0:
            return
        if survivor.total is None:
            survivor.total = np.zeros_like(survivor.center)
        if survivor.total_sq is None:
            survivor.total_sq = np.zeros_like(survivor.center)
        if other.total is not None:
            survivor.total = survivor.total + other.total
        if other.total_sq is not None:
            survivor.total_sq = survivor.total_sq + other.total_sq
        survivor.count = total_count
        survivor.error = (
            float(survivor.error) * float(survivor_count)
            + float(other.error) * float(other_count)
        ) / float(total_count)
        survivor.recent = (
            self._decayed_recent(survivor, t)
            + self._decayed_recent(other, t)
        )
        survivor.last_seen = int(t)
        survivor.terminal = bool(survivor.terminal or other.terminal)
        survivor.terminal_count += int(other.terminal_count)
        survivor.last_terminal = max(
            int(survivor.last_terminal), int(other.last_terminal),
        )
        if not survivor.protected:
            survivor.center = survivor.total / float(total_count)
        self.regions[int(node_id)].remove(other)
        self.merges += 1

    def _merge_close(self, node_id: int, t: int) -> None:
        if self.merge_distance <= 0.0:
            return
        regions = self.regions[int(node_id)]
        while len(regions) > 1:
            best = None
            best_distance = np.inf
            for index, first in enumerate(regions):
                for second in regions[index + 1:]:
                    distance = float(np.linalg.norm(
                        first.center - second.center
                    ))
                    if distance < best_distance:
                        best = (first, second)
                        best_distance = distance
            if best is None or best_distance > self.merge_distance:
                return
            self._merge_regions(node_id, best[0], best[1], t)

    def _victim(self, node_id: int, t: int, exclude=None):
        candidates = [
            region for region in self.regions[int(node_id)]
            if not region.protected and region is not exclude
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda region: self._utility(region, t))

    def _release_terminal(self, node_id: int, t: int):
        protected = [
            region for region in self.regions[int(node_id)]
            if region.protected
        ]
        if not protected:
            return None
        expired = [
            region for region in protected
            if int(t) - int(region.last_terminal) > self.terminal_ttl
        ]
        if expired:
            victim = min(
                expired, key=lambda region: self._utility(region, t),
            )
        else:
            candidates = [
                region for region in protected
                if (
                    region.terminal_count / float(max(region.count, 1))
                    < self.terminal_min_rate
                )
            ]
            if not candidates:
                return None
            victim = min(
                candidates,
                key=lambda region: (
                    region.terminal_count
                    / float(max(region.count, 1))
                ),
            )
        victim.protected = False
        if victim.total is not None and victim.count > 0:
            victim.center = victim.total / float(victim.count)
        self.terminal_releases += 1
        return victim

    def _refresh_terminal_protection(
        self, node_id: int, region: NodeRegion, t: int,
    ) -> None:
        if self.max_terminal <= 0:
            return
        regions = self.regions[int(node_id)]
        for item in [
            candidate for candidate in regions if candidate.protected
        ]:
            if int(t) - int(item.last_terminal) > self.terminal_ttl:
                item.protected = False
                if item.total is not None and item.count > 0:
                    item.center = item.total / float(item.count)
                self.terminal_releases += 1
        protected = [
            candidate for candidate in regions if candidate.protected
        ]
        if region.protected:
            return
        rate = region.terminal_count / float(max(region.count, 1))
        if (
            region.terminal_count < self.terminal_min_hits
            or rate < self.terminal_min_rate
        ):
            return
        if len(protected) < self.max_terminal:
            region.protected = True
            return
        victim = min(
            protected,
            key=lambda candidate: (
                candidate.terminal_count
                / float(max(candidate.count, 1))
            ),
        )
        victim_rate = victim.terminal_count / float(max(victim.count, 1))
        if rate > victim_rate:
            victim.protected = False
            if victim.total is not None and victim.count > 0:
                victim.center = victim.total / float(victim.count)
            self.terminal_releases += 1
            region.protected = True

    def _update_region(
        self, node_id: int, region: NodeRegion, local: np.ndarray,
        error: float, terminal: bool, t: int,
    ) -> None:
        if int(region.last_seen) < int(t):
            region.recent *= (
                self.recency_decay ** (int(t) - int(region.last_seen))
            )
        region.recent += 1.0
        region.last_seen = int(t)
        region.count += 1
        if region.total is None:
            region.total = np.zeros_like(local)
        if region.total_sq is None:
            region.total_sq = np.zeros_like(local)
        region.total += local
        region.total_sq += local * local
        if not region.protected:
            region.center = region.total / float(region.count)
        region.error = (
            (1.0 - self.error_rate) * float(region.error)
            + self.error_rate * float(error)
        )
        if terminal:
            self.terminal_hits += 1
            region.terminal_count += 1
            region.last_terminal = int(t)
            region.terminal = True
            self._refresh_terminal_protection(node_id, region, t)

    def _spawn_region(
        self, node_id: int, local: np.ndarray, error: float,
        terminal: bool, t: int,
    ) -> NodeRegion:
        region = self._new_region(
            node_id, local, terminal=bool(terminal), seed=True,
        )
        region.error = float(error)
        if terminal:
            self.terminal_hits += 1
            region.terminal_count = 1
            region.last_terminal = int(t)
            self._refresh_terminal_protection(node_id, region, t)
        return region

    def _should_birth(
        self, node_id: int, nearest: NodeRegion, distance: float,
        error: float, t: int,
    ) -> bool:
        if nearest.count < self.min_count:
            return False
        if int(t) - int(self._last_birth[int(node_id)]) < (
            self.birth_cooldown
        ):
            return False
        novelty = float(distance) / self.birth_distance
        error_score = float(error) / self.birth_error
        return bool(
            novelty >= 1.0
            or (novelty >= 0.5 and error_score >= 1.0)
        )

    def _prune_region(self, node_id: int, region: NodeRegion) -> None:
        self.regions[int(node_id)].remove(region)
        self.prunes += 1

    def _maybe_grow(
        self, node_id: int, local: np.ndarray, error: float,
        terminal: bool, t: int, nearest: NodeRegion, distance: float,
    ) -> None:
        regions = self.regions[int(node_id)]
        if len(regions) < self.max_per_node:
            candidate = self._best_split(node_id, t)
            if candidate is not None and self._split(
                node_id, candidate, t,
            ):
                return
            if self._should_birth(
                node_id, nearest, distance, error, t,
            ):
                self._spawn_region(
                    node_id, local, error, terminal, t,
                )
                self._last_birth[int(node_id)] = int(t)
            return

        candidate = self._best_split(node_id, t)
        if candidate is not None:
            victim = self._victim(node_id, t, exclude=candidate)
            if victim is None:
                victim = self._release_terminal(node_id, t)
            if victim is not None:
                self._prune_region(node_id, victim)
                if self._split(node_id, candidate, t):
                    return

        if not self._should_birth(
            node_id, nearest, distance, error, t,
        ):
            return
        victim = self._victim(node_id, t, exclude=nearest)
        if victim is None:
            victim = self._release_terminal(node_id, t)
        if victim is None:
            return
        self._prune_region(node_id, victim)
        self._spawn_region(node_id, local, error, terminal, t)
        self._last_birth[int(node_id)] = int(t)

    def _observe_adaptive(
        self, values: np.ndarray, errors: np.ndarray, terminal: bool,
    ) -> None:
        for node, error in zip(self.bank.nodes, errors):
            self._observations[node.id] += 1
            t = int(self._observations[node.id])
            local = values[node.slice]
            regions = self.regions[node.id]
            if not regions:
                self._spawn_region(
                    node.id, local, float(error), terminal, t,
                )
                continue
            nearest = min(
                regions,
                key=lambda item: float(np.linalg.norm(
                    item.center - local
                )),
            )
            distance = float(np.linalg.norm(nearest.center - local))
            self._update_region(
                node.id, nearest, local, float(error), terminal, t,
            )
            self._merge_close(node.id, t)
            regions = self.regions[node.id]
            if not regions:
                continue
            nearest = min(
                regions,
                key=lambda item: float(np.linalg.norm(
                    item.center - local
                )),
            )
            distance = float(np.linalg.norm(nearest.center - local))
            self._maybe_grow(
                node.id, local, float(error), terminal, t,
                nearest, distance,
            )

    def _terminal_count(self, node_id: int) -> int:
        return sum(
            int(item.terminal) for item in self.regions[int(node_id)]
        )

    def ensure_node(self, node_id: int) -> None:
        node_id = int(node_id)
        if node_id in self.regions:
            return
        self.regions[node_id] = []
        self._observations[node_id] = 0
        self._last_birth[node_id] = -10 ** 9
        self._last_split[node_id] = -10 ** 9

    def drop_node(self, node_id: int) -> None:
        node_id = int(node_id)
        self.regions.pop(node_id, None)
        self._observations.pop(node_id, None)
        self._last_birth.pop(node_id, None)
        self._last_split.pop(node_id, None)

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

    def _birth_score(
        self, distance: float, error: float,
    ) -> float:
        distance_score = distance / max(self.birth_distance, 1e-6)
        error_score = error / max(self.birth_error, 1e-6)
        return (
            0.5 * distance_score
            + 0.5 * error_score
        )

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
        # A real episode boundary is structural. Internal risk and the
        # sign of its reward must not create or protect observation regions.
        terminal = bool(signal is not None and signal.done)
        self._observe_inputs(state, terminal)
        if self.adaptive:
            self._observe_adaptive(
                values, errors, terminal,
            )
            return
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
                or self._birth_score(
                    distance, float(error),
                ) < 1.0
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

    def summary(self) -> Dict[str, object]:
        return {
            "region_births": int(self.births),
            "region_prunes": int(self.prunes),
            "splits": int(self.splits),
            "merges": int(self.merges),
            "terminal_releases": int(self.terminal_releases),
            "terminal_hits": int(self.terminal_hits),
            "terminal_protected": int(self.terminal_protected),
            "protected_terminal_regions": sum(
                int(item.protected)
                for items in self.regions.values()
                for item in items
            ),
            "regions": {
                node_id: len(items)
                for node_id, items in self.regions.items()
            },
            "terminal_regions": sum(
                int(item.terminal)
                for items in self.regions.values()
                for item in items
            ),
            "adaptive": bool(self.adaptive),
            "max_per_node": int(self.max_per_node),
            "max_terminal": int(self.max_terminal),
            "seen": int(len(self._seen)),
            "input_nodes": self.input_summary(),
        }


class NodeBank(_InputNodeSupport):
    """A fixed node layout plus node-aware state annotation.

    The bank validates that the slices are disjoint and cover the whole vector.
    A future ``SlotNodeBank`` can reuse the same ``annotate`` contract while
    changing the node set; components must never infer node semantics from the
    vector alone.

    Built-in input nodes (pain/value/risk by default) live in ``input_nodes``
    and carry runtime values through ``State.node_values``.  They are graph
    nodes with stable negative ids but no slice in ``φ``.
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
        region_adaptive: bool = False,
        region_options: dict | None = None,
        input_nodes: Sequence[InputNode] | None = None,
        circuit_field=False,
        circuit_gpu: bool = False,
    ):
        self.nodes: List[Node] = list(nodes)
        if not self.nodes:
            raise ValueError("NodeBank requires at least one node")
        self._validate_layout()
        self._init_input_nodes(input_nodes)
        self.dim = max(node.stop for node in self.nodes)
        self.node_ids = np.zeros(self.dim, dtype=int)
        self.observed_mask = np.zeros(self.dim, dtype=bool)
        for node in self.nodes:
            self.node_ids[node.slice] = node.id
            self.observed_mask[node.slice] = node.observed
        region_config = dict(
            max_per_node=max_per_node,
            max_terminal=max_terminal,
            birth_distance=birth_distance,
            birth_error=birth_error,
            min_count=min_count,
            birth_cooldown=birth_cooldown,
        )
        if region_options:
            region_config.update(region_options)
        self.region_bank = (
            NodeRegions(
                self,
                adaptive=bool(region_adaptive),
                **region_config,
            )
            if region_growth
            else None
        )
        if circuit_field is True:
            from .node_circuit import NodeCircuitField
            self.circuit_field = NodeCircuitField(
                len(self.feature_nodes), use_gpu=bool(circuit_gpu),
            )
        elif circuit_field:
            self.circuit_field = circuit_field
        else:
            self.circuit_field = None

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
            node_values=dict(state.node_values),
        )

    def observe_regions(self, state: State, node_error: np.ndarray,
                        signal: Signal | None = None, key=None) -> None:
        if self.region_bank is not None:
            self.region_bank.observe(state, node_error, signal, key=key)

    def reset_circuit(self) -> None:
        cf = getattr(self, "circuit_field", None)
        if cf is not None:
            cf.reset()

    def step_circuit(self, state_vec: np.ndarray, edge_bank=None) -> None:
        cf = getattr(self, "circuit_field", None)
        if cf is not None:
            cf.step(state_vec, self.feature_nodes, edge_bank=edge_bank)

    def adapt_circuit(self, node_errors: np.ndarray) -> None:
        cf = getattr(self, "circuit_field", None)
        if cf is not None:
            cf.adapt_rc(node_errors)

    def circuit_snapshot(self) -> np.ndarray | None:
        cf = getattr(self, "circuit_field", None)
        return cf.snapshot() if cf is not None else None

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
            "input_nodes": self.input_summary(),
        }
        if self.region_bank is not None:
            result["regions"] = self.region_bank.summary()
        return result

    @property
    def feature_nodes(self) -> List[Node]:
        """Slots used by fixed-width feature maps; legacy banks use nodes."""
        return self.nodes

    def node_for(self, coordinate: int) -> Node:
        coordinate = int(coordinate)
        if coordinate < 0 or coordinate >= self.dim:
            raise IndexError(coordinate)
        node_id = int(self.node_ids[coordinate])
        for node in self.nodes:
            if node.id == node_id:
                return node
        raise KeyError(node_id)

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


class SlotNodeBank(_InputNodeSupport):
    """A fixed-slot node layout with an active mask.

    The state dimension is fixed at ``max_nodes * slot_dim``.  A slot owns one
    contiguous slice forever; activating or deactivating a slot changes only
    the node masks, never the state dimension.  Inactive slots are zeroed by
    ``annotate`` so they cannot leak stale values into the world/value models.
    ``feature_nodes`` returns every slot (including inactive ones) so a
    fixed-width feature map keeps the same design matrix before and after
    growth.
    """

    def __init__(
        self,
        max_nodes: int,
        slot_dim: int = 1,
        active: int | Sequence[int] = 1,
        kinds: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
        region_growth: bool = False,
        region_adaptive: bool = False,
        region_options: dict | None = None,
        max_per_node: int = 8,
        max_terminal: int = 2,
        birth_distance: float = 0.5,
        birth_error: float = 0.05,
        min_count: int = 3,
        birth_cooldown: int = 4,
        input_nodes: Sequence[InputNode] | None = None,
        circuit_field=False,
        circuit_gpu: bool = False,
    ):
        self.max_nodes = max(int(max_nodes), 1)
        self.slot_dim = max(int(slot_dim), 1)
        self.dim = self.max_nodes * self.slot_dim
        if isinstance(active, int):
            active_set = set(range(max(int(active), 0)))
        else:
            active_set = {int(item) for item in active}
        if any(item < 0 or item >= self.max_nodes for item in active_set):
            raise ValueError("active slot out of range")
        all_kinds = list(kinds) if kinds is not None else []
        if len(all_kinds) < self.max_nodes:
            all_kinds.extend(
                ["latent"] * (self.max_nodes - len(all_kinds))
            )
        all_names = list(names) if names is not None else []
        if len(all_names) < self.max_nodes:
            all_names.extend(
                "slot%d" % index
                for index in range(len(all_names), self.max_nodes)
            )
        self.slots: List[Node] = []
        for index in range(self.max_nodes):
            kind = str(all_kinds[index])
            if kind not in ("observed", "latent", "derived", "event"):
                raise ValueError("unknown node kind: %s" % kind)
            observed = kind == "observed"
            self.slots.append(Node(
                id=index,
                name=str(all_names[index]),
                kind=kind,
                start=index * self.slot_dim,
                stop=(index + 1) * self.slot_dim,
                observed=observed,
                active=index in active_set,
            ))
        self.node_ids = np.full(self.dim, -1, dtype=int)
        self.active_mask = np.zeros(self.dim, dtype=bool)
        self.observed_mask = np.zeros(self.dim, dtype=bool)
        self._refresh_masks()
        self._candidate_stats: Dict[int, Dict[str, object]] = {}
        self._reset_candidate_stats()
        self._init_input_nodes(input_nodes)
        region_config = dict(
            max_per_node=max_per_node,
            max_terminal=max_terminal,
            birth_distance=birth_distance,
            birth_error=birth_error,
            min_count=min_count,
            birth_cooldown=birth_cooldown,
        )
        if region_options:
            region_config.update(region_options)
        self.region_bank = (
            NodeRegions(
                self,
                adaptive=bool(region_adaptive),
                **region_config,
            )
            if region_growth
            else None
        )
        if circuit_field is True:
            from .node_circuit import NodeCircuitField
            self.circuit_field = NodeCircuitField(
                len(self.feature_nodes), use_gpu=bool(circuit_gpu),
            )
        elif circuit_field:
            self.circuit_field = circuit_field
        else:
            self.circuit_field = None

    @property
    def nodes(self) -> List[Node]:
        return [node for node in self.slots if node.active]

    @property
    def feature_nodes(self) -> List[Node]:
        return list(self.slots)

    @property
    def active_count(self) -> int:
        return int(sum(int(node.active) for node in self.slots))

    def is_active(self, slot_id: int) -> bool:
        slot_id = int(slot_id)
        if slot_id < 0 or slot_id >= self.max_nodes:
            raise IndexError(slot_id)
        return bool(self.slots[slot_id].active)

    def _refresh_masks(self) -> None:
        self.node_ids = np.full(self.dim, -1, dtype=int)
        self.active_mask = np.zeros(self.dim, dtype=bool)
        self.observed_mask = np.zeros(self.dim, dtype=bool)
        for node in self.slots:
            if not node.active:
                continue
            self.node_ids[node.slice] = node.id
            self.active_mask[node.slice] = True
            self.observed_mask[node.slice] = bool(node.observed)

    def _empty_candidate(self) -> Dict[str, object]:
        return {
            "count": 0,
            "sum": np.zeros(self.slot_dim, dtype=float),
            "sum_sq": np.zeros(self.slot_dim, dtype=float),
            "diff_count": {},
            "diff_sum": {},
            "diff_sq": {},
        }

    def _reset_candidate_diffs(self) -> None:
        active = self.nodes
        for stats in self._candidate_stats.values():
            stats["diff_count"] = {node.id: 0 for node in active}
            stats["diff_sum"] = {
                node.id: np.zeros(self.slot_dim, dtype=float)
                for node in active
            }
            stats["diff_sq"] = {
                node.id: np.zeros(self.slot_dim, dtype=float)
                for node in active
            }

    def _reset_candidate_stats(self) -> None:
        self._candidate_stats = {
            node.id: self._empty_candidate()
            for node in self.slots if not node.active
        }
        self._reset_candidate_diffs()

    def candidate_stats(self) -> List[Dict[str, object]]:
        """Variance/redundancy statistics for every inactive slot."""
        active = self.nodes
        result = []
        for slot in self.slots:
            if slot.active:
                continue
            stats = self._candidate_stats.get(slot.id)
            if stats is None:
                continue
            count = int(stats["count"])
            if count <= 0:
                variance = np.zeros(self.slot_dim)
            else:
                mean = np.asarray(stats["sum"]) / float(count)
                variance = np.maximum(
                    np.asarray(stats["sum_sq"]) / float(count)
                    - mean * mean,
                    0.0,
                )
            diff_variance = []
            for node in active:
                diff_count = int(
                    stats["diff_count"].get(node.id, 0)
                )
                if diff_count <= 0:
                    continue
                diff_mean = (
                    np.asarray(stats["diff_sum"][node.id])
                    / float(diff_count)
                )
                diff_var = np.maximum(
                    np.asarray(stats["diff_sq"][node.id])
                    / float(diff_count)
                    - diff_mean * diff_mean,
                    0.0,
                )
                diff_variance.append(float(np.mean(diff_var)))
            min_diff = (
                min(diff_variance)
                if diff_variance
                else float(np.mean(variance))
            )
            result.append(dict(
                slot=int(slot.id),
                count=count,
                variance=float(np.mean(variance)),
                diff_variance=float(min_diff),
                score=float(
                    np.sqrt(max(float(np.mean(variance)), 0.0))
                    * np.sqrt(max(float(min_diff), 0.0))
                ),
            ))
        result.sort(key=lambda item: item["score"], reverse=True)
        return result

    def grow_best(
        self,
        min_count: int = 20,
        min_variance: float = 1e-4,
        min_diff: float = 1e-4,
        name: str | None = None,
        kind: str | None = None,
        observed: bool | None = None,
    ):
        for item in self.candidate_stats():
            if int(item["count"]) < int(min_count):
                continue
            if float(item["variance"]) < float(min_variance):
                continue
            if float(item["diff_variance"]) < float(min_diff):
                continue
            return self.activate(
                int(item["slot"]), name=name, kind=kind,
                observed=observed,
            )
        return None

    def activate(
        self,
        slot_id: int,
        name: str | None = None,
        kind: str | None = None,
        observed: bool | None = None,
    ) -> Node:
        slot_id = int(slot_id)
        if slot_id < 0 or slot_id >= self.max_nodes:
            raise IndexError(slot_id)
        current = self.slots[slot_id]
        if current.active:
            return current
        node_kind = str(kind) if kind is not None else current.kind
        if observed is None:
            node_observed = node_kind == "observed"
        else:
            node_observed = bool(observed)
        node = Node(
            id=slot_id,
            name=str(name) if name is not None else current.name,
            kind=node_kind,
            start=slot_id * self.slot_dim,
            stop=(slot_id + 1) * self.slot_dim,
            observed=node_observed,
            active=True,
        )
        self.slots[slot_id] = node
        self._refresh_masks()
        self._candidate_stats.pop(slot_id, None)
        self._reset_candidate_diffs()
        if self.region_bank is not None:
            self.region_bank.ensure_node(slot_id)
        return node

    @contextmanager
    def trial_activation(self, slots: Sequence[int]):
        """Expose a candidate layout without consuming its training statistics."""
        original_stats = self._candidate_stats
        self._candidate_stats = deepcopy(original_stats)
        activated = []
        try:
            for slot in slots:
                if not self.is_active(slot):
                    self.activate(slot)
                    activated.append(slot)
            yield
        finally:
            try:
                for slot in reversed(activated):
                    self.deactivate(slot)
            finally:
                self._candidate_stats = original_stats

    def deactivate(self, slot_id: int) -> bool:
        slot_id = int(slot_id)
        if slot_id < 0 or slot_id >= self.max_nodes:
            raise IndexError(slot_id)
        current = self.slots[slot_id]
        if not current.active:
            return False
        self.slots[slot_id] = Node(
            id=slot_id,
            name=current.name,
            kind=current.kind,
            start=current.start,
            stop=current.stop,
            observed=current.observed,
            active=False,
        )
        self._refresh_masks()
        self._candidate_stats[slot_id] = self._empty_candidate()
        self._reset_candidate_diffs()
        if self.region_bank is not None:
            self.region_bank.drop_node(slot_id)
        return True

    def grow(
        self,
        name: str | None = None,
        kind: str | None = None,
        observed: bool | None = None,
    ) -> Node | None:
        for node in self.slots:
            if not node.active:
                return self.activate(
                    node.id, name=name, kind=kind, observed=observed,
                )
        return None

    def annotate(self, state: State) -> State:
        """Attach masks to a state; this is side-effect free.

        Growth statistics are updated only through ``track_candidates`` so
        evaluation and imagined states cannot change what the growth policy
        sees.
        """
        if state.dim != self.dim:
            raise ValueError(
                "state dim %d does not match slot bank dim %d"
                % (state.dim, self.dim)
            )
        raw = state.as_array()
        vector = raw.copy()
        vector[~self.active_mask] = 0.0
        info = dict(state.info)
        info["_slot_raw"] = raw.copy()
        return State(
            vector,
            info=info,
            node_ids=self.node_ids.copy(),
            observed_mask=self.observed_mask.copy(),
            node_values=dict(state.node_values),
        )

    def track_candidates(self, state: State) -> None:
        """Update inactive-slot candidate statistics from a training state.

        This is the explicit training-data hook.  ``annotate`` never calls it,
        so evaluation rollouts and imagined states leave the growth proposal
        untouched.  The raw (pre-mask) vector is used; callers may pass either
        the annotated state or the pre-annotation state.
        """
        if state.dim != self.dim:
            raise ValueError(
                "state dim %d does not match slot bank dim %d"
                % (state.dim, self.dim)
            )
        raw = self.raw_vector(state)
        active = self.nodes
        for slot in self.slots:
            if slot.active:
                continue
            stats = self._candidate_stats.get(slot.id)
            if stats is None:
                continue
            values = raw[slot.slice]
            stats["count"] = int(stats["count"]) + 1
            stats["sum"] = np.asarray(stats["sum"]) + values
            stats["sum_sq"] = (
                np.asarray(stats["sum_sq"]) + values * values
            )
            for node in active:
                diff = values - raw[node.slice]
                stats["diff_count"][node.id] = (
                    int(stats["diff_count"].get(node.id, 0)) + 1
                )
                stats["diff_sum"][node.id] = (
                    np.asarray(stats["diff_sum"][node.id]) + diff
                )
                stats["diff_sq"][node.id] = (
                    np.asarray(stats["diff_sq"][node.id]) + diff * diff
                )

    def raw_vector(self, state: State) -> np.ndarray:
        """Return the pre-mask vector, including inactive slot values."""
        raw = state.info.get("_slot_raw")
        if raw is None:
            return state.as_array()
        raw = np.asarray(raw, dtype=float).reshape(-1)
        if raw.size != self.dim:
            return state.as_array()
        return raw

    def observe_regions(self, state: State, node_error: np.ndarray,
                        signal: Signal | None = None, key=None) -> None:
        if self.region_bank is not None:
            self.region_bank.observe(state, node_error, signal, key=key)

    def reset_circuit(self) -> None:
        cf = getattr(self, "circuit_field", None)
        if cf is not None:
            cf.reset()

    def step_circuit(self, state_vec: np.ndarray, edge_bank=None) -> None:
        cf = getattr(self, "circuit_field", None)
        if cf is not None:
            cf.step(state_vec, self.feature_nodes, edge_bank=edge_bank)

    def adapt_circuit(self, node_errors: np.ndarray) -> None:
        cf = getattr(self, "circuit_field", None)
        if cf is not None:
            cf.adapt_rc(node_errors)

    def circuit_snapshot(self) -> np.ndarray | None:
        cf = getattr(self, "circuit_field", None)
        return cf.snapshot() if cf is not None else None

    def errors(self, predicted: State, actual: State) -> np.ndarray:
        if predicted.dim != self.dim or actual.dim != self.dim:
            raise ValueError("predicted and actual states must match slot bank")
        nodes = self.nodes
        values = np.zeros(len(nodes), dtype=float)
        for index, node in enumerate(nodes):
            delta = (
                actual.as_array()[node.slice]
                - predicted.as_array()[node.slice]
            )
            values[index] = float(np.mean(np.abs(delta)))
        return values

    def node_for(self, coordinate: int) -> Node:
        coordinate = int(coordinate)
        if coordinate < 0 or coordinate >= self.dim:
            raise IndexError(coordinate)
        node_id = int(self.node_ids[coordinate])
        if node_id < 0:
            raise KeyError("inactive slot")
        return self.slots[node_id]

    def summary(self) -> Dict[str, object]:
        result = {
            "dim": self.dim,
            "max_nodes": self.max_nodes,
            "slot_dim": self.slot_dim,
            "nodes": self.active_count,
            "observed_dim": int(self.observed_mask.sum()),
            "latent_dim": int(
                (self.active_mask & ~self.observed_mask).sum()
            ),
            "layout": [
                dict(
                    id=node.id,
                    name=node.name,
                    kind=node.kind,
                    start=node.start,
                    stop=node.stop,
                    observed=node.observed,
                    active=node.active,
                )
                for node in self.slots
            ],
            "input_nodes": self.input_summary(),
        }
        if self.region_bank is not None:
            result["regions"] = self.region_bank.summary()
        return result
