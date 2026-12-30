"""Typed node edges with support, weight and uncertainty.

A node is a single-valued state factor; it does not contain a group of similar
nodes.  Relations between nodes live here:

    association   symmetric co-occurrence; not causal
    transition    directed state-to-state relation; optional action/lag
    action        transition conditioned on an action
    derivation    target is computed from the source
    membership    event/memory binds a member node

``support`` is the evidence count, ``weight`` is the type-specific strength
(normalized transition probability for transition/action, confidence for the
others), and ``uncertainty`` is a simple support-based confidence gap.  This is
deliberately a small reference bank, not a full probabilistic graph.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .types import Signal, State


EDGE_KINDS = (
    "association", "transition", "action", "derivation", "membership",
)


@dataclass
class Edge:
    source: int
    target: int
    kind: str
    action: Optional[int] = None
    lag: int = 0
    region: Optional[int] = None
    weight: float = 0.0
    support: int = 0
    uncertainty: float = 1.0
    sign: int = 1
    outcome: Dict[str, float] = field(default_factory=dict)
    mean_delta: Optional[np.ndarray] = None
    # Controlled program-graph overrides.  ``fixed_weight`` stores the
    # nonnegative magnitude; ``sign`` carries the effective direction.
    fixed_weight: Optional[float] = None
    program_created: bool = False
    host_sign: Optional[int] = None


class EdgeBank:
    """A small typed-edge store for node relations.

    Transition/action weights are normalized by the source's outgoing support,
    so a source with many possible targets does not give every target a
    confidence of one.  Association/derivation/membership weights use a support
    confidence ``support / (support + 1)``.
    """

    def __init__(
        self,
        max_edges: int = 20_000,
        seen_limit: int = 100_000,
        record_association: bool = True,
        record_transition: bool = True,
        record_action: bool = True,
        record_cross: bool = False,
        change_eps: float = 1e-8,
        input_change_eps: float = 0.1,
    ):
        self.edges: Dict[
            Tuple[int, int, str, Optional[int], int, Optional[int]], Edge
        ] = {}
        self.max_edges = max(int(max_edges), 1)
        self.seen_limit = max(int(seen_limit), 0)
        self.record_association = bool(record_association)
        self.record_transition = bool(record_transition)
        self.record_action = bool(record_action)
        self.record_cross = bool(record_cross)
        self.change_eps = max(float(change_eps), 0.0)
        self.input_change_eps = max(float(input_change_eps), 0.0)
        self._seen = set()
        self._seen_order = deque()
        self._groups: Dict[
            Tuple[int, str, Optional[int], int, Optional[int]], List[Edge]
        ] = {}
        # Program/control tombstones: stored edge object (if any) is restored
        # when the block is removed, preserving host-observed statistics.
        self._blocked: Dict[
            Tuple[int, int, str, Optional[int], int, Optional[int]],
            Optional[Edge],
        ] = {}

    @staticmethod
    def _key(source: int, target: int, kind: str,
             action: Optional[int], lag: int,
             region: Optional[int] = None):
        return (
            int(source), int(target), str(kind), action, int(lag), region,
        )

    @staticmethod
    def _group_key(
        edge: Edge,
    ) -> Tuple[int, str, Optional[int], int, Optional[int]]:
        return (
            int(edge.source), str(edge.kind), edge.action,
            int(edge.lag), edge.region,
        )

    def _group(self, edge: Edge) -> List[Edge]:
        return self._groups.get(self._group_key(edge), [])

    def _refresh(self, edge: Edge) -> None:
        if edge.kind in ("transition", "action"):
            group = self._group(edge)
            total = sum(
                max(item.support, 0)
                for item in group
                if getattr(item, "fixed_weight", None) is None
            )
            for item in group:
                fixed = getattr(item, "fixed_weight", None)
                if fixed is not None:
                    item.weight = float(fixed)
                    item.uncertainty = 0.0
                    continue
                item.uncertainty = 1.0 / (1.0 + float(item.support))
                item.weight = (
                    float(item.support) / float(total) if total > 0 else 0.0
                )
        else:
            fixed = getattr(edge, "fixed_weight", None)
            if fixed is not None:
                edge.weight = float(fixed)
                edge.uncertainty = 0.0
                return
            edge.uncertainty = 1.0 / (1.0 + float(edge.support))
            edge.weight = float(edge.support) / (1.0 + float(edge.support))

    def _evict_one(self, feedback_only=False) -> bool:
        if not self.edges:
            return False
        # Feedback annotations may use spare capacity, never displace
        # observational relationships or trigger their bulk pruning.
        victim = min(self.edges.values(), key=lambda e: (
            e.source >= 0 and e.target >= 0, e.support))
        if feedback_only and victim.source >= 0 and victim.target >= 0:
            return False
        key = self._key(
            victim.source, victim.target, victim.kind,
            victim.action, victim.lag, victim.region,
        )
        edge = self.edges.pop(key)
        group = self._groups.get(self._group_key(edge))
        if group is not None and edge in group:
            group.remove(edge)
        if group is not None and not group:
            self._groups.pop(self._group_key(edge), None)
        elif group:
            self._refresh(group[0])
        return True

    def observe(
        self,
        source: int,
        target: int,
        kind: str,
        action: Optional[int] = None,
        lag: int = 0,
        region: Optional[int] = None,
        amount: int = 1,
        outcome: Optional[Dict[str, float]] = None,
        delta: Optional[np.ndarray] = None,
        sign: int = 1,
    ) -> Edge:
        if kind not in EDGE_KINDS:
            raise ValueError("unknown edge kind: %s" % kind)
        key = self._key(source, target, kind, action, lag, region)
        if key in self._blocked:
            support = max(int(amount), 0)
            edge = Edge(
                source=int(source), target=int(target), kind=str(kind),
                action=action, lag=int(lag), region=region, sign=int(sign),
                support=support,
            )
            support_float = float(support)
            edge.uncertainty = 1.0 / (1.0 + support_float)
            if edge.kind in ("transition", "action"):
                edge.weight = 1.0 if support > 0 else 0.0
            else:
                edge.weight = support_float / (1.0 + support_float)
            return edge
        edge = self.edges.get(key)
        if edge is None:
            if len(self.edges) >= self.max_edges:
                self._evict_one(feedback_only=source < 0 or target < 0)
            edge = Edge(
                source=int(source), target=int(target), kind=str(kind),
                action=action, lag=int(lag), region=region, sign=int(sign),
            )
            if len(self.edges) < self.max_edges:
                self.edges[key] = edge
                self._groups.setdefault(self._group_key(edge), []).append(edge)
        edge.support += max(int(amount), 0)
        edge.sign = int(sign)
        if outcome:
            for name, value in outcome.items():
                previous = float(edge.outcome.get(name, 0.0))
                edge.outcome[name] = previous + (
                    float(value) - previous
                ) / float(max(edge.support, 1))
        if delta is not None:
            vector = np.asarray(delta, dtype=float).reshape(-1)
            if edge.mean_delta is None:
                edge.mean_delta = vector.copy()
            else:
                edge.mean_delta += (
                    vector - edge.mean_delta
                ) / float(max(edge.support, 1))
        if key in self.edges:
            self._refresh(edge)
        return edge

    def observe_association(self, first: int, second: int,
                            amount: int = 1) -> Edge:
        if int(first) == int(second):
            raise ValueError("association requires two distinct nodes")
        source, target = sorted((int(first), int(second)))
        return self.observe(
            source, target, "association", amount=amount,
        )

    def observe_transition(
        self, source: int, target: int, action: Optional[int] = None,
        lag: int = 1, outcome: Optional[Dict[str, float]] = None,
        delta: Optional[np.ndarray] = None, region: Optional[int] = None,
    ) -> Edge:
        kind = "action" if action is not None else "transition"
        return self.observe(
            source, target, kind, action=action, lag=lag, region=region,
            outcome=outcome, delta=delta,
        )

    def correct_transition(
        self, source: int, target: int, kind: str,
        action: Optional[int], lag: int, error: np.ndarray,
        rate: float, region: Optional[int] = None,
    ) -> Edge:
        """Apply an error-driven delta correction to one transition edge.

        This is the local counterpart of ``observe_transition``: support still
        counts evidence, but ``mean_delta`` follows the prediction error
        instead of the running average.  It is only called by the opt-in
        prediction-error loop.
        """
        edge = self.observe(
            source, target, kind, action=action, lag=lag, region=region,
            amount=0,
        )
        vector = np.asarray(error, dtype=float).reshape(-1)
        if edge.mean_delta is None or edge.mean_delta.size != vector.size:
            edge.mean_delta = np.zeros_like(vector)
        edge.mean_delta = (
            np.asarray(edge.mean_delta, dtype=float)
            + float(rate) * vector
        )
        edge.support += 1
        self._refresh(edge)
        return edge

    def observe_derivation(self, source: int, target: int,
                           amount: int = 1, sign: int = 1) -> Edge:
        return self.observe(
            source, target, "derivation", amount=amount, sign=sign,
        )

    def observe_membership(self, source: int, target: int,
                           amount: int = 1) -> Edge:
        return self.observe(
            source, target, "membership", amount=amount,
        )

    @staticmethod
    def _nearest_region(node_bank, node, local: np.ndarray):
        region_bank = getattr(node_bank, "region_bank", None)
        if region_bank is None:
            return None
        regions = region_bank.regions.get(node.id, [])
        if not regions:
            return None
        nearest = min(
            regions,
            key=lambda region: float(np.linalg.norm(region.center - local)),
        )
        return int(nearest.id)

    def observe_state_transition(
        self,
        node_bank,
        state: State,
        next_state: State,
        action: int,
        signal: Signal,
        key=None,
        *,
        associations_only: bool = False,
    ) -> None:
        """Record co-change even when the local learner owns the delta updates."""
        if associations_only and not self.record_association:
            return
        if key is not None and self.seen_limit > 0:
            if key in self._seen:
                return
            self._seen.add(key)
            self._seen_order.append(key)
            while len(self._seen) > self.seen_limit:
                old = self._seen_order.popleft()
                self._seen.discard(old)
        values = state.as_array()
        next_values = next_state.as_array()
        input_values = dict(getattr(state, "node_values", {}))
        next_input_values = dict(getattr(next_state, "node_values", {}))
        input_nodes = list(getattr(node_bank, "input_nodes", ()))
        outcome = {
            "pain": float(signal.pain),
            "dopamine": float(signal.dopamine),
        }
        source_regions = {} if associations_only else {
            node.id: self._nearest_region(
                node_bank, node, values[node.slice],
            )
            for node in node_bank.nodes
        }
        changed = []
        for node in node_bank.nodes:
            delta = next_values[node.slice] - values[node.slice]
            if float(np.linalg.norm(delta)) <= self.change_eps:
                continue
            changed.append(int(node.id))
            if associations_only:
                continue
            region = source_regions[node.id]
            if self.record_action:
                self.observe_transition(
                    node.id, node.id, action=int(action), lag=1,
                    outcome=outcome, delta=delta, region=region,
                )
            if self.record_transition:
                self.observe_transition(
                    node.id, node.id, action=None, lag=1,
                    outcome=outcome, delta=delta, region=region,
                )
            if self.record_cross and self.record_action:
                for source in node_bank.nodes:
                    if source.id == node.id:
                        continue
                    self.observe_transition(
                        source.id, node.id, action=int(action), lag=1,
                        region=source_regions[source.id],
                        outcome=outcome, delta=delta,
                    )

        changed_inputs = []
        input_pressure = 0.0
        for input_node in input_nodes:
            if getattr(input_node, "internal_only", False):
                continue
            before = float(input_values.get(input_node.id, 0.0))
            after = float(next_input_values.get(input_node.id, before))
            if input_node.name in ("pain", "risk"):
                input_pressure = max(input_pressure, abs(after))
            delta_value = after - before
            if abs(delta_value) <= self.input_change_eps:
                continue
            changed_inputs.append(int(input_node.id))
            if associations_only:
                continue
            delta = np.asarray([delta_value], dtype=float)
            if self.record_action:
                self.observe_transition(
                    input_node.id, input_node.id, action=int(action),
                    lag=1, outcome=outcome, delta=delta,
                )
            if self.record_transition:
                self.observe_transition(
                    input_node.id, input_node.id, action=None, lag=1,
                    outcome=outcome, delta=delta,
                )

        if self.record_association:
            changed_all = list(changed) + changed_inputs
            for index, first in enumerate(changed_all):
                for second in changed_all[index + 1:]:
                    self.observe_association(first, second)
            if input_pressure >= 0.5 and changed_inputs:
                observed = [
                    int(node.id) for node in node_bank.nodes
                    if node.observed
                ]
                for input_id in changed_inputs:
                    for node_id in observed:
                        # A co-change above already counted this fact.
                        if node_id != input_id and node_id not in changed:
                            self.observe_association(input_id, node_id)

    def directed_links(self):
        """Read a symmetric association both ways without duplicating evidence.

        The canonical ordering of an association is only its storage key.
        For all other edge types the stored order is meaningful.
        """
        for edge in self.edges.values():
            if edge.support <= 0:
                continue
            yield edge.source, edge.target, edge
            if edge.kind == "association" and edge.source != edge.target:
                yield edge.target, edge.source, edge

    @staticmethod
    def _explicit_node(value, name: str) -> int:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be an integer node id")
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(f"{name} must be an integer node id") from exc

    def _explicit_key(self, source, target, kind, action=None, lag=0, region=None):
        source = self._explicit_node(source, "source")
        target = self._explicit_node(target, "target")
        if kind not in EDGE_KINDS:
            raise ValueError("unknown edge kind: %s" % kind)
        if kind == "association" and source != target and source > target:
            source, target = target, source
        action = None if action is None else int(action)
        lag = int(lag)
        region = None if region is None else int(region)
        return self._key(source, target, kind, action, lag, region), (
            source, target, kind, action, lag, region,
        )

    def set_explicit_edge(
        self,
        source: int,
        target: int,
        kind: str,
        weight: float,
        *,
        action: Optional[int] = None,
        lag: int = 0,
        region: Optional[int] = None,
    ) -> Edge:
        """Set a controlled program weight override on an edge.

        The override is independent of support-based normalization and is
        visible to all EdgeBank readers through the normal Edge object.  A
        tombstone on the same key is lifted and the saved host edge restored
        before applying the override.
        """
        key, parts = self._explicit_key(
            source, target, kind, action=action, lag=lag, region=region,
        )
        source, target, kind, action, lag, region = parts
        if isinstance(weight, (bool, np.bool_)) or type(weight) not in (
            int, float, np.integer, np.floating,
        ):
            raise ValueError("explicit edge weight must be finite numeric")
        number = float(weight)
        if not np.isfinite(number):
            raise ValueError("explicit edge weight must be finite")
        sign = -1 if number < 0.0 else 1
        magnitude = abs(number)
        restored = None
        if key in self._blocked:
            restored = self._blocked.pop(key)
        edge = self.edges.get(key)
        if edge is None and restored is not None:
            if len(self.edges) >= self.max_edges:
                self._evict_one()
            if len(self.edges) < self.max_edges:
                edge = restored
                self.edges[key] = edge
                self._groups.setdefault(self._group_key(edge), []).append(edge)
        if edge is None:
            if len(self.edges) >= self.max_edges:
                self._evict_one()
            edge = Edge(
                source=source, target=target, kind=kind,
                action=action, lag=lag, region=region,
                support=1, sign=sign, fixed_weight=magnitude,
                program_created=True,
            )
            if len(self.edges) < self.max_edges:
                self.edges[key] = edge
                self._groups.setdefault(self._group_key(edge), []).append(edge)
            self._refresh(edge)
            return edge
        if (
            getattr(edge, "fixed_weight", None) is None
            and getattr(edge, "host_sign", None) is None
        ):
            edge.host_sign = int(edge.sign)
        edge.fixed_weight = magnitude
        edge.sign = sign
        edge.support = max(1, int(edge.support))
        group = self._group(edge)
        if edge not in group:
            group.append(edge)
            self._groups[self._group_key(edge)] = group
        self._refresh(edge)
        return edge

    def block_explicit_edge(
        self,
        source: int,
        target: int,
        kind: str,
        *,
        action: Optional[int] = None,
        lag: int = 0,
        region: Optional[int] = None,
    ) -> bool:
        """Hide an edge with a controlled tombstone, saving it for restore."""
        key, _ = self._explicit_key(
            source, target, kind, action=action, lag=lag, region=region,
        )
        if key in self._blocked:
            return False
        edge = self.edges.pop(key, None)
        if edge is not None:
            group = self._group(edge)
            if edge in group:
                group.remove(edge)
            if group:
                self._refresh(group[0])
            else:
                self._groups.pop(self._group_key(edge), None)
        while len(self._blocked) >= max(int(self.max_edges), 1):
            oldest = next(iter(self._blocked))
            self._blocked.pop(oldest, None)
        self._blocked[key] = edge
        return True

    def unblock_edge(
        self,
        source: int,
        target: int,
        kind: str,
        *,
        action: Optional[int] = None,
        lag: int = 0,
        region: Optional[int] = None,
    ) -> bool:
        key, _ = self._explicit_key(
            source, target, kind, action=action, lag=lag, region=region,
        )
        if key not in self._blocked:
            return False
        saved = self._blocked.pop(key)
        if saved is not None and key not in self.edges:
            if len(self.edges) >= self.max_edges:
                self._evict_one()
            if len(self.edges) < self.max_edges:
                self.edges[key] = saved
                self._groups.setdefault(self._group_key(saved), []).append(saved)
                self._refresh(saved)
        return True

    def clear_explicit_edge(
        self,
        source: int,
        target: int,
        kind: str,
        *,
        action: Optional[int] = None,
        lag: int = 0,
        region: Optional[int] = None,
    ) -> bool:
        """Remove a program override, restoring host evidence if present."""
        key, _ = self._explicit_key(
            source, target, kind, action=action, lag=lag, region=region,
        )
        edge = self.edges.get(key)
        if edge is None or getattr(edge, "fixed_weight", None) is None:
            return False
        if getattr(edge, "program_created", False):
            self.edges.pop(key, None)
            group = self._group(edge)
            if edge in group:
                group.remove(edge)
            if group:
                self._refresh(group[0])
            else:
                self._groups.pop(self._group_key(edge), None)
        else:
            edge.fixed_weight = None
            if getattr(edge, "host_sign", None) is not None:
                edge.sign = int(edge.host_sign)
                edge.host_sign = None
            self._refresh(edge)
        return True

    def edges_of(self, kind: Optional[str] = None,
                 source: Optional[int] = None,
                 target: Optional[int] = None,
                 action: Optional[int] = None,
                 region: Optional[int] = None) -> List[Edge]:
        result = []
        for edge in self.edges.values():
            if kind is not None and edge.kind != kind:
                continue
            if source is not None and edge.source != int(source):
                continue
            if target is not None and edge.target != int(target):
                continue
            if action is not None and edge.action != int(action):
                continue
            if region is not None and edge.region != int(region):
                continue
            result.append(edge)
        return result

    def reset(self) -> int:
        """Clear all edges and dedup state.

        ``System.fit`` can call this before re-encoding the replay so edge
        statistics are rebuilt from the current regions/world model instead of
        accumulating across drifting centers and model changes.
        """
        removed = len(self.edges)
        self.edges.clear()
        self._groups.clear()
        self._blocked.clear()
        self._seen.clear()
        self._seen_order.clear()
        return removed

    def retain_regions(self, live_region_ids) -> int:
        """Drop region-conditioned edges whose region no longer exists.

        Regions are pruned/replaced by ``NodeRegions``; edges that still point
        at a dead region can never be read by the planner and would otherwise
        accumulate in the feature statistics.  Edges without a region
        (association/derivation/membership) are untouched.
        """
        live = {int(item) for item in live_region_ids}
        victims = [
            key for key, edge in self.edges.items()
            if edge.region is not None and int(edge.region) not in live
        ]
        affected = set()
        for key in victims:
            edge = self.edges.pop(key)
            group_key = self._group_key(edge)
            group = self._groups.get(group_key)
            if group is not None and edge in group:
                group.remove(edge)
            if group is not None and not group:
                self._groups.pop(group_key, None)
            else:
                affected.add(group_key)
        for group_key in affected:
            group = self._groups.get(group_key, [])
            if group:
                self._refresh(group[0])
        return len(victims)

    def prune(self, min_support: int = 2) -> int:
        """Retain relationships by support, independent of outcome labels."""
        victims = []
        affected = set()
        for key, edge in self.edges.items():
            if edge.support >= int(min_support):
                continue
            victims.append(key)
            affected.add(self._group_key(edge))
        for key in victims:
            edge = self.edges.pop(key)
            group = self._groups.get(self._group_key(edge))
            if group is not None and edge in group:
                group.remove(edge)
        for group_key in affected:
            group = self._groups.get(group_key, [])
            if group:
                self._refresh(group[0])
            else:
                self._groups.pop(group_key, None)
        return len(victims)

    def summary(self) -> Dict[str, object]:
        by_kind: Dict[str, int] = {}
        supports = []
        for edge in self.edges.values():
            by_kind[edge.kind] = by_kind.get(edge.kind, 0) + 1
            supports.append(edge.support)
        top = sorted(
            self.edges.values(),
            key=lambda item: (item.support, item.weight),
            reverse=True,
        )[:10]
        return {
            "edges": len(self.edges),
            "blocked": len(self._blocked),
            "max_edges": int(self.max_edges),
            "by_kind": by_kind,
            "mean_support": (
                float(np.mean(supports)) if supports else 0.0
            ),
            "mean_uncertainty": (
                float(np.mean([edge.uncertainty for edge in self.edges.values()]))
                if self.edges else 0.0
            ),
            "seen": int(len(self._seen)),
            "recording": {
                "association": self.record_association,
                "transition": self.record_transition,
                "action": self.record_action,
                "cross": self.record_cross,
            },
            "top": [
                dict(
                    source=edge.source,
                    target=edge.target,
                    kind=edge.kind,
                    action=edge.action,
                    lag=edge.lag,
                    region=edge.region,
                    support=edge.support,
                    weight=edge.weight,
                    uncertainty=edge.uncertainty,
                    mean_delta=(
                        None if edge.mean_delta is None
                        else edge.mean_delta.tolist()
                    ),
                )
                for edge in top
            ],
        }
