"""Read-only feature index and a single-layer forward/backward meeting.

Temporal links come from action and transition edges. Same-state associations
are kept as shadow composition candidates and are not used to move. The search
records a trace and, when the two fronts meet, a frame request. It does not
execute rules or write the edge bank.

Walking these edges backwards is not stage-factor demand. A high-value stage
passes value only when a predicted successor fills a missing transition
factor; that wiring lives in ``stage_demand.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rules import TransitionRequest
from .types import advance_action_history


FEATURE_KINDS = ("node", "coordinate", "edge", "rule")
TEMPORAL_KINDS = ("action", "transition")


@dataclass(frozen=True)
class FeatureId:
    """One stable feature and the record it was read from."""

    kind: str
    key: tuple
    provenance: str

    def __post_init__(self) -> None:
        if self.kind not in FEATURE_KINDS:
            raise ValueError("unknown feature kind: %s" % self.kind)
        if not self.provenance:
            raise ValueError("a feature needs a provenance")


@dataclass(frozen=True)
class TemporalLink:
    """An observed predecessor or successor. Weight is the edge probability."""

    source: FeatureId
    destination: FeatureId
    action: int | None
    support: int
    weight: float
    uncertainty: float

    @property
    def known(self) -> bool:
        return self.support > 0 and self.weight > 0.0


@dataclass(frozen=True)
class CompositionCandidate:
    """A same-state co-occurrence. It cannot be followed as a transition."""

    members: tuple[FeatureId, ...]
    support: int
    provenance: str = "association"


@dataclass(frozen=True)
class FrontierStep:
    feature: FeatureId
    probability: float
    steps: int
    history: tuple[float, ...]
    action: int | None


@dataclass(frozen=True)
class MeetingTrace:
    """One read-only search. Unknown relations stay out of the probability."""

    mode: str
    start: FeatureId
    goal: FeatureId
    forward: tuple[FrontierStep, ...]
    backward: tuple[FrontierStep, ...]
    meetings: tuple[FeatureId, ...]
    unknown: tuple[tuple[FeatureId, int | None], ...]
    confidence: float
    reached: bool
    request: TransitionRequest | None

    @property
    def unknown_mass(self) -> int:
        return len(self.unknown)


def node_feature(node_id: int, provenance: str = "edge_bank") -> FeatureId:
    return FeatureId("node", (int(node_id),), provenance)


def _node_of(edge_end: int, provenance: str) -> FeatureId:
    return node_feature(edge_end, provenance)


class FeatureGraph:
    """Successor and predecessor tables copied from an edge bank."""

    def __init__(
        self,
        links: tuple[TemporalLink, ...] = (),
        compositions: tuple[CompositionCandidate, ...] = (),
        width: int = 0,
    ):
        self.links = tuple(links)
        self.compositions = tuple(compositions)
        self.width = max(int(width), 0)
        self._out: dict[FeatureId, tuple[TemporalLink, ...]] = {}
        self._into: dict[FeatureId, tuple[TemporalLink, ...]] = {}
        for link in self.links:
            self._out.setdefault(link.source, ())
            self._out[link.source] = self._out[link.source] + (link,)
            self._into.setdefault(link.destination, ())
            self._into[link.destination] = self._into[link.destination] + (link,)

    @classmethod
    def from_edge_bank(cls, bank, *, provenance: str = "edge_bank", width: int = 0) -> "FeatureGraph":
        """Copy temporal edges. Associations become shadow compositions only."""
        links = []
        compositions = []
        for edge in bank.edges.values():
            if edge.kind in TEMPORAL_KINDS:
                links.append(TemporalLink(
                    _node_of(edge.source, provenance),
                    _node_of(edge.target, provenance),
                    None if edge.action is None else int(edge.action),
                    int(edge.support),
                    float(edge.weight),
                    float(edge.uncertainty),
                ))
            elif edge.kind == "association":
                compositions.append(CompositionCandidate(
                    (
                        _node_of(edge.source, provenance),
                        _node_of(edge.target, provenance),
                    ),
                    int(edge.support),
                ))
        return cls(tuple(links), tuple(compositions), width=width)

    def successors(
        self, feature: FeatureId, action: int | None = None, *, any_action: bool = False,
    ) -> tuple[TemporalLink, ...]:
        links = tuple(link for link in self._out.get(feature, ()) if link.known)
        if any_action:
            return links
        return tuple(link for link in links if link.action == action)

    def predecessors(self, feature: FeatureId) -> tuple[TemporalLink, ...]:
        return tuple(link for link in self._into.get(feature, ()) if link.known)

    def reversed(self) -> "FeatureGraph":
        """Swap each temporal edge. Support stays, but the observed direction does not."""
        links = tuple(
            TemporalLink(
                link.destination, link.source, link.action, link.support,
                link.weight, link.uncertainty,
            )
            for link in self.links
        )
        return FeatureGraph(links, self.compositions, width=self.width)


def _history_tuple(history: np.ndarray) -> tuple[float, ...]:
    return tuple(float(item) for item in np.asarray(history, dtype=float).reshape(-1))


def _expand_forward(
    graph: FeatureGraph, start: FeatureId, depth: int, max_history: int,
) -> tuple[dict[FeatureId, float], tuple[FrontierStep, ...], tuple]:
    best = {start: 1.0}
    steps = [FrontierStep(start, 1.0, 0, (), None)]
    frontier = [(start, 1.0, np.zeros(0, dtype=float), 0)]
    unknown = []
    for _ in range(max(int(depth), 0)):
        nxt = []
        for feature, probability, history, taken in frontier:
            links = graph.successors(feature, any_action=True)
            actions = {link.action for link in links}
            if not actions:
                unknown.append((feature, None))
                continue
            for action in sorted(actions, key=lambda item: -1 if item is None else item):
                chosen = graph.successors(feature, action)
                if not chosen:
                    unknown.append((feature, action))
                    continue
                updated = advance_action_history(
                    history, -1 if action is None else int(action), max_history,
                )
                recorded = _history_tuple(updated)
                for link in chosen:
                    probability_next = probability * link.weight
                    if probability_next <= best.get(link.destination, 0.0):
                        continue
                    best[link.destination] = probability_next
                    steps.append(FrontierStep(
                        link.destination, probability_next, taken + 1,
                        recorded, None if action is None else int(action),
                    ))
                    nxt.append((
                        link.destination, probability_next, updated, taken + 1,
                    ))
        frontier = nxt
    return best, tuple(steps), tuple(unknown)


def _expand_backward(
    graph: FeatureGraph, goal: FeatureId, depth: int,
) -> tuple[dict[FeatureId, float], tuple[FrontierStep, ...], tuple]:
    best = {goal: 1.0}
    steps = [FrontierStep(goal, 1.0, 0, (), None)]
    frontier = [(goal, 1.0)]
    unknown = []
    for _ in range(max(int(depth), 0)):
        nxt = []
        for feature, probability in frontier:
            links = graph.predecessors(feature)
            if not links:
                unknown.append((feature, None))
                continue
            for link in links:
                probability_next = probability * link.weight
                previous = best.get(link.source, 0.0)
                if probability_next > previous:
                    best[link.source] = probability_next
                steps.append(FrontierStep(
                    link.source, probability_next, 0, (), link.action,
                ))
                nxt.append((link.source, probability_next))
        frontier = nxt
    return best, tuple(steps), tuple(unknown)


def _request(graph: FeatureGraph, meetings: tuple[FeatureId, ...], depth: int):
    if graph.width <= 0 or not meetings:
        return None
    desired = np.zeros(graph.width, dtype=float)
    mask = np.zeros(graph.width, dtype=bool)
    for feature in meetings:
        if feature.kind != "node" or not feature.key:
            continue
        index = int(feature.key[0])
        if 0 <= index < graph.width:
            desired[index] = 1.0
            mask[index] = True
    if not mask.any():
        return None
    return TransitionRequest(0, desired=desired, desired_mask=mask, deadline=depth)


def meet(
    graph: FeatureGraph,
    start: FeatureId,
    goal: FeatureId,
    *,
    depth: int = 4,
    max_history: int = 4,
    mode: str = "both",
) -> MeetingTrace:
    """Meet the forward and backward fronts without writing or acting."""
    if mode not in ("forward", "backward", "both"):
        raise ValueError("mode must be forward, backward, or both")
    forward_best, forward_steps, forward_unknown = _expand_forward(
        graph, start, depth, max_history,
    )
    backward_best, backward_steps, backward_unknown = _expand_backward(
        graph, goal, depth,
    )
    if mode == "forward":
        meetings = (goal,) if goal in forward_best and goal != start else ()
        confidence = float(forward_best.get(goal, 0.0))
        unknown = forward_unknown
    elif mode == "backward":
        meetings = (start,) if start in backward_best and start != goal else ()
        confidence = float(backward_best.get(start, 0.0))
        unknown = backward_unknown
    else:
        shared = [
            feature for feature, probability in forward_best.items()
            if feature in backward_best and probability > 0.0
            and backward_best[feature] > 0.0
        ]
        meetings = tuple(sorted(shared, key=lambda item: (item.kind, item.key)))
        connected = goal in forward_best and start in backward_best
        confidence = float(forward_best[goal]) if connected else 0.0
        unknown = tuple(forward_unknown) + tuple(backward_unknown)
    reached = confidence > 0.0 and len(meetings) > 0
    return MeetingTrace(
        mode=mode,
        start=start,
        goal=goal,
        forward=forward_steps,
        backward=backward_steps,
        meetings=meetings,
        unknown=tuple(unknown),
        confidence=confidence if reached else 0.0,
        reached=reached,
        request=_request(graph, meetings, depth) if mode == "both" and reached else None,
    )
