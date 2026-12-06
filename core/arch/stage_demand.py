"""Instant nodes, stage nodes, and one stage-transition demand.

An instant node is read from a slice of the current state. A stage node is a
homogeneous stretch cut by a key signal. A composition says which instant
nodes must hold together for a stage to be that stage. A stage link says which
of those nodes are required to enter it. Neither record is a temporal walk
over position edges.

``wire_factor_demand`` does not search for the factor and does not write a
bank. The caller supplies the successors a short-horizon model already
predicted. Stage value passes along a successor only when that successor
contains every still-missing factor that both the composition and the stage
link support. Dropping the factor, or moving it off the composition, leaves
nothing to pass.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


NODE_SCOPES = ("instant", "stage")
SAMPLE_ROLES = ("commit", "imagined", "reset", "terminal", "censored")
WRITABLE_ROLES = ("commit", "terminal")


@dataclass(frozen=True)
class ScopedNode:
    """One instant reading or one stage cut by a key signal."""

    node_id: int
    name: str
    scope: str
    state_start: int | None = None
    state_stop: int | None = None
    key_signal: str = ""
    provenance: str = "adapter"

    def __post_init__(self) -> None:
        if self.scope not in NODE_SCOPES:
            raise ValueError("unknown node scope: %s" % self.scope)
        if not self.name or not self.provenance:
            raise ValueError("a scoped node needs a name and a provenance")
        object.__setattr__(self, "node_id", int(self.node_id))
        if self.scope == "instant":
            start = self.state_start
            stop = self.state_stop
            if start is None or stop is None:
                raise ValueError("an instant node needs a state slice")
            if int(start) < 0 or int(stop) <= int(start):
                raise ValueError("instant slice must satisfy 0 <= start < stop")
            if self.key_signal:
                raise ValueError("an instant node is not cut by a stage signal")
            object.__setattr__(self, "state_start", int(start))
            object.__setattr__(self, "state_stop", int(stop))
        else:
            if not self.key_signal:
                raise ValueError("a stage node needs the signal that cuts it")
            if self.state_start is not None or self.state_stop is not None:
                raise ValueError("a stage node is not a coordinate slice")

    @property
    def instant(self) -> bool:
        return self.scope == "instant"


@dataclass(frozen=True)
class Composition:
    """Instant nodes that hold together and constitute one stage.

    This is a conjunction at one time. It is not a successor.
    """

    result: int
    members: tuple[int, ...]
    support: int
    confidence: float

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("a composition needs at least one instant member")
        if len(set(self.members)) != len(self.members):
            raise ValueError("composition members must be unique")
        _check_unit("composition confidence", self.confidence)
        _check_support(self.support)
        object.__setattr__(self, "result", int(self.result))
        object.__setattr__(self, "members", tuple(int(item) for item in self.members))
        object.__setattr__(self, "support", int(self.support))

    @property
    def known(self) -> bool:
        return self.support > 0 and self.confidence > 0.0


@dataclass(frozen=True)
class StageLink:
    """A stage entered from a previous stage when the listed factors hold.

    ``factors`` are instant nodes. An empty factor list is a transition with
    no extra demand. ``support == 0`` keeps the factor unknown.
    """

    source: int
    destination: int
    factors: tuple[int, ...]
    support: int
    weight: float
    uncertainty: float
    action: int | None = None

    def __post_init__(self) -> None:
        if len(set(self.factors)) != len(self.factors):
            raise ValueError("stage-link factors must be unique")
        _check_unit("stage-link weight", self.weight)
        _check_unit("stage-link uncertainty", self.uncertainty)
        _check_support(self.support)
        object.__setattr__(self, "source", int(self.source))
        object.__setattr__(self, "destination", int(self.destination))
        object.__setattr__(self, "factors", tuple(int(item) for item in self.factors))
        object.__setattr__(self, "support", int(self.support))
        if self.action is not None:
            object.__setattr__(self, "action", int(self.action))

    @property
    def confidence(self) -> float:
        return min(float(self.weight), 1.0 - float(self.uncertainty))

    @property
    def known(self) -> bool:
        return self.support > 0 and self.confidence > 0.0


@dataclass(frozen=True)
class Frame:
    """One step as an adapter saw it. The ledger does not interpret the task."""

    instant_ids: tuple[int, ...]
    key_signal: str
    role: str = "commit"
    dopamine: float = 0.0
    pain: float = 0.0
    done: bool = False
    vector: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.role not in SAMPLE_ROLES:
            raise ValueError("unknown sample role: %s" % self.role)
        object.__setattr__(
            self, "instant_ids", tuple(int(item) for item in self.instant_ids),
        )
        object.__setattr__(
            self, "vector", tuple(float(item) for item in self.vector),
        )


@dataclass(frozen=True)
class InstantReading:
    node_id: int
    start: int
    stop: int
    value: float | None


@dataclass(frozen=True)
class ActiveStep:
    """Nodes reproduced from one frame. ``cut`` is a stage boundary."""

    index: int
    instants: tuple[ScopedNode, ...]
    stage: ScopedNode | None
    key_signal: str
    cut: bool
    role: str
    writable: bool
    dopamine: float
    pain: float
    done: bool
    readings: tuple[InstantReading, ...]
    unknown_instants: tuple[int, ...]
    unknown_signal: bool


@dataclass(frozen=True)
class PredictedSuccessor:
    """A next state the short-horizon model already predicted for one action."""

    action: int
    nodes: tuple[int, ...]
    local_value: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.local_value):
            raise ValueError("local value must be finite")
        object.__setattr__(self, "action", int(self.action))
        object.__setattr__(self, "nodes", tuple(int(item) for item in self.nodes))


@dataclass(frozen=True)
class FactorDemand:
    """A factor still missing, supported by both a composition and a stage link."""

    factor_id: int
    support: int
    confidence: float
    evidence: str = "composition+transition"


@dataclass(frozen=True)
class WiredFactor:
    """A demanded factor present on one predicted successor.

    Stage value is stored once on the candidate score. Summing these rows
    would count the same passage again.
    """

    action: int
    factor_id: int
    stage_id: int


@dataclass(frozen=True)
class CandidateScore:
    action: int
    local_value: float
    value_passed: float
    candidate_value: float
    satisfied: bool
    unmet: tuple[int, ...]


@dataclass(frozen=True)
class DemandTrace:
    """What the backward demand asked for, and which successors received it."""

    stage_id: int
    stage_value: float
    required_factors: tuple[FactorDemand, ...]
    successors: tuple[PredictedSuccessor, ...]
    wired: tuple[WiredFactor, ...]
    unmet_factors: tuple[int, ...]
    unknown_factors: tuple[int, ...]
    scores: tuple[CandidateScore, ...]
    next_queries: tuple[int, ...]


def _check_unit(label: str, value: float) -> None:
    if not np.isfinite(value) or float(value) < 0.0 or float(value) > 1.0:
        raise ValueError("%s must lie in [0, 1]" % label)


def _check_support(support: int) -> None:
    if int(support) < 0:
        raise ValueError("support cannot be negative")


def _writable(role: str) -> bool:
    return role in WRITABLE_ROLES


class StageLedger:
    """Immutable instant nodes, stage nodes, compositions, and stage links."""

    def __init__(
        self,
        nodes: tuple[ScopedNode, ...] = (),
        compositions: tuple[Composition, ...] = (),
        links: tuple[StageLink, ...] = (),
    ):
        self.nodes = tuple(nodes)
        self.compositions = tuple(compositions)
        self.links = tuple(links)
        self._by_id: dict[int, ScopedNode] = {}
        self._by_signal: dict[str, ScopedNode] = {}
        for node in self.nodes:
            if node.node_id in self._by_id:
                raise ValueError("duplicate node id: %s" % node.node_id)
            self._by_id[node.node_id] = node
            if node.scope == "stage":
                if node.key_signal in self._by_signal:
                    raise ValueError("duplicate stage signal: %s" % node.key_signal)
                self._by_signal[node.key_signal] = node
        for composition in self.compositions:
            self._require_stage(composition.result, "composition result")
            for member in composition.members:
                self._require_instant(member, "composition member")
        for link in self.links:
            self._require_stage(link.source, "stage-link source")
            self._require_stage(link.destination, "stage-link destination")
            for factor in link.factors:
                self._require_instant(factor, "stage-link factor")

    def node(self, node_id: int) -> ScopedNode:
        try:
            return self._by_id[int(node_id)]
        except KeyError as exc:
            raise KeyError("unknown node id: %s" % node_id) from exc

    def stage_for_signal(self, key_signal: str) -> ScopedNode | None:
        return self._by_signal.get(key_signal)

    def without_factor(self, factor_id: int) -> "StageLedger":
        """Drop one factor from every stage link. Compositions stay."""
        factor_id = int(factor_id)
        links = tuple(
            StageLink(
                link.source,
                link.destination,
                tuple(item for item in link.factors if item != factor_id),
                link.support,
                link.weight,
                link.uncertainty,
                link.action,
            )
            for link in self.links
        )
        return StageLedger(self.nodes, self.compositions, links)

    def with_composition_members(
        self, stage_id: int, members: tuple[int, ...],
    ) -> "StageLedger":
        """Replace the members of one stage's compositions. Links stay."""
        stage_id = int(stage_id)
        self._require_stage(stage_id, "composition result")
        found = False
        updated = []
        for composition in self.compositions:
            if composition.result != stage_id:
                updated.append(composition)
                continue
            found = True
            updated.append(Composition(
                composition.result,
                tuple(int(item) for item in members),
                composition.support,
                composition.confidence,
            ))
        if not found:
            raise KeyError("stage has no composition: %s" % stage_id)
        return StageLedger(self.nodes, tuple(updated), self.links)

    def _require_stage(self, node_id: int, label: str) -> ScopedNode:
        node = self.node(node_id)
        if node.scope != "stage":
            raise ValueError("%s must be a stage node" % label)
        return node

    def _require_instant(self, node_id: int, label: str) -> ScopedNode:
        node = self.node(node_id)
        if node.scope != "instant":
            raise ValueError("%s must be an instant node" % label)
        return node


def replay_nodes(ledger: StageLedger, frames: tuple[Frame, ...]) -> tuple[ActiveStep, ...]:
    """Reproduce instant and stage nodes from a trajectory.

    A new key signal cuts a stage. Imagined, reset, and censored steps are
    not writable labels. The ledger is not modified.
    """
    steps = []
    previous = None
    for index, frame in enumerate(frames):
        instants = []
        unknown = []
        readings = []
        for node_id in frame.instant_ids:
            node = ledger._by_id.get(node_id)
            if node is None or not node.instant:
                unknown.append(node_id)
                continue
            instants.append(node)
            readings.append(_reading(node, frame.vector))
        stage = ledger.stage_for_signal(frame.key_signal)
        steps.append(ActiveStep(
            index=index,
            instants=tuple(instants),
            stage=stage,
            key_signal=frame.key_signal,
            cut=frame.key_signal != previous,
            role=frame.role,
            writable=_writable(frame.role),
            dopamine=float(frame.dopamine),
            pain=float(frame.pain),
            done=bool(frame.done),
            readings=tuple(readings),
            unknown_instants=tuple(unknown),
            unknown_signal=stage is None,
        ))
        previous = frame.key_signal
    return tuple(steps)


def _reading(node: ScopedNode, vector: tuple[float, ...]) -> InstantReading:
    if not vector:
        return InstantReading(node.node_id, node.state_start, node.state_stop, None)
    if node.state_stop > len(vector):
        raise ValueError(
            "state length %s does not cover instant node %s"
            % (len(vector), node.node_id)
        )
    chunk = vector[node.state_start:node.state_stop]
    return InstantReading(
        node.node_id, node.state_start, node.state_stop, float(np.mean(chunk)),
    )


def _named_on_links(ledger: StageLedger, stage_id: int) -> tuple[int, ...]:
    named = []
    for link in ledger.links:
        if link.destination != stage_id:
            continue
        for factor in link.factors:
            if factor not in named:
                named.append(factor)
    return tuple(named)


def _factor_evidence(
    ledger: StageLedger, stage_id: int, factor_id: int,
) -> tuple[int, float] | None:
    links = [
        link for link in ledger.links
        if link.known and link.destination == stage_id and factor_id in link.factors
    ]
    compositions = [
        item for item in ledger.compositions
        if item.known and item.result == stage_id and factor_id in item.members
    ]
    if not links or not compositions:
        return None
    link = max(links, key=lambda item: (item.support, item.confidence))
    composition = max(
        compositions, key=lambda item: (item.support, item.confidence),
    )
    support = min(link.support, composition.support)
    confidence = min(link.confidence, composition.confidence)
    if support <= 0 or confidence <= 0.0:
        return None
    return support, confidence


def wire_factor_demand(
    ledger: StageLedger,
    stage_id: int,
    stage_value: float,
    held: tuple[int, ...],
    successors: tuple[PredictedSuccessor, ...],
) -> DemandTrace:
    """Pass stage value only through successors that fill the missing factor.

    The factor has to be required by a known stage link and present in a known
    composition of that stage. Factors with no such pair stay unknown and pass
    nothing. Successors are used as given: this does not look for another
    state that would have contained the factor.
    """
    if not np.isfinite(stage_value):
        raise ValueError("stage value must be finite")
    stage = ledger.node(int(stage_id))
    if stage.scope != "stage":
        raise ValueError("demand starts from a stage node")
    present = {int(item) for item in held}
    for node_id in present:
        ledger._require_instant(node_id, "held node")
    for successor in successors:
        for node_id in successor.nodes:
            if node_id not in ledger._by_id:
                raise KeyError("unknown successor node: %s" % node_id)

    required = []
    unknown = []
    for factor_id in _named_on_links(ledger, stage.node_id):
        evidence = _factor_evidence(ledger, stage.node_id, factor_id)
        if evidence is None:
            unknown.append(factor_id)
            continue
        if factor_id in present:
            continue
        support, confidence = evidence
        required.append(FactorDemand(factor_id, support, confidence))
    required_ids = tuple(item.factor_id for item in required)
    scores = []
    wired = []
    reached = set()
    for successor in successors:
        have = set(successor.nodes)
        unmet = tuple(factor_id for factor_id in required_ids if factor_id not in have)
        satisfied = bool(required_ids) and not unmet
        value_passed = float(stage_value) if satisfied else 0.0
        reached.update(factor_id for factor_id in required_ids if factor_id in have)
        if satisfied:
            for factor_id in required_ids:
                wired.append(WiredFactor(
                    successor.action, factor_id, stage.node_id,
                ))
        scores.append(CandidateScore(
            action=successor.action,
            local_value=float(successor.local_value),
            value_passed=value_passed,
            candidate_value=float(successor.local_value) + value_passed,
            satisfied=satisfied,
            unmet=unmet,
        ))
    unmet_factors = tuple(
        factor_id for factor_id in required_ids if factor_id not in reached
    )
    return DemandTrace(
        stage_id=stage.node_id,
        stage_value=float(stage_value),
        required_factors=tuple(required),
        successors=tuple(successors),
        wired=tuple(wired),
        unmet_factors=unmet_factors,
        unknown_factors=tuple(unknown),
        scores=tuple(scores),
        next_queries=unmet_factors,
    )
