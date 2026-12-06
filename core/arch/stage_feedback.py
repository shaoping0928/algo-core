"""Calibrate one wired stage demand from what was actually observed.

The running prediction is the stage value stored here. Its error is the
native return when the goal stage appears, otherwise zero. Each update is
scaled by a rate and clipped. The same delta is written onto the stage and
onto the factors that were wired to the committed action.

Credit stops there. An action that was not committed, a factor that was not
on that wiring, an imagined branch, and a censored outcome do not move the
belief. A censored outcome is unknown, so it is not stored as a failure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stage_demand import WRITABLE_ROLES, SAMPLE_ROLES, DemandTrace


@dataclass(frozen=True)
class GoalTrace:
    """One committed decision and the observation that followed it."""

    stage_id: int
    stage_value: float
    factor_ids: tuple[int, ...]
    committed_action: int
    predicted_nodes: tuple[int, ...]
    observed_nodes: tuple[int, ...]
    observed_stage: int | None
    native_return: float
    role: str = "commit"
    censored: bool = False

    def __post_init__(self) -> None:
        if self.role not in SAMPLE_ROLES:
            raise ValueError("unknown sample role: %s" % self.role)
        if not np.isfinite(self.stage_value) or not np.isfinite(self.native_return):
            raise ValueError("stage value and native return must be finite")
        object.__setattr__(self, "stage_id", int(self.stage_id))
        object.__setattr__(self, "committed_action", int(self.committed_action))
        object.__setattr__(
            self, "factor_ids", _unique_ints(self.factor_ids),
        )
        object.__setattr__(
            self, "predicted_nodes", tuple(int(item) for item in self.predicted_nodes),
        )
        object.__setattr__(
            self, "observed_nodes", tuple(int(item) for item in self.observed_nodes),
        )
        if self.observed_stage is not None:
            object.__setattr__(self, "observed_stage", int(self.observed_stage))


@dataclass(frozen=True)
class StageBelief:
    stage_id: int
    value: float
    support: int


@dataclass(frozen=True)
class FactorBelief:
    stage_id: int
    factor_id: int
    support: int
    appeared: int
    stage_hits: int
    credit: float


@dataclass(frozen=True)
class WiringBelief:
    """Stage values and the factors that are still allowed to carry them."""

    stages: tuple[StageBelief, ...] = ()
    factors: tuple[FactorBelief, ...] = ()

    def value_of(self, stage_id: int, default: float = 0.0) -> float:
        for stage in self.stages:
            if stage.stage_id == int(stage_id):
                return float(stage.value)
        return float(default)

    def factor_of(self, stage_id: int, factor_id: int) -> FactorBelief | None:
        for factor in self.factors:
            if factor.stage_id == int(stage_id) and factor.factor_id == int(factor_id):
                return factor
        return None

    def replace_stage(self, stage: StageBelief) -> "WiringBelief":
        kept = tuple(item for item in self.stages if item.stage_id != stage.stage_id)
        return WiringBelief(kept + (stage,), self.factors)

    def replace_factors(self, updates: tuple[FactorBelief, ...]) -> "WiringBelief":
        keys = {(item.stage_id, item.factor_id) for item in updates}
        kept = tuple(
            item for item in self.factors
            if (item.stage_id, item.factor_id) not in keys
        )
        return WiringBelief(self.stages, kept + updates)


@dataclass(frozen=True)
class CreditUpdate:
    applied: bool
    reason: str
    stage_id: int
    factor_ids: tuple[int, ...]
    predicted: float
    target: float
    error: float
    value_delta: float
    ignored_nodes: tuple[int, ...]


@dataclass(frozen=True)
class Candidate:
    action: int
    local_value: float
    nodes: tuple[int, ...]


def _unique_ints(values) -> tuple[int, ...]:
    found = []
    for item in values:
        item = int(item)
        if item not in found:
            found.append(item)
    return tuple(found)


def _check_step(rate: float, clip: float) -> None:
    if not np.isfinite(rate) or float(rate) <= 0.0 or float(rate) > 1.0:
        raise ValueError("rate must lie in (0, 1]")
    if not np.isfinite(clip) or float(clip) <= 0.0:
        raise ValueError("clip must be finite and positive")


def goal_from_demand(
    trace: DemandTrace,
    committed_action: int,
    observed_nodes: tuple[int, ...],
    observed_stage: int | None,
    native_return: float,
    *,
    role: str = "commit",
    censored: bool = False,
) -> GoalTrace:
    """Keep only the factors wired to the action that was actually committed."""
    committed_action = int(committed_action)
    factors = []
    for item in trace.wired:
        if item.action == committed_action and item.factor_id not in factors:
            factors.append(item.factor_id)
    predicted = ()
    for successor in trace.successors:
        if successor.action == committed_action:
            predicted = successor.nodes
            break
    return GoalTrace(
        trace.stage_id,
        float(trace.stage_value),
        tuple(factors),
        committed_action,
        predicted,
        observed_nodes,
        observed_stage,
        float(native_return),
        role,
        censored,
    )


def _blank_update(goal: GoalTrace, reason: str, predicted: float) -> CreditUpdate:
    return CreditUpdate(
        False, reason, goal.stage_id, (), predicted, 0.0, 0.0, 0.0, (),
    )


def _factor(belief: WiringBelief, stage_id: int, factor_id: int) -> FactorBelief:
    found = belief.factor_of(stage_id, factor_id)
    if found is not None:
        return found
    return FactorBelief(stage_id, factor_id, 0, 0, 0, 0.0)


def _stage(belief: WiringBelief, stage_id: int) -> StageBelief:
    for stage in belief.stages:
        if stage.stage_id == stage_id:
            return stage
    return StageBelief(stage_id, 0.0, 0)


def settle(
    belief: WiringBelief,
    goal: GoalTrace,
    *,
    rate: float = 0.5,
    clip: float = 1.0,
) -> tuple[WiringBelief, CreditUpdate]:
    """Apply one bounded update along the committed wiring, or leave it unchanged."""
    _check_step(rate, clip)
    rate = float(rate)
    clip = float(clip)
    predicted = belief.value_of(goal.stage_id)
    if goal.censored:
        return belief, _blank_update(goal, "censored", predicted)
    if goal.role not in WRITABLE_ROLES:
        return belief, _blank_update(goal, "unwritable", predicted)
    if not goal.factor_ids:
        return belief, _blank_update(goal, "unwired", predicted)

    observed = set(goal.observed_nodes)
    wired = set(goal.factor_ids)
    ignored = tuple(node for node in goal.observed_nodes if node not in wired)
    missing = tuple(factor_id for factor_id in goal.factor_ids if factor_id not in observed)
    if missing:
        updates = []
        for factor_id in goal.factor_ids:
            current = _factor(belief, goal.stage_id, factor_id)
            credit = current.credit
            if factor_id in missing:
                credit -= rate * clip
            updates.append(FactorBelief(
                goal.stage_id,
                factor_id,
                current.support + 1,
                current.appeared + int(factor_id in observed),
                current.stage_hits,
                credit,
            ))
        return belief.replace_factors(tuple(updates)), CreditUpdate(
            True, "factor_missing", goal.stage_id, missing,
            predicted, 0.0, 0.0, 0.0, ignored,
        )

    appeared = goal.observed_stage == goal.stage_id
    target = float(goal.native_return) if appeared else 0.0
    error = float(np.clip(target - predicted, -clip, clip))
    delta = rate * error
    stage = _stage(belief, goal.stage_id)
    updates = []
    for factor_id in goal.factor_ids:
        current = _factor(belief, goal.stage_id, factor_id)
        updates.append(FactorBelief(
            goal.stage_id,
            factor_id,
            current.support + 1,
            current.appeared + 1,
            current.stage_hits + int(appeared),
            current.credit + delta,
        ))
    updated = belief.replace_stage(StageBelief(
        goal.stage_id, stage.value + delta, stage.support + 1,
    )).replace_factors(tuple(updates))
    return updated, CreditUpdate(
        True, "commit", goal.stage_id, goal.factor_ids,
        predicted, target, error, delta, ignored,
    )


def settle_all(
    belief: WiringBelief,
    goals: tuple[GoalTrace, ...],
    *,
    rate: float = 0.5,
    clip: float = 1.0,
) -> WiringBelief:
    current = belief
    for goal in goals:
        current, _update = settle(current, goal, rate=rate, clip=clip)
    return current


def proposed_factors(belief: WiringBelief, stage_id: int) -> tuple[int, ...]:
    """Factors whose credit is still positive, in stored order."""
    return tuple(
        factor.factor_id
        for factor in belief.factors
        if factor.stage_id == int(stage_id) and factor.credit > 0.0
    )


def guided_action(
    belief: WiringBelief,
    stage_id: int,
    candidates: tuple[Candidate, ...],
) -> int:
    """Add the stage value only to successors that carry every proposed factor."""
    if not candidates:
        raise ValueError("guidance needs the fixed candidates")
    proposed = proposed_factors(belief, stage_id)
    bonus = belief.value_of(stage_id) if proposed and belief.value_of(stage_id) > 0.0 else 0.0

    def score(candidate: Candidate) -> float:
        if bonus and all(factor_id in candidate.nodes for factor_id in proposed):
            return float(candidate.local_value) + bonus
        return float(candidate.local_value)

    best = max(candidates, key=lambda item: (score(item), -item.action))
    return int(best.action)


def absolute_error(belief: WiringBelief, goals: tuple[GoalTrace, ...]) -> float:
    """Mean absolute error of the calibrated stage value on writable goals."""
    errors = []
    for goal in goals:
        if goal.censored or goal.role not in WRITABLE_ROLES or not goal.factor_ids:
            continue
        target = float(goal.native_return) if goal.observed_stage == goal.stage_id else 0.0
        errors.append(abs(belief.value_of(goal.stage_id) - target))
    if not errors:
        return 0.0
    return float(sum(errors) / len(errors))
