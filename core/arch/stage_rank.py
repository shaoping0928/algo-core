"""Shadow ranking of a fixed set of successors.

The short-horizon model has already named the candidate actions and their
next nodes. This layer only rescores them:

    local score     = local value - cost - risk
    shadow score    = local value + stage value - uncertainty - cost - risk

Stage value is added only when every demanded factor is on that successor
and, in recorded transitions, each of those factors raises the rate at which
the goal stage appears. An unsupported factor, or one that does not raise
that rate, leaves the order where the local score put it.

The result is a record. The committed action stays the local choice. Nothing
is written to an edge bank and nothing is sent to the environment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stage_demand import DemandTrace


@dataclass(frozen=True)
class ActionAccount:
    """Cost and risk of one already-proposed action."""

    action: int
    cost: float = 0.0
    risk: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "action", int(self.action))
        _check_penalty("cost", self.cost)
        _check_penalty("risk", self.risk)


@dataclass(frozen=True)
class TransitionCase:
    """One recorded passage, used only to test whether a factor lifts the stage."""

    factors: tuple[int, ...]
    reached: bool

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "factors", tuple(int(item) for item in self.factors),
        )


@dataclass(frozen=True)
class ActionOutcome:
    """What actually followed one candidate. Pairing reads this, it does not act."""

    action: int
    reached: bool
    cost: float
    risk: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "action", int(self.action))
        _check_penalty("outcome cost", self.cost)
        _check_penalty("outcome risk", self.risk)


@dataclass(frozen=True)
class Situation:
    """One offline decision with its evidence and its recorded outcomes."""

    trace: DemandTrace
    accounts: tuple[ActionAccount, ...]
    cases: tuple[TransitionCase, ...]
    outcomes: tuple[ActionOutcome, ...]


@dataclass(frozen=True)
class FactorLift:
    factor_id: int
    with_support: int
    without_support: int
    with_rate: float
    without_rate: float
    lifts: bool


@dataclass(frozen=True)
class ChoiceScore:
    action: int
    local_value: float
    value_passed: float
    uncertainty_cost: float
    cost: float
    risk: float
    local_score: float
    shadow_score: float
    local_rank: int
    shadow_rank: int
    successor_nodes: tuple[int, ...]


@dataclass(frozen=True)
class RankChange:
    """One action whose place changed, and the wired successor that explains it."""

    action: int
    local_rank: int
    shadow_rank: int
    stage_id: int
    factor_ids: tuple[int, ...]
    cause_action: int
    successor_nodes: tuple[int, ...]


@dataclass(frozen=True)
class ShadowDecision:
    """Both orders. ``committed_action`` is the local policy, not the shadow."""

    stage_id: int
    committed_action: int
    shadow_action: int
    changed: bool
    lifts: tuple[FactorLift, ...]
    scores: tuple[ChoiceScore, ...]
    changes: tuple[RankChange, ...]


@dataclass(frozen=True)
class PairedReport:
    """Same situations, local choice against the recorded shadow choice."""

    count: int
    reorders: int
    local_reached: float
    shadow_reached: float
    local_cost: float
    shadow_cost: float
    local_risk: float
    shadow_risk: float
    changes: tuple[RankChange, ...]


def _check_penalty(label: str, value: float) -> None:
    if not np.isfinite(value) or float(value) < 0.0:
        raise ValueError("%s must be finite and non-negative" % label)


def _rate(rows: list[TransitionCase]) -> float:
    if not rows:
        return 0.0
    return sum(bool(row.reached) for row in rows) / len(rows)


def factor_lift(
    cases: tuple[TransitionCase, ...],
    factor_id: int,
    min_support: int,
) -> FactorLift:
    """A factor lifts the stage only with support on both sides and a higher rate."""
    if min_support < 1:
        raise ValueError("min_support must be at least 1")
    factor_id = int(factor_id)
    present = [case for case in cases if factor_id in case.factors]
    absent = [case for case in cases if factor_id not in case.factors]
    with_rate = _rate(present)
    without_rate = _rate(absent)
    lifts = (
        len(present) >= min_support
        and len(absent) >= min_support
        and with_rate > without_rate
    )
    return FactorLift(
        factor_id, len(present), len(absent), with_rate, without_rate, lifts,
    )


def _confidence(trace: DemandTrace) -> float:
    if not trace.required_factors:
        return 0.0
    return min(float(item.confidence) for item in trace.required_factors)


def _accounts_for(trace: DemandTrace, accounts: tuple[ActionAccount, ...]):
    by_action = {}
    for account in accounts:
        if account.action in by_action:
            raise ValueError("duplicate account for action %s" % account.action)
        by_action[account.action] = account
    expected = [score.action for score in trace.scores]
    if len(set(expected)) != len(expected):
        raise ValueError("successor actions must be unique")
    missing = [action for action in expected if action not in by_action]
    extra = [action for action in by_action if action not in expected]
    if missing or extra:
        raise ValueError("accounts must match the fixed successors")
    return by_action


def _successor_nodes(trace: DemandTrace) -> dict[int, tuple[int, ...]]:
    return {
        successor.action: successor.nodes
        for successor in trace.successors
    }


def rank_situation(
    trace: DemandTrace,
    accounts: tuple[ActionAccount, ...],
    cases: tuple[TransitionCase, ...],
    *,
    min_support: int = 4,
) -> ShadowDecision:
    """Record the local order and the demand order. Do not commit the latter."""
    if not trace.scores:
        raise ValueError("ranking needs the fixed successors")
    by_account = _accounts_for(trace, accounts)
    lifts = tuple(
        factor_lift(cases, factor.factor_id, min_support)
        for factor in trace.required_factors
    )
    admit = bool(lifts) and all(item.lifts for item in lifts)
    confidence = _confidence(trace) if admit else 0.0
    nodes = _successor_nodes(trace)
    rows = []
    for score in trace.scores:
        account = by_account[score.action]
        if admit and score.value_passed > 0.0:
            passed = float(score.value_passed)
            uncertainty = passed * (1.0 - confidence)
        else:
            passed = 0.0
            uncertainty = 0.0
        local_score = float(score.local_value) - account.cost - account.risk
        shadow_score = local_score + passed - uncertainty
        rows.append(ChoiceScore(
            score.action,
            float(score.local_value),
            passed,
            uncertainty,
            account.cost,
            account.risk,
            local_score,
            shadow_score,
            0,
            0,
            nodes.get(score.action, ()),
        ))
    local_rank = _places(rows, lambda row: row.local_score)
    shadow_rank = _places(rows, lambda row: row.shadow_score)
    scored = tuple(
        ChoiceScore(
            row.action, row.local_value, row.value_passed, row.uncertainty_cost,
            row.cost, row.risk, row.local_score, row.shadow_score,
            local_rank[row.action], shadow_rank[row.action], row.successor_nodes,
        )
        for row in rows
    )
    changes = _changes(trace, scored, lifts)
    ordered = sorted(scored, key=lambda row: (row.local_rank, row.action))
    shadow_ordered = sorted(scored, key=lambda row: (row.shadow_rank, row.action))
    return ShadowDecision(
        trace.stage_id,
        ordered[0].action,
        shadow_ordered[0].action,
        ordered[0].action != shadow_ordered[0].action,
        lifts,
        scored,
        changes,
    )


def _places(rows: list[ChoiceScore], score_of) -> dict[int, int]:
    ordered = sorted(rows, key=lambda row: (-float(score_of(row)), row.action))
    return {row.action: index for index, row in enumerate(ordered)}


def _changes(
    trace: DemandTrace,
    rows: tuple[ChoiceScore, ...],
    lifts: tuple[FactorLift, ...],
) -> tuple[RankChange, ...]:
    gained = [row for row in rows if row.value_passed > row.uncertainty_cost]
    if not gained:
        return ()
    factor_ids = tuple(item.factor_id for item in lifts if item.lifts)
    changes = []
    for row in rows:
        if row.local_rank == row.shadow_rank:
            continue
        if row in gained:
            cause = row
        else:
            ahead = [
                item for item in gained if item.shadow_rank < row.shadow_rank
            ]
            if not ahead:
                raise ValueError("a rank change has no wired successor")
            cause = min(ahead, key=lambda item: (item.shadow_rank, item.action))
        changes.append(RankChange(
            row.action,
            row.local_rank,
            row.shadow_rank,
            trace.stage_id,
            factor_ids,
            cause.action,
            cause.successor_nodes,
        ))
    return tuple(sorted(changes, key=lambda item: item.action))


def _outcome_for(situation: Situation, action: int) -> ActionOutcome:
    matches = [item for item in situation.outcomes if item.action == action]
    if len(matches) != 1:
        raise ValueError("each compared action needs one recorded outcome")
    return matches[0]


def compare_paired(
    situations: tuple[Situation, ...],
    *,
    min_support: int = 4,
) -> PairedReport:
    """Pair the local choice with the shadow choice on recorded outcomes.

    This does not roll the environment. Both arms read the outcome already
    stored for that action.
    """
    if not situations:
        return PairedReport(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ())
    decisions = tuple(
        rank_situation(
            situation.trace, situation.accounts, situation.cases,
            min_support=min_support,
        )
        for situation in situations
    )
    local_reached = local_cost = local_risk = 0.0
    shadow_reached = shadow_cost = shadow_risk = 0.0
    changes = []
    reorders = 0
    for situation, decision in zip(situations, decisions):
        local = _outcome_for(situation, decision.committed_action)
        shadow = _outcome_for(situation, decision.shadow_action)
        local_reached += float(local.reached)
        local_cost += local.cost
        local_risk += local.risk
        shadow_reached += float(shadow.reached)
        shadow_cost += shadow.cost
        shadow_risk += shadow.risk
        if decision.changed:
            reorders += 1
        changes.extend(decision.changes)
    count = len(situations)
    return PairedReport(
        count,
        reorders,
        local_reached / count,
        shadow_reached / count,
        local_cost / count,
        shadow_cost / count,
        local_risk / count,
        shadow_risk / count,
        tuple(changes),
    )
