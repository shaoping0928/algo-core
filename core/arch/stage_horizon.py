"""Longer stages as coarser summaries, with a demand that outlives one replan.

A longer layer averages a wider window and may keep its factor demand across
several short replans. The short layer sees only the latest step and a smaller
budget. Both layers rank the same node factors. Only the window, the budget
and the lifetime change.

Local value and one-step lookahead score those same candidates and ignore the
carried demand. Nothing here is written into an edge bank or into System's
default action.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stage_feedback import WiringBelief


@dataclass(frozen=True)
class LayerSpec:
    """One search layer. The rank rule is shared; scope and lifetime are not."""

    level: int
    duration: int
    budget: int

    def __post_init__(self) -> None:
        if int(self.duration) < 1:
            raise ValueError("duration must be at least 1")
        if int(self.budget) < 0:
            raise ValueError("budget cannot be negative")
        object.__setattr__(self, "level", int(self.level))
        object.__setattr__(self, "duration", int(self.duration))
        object.__setattr__(self, "budget", int(self.budget))


@dataclass(frozen=True)
class OpenDemand:
    """An upper demand kept until it is met, expires, or feedback withdraws it."""

    stage_id: int
    factor_ids: tuple[int, ...]
    stage_value: float
    remaining: int

    def __post_init__(self) -> None:
        if not self.factor_ids:
            raise ValueError("a demand needs at least one factor")
        if len(set(self.factor_ids)) != len(self.factor_ids):
            raise ValueError("demand factors must be unique")
        if not np.isfinite(self.stage_value):
            raise ValueError("stage value must be finite")
        if int(self.remaining) < 0:
            raise ValueError("remaining replans cannot be negative")
        object.__setattr__(self, "stage_id", int(self.stage_id))
        object.__setattr__(self, "factor_ids", tuple(int(item) for item in self.factor_ids))
        object.__setattr__(self, "remaining", int(self.remaining))


@dataclass(frozen=True)
class Choice:
    """One fixed candidate at a short replan."""

    action: int
    local_value: float
    lookahead_value: float
    nodes: tuple[int, ...]
    stage_return: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.local_value) or not np.isfinite(self.lookahead_value):
            raise ValueError("choice values must be finite")
        if not np.isfinite(self.stage_return):
            raise ValueError("stage return must be finite")
        object.__setattr__(self, "action", int(self.action))
        object.__setattr__(self, "nodes", tuple(int(item) for item in self.nodes))


@dataclass(frozen=True)
class Roll:
    actions: tuple[int, ...]
    native_return: float
    reached: bool
    reranked: tuple[bool, ...]


@dataclass(frozen=True)
class HorizonReport:
    episodes: int
    local_return: float
    lookahead_return: float
    demand_return: float
    local_reached: float
    lookahead_reached: float
    demand_reached: float


def summarize(window: tuple[tuple[float, ...], ...], duration: int) -> tuple[float, ...]:
    """Mean of the last ``duration`` steps. Duration 1 is only the latest step."""
    if int(duration) < 1:
        raise ValueError("duration must be at least 1")
    if not window:
        raise ValueError("a summary needs at least one step")
    width = len(window[0])
    if width == 0 or any(len(step) != width for step in window):
        raise ValueError("steps in a window must share one width")
    chunk = np.asarray(window[-int(duration):], dtype=float)
    if not np.isfinite(chunk).all():
        raise ValueError("window values must be finite")
    return tuple(float(item) for item in chunk.mean(axis=0))


def _majority(labels: list[str]) -> str:
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    best = max(counts.values())
    return min(label for label, count in counts.items() if count == best)


def _nearest(summary: tuple[float, ...], rows: tuple[tuple[tuple[float, ...], str], ...]) -> str:
    distances = [
        float(sum(abs(left - right) for left, right in zip(summary, row[0])))
        for row in rows
    ]
    best = min(distances)
    tied = [
        row[1] for row, distance in zip(rows, distances)
        if distance <= best + 1e-9
    ]
    return _majority(tied)


def forecast_accuracy(
    train: tuple[tuple[tuple[float, ...], ...], ...],
    train_targets: tuple[str, ...],
    holdout: tuple[tuple[tuple[float, ...], ...], ...],
    holdout_targets: tuple[str, ...],
    duration: int,
) -> float:
    """Held-out accuracy of the next stage, read from a summary of ``duration``."""
    if len(train) != len(train_targets) or len(holdout) != len(holdout_targets):
        raise ValueError("each window needs one target")
    if not holdout:
        return 0.0
    rows = tuple(
        (summarize(window, duration), target)
        for window, target in zip(train, train_targets)
    )
    if not rows:
        return 0.0
    hits = 0
    for window, target in zip(holdout, holdout_targets):
        if _nearest(summarize(window, duration), rows) == target:
            hits += 1
    return hits / len(holdout)


def separating_instant(
    windows: tuple[tuple[tuple[float, ...], ...], ...],
    targets: tuple[str, ...],
    instant_ids: tuple[int, ...],
    duration: int,
    *,
    min_gap: float = 0.2,
) -> int | None:
    """The instant whose coarse mean best separates the next-stage labels."""
    if len(windows) != len(targets):
        raise ValueError("each window needs one target")
    if not windows:
        return None
    if len(instant_ids) != len(windows[0][0]):
        raise ValueError("instant ids must match the window width")
    groups: dict[str, list[tuple[float, ...]]] = {}
    for window, target in zip(windows, targets):
        groups.setdefault(target, []).append(summarize(window, duration))
    if len(groups) < 2:
        return None
    means = {
        label: np.mean(np.asarray(rows, dtype=float), axis=0)
        for label, rows in groups.items()
    }
    width = len(instant_ids)
    gaps = []
    for index in range(width):
        column = [float(row[index]) for row in means.values()]
        gaps.append(max(column) - min(column))
    best = int(np.argmax(gaps))
    if gaps[best] < float(min_gap):
        return None
    return int(instant_ids[best])


def demand_from_windows(
    windows: tuple[tuple[tuple[float, ...], ...], ...],
    targets: tuple[str, ...],
    instant_ids: tuple[int, ...],
    spec: LayerSpec,
    stage_id: int,
    stage_value: float,
    *,
    min_gap: float = 0.2,
) -> OpenDemand | None:
    """Open a demand only when a longer summary isolates a factor and budget remains."""
    if spec.budget < 1 or not np.isfinite(stage_value) or float(stage_value) <= 0.0:
        return None
    factor_id = separating_instant(
        windows, targets, instant_ids, spec.duration, min_gap=min_gap,
    )
    if factor_id is None:
        return None
    return OpenDemand(stage_id, (factor_id,), float(stage_value), spec.budget)


def demand_alive(demand: OpenDemand | None, belief: WiringBelief) -> bool:
    if demand is None or demand.remaining <= 0 or demand.stage_value <= 0.0:
        return False
    for factor_id in demand.factor_ids:
        found = belief.factor_of(demand.stage_id, factor_id)
        if found is not None and found.support > 0 and found.credit <= 0.0:
            return False
    return True


def advance_demand(
    demand: OpenDemand | None,
    nodes: tuple[int, ...],
    belief: WiringBelief,
) -> OpenDemand | None:
    """Keep the demand after one short replan, or drop it."""
    if not demand_alive(demand, belief):
        return None
    if all(factor_id in nodes for factor_id in demand.factor_ids):
        return None
    if demand.remaining <= 1:
        return None
    return OpenDemand(
        demand.stage_id, demand.factor_ids, demand.stage_value, demand.remaining - 1,
    )


def select(
    choices: tuple[Choice, ...],
    mode: str,
    demand: OpenDemand | None,
    belief: WiringBelief,
) -> Choice:
    """Rank one fixed candidate set. Demand does not add candidates."""
    if mode not in ("local", "lookahead", "demand"):
        raise ValueError("mode must be local, lookahead, or demand")
    if not choices:
        raise ValueError("a replan needs the fixed candidates")
    alive = mode == "demand" and demand_alive(demand, belief)

    def score(choice: Choice) -> float:
        if mode == "lookahead":
            return float(choice.lookahead_value)
        base = float(choice.local_value)
        if alive and all(factor_id in choice.nodes for factor_id in demand.factor_ids):
            return base + float(demand.stage_value)
        return base

    return max(choices, key=lambda choice: (score(choice), -choice.action))


def roll(
    steps: tuple[tuple[Choice, ...], ...],
    demand: OpenDemand | None,
    belief: WiringBelief,
    mode: str,
) -> Roll:
    """Replay one episode. Each step replans; an upper demand can survive them."""
    current = demand if mode == "demand" else None
    actions = []
    reranked = []
    native = 0.0
    for choices in steps:
        local = select(choices, "local", None, belief)
        chosen = select(choices, mode, current, belief)
        actions.append(chosen.action)
        reranked.append(chosen.action != local.action)
        native += float(chosen.stage_return)
        if mode == "demand":
            current = advance_demand(current, chosen.nodes, belief)
    return Roll(tuple(actions), native, native > 0.0, tuple(reranked))


def compare_policies(
    episodes: tuple[tuple[tuple[Choice, ...], ...], ...],
    demand: OpenDemand | None,
    belief: WiringBelief | None = None,
) -> HorizonReport:
    """Same episodes, same candidates. Local, one-step lookahead, and demand."""
    belief = belief if belief is not None else WiringBelief()
    if not episodes:
        return HorizonReport(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    totals = {"local": 0.0, "lookahead": 0.0, "demand": 0.0}
    reached = {"local": 0.0, "lookahead": 0.0, "demand": 0.0}
    for steps in episodes:
        for mode in totals:
            outcome = roll(steps, demand, belief, mode)
            totals[mode] += outcome.native_return
            reached[mode] += float(outcome.reached)
    count = len(episodes)
    return HorizonReport(
        count,
        totals["local"] / count,
        totals["lookahead"] / count,
        totals["demand"] / count,
        reached["local"] / count,
        reached["lookahead"] / count,
        reached["demand"] / count,
    )
