"""Wire a stage demand onto an existing planner.

The inner planner still scores the short horizon. The world model predicts
one next state per candidate action. Stage value is added only when that
prediction fills the missing factor and the factor's lift over the base rate
is known and positive. The same demand is kept across calls until the factor
is observed, the budget runs out, or it is withdrawn.

Censored visits are not stored. Unchosen actions are not given visits.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log

import numpy as np

from .stage_feedback import WiringBelief
from .stage_horizon import OpenDemand, advance_demand, demand_alive
from .types import Plan, State, advance_action_history


@dataclass(frozen=True)
class StageVisit:
    """One committed stage passage. Censored rows stay out of the estimates."""

    episode: int
    stage_id: int
    factor_ids: tuple[int, ...]
    reached: bool
    duration: int
    native_return: float
    terminal: bool
    censored: bool = False
    next_stage: int | None = None

    def __post_init__(self) -> None:
        if int(self.duration) < 0:
            raise ValueError("duration cannot be negative")
        if not np.isfinite(self.native_return):
            raise ValueError("native return must be finite")
        object.__setattr__(self, "episode", int(self.episode))
        object.__setattr__(self, "stage_id", int(self.stage_id))
        object.__setattr__(
            self, "factor_ids", tuple(dict.fromkeys(int(item) for item in self.factor_ids)),
        )
        if self.next_stage is not None:
            object.__setattr__(self, "next_stage", int(self.next_stage))


def _usable(visits: tuple[StageVisit, ...], stage_id: int | None = None):
    rows = [visit for visit in visits if not visit.censored]
    if stage_id is None:
        return rows
    return [visit for visit in rows if visit.stage_id == int(stage_id)]


def factor_lift(
    visits: tuple[StageVisit, ...],
    stage_id: int,
    factor_id: int,
    *,
    min_episodes: int = 2,
    prior: float = 1.0,
) -> tuple[bool, float]:
    """Log lift of a factor over the stage base rate, counted once per episode."""
    if min_episodes < 1 or prior <= 0.0:
        raise ValueError("lift needs a positive prior and at least one episode")
    episodes: dict[int, dict[str, bool]] = {}
    for visit in _usable(visits, stage_id):
        slot = episodes.setdefault(visit.episode, {"factor": False, "reached": False})
        if int(factor_id) in visit.factor_ids:
            slot["factor"] = True
        if visit.reached:
            slot["reached"] = True
    if not episodes:
        return False, 0.0
    base = sum(slot["reached"] for slot in episodes.values()) / len(episodes)
    present = [slot for slot in episodes.values() if slot["factor"]]
    absent = [slot for slot in episodes.values() if not slot["factor"]]
    if len(present) < min_episodes or len(absent) < min_episodes or base <= 0.0:
        return False, 0.0
    hits = sum(slot["reached"] for slot in present)
    conditional = (hits + prior * base) / (len(present) + prior)
    lift = log(max(conditional, 1e-12) / base)
    return lift > 0.0, float(lift)


def continuation_value(
    visits: tuple[StageVisit, ...],
    stage_id: int,
    *,
    steps: int = 2,
    shrinkage: float = 4.0,
    gamma: float = 0.99,
) -> float:
    """Finite-horizon value of a stage, shrunk toward the global return."""
    if steps < 1 or shrinkage <= 0.0 or not 0.0 <= gamma <= 1.0:
        raise ValueError("continuation needs positive steps, shrinkage, and a gamma in [0, 1]")
    usable = _usable(visits)
    if not usable:
        return 0.0
    baseline = sum(visit.native_return for visit in usable) / len(usable)
    by_stage: dict[int, list[StageVisit]] = {}
    for visit in usable:
        by_stage.setdefault(visit.stage_id, []).append(visit)
    values = {
        sid: baseline for sid in by_stage
    }
    for _ in range(int(steps)):
        updated = {}
        for sid, rows in by_stage.items():
            total = 0.0
            for visit in rows:
                nxt = 0.0
                if not visit.terminal and visit.next_stage is not None:
                    nxt = values.get(visit.next_stage, 0.0)
                total += visit.native_return + gamma * nxt
            updated[sid] = (total + shrinkage * baseline) / (len(rows) + shrinkage)
        values = updated
    return float(values.get(int(stage_id), 0.0))


def _episode_rows(transitions):
    grouped: dict[int, list] = {}
    for row in transitions:
        grouped.setdefault(int(row.episode), []).append(row)
    return grouped


def _drift_channels(grouped, width: int) -> set[int]:
    drift = set()
    for index in range(width):
        usable = 0
        monotone = 0
        for rows in grouped.values():
            if len(rows) < 3:
                continue
            series = np.asarray(
                [float(np.asarray(row.obs, dtype=float).reshape(-1)[index]) for row in rows],
                dtype=float,
            )
            delta = np.diff(series)
            if abs(float(series[-1] - series[0])) <= 1e-8:
                continue
            usable += 1
            if np.mean(delta >= -1e-8) >= 0.95 or np.mean(delta <= 1e-8) >= 0.95:
                monotone += 1
        if usable and monotone / usable >= 0.8:
            drift.add(index)
    return drift


def _action_gap(grouped, index: int, threshold: float, offset: int) -> float:
    by_action: dict[int, list[bool]] = {}
    for items in grouped.values():
        ordered = sorted(items, key=lambda row: int(row.step))
        for pos, row in enumerate(ordered):
            future = pos + int(offset)
            if future >= len(ordered):
                continue
            obs = np.asarray(ordered[future].obs, dtype=float).reshape(-1)
            if index >= len(obs):
                continue
            by_action.setdefault(int(row.action), []).append(
                float(obs[index]) >= threshold
            )
    if len(by_action) < 2:
        return 0.0
    rates = [sum(values) / len(values) for values in by_action.values() if values]
    if len(rates) < 2:
        return 0.0
    return float(max(rates) - min(rates))


def _action_effect(grouped, index: int, offset: int) -> dict[int, float]:
    """Mean factor value `offset` steps after each committed action."""
    totals: dict[int, float] = {}
    counts: dict[int, int] = {}
    for items in grouped.values():
        ordered = sorted(items, key=lambda row: int(row.step))
        for pos, row in enumerate(ordered):
            future = pos + int(offset)
            if future >= len(ordered):
                continue
            obs = np.asarray(ordered[future].obs, dtype=float).reshape(-1)
            if index >= len(obs):
                continue
            action = int(row.action)
            totals[action] = totals.get(action, 0.0) + float(obs[index])
            counts[action] = counts.get(action, 0) + 1
    return {
        action: totals[action] / counts[action]
        for action in totals
        if counts[action] > 0
    }


def wire_from_transitions(inner, transitions, budget: int = 1, **kwargs) -> "WiredPlanner":
    """Build a wired planner from committed transitions. No factor leaves it unwired."""
    rows = [row for row in transitions]
    if not rows:
        return WiredPlanner(inner, None, (), **kwargs)
    width = int(np.asarray(rows[0].obs, dtype=float).reshape(-1).size)
    grouped = _episode_rows(rows)
    levels = []
    for row in rows:
        levels.append(np.asarray(row.obs, dtype=float).reshape(-1)[:width])
    sample = np.vstack(levels)
    threshold = np.median(sample, axis=0)
    drift = _drift_channels(grouped, width)
    episode_return = {}
    for episode, items in grouped.items():
        episode_return[episode] = sum(float(item.signal.dopamine) for item in items)
    returns = list(episode_return.values())
    goal = float(np.median(returns)) if returns else 0.0
    visits = []
    for episode, items in grouped.items():
        medians = np.median(np.vstack([
            np.asarray(item.obs, dtype=float).reshape(-1)[:width] for item in items
        ]), axis=0)
        factors = tuple(
            index for index in range(width)
            if index not in drift and float(medians[index]) >= float(threshold[index])
        )
        last = items[-1].signal
        visits.append(StageVisit(
            episode, 0, factors,
            episode_return[episode] >= goal,
            len(items), episode_return[episode],
            terminal=bool(last.done or last.pain > 0.5),
        ))
    best_id = None
    best_lift = 0.0
    best_offset = 1
    visit_rows = tuple(visits)
    for index in range(width):
        if index in drift:
            continue
        known, lift = factor_lift(
            visit_rows, 0, index, min_episodes=kwargs.get("min_episodes", 2),
        )
        if not known or lift <= best_lift:
            continue
        offset = max(
            range(1, 7),
            key=lambda step: _action_gap(grouped, index, float(threshold[index]), step),
        )
        if _action_gap(grouped, index, float(threshold[index]), offset) < 0.05:
            continue
        best_id = index
        best_lift = lift
        best_offset = int(offset)
    effects: dict[int, float] = {}
    separation = 0.0
    if best_id is not None:
        effects = _action_effect(grouped, best_id, best_offset)
        if len(effects) >= 2:
            separation = max(effects.values()) - min(effects.values())
        else:
            best_id = None
            effects = {}
    demand = None
    if best_id is not None and int(budget) > 0 and separation > 0.0:
        demand = OpenDemand(0, (int(best_id),), 1.0, int(budget))
    else:
        best_id = None

    def factors_in(obs) -> tuple[int, ...]:
        # A median crossing is not the factor. It has to clear the gap the
        # actions actually produced, or the demand is treated as already met.
        if best_id is None:
            return ()
        if hasattr(obs, "as_array"):
            obs = obs.as_array()
        vector = np.asarray(obs, dtype=float).reshape(-1)
        if best_id >= len(vector):
            return ()
        if float(vector[best_id]) >= float(threshold[best_id]) + separation:
            return (int(best_id),)
        return ()

    return WiredPlanner(
        inner, demand, visit_rows, factors_in,
        effect_steps=1, action_effects=effects, **kwargs,
    )


class WiredPlanner:
    """Score the inner planner's candidates, then add a supported stage demand."""

    def __init__(
        self,
        inner,
        demand: OpenDemand | None,
        visits: tuple[StageVisit, ...] = (),
        read_factors=None,
        belief: WiringBelief | None = None,
        min_episodes: int = 2,
        prior: float = 1.0,
        shrinkage: float = 4.0,
        steps: int = 2,
        effect_steps: int = 1,
        action_effects: dict[int, float] | None = None,
    ):
        self.inner = inner
        self.demand = demand
        self.visits = tuple(visits)
        self.read_factors = read_factors or (lambda _state: ())
        self.belief = belief if belief is not None else WiringBelief()
        self.min_episodes = int(min_episodes)
        self.prior = float(prior)
        self.shrinkage = float(shrinkage)
        self.steps = int(steps)
        self.effect_steps = max(int(effect_steps), 1)
        self.action_effects = dict(action_effects or {})
        self.opened = demand
        self.factors_in = self.read_factors
        self.decisions = 0
        self.changes = 0
        self.rewarded = 0

    def begin_episode(self) -> None:
        self.demand = self.opened
        begin = getattr(self.inner, "begin_episode", None)
        if callable(begin):
            begin()

    def advance(self, factor_ids) -> None:
        self.demand = advance_demand(
            self.demand, tuple(int(item) for item in factor_ids), self.belief,
        )

    def plan(self, state, world, value, objective, action_space, history) -> Plan:
        local = self.inner.plan(
            state, world, value, objective, action_space, history,
        )
        actions = tuple(int(action) for action in action_space)
        q_values = None
        if hasattr(value, "q_values"):
            q_values = np.asarray(value.q_values(state), dtype=float)
        bonus_value = self._stage_bonus()
        scores = {}
        bases = {}
        predictions = {}
        tail = local.first_action
        for action in actions:
            predictions[action] = self._after_action(
                world, state, action, history, tail,
            )
        holders = [
            action for action in actions
            if self._factor_ready(tuple(self.read_factors(predictions[action])))
        ]
        for index, action in enumerate(actions):
            if q_values is not None:
                future_q = np.asarray(
                    value.q_values(predictions[action]), dtype=float,
                )
                base = float(np.max(future_q)) if future_q.size else 0.0
            elif action == local.first_action:
                base = float(-local.cost)
            else:
                base = -1e9
            bonus = bonus_value if len(holders) == 1 and action == holders[0] else 0.0
            bases[action] = base
            scores[action] = base + bonus
        best = max(actions, key=lambda action: (scores[action], -action))
        self.decisions += 1
        self.changes += int(best != local.first_action)
        self.rewarded += int(any(
            scores[action] > bases[action] for action in actions
        ))
        # A stage override did not execute the inner planner's choice.
        observation = getattr(local, "search_observation", None) if best == local.first_action else None
        monitor = ({k: v for k, v in local.components.items() if k.startswith("monitor_")}
                   if observation is not None else {})
        if best == local.first_action:
            monitor.update((k, v) for k, v in local.components.items()
                           if k.startswith(("stage_progress", "continuation_", "stage_terminal_",
                                            "stage_switch_", "stage_event_")) or k == "stage_exposure")
        return Plan(
            [best],
            [predictions[best]],
            cost=float(-scores[best]),
            search_observation=observation,
            components={
                **monitor,
                "local_action": float(local.first_action),
                "wired_action": float(best),
                "stage_id": float(self.demand.stage_id) if self.demand is not None else -1.0,
                "bonus": float(scores[best] - bases[best]),
                "changed": 1.0 if best != local.first_action else 0.0,
            },
        )

    def commit(self, visit: StageVisit) -> "WiredPlanner":
        """Record one committed passage. Censored visits leave the planner unchanged."""
        if visit.censored:
            return self
        demand = advance_demand(self.demand, visit.factor_ids, self.belief)
        return WiredPlanner(
            self.inner, demand, self.visits + (visit,), self.read_factors,
            belief=self.belief, min_episodes=self.min_episodes, prior=self.prior,
            shrinkage=self.shrinkage, steps=self.steps,
            effect_steps=self.effect_steps, action_effects=self.action_effects,
        )

    def _after_action(self, world, state, action: int, history, tail: int):
        """Roll until the action just chosen can be the one that hits the body."""
        horizon = int(getattr(world, "history_dim", 0) or 0)
        if horizon <= 0:
            horizon = 1
        current = state
        branch = np.asarray(history, dtype=float).reshape(-1)
        for step in range(horizon):
            act = int(action) if step == 0 else int(tail)
            current = world.predict(current, act, branch)
            branch = advance_action_history(branch, act, horizon)
        return current

    def _stage_bonus(self) -> float:
        if not demand_alive(self.demand, self.belief):
            return 0.0
        return continuation_value(
            self.visits, self.demand.stage_id,
            steps=self.steps, shrinkage=self.shrinkage,
        )

    def _factor_ready(self, factors: tuple[int, ...]) -> bool:
        if not demand_alive(self.demand, self.belief):
            return False
        if any(factor_id not in factors for factor_id in self.demand.factor_ids):
            return False
        for factor_id in self.demand.factor_ids:
            known, _lift = factor_lift(
                self.visits, self.demand.stage_id, factor_id,
                min_episodes=self.min_episodes, prior=self.prior,
            )
            if not known:
                return False
        return True
