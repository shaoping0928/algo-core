"""Task-agnostic bridge wiring stage memory, demand, ranking, and feedback.

Connects ``stage_memory``, ``stage_demand``, ``stage_rank``, and
``stage_feedback`` into ``System`` and ``SequenceSearchPlanner`` using only
``(obs, action, signal, done)``. Discontinuous state jumps and terminal signals
cut stages; held-out ``admit_signals`` gates which cuts are real;
``factor_lift`` selects which instant factors raise stage survival; and
``stage_feedback.settle`` calibrates ``WiringBelief`` across recurring stages.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .stage_demand import (
    Composition,
    DemandTrace,
    PredictedSuccessor,
    ScopedNode,
    StageLedger,
    StageLink,
    wire_factor_demand,
)
from .stage_feedback import (
    GoalTrace,
    StageBelief,
    WiringBelief,
    goal_from_demand,
    settle,
)
from .stage_memory import (
    SignalCut,
    StageMemory,
    StageStep,
    Trajectory,
    _admitted,
    admit_signals,
    build_memory,
)
from .stage_rank import TransitionCase, factor_lift
from .types import Signal, Transition


@dataclass(frozen=True)
class ActiveStageDemand:
    """One verified stage demand extracted from committed stage passages."""

    stage_id: int
    stage_signal: str
    factor_id: int
    threshold: float
    above: bool
    stage_value: float
    confidence: float
    ledger: StageLedger


class StageBridge:
    """Maintains stage memory, active demand, and online belief settlement."""

    def __init__(
        self,
        *,
        min_separation: float = 0.2,
        min_support: int = 3,
        bonus_scale: float = 0.25,
    ):
        self.min_separation = float(min_separation)
        self.min_support = max(int(min_support), 1)
        self.bonus_scale = float(bonus_scale)
        self.cuts: tuple[SignalCut, ...] = ()
        self.admitted: dict[str, float] = {}
        self.memory: StageMemory | None = None
        self.ledger: StageLedger | None = None
        self.demand: ActiveStageDemand | None = None
        self.belief = WiringBelief()
        self._jump_thresholds: np.ndarray | None = None
        self._obs_dim: int = 0
        self._last_trace: DemandTrace | None = None
        self._last_action: int = 0
        self._pending_return: float = 0.0
        self._pending_nodes: list[int] = []
        self.settlements: int = 0

    def _detect_signals(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        signal: Signal,
    ) -> tuple[str, ...]:
        tags: list[str] = []
        if float(signal.pain) > 0.5:
            tags.append("pain")
        if bool(signal.done):
            tags.append("done")
        if self._jump_thresholds is not None:
            diff = np.abs(next_obs[:self._obs_dim] - obs[:self._obs_dim])
            for col in range(self._obs_dim):
                if float(diff[col]) > float(self._jump_thresholds[col]):
                    tags.append("jump_%d" % col)
        if not tags:
            tags.append("cruise")
        return tuple(tags)

    def _build_trajectories(
        self,
        grouped: dict[int, list[Transition]],
        instant_ids: tuple[int, ...],
    ) -> tuple[Trajectory, ...]:
        trajs: list[Trajectory] = []
        for ep in sorted(grouped):
            rows = sorted(grouped[ep], key=lambda r: int(r.step))
            steps: list[StageStep] = []
            for row in rows:
                obs = np.asarray(row.obs, dtype=float).reshape(-1)[:self._obs_dim]
                nobs = np.asarray(row.next_obs, dtype=float).reshape(-1)[:self._obs_dim]
                readings = tuple((idx, float(obs[idx])) for idx in instant_ids)
                sigs = self._detect_signals(obs, nobs, row.signal)
                role = "terminal" if bool(row.signal.done) else "commit"
                steps.append(StageStep(
                    readings=readings,
                    signals=sigs,
                    role=role,
                ))
            trajs.append(Trajectory(tuple(steps)))
        return tuple(trajs)

    def fit(self, transitions: Sequence[Transition]) -> None:
        rows = list(transitions)
        if len(rows) < 8:
            return
        self._obs_dim = int(np.asarray(rows[0].obs, dtype=float).reshape(-1).size)
        instant_ids = tuple(range(self._obs_dim))
        grouped: dict[int, list[Transition]] = {}
        for row in rows:
            grouped.setdefault(int(row.episode), []).append(row)

        diffs = np.asarray(
            [
                np.abs(
                    np.asarray(row.next_obs, dtype=float).reshape(-1)[:self._obs_dim]
                    - np.asarray(row.obs, dtype=float).reshape(-1)[:self._obs_dim]
                )
                for row in rows
                if not bool(row.signal.done)
            ],
            dtype=float,
        )
        if len(diffs):
            med = np.median(diffs, axis=0)
            mad = np.median(np.abs(diffs - med), axis=0)
            self._jump_thresholds = np.maximum(med + 8.0 * np.maximum(mad, 1e-4), 0.1)
        else:
            self._jump_thresholds = np.full(self._obs_dim, 1e9, dtype=float)

        trajs = self._build_trajectories(grouped, instant_ids)
        if len(trajs) >= 2:
            cut = max(1, int(0.7 * len(trajs)))
            train_t, holdout_t = trajs[:cut], trajs[cut:]
        else:
            train_t, holdout_t = trajs, trajs
        self.cuts = admit_signals(
            train_t, holdout_t, instant_ids, min_separation=self.min_separation,
        )
        self.admitted = _admitted(self.cuts)
        if self.admitted:
            self.memory = build_memory(trajs, self.admitted, instant_ids)
        else:
            self.memory = None

        # Extract non-drift instant medians and stage passages for factor_lift
        obs_mat = np.vstack([
            np.asarray(row.obs, dtype=float).reshape(-1)[:self._obs_dim]
            for row in rows
        ])
        medians = np.median(obs_mat, axis=0)
        drift: set[int] = set()
        for col in range(self._obs_dim):
            usable = mono = 0
            for items in grouped.values():
                if len(items) < 4:
                    continue
                s = np.asarray([float(np.asarray(r.obs, dtype=float).reshape(-1)[col]) for r in items])
                if abs(float(s[-1] - s[0])) < 1e-8:
                    continue
                usable += 1
                d = np.diff(s)
                if float(np.std(d)) < 1e-5 and float(np.mean(d)) > 0.0:
                    mono += 1
            if usable and mono / usable >= 0.9:
                drift.add(col)

        cases: list[TransitionCase] = []
        passage_returns: list[float] = []
        for ep in sorted(grouped):
            items = sorted(grouped[ep], key=lambda r: int(r.step))
            chunk: list[Transition] = []
            for row in items:
                chunk.append(row)
                obs = np.asarray(row.obs, dtype=float).reshape(-1)[:self._obs_dim]
                nobs = np.asarray(row.next_obs, dtype=float).reshape(-1)[:self._obs_dim]
                sigs = self._detect_signals(obs, nobs, row.signal)
                is_cut = any(sig in self.admitted and sig != "cruise" for sig in sigs)
                if is_cut or bool(row.signal.done):
                    reached = float(row.signal.pain) <= 0.5
                    ret = sum(float(item.signal.dopamine) for item in chunk)
                    passage_returns.append(ret)
                    chunk_obs = np.vstack([
                        np.asarray(item.obs, dtype=float).reshape(-1)[:self._obs_dim]
                        for item in chunk
                    ])
                    chunk_med = np.median(chunk_obs, axis=0)
                    active_factors = []
                    for col in range(self._obs_dim):
                        if col in drift:
                            continue
                        if float(chunk_med[col]) >= float(medians[col]):
                            active_factors.append(col)
                        else:
                            active_factors.append(col + self._obs_dim)
                    cases.append(TransitionCase(tuple(active_factors), reached))
                    chunk = []

        if len(cases) < 2 * self.min_support:
            self.demand = None
            return

        best_fid = None
        best_gap = 0.0
        best_conf = 0.0
        case_tuple = tuple(cases)
        for fid in range(2 * self._obs_dim):
            base_col = fid % self._obs_dim
            if base_col in drift:
                continue
            lift = factor_lift(case_tuple, fid, self.min_support)
            if not lift.lifts:
                continue
            gap = float(lift.with_rate - lift.without_rate)
            if gap > best_gap:
                best_gap = gap
                best_fid = fid
                best_conf = float(np.clip(gap, 0.0, 1.0))

        if best_fid is None:
            self.demand = None
            return

        col = best_fid % self._obs_dim
        above = best_fid < self._obs_dim
        stage_id = 2 * self._obs_dim
        src_id = stage_id + 1
        nodes = tuple(
            ScopedNode(col_i, "obs_%d" % col_i, "instant", state_start=col_i, state_stop=col_i + 1)
            for col_i in range(self._obs_dim)
        ) + (
            ScopedNode(stage_id, "stage_pass", "stage", key_signal="pass"),
            ScopedNode(src_id, "stage_cruise", "stage", key_signal="cruise"),
        )
        support = len(cases)
        ledger = StageLedger(
            nodes=nodes,
            compositions=(Composition(stage_id, (col,), support, best_conf),),
            links=(StageLink(src_id, stage_id, (col,), support, 1.0, 1.0 - best_conf),),
        )
        self.ledger = ledger
        mean_ret = float(np.mean(passage_returns)) if passage_returns else 1.0
        stage_val = max(0.1, self.bonus_scale * mean_ret)
        self.belief = self.belief.replace_stage(
            StageBelief(stage_id, stage_val, support),
        )
        self.demand = ActiveStageDemand(
            stage_id=stage_id,
            stage_signal="pass",
            factor_id=col,
            threshold=float(medians[col]),
            above=above,
            stage_value=stage_val,
            confidence=best_conf,
            ledger=ledger,
        )

    def factor_satisfied(self, states: np.ndarray) -> np.ndarray:
        """Return boolean mask of states satisfying the active demanded factor."""
        if self.demand is None or len(states) == 0:
            return np.zeros(len(states), dtype=bool)
        col = self.demand.factor_id
        if col >= states.shape[1]:
            return np.zeros(len(states), dtype=bool)
        vals = states[:, col]
        if self.demand.above:
            return vals >= self.demand.threshold
        return vals <= self.demand.threshold

    def stage_bonus(self, states: np.ndarray) -> np.ndarray:
        """Calibrated stage-value bonus for states satisfying the active demand."""
        if self.demand is None or len(states) == 0:
            return np.zeros(len(states), dtype=float)
        mask = self.factor_satisfied(states)
        val = float(self.belief.value_of(self.demand.stage_id, self.demand.stage_value))
        bonus = max(0.0, val * self.demand.confidence)
        return np.where(mask, bonus, 0.0)

    def begin_episode(self) -> None:
        self._last_trace = None
        self._pending_return = 0.0
        self._pending_nodes = []

    def record_decision(
        self,
        state_vec: np.ndarray,
        action: int,
        next_states_by_action: dict[int, np.ndarray],
    ) -> None:
        """Record a ``DemandTrace`` for the current decision using ``wire_factor_demand``."""
        if self.demand is None:
            self._last_trace = None
            return
        held = (self.demand.factor_id,) if bool(self.factor_satisfied(state_vec[None])[0]) else ()
        successors = []
        for act, nxt in next_states_by_action.items():
            sat = bool(self.factor_satisfied(nxt[None])[0])
            successors.append(PredictedSuccessor(
                int(act),
                (self.demand.factor_id,) if sat else (),
                0.0,
            ))
        stage_val = float(self.belief.value_of(self.demand.stage_id, self.demand.stage_value))
        self._last_trace = wire_factor_demand(
            self.demand.ledger,
            self.demand.stage_id,
            stage_val,
            held,
            tuple(successors),
        )
        self._last_action = int(action)

    def observe_step(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        signal: Signal,
        done: bool,
    ) -> None:
        """Settle ``GoalTrace`` at stage boundaries or episode end; re-open on cut."""
        if self.demand is None or self._last_trace is None:
            return
        self._pending_return += float(signal.dopamine)
        if bool(self.factor_satisfied(next_obs[None])[0]):
            if self.demand.factor_id not in self._pending_nodes:
                self._pending_nodes.append(self.demand.factor_id)
        sigs = self._detect_signals(obs, next_obs, signal)
        is_cut = any(sig in self.admitted and sig != "cruise" for sig in sigs)
        if not (is_cut or done):
            return
        observed_stage = self.demand.stage_id if float(signal.pain) <= 0.5 and is_cut else None
        censored = bool(done and float(signal.pain) <= 0.5 and not is_cut)
        role = "terminal" if float(signal.pain) > 0.5 else "commit"
        goal: GoalTrace = goal_from_demand(
            self._last_trace,
            self._last_action,
            tuple(self._pending_nodes),
            observed_stage,
            self._pending_return,
            role=role,
            censored=censored,
        )
        self.belief, update = settle(self.belief, goal, rate=0.25, clip=1.0)
        if update.applied:
            self.settlements += 1
        # Re-open for the next stage passage!
        self._pending_return = 0.0
        self._pending_nodes = []
