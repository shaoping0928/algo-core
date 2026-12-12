"""Task-agnostic bridge wiring stage memory, demand, ranking, and feedback.

Connects ``stage_memory``, ``stage_demand``, ``stage_rank``, and
``stage_feedback`` into ``System`` and ``SequenceSearchPlanner`` using only
``(obs, action, signal, done)``. Discontinuous state jumps and terminal signals
cut stages; held-out ``admit_signals`` gates which cuts are real;
``factor_lift`` selects which instant factors raise stage survival; and
``stage_feedback.settle`` calibrates ``WiringBelief`` across recurring stages.
"""
from __future__ import annotations

from contextlib import contextmanager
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
    build_passage_memory,
)
from .stage_returns import StageReturns
from .stage_values import ArrivalValue, arrival_values
from .stage_rank import TransitionCase, factor_lift
from .types import Signal, Transition

_TERMINAL_SIGNALS = ("done", "pain")


@dataclass(frozen=True)
class PassageCredit:
    """One vote per committed, wired passage. No rewards enter these rates."""
    attempts: int = 0
    realized: int = 0
    arrivals: int = 0

    def observe(self, realized: bool, arrived: bool) -> PassageCredit:
        return PassageCredit(self.attempts + 1, self.realized + int(realized),
                             self.arrivals + int(realized and arrived))

    @property
    def realization(self):
        return self.realized / self.attempts if self.attempts else 0.

    @property
    def conditional_arrival(self):
        return self.arrivals / self.realized if self.realized else 0.

    def weight(self, baseline: float, minimum: int) -> float:
        if self.realized < minimum:
            return 0.
        return self.realization * max(0., self.conditional_arrival - baseline)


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
    magnitude: bool = False
    # Fitted demands use a separate utility. Belief then tracks arrival only.
    utility: float | None = None
    source_stage: str | None = None


@dataclass(frozen=True)
class StageMacroEdge:
    """One macro transition ``src_stage -> dst_stage`` gated by a factor."""

    src_stage: str
    dst_stage: str
    factor_id: int
    threshold: float
    above: bool
    mean_return: float
    success_prob: float
    support: int
    source_support: int = 0
    safe_support: int = 0
    arrival: ArrivalValue | None = None

    @property
    def advantage(self) -> float:
        # Explicit hand-built graphs supply an immediate edge payoff.
        if not self.source_support:
            return self.mean_return
        return self.arrival.advantage if self.arrival else 0.


class StageBridge:
    """Maintains stage memory, active demand, and online belief settlement."""

    def __init__(
        self,
        *,
        min_separation: float = 0.2,
        min_cut_gap: int = 1,
        min_support: int = 3,
        bonus_scale: float = 0.25,
        min_factor_support: int = 2,
        min_stage_confidence: float = 0.5,
        use_regime: bool = True,
        persist_validated_demand: bool = False,
        prefer_validated_factor: bool = False,
        guard_stage_return: bool = False,
        reward_mode: str = "repeat",
        return_horizon: int = 0,
        split_credit: bool = False,
        stage_horizon: int = 4,
        stage_beam_width: int = 8,
        stage_chunk_size: int = 2,
        stage_gamma: float = 0.95,
        lead_steps: float = 8.0,
    ):
        self.min_separation = float(min_separation)
        # Minimum distance between accepted cuts.  1 preserves the historical
        # behaviour (consecutive cuts are allowed); 2 suppresses the
        # consecutive-step chatter measured by the boundary audit.
        self.min_cut_gap = max(int(min_cut_gap), 1)
        self._step_index = 0
        self._last_cut_step: int | None = None
        self.min_support = max(int(min_support), 1)
        self.bonus_scale = float(bonus_scale)
        self.min_factor_support = max(int(min_factor_support), 1)
        self.min_stage_confidence = float(np.clip(min_stage_confidence, 0.0, 1.0))
        self.use_regime = bool(use_regime)
        self.persist_validated_demand = bool(persist_validated_demand)
        self.prefer_validated_factor = bool(prefer_validated_factor)
        self._validated_demand: ActiveStageDemand | None = None
        self.stage_horizon = max(int(stage_horizon), 1)
        self.stage_beam_width = max(int(stage_beam_width), 1)
        self.stage_chunk_size = max(int(stage_chunk_size), 1)
        self.stage_gamma = float(stage_gamma)
        self.returns = StageReturns(return_horizon, stage_gamma) if return_horizon else None
        self._hit_step = None
        self.read_only = False
        self.lead_steps = float(lead_steps)
        self.cuts: tuple[SignalCut, ...] = ()
        self.admitted: dict[str, float] = {}
        self.memory: StageMemory | None = None
        self.ledger: StageLedger | None = None
        self.demand: ActiveStageDemand | None = None
        self._default_demand: ActiveStageDemand | None = None
        self._stage_edges: dict[str, list[StageMacroEdge]] = {}
        self._stage_ids: dict[str, int] = {}
        self._medians: np.ndarray | None = None
        self._current_stage: str = "start"
        self.belief = WiringBelief()
        self.split_credit = bool(split_credit)
        self.passage_credit: dict[tuple, PassageCredit] = {}
        self._credit_signature = None
        # A column alone cannot distinguish x >= median from x < median.
        self.guard_stage_return = bool(guard_stage_return)
        if reward_mode not in ("repeat", "first", "consume"):
            raise ValueError("reward_mode must be repeat, first or consume")
        self.reward_mode = reward_mode
        self.demand_met = False
        self._arrival_stats: dict[str, tuple[int, float]] = {}
        self._predicates: dict[tuple[int, int], tuple[bool, bool]] = {}
        self._jump_thresholds: np.ndarray | None = None
        self._lead_proj: np.ndarray | None = None
        self._regime_pred: tuple[int, bool, float] | None = None
        self._obs_dim: int = 0
        self._ext_dim: int = 0
        self._last_trace: DemandTrace | None = None
        self._last_action: int = 0
        self._passage_decision: tuple[DemandTrace, int] | None = None
        self._pending_return: float = 0.0
        self._pending_nodes: list[int] = []
        self.settlements: int = 0
        self.goal_hits: int = 0
        self.goal_misses: int = 0
        self.factor_missing: int = 0
        self.goal_censored: int = 0
        self.goal_unwired: int = 0
        self.value_updates: int = 0
        self.value_abs_error: float = 0.0
        self.value_bias: float = 0.0

    def cut_schema(self) -> str:
        """Keep online stage counts apart when the meaning of a cut changes."""
        from hashlib import sha256
        sig = sha256(repr((self.min_cut_gap, sorted(self.admitted))).encode())
        if any(name.startswith("jump_") for name in self.admitted):
            sig.update(self._jump_thresholds.tobytes())
        if any(name.startswith("regime_") for name in self.admitted):
            sig.update(repr(self._regime_pred).encode())
            if self._regime_pred and self._regime_pred[0] >= self._obs_dim:
                sig.update(self._lead_proj.tobytes())
        return sig.hexdigest()

    def _extend_obs(self, obs_mat: np.ndarray) -> np.ndarray:
        base = obs_mat[:, :self._obs_dim]
        if self._lead_proj is None:
            return base
        return np.hstack([base, base @ self._lead_proj])

    def _seed_stage(self, stage_id: int, value: float, support: int) -> None:
        """Seed a stage prior once; later fits keep settled online credit."""
        existing = next(
            (
                stage for stage in self.belief.stages
                if stage.stage_id == int(stage_id)
            ),
            None,
        )
        if existing is not None and existing.support > 0:
            return
        self.belief = self.belief.replace_stage(
            StageBelief(int(stage_id), float(value), int(support)),
        )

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
        if self._regime_pred is not None:
            ext_col, mag, thr = self._regime_pred
            ext_cur = self._extend_obs(obs[:self._obs_dim][None])[0]
            ext_nxt = self._extend_obs(next_obs[:self._obs_dim][None])[0]
            v_cur = abs(float(ext_cur[ext_col])) if mag else float(ext_cur[ext_col])
            v_nxt = abs(float(ext_nxt[ext_col])) if mag else float(ext_nxt[ext_col])
            if v_cur <= thr < v_nxt:
                tags.append("regime_enter")
            elif v_nxt <= thr < v_cur:
                tags.append("regime_exit")
        return tuple(tags)

    def _gate_cut_signals(
        self,
        sigs: tuple[str, ...],
        step: int,
        last_cut_step: int | None,
    ) -> tuple[str, ...]:
        """Return admitted hits after the optional refractory gate.

        Terminal tags always pass.  The gate only suppresses non-terminal
        cuts that are closer than ``min_cut_gap`` steps to the previous
        accepted cut.  ``min_cut_gap=1`` keeps the historical behaviour.
        """
        hits = tuple(sig for sig in sigs if sig in self.admitted)
        if not hits:
            return ()
        if any(sig in _TERMINAL_SIGNALS for sig in hits):
            return hits
        if (
            self.min_cut_gap > 1
            and last_cut_step is not None
            and int(step) - int(last_cut_step) < self.min_cut_gap
        ):
            return ()
        return hits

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
                ext = self._extend_obs(obs[None])[0]
                readings = tuple((idx, float(ext[idx])) for idx in instant_ids)
                sigs = self._detect_signals(obs, nobs, row.signal)
                role = "terminal" if bool(row.signal.done) else "commit"
                after = ()
                if sigs or row.signal.done:
                    nxt = self._extend_obs(nobs[None])[0]
                    after = tuple((idx, float(nxt[idx])) for idx in instant_ids)
                steps.append(StageStep(
                    readings=readings,
                    next_readings=after,
                    signals=sigs,
                    role=role,
                    dopamine=float(row.signal.dopamine),
                    pain=float(row.signal.pain),
                ))
            trajs.append(Trajectory(tuple(steps)))
        return tuple(trajs)

    def _gated_trajectories(
        self, trajs: tuple[Trajectory, ...],
    ) -> tuple[Trajectory, ...]:
        """Apply the cut refractory after the admitted signal set is known."""
        if self.min_cut_gap <= 1 or not self.admitted:
            return trajs
        output = []
        for traj in trajs:
            steps = []
            last_cut_step = None
            for step_index, step in enumerate(traj.steps):
                hits = self._gate_cut_signals(
                    step.signals, step_index, last_cut_step,
                )
                if (
                    hits
                    and step.role != "terminal"
                    and any(sig not in _TERMINAL_SIGNALS for sig in hits)
                ):
                    last_cut_step = step_index
                admitted_nonterminal = {
                    sig for sig in step.signals
                    if sig in self.admitted and sig not in _TERMINAL_SIGNALS
                }
                suppressed = admitted_nonterminal - set(hits)
                signals = tuple(
                    sig for sig in step.signals if sig not in suppressed
                )
                steps.append(StageStep(
                    readings=step.readings,
                    next_readings=step.next_readings,
                    signals=signals,
                    role=step.role,
                    dopamine=step.dopamine,
                    pain=step.pain,
                ))
            output.append(Trajectory(tuple(steps)))
        return tuple(output)

    def fit(self, transitions: Sequence[Transition]) -> None:
        rows = list(transitions)
        if len(rows) < 8:
            return
        self._obs_dim = int(np.asarray(rows[0].obs, dtype=float).reshape(-1).size)
        grouped: dict[int, list[Transition]] = {}
        for row in rows:
            grouped.setdefault(int(row.episode), []).append(row)

        # Detect monotone drift channels first so coupled/regime views exclude them
        drift: set[int] = set()
        for col in range(self._obs_dim):
            usable = increasing = decreasing = 0
            for items in grouped.values():
                if len(items) < 4:
                    continue
                s = np.asarray([float(np.asarray(r.obs, dtype=float).reshape(-1)[col]) for r in items])
                if abs(float(s[-1] - s[0])) < 1e-8:
                    continue
                usable += 1
                d = np.diff(s)
                if float(np.std(d)) < 1e-5:
                    increasing += int(np.mean(d) > 0.)
                    decreasing += int(np.mean(d) < 0.)
            if usable and max(increasing, decreasing) / usable >= 0.9:
                drift.add(col)

        # Action-feasibility check across lags 0..5: veto dynamic/moving channels whose
        # step-deltas never respond to actions (e.g. clocks), while preserving
        # static episode-context features.
        uncontrollable: set[int] = set()
        ep_diffs_by_lag: dict[int, list[tuple[int, np.ndarray]]] = {k: [] for k in range(6)}
        for items in grouped.values():
            if len(items) < 2:
                continue
            s_items = sorted(items, key=lambda r: int(r.step))
            obs_ep_arr = np.vstack([np.asarray(r.obs, dtype=float).reshape(-1)[:self._obs_dim] for r in s_items])
            nxt_ep_arr = np.vstack([np.asarray(r.next_obs, dtype=float).reshape(-1)[:self._obs_dim] for r in s_items])
            d_ep = nxt_ep_arr - obs_ep_arr
            for t in range(len(s_items)):
                act_t = int(s_items[t].action)
                for k in range(6):
                    if t + k < len(s_items) and not bool(s_items[t + k].signal.done):
                        ep_diffs_by_lag[k].append((act_t, d_ep[t + k]))
        for col in range(self._obs_dim):
            if col in drift:
                continue
            max_gap = 0.0
            has_data = False
            is_moving = False
            for k in range(6):
                pairs = ep_diffs_by_lag[k]
                if len(pairs) < 8:
                    continue
                by_act: dict[int, list[float]] = {}
                all_v: list[float] = []
                for act_t, d_vec in pairs:
                    v = float(d_vec[col])
                    by_act.setdefault(act_t, []).append(v)
                    all_v.append(v)
                if len(by_act) < 2:
                    continue
                has_data = True
                if abs(float(np.mean(all_v))) > 1e-4 or float(np.std(all_v)) > 1e-4:
                    is_moving = True
                means = [float(np.mean(vs)) for vs in by_act.values() if len(vs) >= 2]
                if len(means) >= 2:
                    scale = float(np.std(all_v)) + 1e-6
                    gap = (max(means) - min(means)) / scale
                    if gap > max_gap:
                        max_gap = gap
            if has_data and is_moving and max_gap < 0.02:
                uncontrollable.add(col)
        excluded = drift | uncontrollable if len(drift | uncontrollable) < self._obs_dim else drift

        # Parallel coupled-dynamics lead projection Z_lead = Z + lead_steps * (Z_next - Z)
        non_term_obs = [
            np.asarray(row.obs, dtype=float).reshape(-1)[:self._obs_dim]
            for row in rows if not bool(row.signal.done)
        ]
        non_term_nxt = [
            np.asarray(row.next_obs, dtype=float).reshape(-1)[:self._obs_dim]
            for row in rows if not bool(row.signal.done)
        ]
        if len(non_term_obs) >= 16:
            X_obs = np.vstack(non_term_obs)
            X_nxt = np.vstack(non_term_nxt)
            dX = X_nxt - X_obs
            reg = 1e-4 * np.eye(self._obs_dim)
            W_vel = np.linalg.solve(X_obs.T @ X_obs + reg, X_obs.T @ dX)
            self._lead_proj = np.eye(self._obs_dim) + self.lead_steps * W_vel
        else:
            self._lead_proj = None

        # Parallel return-shift regime predicate discovery over [Z, Z_lead]
        ext_list: list[np.ndarray] = []
        ret_list: list[np.ndarray] = []
        for ep in sorted(grouped):
            items = sorted(grouped[ep], key=lambda r: int(r.step))
            n_ep = len(items)
            rewards = [float(r.signal.dopamine) - float(r.signal.pain) for r in items]
            rets = np.zeros(n_ep, dtype=float)
            run = 0.0
            for i in range(n_ep - 1, -1, -1):
                run = rewards[i] + self.stage_gamma * run
                rets[i] = run
            obs_ep = np.vstack([np.asarray(r.obs, dtype=float).reshape(-1)[:self._obs_dim] for r in items])
            ext_list.append(self._extend_obs(obs_ep))
            ret_list.append(rets)
        E_all = np.vstack(ext_list)
        self._ext_dim = int(E_all.shape[1])
        instant_ids = tuple(range(self._ext_dim))

        # Fit the return split before the chronological admission holdout.
        fit_count = max(1, int(.7 * len(ret_list)))
        fit_returns = np.concatenate(ret_list[:fit_count])
        fit_features = np.vstack(ext_list[:fit_count])
        q25 = float(np.quantile(fit_returns, 0.25))
        q60 = float(np.quantile(fit_returns, 0.60))
        lo_mask = fit_returns <= q25
        hi_mask = fit_returns >= q60
        best_pred = None
        best_sep = 0.25
        base_best_sep = 0.0
        if lo_mask.any() and hi_mask.any():
            # Evaluate base key features first; only accept Z_lead extrapolation if it
            # substantially beats every base feature (>= max(0.35, base_best_sep + 0.10)).
            for col in range(self._obs_dim):
                if col in drift:
                    continue
                for mag in (True, False):
                    vals = np.abs(fit_features[:, col]) if mag else fit_features[:, col]
                    for q in np.linspace(0.10, 0.90, 17):
                        thr = float(np.quantile(vals, q))
                        sep = abs(float((vals[lo_mask] > thr).mean()) - float((vals[hi_mask] > thr).mean()))
                        if sep > base_best_sep:
                            base_best_sep = sep
                        if sep > best_sep:
                            best_sep = sep
                            best_pred = (col, mag, thr)
            lead_min_sep = max(0.35, base_best_sep + 0.10, best_sep)
            for col in range(self._obs_dim, self._ext_dim):
                if (col % self._obs_dim) in drift:
                    continue
                for mag in (True, False):
                    vals = np.abs(fit_features[:, col]) if mag else fit_features[:, col]
                    for q in np.linspace(0.10, 0.90, 17):
                        thr = float(np.quantile(vals, q))
                        sep = abs(float((vals[lo_mask] > thr).mean()) - float((vals[hi_mask] > thr).mean()))
                        if sep > lead_min_sep:
                            lead_min_sep = sep
                            best_sep = sep
                            best_pred = (col, mag, thr)
        self._regime_pred = best_pred

        diffs = np.asarray(
            [
                np.abs(nobs - obs)
                for obs, nobs in zip(non_term_obs, non_term_nxt)
            ],
            dtype=float,
        )
        if len(diffs):
            q70 = np.quantile(diffs, 0.70, axis=0)
            self._jump_thresholds = np.maximum(2.0 * q70, 0.25)
        else:
            self._jump_thresholds = np.full(self._obs_dim, 1e9, dtype=float)

        # First evaluate discrete jump/event cuts cleanly without regime cuts mixing into macro edges;
        # only if no jump_ signal is admitted on holdout, activate the continuous coupled regime view.
        saved_regime = self._regime_pred if self.use_regime else None
        self._regime_pred = None
        trajs_jump = self._build_trajectories(grouped, instant_ids)
        if len(trajs_jump) >= 2:
            cut = max(1, int(0.7 * len(trajs_jump)))
            train_j, holdout_j = trajs_jump[:cut], trajs_jump[cut:]
        else:
            train_j, holdout_j = trajs_jump, trajs_jump
        cuts_jump = admit_signals(
            train_j, holdout_j, instant_ids, min_separation=self.min_separation,
        )
        admitted_jump = _admitted(cuts_jump)
        if any(sig.startswith("jump_") for sig in admitted_jump):
            trajs = trajs_jump
            self.cuts = cuts_jump
            self.admitted = admitted_jump
        else:
            self._regime_pred = saved_regime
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
        self.memory = build_passage_memory(
            self._gated_trajectories(trajs), self.admitted, instant_ids,
        )
        self._measure_arrivals(ret_list, trajs)
        medians = np.median(E_all, axis=0)
        cases: list[TransitionCase] = []
        arrivals, defaults = arrival_values(self.memory, trajs, self.stage_gamma)
        # A cached plan embeds the previous graph's thresholds and payoffs.
        # Retain learned credit, but never reapply that plan after a refit.
        self._validated_demand = None
        # Identical refits preserve calibration. A changed cut or feature
        # defines a new experiment, even if its integer index is unchanged.
        signature = (
            self.min_cut_gap, tuple(sorted(self.admitted)), self._regime_pred,
            self._jump_thresholds.tobytes(), medians.tobytes(),
            self._lead_proj.tobytes() if self._lead_proj is not None else None,
        )
        if signature != self._credit_signature:
            self.passage_credit.clear()
            self._credit_signature = signature
        raw_macro: list[tuple[str, str, tuple[int, ...], bool, float]] = []
        for passage in self.memory.segments:
            factors = tuple(
                col if value >= medians[col] else col + self._ext_dim
                for col, value in enumerate(passage.summary)
                if col % self._obs_dim not in drift
            )
            raw_macro.append((
                passage.source, passage.key_signal, factors,
                passage.reached, passage.native_return,
            ))
            cases.append(TransitionCase(factors, passage.reached))

        search_dim = self._obs_dim if any(sig.startswith("jump_") for sig in self.admitted) else self._ext_dim
        self._medians = medians.copy()
        self._build_stage_edges(raw_macro, medians, excluded, search_dim=search_dim, arrivals=arrivals)

        if len(cases) < 2 * self.min_support:
            self.demand = None
            self._default_demand = None
            return

        best_fid = None
        best_gap = 0.0
        best_conf = 0.0
        case_tuple = tuple(cases)
        # The polarity offset belongs to the full representation even when
        # only the raw observation columns are eligible for a jump demand.
        for fid in range(2 * self._ext_dim):
            col = fid % self._ext_dim
            if col >= search_dim or col % self._obs_dim in excluded:
                continue
            lift = factor_lift(case_tuple, fid, self.min_support)
            if not lift.lifts:
                continue
            gap = float(lift.with_rate - lift.without_rate)
            if gap > best_gap:
                best_gap = gap
                best_fid = fid
                best_conf = float(np.clip(gap, 0.0, 1.0))

        def default_utility(name):
            estimate = defaults.get(name)
            if estimate is None or estimate.support < self.min_support:
                return 0.
            return max(0., self.bonus_scale * estimate.advantage)

        regime_col = None if self._regime_pred is None else int(self._regime_pred[0])
        regime_allowed = (
            self.use_regime
            and self._regime_pred is not None
            and not any(sig.startswith("jump_") for sig in self.admitted)
            and self._regime_factor_allowed(regime_col, excluded)
        )
        # Neither crossing direction implies success. Require actual positive
        # continuation advantage and abstain on equal evidence.
        directions = [(default_utility(name), name, above)
                      for name, above in (("regime_enter", True), ("regime_exit", False))
                      if name in self.admitted and default_utility(name) > 0.]
        directions.sort(reverse=True)
        if (regime_allowed and directions
                and (len(directions) == 1 or directions[0][0] > directions[1][0])):
            stage_val, name, above = directions[0]
            estimate = defaults[name]
            col, mag, thr = self._regime_pred
            stage_id = self._stage_id_for(name)
            nodes = tuple(
                ScopedNode(col_i, "ext_%d" % col_i, "instant", state_start=col_i, state_stop=col_i + 1)
                for col_i in range(self._ext_dim)
            ) + (
                ScopedNode(stage_id, name, "stage", key_signal=name),
            )
            support = estimate.support
            ledger = StageLedger(
                nodes=nodes,
                compositions=(Composition(stage_id, (col,), support, best_sep),),
                links=(),
            )
            self.ledger = ledger
            self._default_demand = ActiveStageDemand(
                stage_id=stage_id,
                stage_signal=name,
                factor_id=col,
                threshold=thr,
                above=above,
                stage_value=estimate.value,
                confidence=best_sep,
                ledger=ledger,
                magnitude=mag,
                utility=stage_val,
            )
            self.demand = self._default_demand
            return

        if best_fid is None:
            self.demand = None
            self._default_demand = None
            return

        col = best_fid % self._ext_dim
        above = best_fid < self._ext_dim
        stage_id = self._stage_id_for("pass")
        src_id = self._stage_id_for("cruise")
        nodes = tuple(
            ScopedNode(col_i, "obs_%d" % col_i, "instant", state_start=col_i, state_stop=col_i + 1)
            for col_i in range(self._ext_dim)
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
        stage_val = default_utility("pass")
        self._default_demand = ActiveStageDemand(
            stage_id=stage_id,
            stage_signal="pass",
            factor_id=col,
            threshold=float(medians[col]),
            above=above,
            stage_value=defaults["pass"].value if "pass" in defaults else 0.,
            confidence=best_conf,
            utility=stage_val,
            ledger=ledger,
        )
        self.demand = self.plan_stage("start") or self._default_demand

    def _measure_arrivals(
        self, returns: list[np.ndarray], trajectories: tuple[Trajectory, ...],
    ) -> None:
        """Separate evidence of reaching a cut from evidence of its utility.

        Compare return from the crossing transition onward against the same
        episode's mean return-to-go. Never count the preceding passage's
        accumulated reward as a benefit of entering the destination. Omit
        truncated episodes and give a recurring signal one vote per episode.
        """
        baseline = {
            i: float(np.mean(returns[i]))
            for i, trajectory in enumerate(trajectories)
            if trajectory.steps and trajectory.steps[-1].role == "terminal"
        }
        by_stage: dict[str, dict[int, list[float]]] = {}
        for segment in self.memory.segments:
            i = segment.trajectory_index
            if i not in baseline or not segment.reached:
                continue
            gain = float(returns[i][segment.stop - 1]) - baseline[i]
            by_stage.setdefault(segment.key_signal, {}).setdefault(i, []).append(gain)
        self._arrival_stats = {
            name: (len(episodes), float(np.mean([np.mean(v) for v in episodes.values()])))
            for name, episodes in by_stage.items()
        }

    def _low_return(self, name: str) -> bool:
        support, gain = self._arrival_stats.get(name, (0, 0.0))
        return self.guard_stage_return and support >= self.min_support and gain < 0.0

    def _regime_factor_allowed(self, col: int, excluded: set[int]) -> bool:
        """A regime demand may only use a channel the actions can move."""
        return int(col) % max(self._obs_dim, 1) not in excluded

    def _stage_id_for(self, stage_name: str) -> int:
        if stage_name not in self._stage_ids:
            base = 2 * max(self._obs_dim, 1)
            self._stage_ids[stage_name] = base + len(self._stage_ids)
        return self._stage_ids[stage_name]

    def _build_stage_edges(
        self,
        raw_macro: list[tuple[str, str, tuple[int, ...], bool, float]],
        medians: np.ndarray,
        drift: set[int],
        search_dim: int | None = None,
        arrivals: dict[tuple[str, str], ArrivalValue] | None = None,
    ) -> None:
        """Build abstract macro-transition graph ``src_stage -> dst_stage``."""
        self._stage_edges = {}
        # IDs also key learned beliefs. New cuts must not renumber old stages.
        for s_name in sorted({s for s, _d, *_ in raw_macro} | {d for _s, d, *_ in raw_macro}):
            self._stage_id_for(s_name)
        by_src: dict[str, list[tuple[str, tuple[int, ...], bool, float]]] = {}
        by_src_dst: dict[tuple[str, str], list[tuple[tuple[int, ...], bool, float]]] = {}
        for src, dst, fids, reached, ret in raw_macro:
            by_src.setdefault(src, []).append((dst, fids, reached, ret))
            by_src_dst.setdefault((src, dst), []).append((fids, reached, ret))
        for (src, dst), items in by_src_dst.items():
            if len(items) < self.min_support:
                continue
            safe = sum(int(r) for _, r, _ in items)
            # Include competing, failed and later pruned outcomes in the denominator.
            prob = safe / len(by_src[src])
            if not safe:
                continue
            # Compare passages from `src` that safely reached `dst` vs all other outcomes from `src`
            src_cases = tuple(
                TransitionCase(fids, (d == dst and r))
                for d, fids, r, _ in by_src[src]
            )
            ext_dim = self._ext_dim or self._obs_dim
            lim = search_dim if search_dim is not None else ext_dim
            best_fid = None
            best_gap = 0.0
            verified_gap = 0.0
            verified_fid = None
            for fid in range(2 * ext_dim):
                col_i = fid % ext_dim
                if col_i >= lim or (col_i % self._obs_dim) in drift:
                    continue
                lift = factor_lift(src_cases, fid, max(1, min(self.min_support, len(items))))
                gap = float(lift.with_rate - lift.without_rate) if lift.lifts else 0.0
                if gap > best_gap:
                    best_gap = gap
                    best_fid = fid
                # A previously learned direction must still improve arrival
                # at this particular destination from this particular source.
                if (self.prefer_validated_factor and gap > verified_gap
                        and self._edge_verified(src, dst, col_i, fid < ext_dim, prob)):
                    verified_gap = gap
                    verified_fid = fid
            if verified_fid is not None:
                best_fid = verified_fid
            if best_fid is None:
                # No local lift within `src`: check global factor lift across all passages
                all_cases = tuple(
                    TransitionCase(fids, r)
                    for s_items in by_src.values()
                    for _d, fids, r, _ret in s_items
                )
                for fid in range(2 * ext_dim):
                    col_i = fid % ext_dim
                    if col_i >= lim or (col_i % self._obs_dim) in drift:
                        continue
                    lift = factor_lift(all_cases, fid, self.min_support)
                    gap = float(lift.with_rate - lift.without_rate) if lift.lifts else 0.0
                    if gap > best_gap:
                        best_gap = gap
                        best_fid = fid
            if best_fid is None:
                continue
            col = best_fid % ext_dim
            above = best_fid < ext_dim
            mean_ret = float(np.mean([ret for _, _, ret in items]))
            edge = StageMacroEdge(
                src_stage=src,
                dst_stage=dst,
                factor_id=col,
                threshold=float(medians[col]),
                above=above,
                mean_return=mean_ret,
                success_prob=prob,
                support=len(items),
                source_support=len(by_src[src]),
                safe_support=safe,
                arrival=(arrivals or {}).get((src, dst)),
            )
            self._stage_edges.setdefault(src, []).append(edge)

    def plan_stage(self, current_stage: str) -> ActiveStageDemand | None:
        """Multi-step pruned beam search on the stage graph; return 1st-step demand."""
        edges = self._stage_edges.get(current_stage)
        if not edges:
            return self._default_demand
        # Each directed transition may supply evidence only once per plan.
        # Otherwise an A -> B -> A cycle can inflate a demand with depth.
        Path = tuple[str, StageMacroEdge | None, float, float, float, frozenset]

        beam: list[Path] = [
            (current_stage, None, 0.0, 1.0, 1.0, frozenset()),
        ]
        for hop in range(self.stage_horizon):
            cands: list[Path] = []
            for st_key, first_e, sc, prob, disc, used in beam:
                out_edges = [e for e in self._stage_edges.get(st_key, ())
                             if (st_key, e.dst_stage) not in used]
                if not out_edges:
                    cands.append((st_key, first_e, sc, prob, disc, used))
                    continue
                for e in out_edges:
                    fe = e if first_e is None else first_e
                    new_prob = prob * e.success_prob
                    # Only the incremental advantage is additive across hops.
                    # Neither the passage sum nor the full return-to-go is.
                    gain = e.advantage
                    if e.arrival and e.arrival.support < self.min_support:
                        gain = 0.
                    step_val = disc * new_prob * gain
                    cands.append((e.dst_stage, fe, sc + step_val, new_prob,
                                  disc * self.stage_gamma, used | {(st_key, e.dst_stage)}))
            if not cands:
                break
            cands.sort(key=lambda item: item[2], reverse=True)
            if (hop + 1) % self.stage_chunk_size == 0 or hop + 1 == self.stage_horizon:
                # Prune while keeping diversity across first_edge
                kept: list[Path] = []
                seen_first: dict[tuple[int, bool, str], int] = {}
                for item in cands:
                    fe = item[1]
                    key = (fe.factor_id, fe.above, fe.dst_stage) if fe is not None else (-1, True, "")
                    if seen_first.get(key, 0) < max(1, self.stage_beam_width // max(1, len(edges))):
                        kept.append(item)
                        seen_first[key] = seen_first.get(key, 0) + 1
                    if len(kept) >= self.stage_beam_width:
                        break
                for item in cands:
                    if len(kept) >= self.stage_beam_width:
                        break
                    if item not in kept:
                        kept.append(item)
                beam = kept
            else:
                beam = cands

        best = max(beam, key=lambda item: item[2])
        first_edge = best[1]
        if first_edge is None:
            return self._default_demand
        stage_id = self._stage_id_for(first_edge.dst_stage)
        src_id = self._stage_id_for(first_edge.src_stage)
        src_name = first_edge.src_stage
        if src_id == stage_id:
            src_id = stage_id + len(self._stage_ids) + 1
            src_name = first_edge.src_stage + "_prev"
        col = first_edge.factor_id
        conf = float(np.clip(first_edge.success_prob, 0., 1.0))
        ext_dim = self._ext_dim or self._obs_dim
        nodes = tuple(
            ScopedNode(col_i, "obs_%d" % col_i, "instant", state_start=col_i, state_stop=col_i + 1)
            for col_i in range(ext_dim)
        ) + (
            ScopedNode(stage_id, first_edge.dst_stage, "stage", key_signal=first_edge.dst_stage),
            ScopedNode(src_id, src_name, "stage", key_signal=src_name),
        )
        ledger = StageLedger(
            nodes=nodes,
            compositions=(Composition(stage_id, (col,), first_edge.support, conf),),
            links=(StageLink(src_id, stage_id, (col,), first_edge.support, 1.0, 1.0 - conf),),
        )
        # The bonus applies first-hop reach once. Retain downstream reach
        # and discount in the conditional utility passed to the lower level.
        if first_edge.source_support:
            stage_val = first_edge.arrival.value if first_edge.arrival else 0.
            utility = max(0., self.bonus_scale * best[2] / conf) if conf else 0.
        else:
            stage_val = max(0., self.bonus_scale * first_edge.mean_return)
            utility = None
        return ActiveStageDemand(
            stage_id=stage_id,
            stage_signal=first_edge.dst_stage,
            factor_id=col,
            threshold=first_edge.threshold,
            above=first_edge.above,
            stage_value=stage_val,
            confidence=conf,
            ledger=ledger,
            utility=utility,
            source_stage=first_edge.src_stage,
        )

    def factor_satisfied(self, states: np.ndarray) -> np.ndarray:
        """Return boolean mask of states satisfying the active demanded factor."""
        if self.demand is None or len(states) == 0:
            return np.zeros(len(states), dtype=bool)
        ext = self._extend_obs(states) if self._obs_dim > 0 else states
        col = self.demand.factor_id
        if col >= ext.shape[1]:
            return np.zeros(len(states), dtype=bool)
        vals = np.abs(ext[:, col]) if self.demand.magnitude else ext[:, col]
        if self.demand.above:
            return vals >= self.demand.threshold
        return vals <= self.demand.threshold

    def _verified(self, stage_id: int, col: int, above: bool, magnitude: bool = False) -> bool:
        direction = self._predicates.get((stage_id, col))
        if direction is not None and direction != (above, magnitude):
            return False
        factor = self.belief.factor_of(stage_id, col)
        return (factor is not None and factor.support >= self.min_factor_support
                and factor.credit > 0.0)

    def _edge_verified(self, src, dst, col, above, probability):
        if not self.split_credit:
            return self._verified(self._stage_ids[dst], col, above)
        item = self.passage_credit.get((src, dst, col, above, False))
        return bool(item and item.weight(probability, self.min_factor_support) > 0.)

    def _credit_weight(self, demand):
        if not self.split_credit:
            return float(self._verified(demand.stage_id, demand.factor_id,
                                        demand.above, demand.magnitude))
        # Synthetic defaults carry a heuristic confidence, not P(dst | src).
        if demand.source_stage != self._current_stage:
            return 0.
        key = (demand.source_stage, demand.stage_signal, demand.factor_id,
               demand.above, demand.magnitude)
        item = self.passage_credit.get(key)
        return item.weight(demand.confidence, self.min_factor_support) if item else 0.

    def return_key(self):
        d = self.demand
        if d is None:
            return None
        return (self._current_stage, d.stage_signal, d.factor_id, d.above, d.magnitude)

    def _demand_value(self) -> float:
        if self.demand.utility is not None:
            return self.demand.utility
        return float(self.belief.value_of(self.demand.stage_id, self.demand.stage_value))

    def stage_bonus(self, states: np.ndarray) -> np.ndarray:
        """Apply either legacy credit or observed realization times arrival lift.

        Neither establishes a return advantage for changing the action.
        Delayed action evidence is screened separately in the planner.
        """
        if self.demand is None or len(states) == 0:
            return np.zeros(len(states), dtype=float)
        if (self.demand.confidence < self.min_stage_confidence
                or self._low_return(self.demand.stage_signal)):
            return np.zeros(len(states), dtype=float)
        weight = self._credit_weight(self.demand)
        if weight <= 0.:
            return np.zeros(len(states), dtype=float)
        mask = self.factor_satisfied(states)
        val = self._demand_value()
        bonus = max(0.0, val * self.demand.confidence * weight)
        return np.where(mask, bonus, 0.0)

    def diagnostics(self) -> dict:
        """Read-only counters for quantity, quality, adoption and accuracy."""
        edges = []
        for src, items in sorted(self._stage_edges.items()):
            for edge in items:
                evidence = self.passage_credit.get(
                    (src, edge.dst_stage, edge.factor_id, edge.above, False), PassageCredit(),
                )
                edges.append({
                    "src": str(src),
                    "dst": str(edge.dst_stage),
                    "factor": int(edge.factor_id),
                    "above": edge.above,
                    "verified": self._edge_verified(src, edge.dst_stage, edge.factor_id,
                                                    edge.above, edge.success_prob),
                    "attempts": evidence.attempts,
                    "realized": evidence.realized,
                    "arrivals": evidence.arrivals,
                    "realization": evidence.realization if evidence.attempts else None,
                    "conditional_arrival": evidence.conditional_arrival if evidence.realized else None,
                    "split_weight": evidence.weight(edge.success_prob, self.min_factor_support),
                    "support": int(edge.support),
                    "success_prob": float(edge.success_prob),
                    "source_support": edge.source_support,
                    "safe_support": edge.safe_support,
                    "arrival_support": edge.arrival.support if edge.arrival else 0,
                    "arrival_value": edge.arrival.value if edge.arrival else None,
                    "advantage": edge.arrival.advantage if edge.arrival else None,
                    "mean_return": float(edge.mean_return),
                })
        factors = [
            {
                "stage_id": int(item.stage_id),
                "factor_id": int(item.factor_id),
                "support": int(item.support),
                "appeared": int(item.appeared),
                "stage_hits": int(item.stage_hits),
                "credit": float(item.credit),
            }
            for item in self.belief.factors
        ]
        validated = [
            item for item in factors
            if item["support"] >= self.min_factor_support and item["credit"] > 0.0
        ]
        demand = None
        if self.demand is not None:
            demand = {
                "stage_id": int(self.demand.stage_id),
                "stage_signal": str(self.demand.stage_signal),
                "factor_id": int(self.demand.factor_id),
                "confidence": float(self.demand.confidence),
                "stage_value": float(self.demand.stage_value),
                "utility": self.demand.utility,
                "source_stage": self.demand.source_stage,
            }
        validated_demand = None
        if self._validated_demand is not None:
            validated_demand = {
                "stage_id": int(self._validated_demand.stage_id),
                "stage_signal": str(self._validated_demand.stage_signal),
                "factor_id": int(self._validated_demand.factor_id),
                "confidence": float(self._validated_demand.confidence),
                "stage_value": float(self._validated_demand.stage_value),
                "utility": self._validated_demand.utility,
                "source_stage": self._validated_demand.source_stage,
            }
        attempts = self.goal_hits + self.goal_misses + self.factor_missing
        return {
            "admitted": sorted(self.admitted),
            "n_admitted": len(self.admitted),
            "n_cuts": len(self.cuts),
            "delayed_returns": self.returns.diagnostics() if self.returns else None,
            "n_passages": len(self.memory.segments) if self.memory else 0,
            "guard_stage_return": self.guard_stage_return,
            "arrival_returns": {
                name: {"episodes": n, "relative_return": gain, "blocked": self._low_return(name)}
                for name, (n, gain) in self._arrival_stats.items()
            },
            "n_stage_names": len(self._stage_ids),
            "n_stage_edges": len(edges),
            "stage_edges": edges,
            "split_credit": self.split_credit,
            "n_verified_edges": sum(int(edge["verified"]) for edge in edges),
            "demand": demand,
            "validated_demand": validated_demand,
            "belief_stages": [
                {
                    "stage_id": int(item.stage_id),
                    "value": float(item.value),
                    "support": int(item.support),
                }
                for item in self.belief.stages
            ],
            "belief_factors": factors,
            "n_factors": len(factors),
            "n_validated_factors": len(validated),
            "validated_factors": validated,
            "settlements": int(self.settlements),
            "goal_hits": int(self.goal_hits),
            "goal_misses": int(self.goal_misses),
            "factor_missing": int(self.factor_missing),
            "goal_censored": int(self.goal_censored),
            "goal_unwired": int(self.goal_unwired),
            "stage_arrival_precision": (
                float(self.goal_hits) / float(attempts) if attempts else 0.0
            ),
            "value_updates": int(self.value_updates),
            "value_mae": (
                float(self.value_abs_error) / float(self.value_updates)
                if self.value_updates else 0.0
            ),
            "value_bias": (
                float(self.value_bias) / float(self.value_updates)
                if self.value_updates else 0.0
            ),
            "min_factor_support": int(self.min_factor_support),
            "min_cut_gap": int(self.min_cut_gap),
            "min_stage_confidence": float(self.min_stage_confidence),
            "persist_validated_demand": bool(self.persist_validated_demand),
            "prefer_validated_factor": self.prefer_validated_factor,
            "use_regime": bool(self.use_regime),
        }

    def _validated_demand_alive(self) -> bool:
        demand = self._validated_demand
        if demand is None:
            return False
        return (
            (demand.source_stage is None or demand.source_stage == self._current_stage)
            and (demand.stage_signal in self.admitted or demand.stage_signal in ("pass", "cruise"))
            and self._credit_weight(demand) > 0.
        )

    def _restore_validated_demand(self) -> bool:
        if not self.persist_validated_demand or not self._validated_demand_alive():
            return False
        self.demand = self._validated_demand
        return True

    @contextmanager
    def evaluation(self):
        """Freeze learning, with an independent cursor for each evaluation run."""
        saved = (
            self.read_only, self._current_stage, self.demand, self._step_index,
            self._last_cut_step, self._last_trace, self._passage_decision,
            self._pending_return, self._pending_nodes, self._stage_ids, self.demand_met, self._hit_step,
        )
        self.read_only = True
        self._stage_ids = self._stage_ids.copy()
        try:
            yield
        finally:
            (
                self.read_only, self._current_stage, self.demand, self._step_index,
                self._last_cut_step, self._last_trace, self._passage_decision,
                self._pending_return, self._pending_nodes, self._stage_ids, self.demand_met, self._hit_step,
            ) = saved

    def _clear_passage(self) -> None:
        self._hit_step = None
        self.demand_met = False
        self._last_trace = None
        self._passage_decision = None
        self._pending_return = 0.0
        self._pending_nodes = []

    def begin_episode(self) -> None:
        if self.returns and not self.read_only:
            self.returns.reset_episode()
        self._clear_passage()
        self._current_stage = "start"
        self._step_index = 0
        self._last_cut_step = None
        if not self._restore_validated_demand():
            self.demand = self.plan_stage(self._current_stage)

    def record_decision(
        self,
        state_vec: np.ndarray,
        action: int,
        next_states_by_action: dict[int, np.ndarray],
        hit_steps: dict[int, int] | None = None,
    ) -> None:
        """Record a ``DemandTrace`` for the current decision using ``wire_factor_demand``."""
        if self.read_only:
            return
        if self.demand is None or (self.reward_mode == "consume" and self.demand_met):
            self._last_trace = None
            self._hit_step = None
            return
        self._hit_step = hit_steps.get(action) if hit_steps is not None else None
        held = (self.demand.factor_id,) if bool(self.factor_satisfied(state_vec[None])[0]) else ()
        successors = []
        for act, nxt in next_states_by_action.items():
            sat = (act in hit_steps if hit_steps is not None
                   else bool(self.factor_satisfied(nxt[None])[0]))
            successors.append(PredictedSuccessor(
                int(act),
                (self.demand.factor_id,) if sat else (),
                0.0,
            ))
        stage_val = self._demand_value()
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
        *,
        action: int | None = None,
    ) -> tuple[str, ...]:
        """Advance on every real transition. Only training settles credit."""
        step_index = self._step_index
        self._step_index += 1
        done = bool(done or signal.done)
        admitted_hits = self._gate_cut_signals(
            self._detect_signals(obs, next_obs, signal), step_index, self._last_cut_step,
        )
        if self.returns and not self.read_only:
            committed = self._last_trace is not None and (action is None or action == self._last_action)
            self.returns.observe(
                self.return_key() if committed else None, self._last_action,
                self._hit_step, signal, bool(admitted_hits), done,
            )
            self._hit_step = None
        if not self.read_only and self.demand is not None:
            self._observe_commit(next_obs, signal, action)
            if (admitted_hits or done) and self._passage_decision is not None:
                self._settle_passage(signal, admitted_hits)
        # Only actual observations consume the request. The crossing state
        # also becomes the initial condition for the following passage.
        if admitted_hits or done:
            self._clear_passage()
        elif self.reward_mode == "consume" and not self.demand_met and self.demand:
            self.demand_met = bool(self.factor_satisfied(np.stack((obs, next_obs))).any())
        if admitted_hits and not done:
            self._current_stage = admitted_hits[0]
            self._last_cut_step = step_index
            self.demand = self.plan_stage(self._current_stage)
            self._restore_validated_demand()
        return admitted_hits

    def _observe_commit(self, next_obs: np.ndarray, signal: Signal, action: int | None) -> None:
        self._pending_return += float(signal.dopamine)
        trace, self._last_trace = self._last_trace, None
        # A new plan (or a random action) must not erase a prior committed
        # prediction. Keep one witness per passage, never one reward per frame.
        if trace is not None and (action is None or action == self._last_action):
            wired = any(w.action == self._last_action for w in trace.wired)
            if self._passage_decision is None or (
                wired and not self._pending_nodes
            ):
                self._passage_decision = (trace, self._last_action)
        if self._passage_decision is None or self._pending_nodes:
            return
        witness, committed = self._passage_decision
        if (any(w.action == committed for w in witness.wired)
                and self.factor_satisfied(next_obs[None])[0]):
            self._pending_nodes.append(self.demand.factor_id)

    def _settle_passage(self, signal: Signal, admitted_hits: tuple[str, ...]) -> None:
        settled_demand = self.demand
        trace, committed = self._passage_decision
        is_cut = bool(admitted_hits)
        # A graph stage names the admitted cut that opens it.  Synthetic
        # default stages ("pass") are not cut signals themselves, so any
        # admitted boundary is their passage; a named stage must see its own
        # signal or it is only a censored/withdrawn demand, never an arrival.
        demanded = self.demand.stage_signal
        if demanded in self.admitted:
            stage_hit = bool(admitted_hits and demanded == admitted_hits[0])
        elif demanded == "terminal":
            stage_hit = not is_cut
        else:
            # Only the synthetic default stages are opened by any boundary.
            stage_hit = bool(is_cut and demanded in ("pass", "cruise"))
        observed_stage = (
            self.demand.stage_id
            if float(signal.pain) <= 0.5 and stage_hit else None
        )
        censored = float(signal.pain) <= 0.5 and not stage_hit
        role = "terminal" if float(signal.pain) > 0.5 else "commit"
        goal: GoalTrace = goal_from_demand(
            trace,
            committed,
            tuple(self._pending_nodes),
            observed_stage,
            1.0 if settled_demand.utility is not None else self._pending_return,
            role=role,
            censored=censored,
        )
        # A different observed exit closes a next-exit prediction as a miss.
        # The legacy stage belief separately treats it as a withdrawn goal.
        if (settled_demand.source_stage == self._current_stage
                and settled_demand.factor_id in goal.factor_ids):
            route = self.return_key()
            evidence = self.passage_credit.get(route, PassageCredit())
            self.passage_credit[route] = evidence.observe(
                settled_demand.factor_id in goal.observed_nodes,
                observed_stage == goal.stage_id,
            )
        prior = self.belief
        key = (goal.stage_id, settled_demand.factor_id)
        predicate = (settled_demand.above, settled_demand.magnitude)
        if self._predicates.get(key, predicate) != predicate:
            prior = WiringBelief(prior.stages, tuple(
                f for f in prior.factors if (f.stage_id, f.factor_id) != key
            ))
        posterior, update = settle(prior, goal, rate=0.25, clip=1.0)
        if update.applied:
            self.belief = posterior
            self._predicates[key] = predicate
            self.settlements += 1
            if update.reason == "factor_missing":
                self.factor_missing += 1
            elif update.reason == "commit":
                if goal.observed_stage == goal.stage_id:
                    self.goal_hits += 1
                else:
                    self.goal_misses += 1
                self.value_updates += 1
                self.value_abs_error += abs(float(update.error))
                self.value_bias += float(update.error)
            if self.persist_validated_demand and self._credit_weight(settled_demand) > 0.:
                self._validated_demand = settled_demand
        elif update.reason == "unwired":
            self.goal_unwired += 1
        if goal.censored:
            self.goal_censored += 1
