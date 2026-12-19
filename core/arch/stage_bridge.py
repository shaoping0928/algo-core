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
from dataclasses import dataclass, replace
from typing import NamedTuple, Sequence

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
from .conditional_transition import ConditionalTransition, MAX_SHARED, observable_concepts
from .stage_dynamics import exit_conditions, exit_counts, motion_split
from .passage_transfer import PassageTransfer
from .stage_returns import StageReturns
from .stage_rule_memory import StageRuleMemory
from .stage_partition import StagePartitionMemory, intact_episodes
from .stage_values import ArrivalValue, arrival_values
from .stage_rank import TransitionCase, factor_lift
from .types import Signal, Transition

_TERMINAL_SIGNALS = ("done",)


class EvidenceKey(NamedTuple):
    source: str
    target: str
    factor: int
    above: bool
    magnitude: bool
    threshold: float
    schema: str
    projection: str | None
    pre_exit: bool = False
    expression: str | None = None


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
    pre_exit: bool = False
    condition: ConditionalTransition | None = None
    # Compare realized arrivals to P(exit | source), not to the prediction
    # already conditioned on the requested factors being present.
    source_rate: float | None = None
    # Only pooled boundary proposals carry a source-averaged survival prior.
    pooled_survival: float | None = None


@dataclass(frozen=True)
class ReviewForecast:
    """An uncommitted within-passage forecast, never a planning input."""
    proposal: ActiveStageDemand
    route: EvidenceKey
    realized: bool = False


@dataclass(frozen=True)
class StageMacroEdge:
    """One macro transition ``src_stage -> dst_stage`` gated by a factor."""

    src_stage: str
    dst_stage: str
    factor_id: int | None
    threshold: float
    above: bool
    mean_return: float
    success_prob: float
    support: int
    source_support: int = 0
    safe_support: int = 0
    arrival: ArrivalValue | None = None
    magnitude: bool = False
    pre_exit: bool = False
    condition: ConditionalTransition | None = None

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
        action_contrast: bool = False,
        stage_horizon: int = 4,
        stage_beam_width: int = 8,
        stage_chunk_size: int = 2,
        stage_gamma: float = 0.95,
        lead_steps: float = 8.0,
        shadow_transfer: bool = False,
        rule_memory: bool = False,
        partition_memory: bool = False,
        demand_review: bool = False,
        value_mode: str = "legacy",
        event_horizons: tuple[int, ...] = (),
    ):
        if value_mode not in ("legacy", "split", "validated"):
            raise ValueError("value_mode must be legacy, split or validated")
        self.value_mode = value_mode
        self.demand_review = bool(demand_review or value_mode != "legacy")
        self.progress = None
        if value_mode == "validated":
            from .stage_progress import StageProgress
            self.progress = StageProgress()
        self._boundary_goals = {}
        self.partition_memory = StagePartitionMemory() if partition_memory else None
        self.event_memory = None
        if event_horizons != ():
            from .stage_events import StageEventMemory
            self.event_memory = StageEventMemory(event_horizons)
        self.rule_memory = StageRuleMemory() if rule_memory else None
        self.transfer = PassageTransfer() if shadow_transfer else None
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
        self.review_proposal: ReviewForecast | None = None
        self.review_evidence: dict[EvidenceKey, PassageCredit] = {}
        self._default_demand: ActiveStageDemand | None = None
        self.transition_counts: dict[str, dict[str, int]] = {}
        self._stage_edges: dict[str, list[StageMacroEdge]] = {}
        self._continuations: dict[str, list[StageMacroEdge]] = {}
        self.exit_conditions = {}
        self._shared = None
        self._condition_width = 0
        self._stage_ids: dict[str, int] = {}
        self._medians: np.ndarray | None = None
        self._current_stage: str = "start"
        self.belief = WiringBelief()
        self.split_credit = bool(split_credit)
        self.action_contrast = bool(action_contrast)
        self._planned_contrast = None
        self._pending_contrasts = []
        self._action_evidence = None
        # Separate from arrival belief. A matched forecast is not a return estimate.
        self.action_evidence = {}
        self.passage_credit: dict[tuple, PassageCredit] = {}
        self.credit_revalidations: int = 0
        # The public belief remains a latest-value diagnostic view. Planning
        # and learning look up the exact route, including its predicate.
        self._route_beliefs: dict[tuple, WiringBelief] = {}
        self._witness_step = None
        self._witness_route = self._planned_route = None
        self._observed_step = None
        self.last_settlement = None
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

    def reset_stream(self):
        """A run that reuses episode numbers cannot validate an old trial."""
        self.review_proposal = None
        self.review_evidence.clear()
        if self.partition_memory is not None:
            self.partition_memory = StagePartitionMemory()
        if self.rule_memory is not None:
            self.rule_memory = StageRuleMemory()
        if self.event_memory is not None:
            self.event_memory.reset()

    def cut_schema(self) -> str:
        """Keep online stage counts apart when the meaning of a cut changes."""
        from hashlib import sha256
        sig = sha256(repr((self.min_cut_gap, sorted(self.admitted))).encode())
        if self._jump_thresholds is not None and any(name.startswith("jump_") for name in self.admitted):
            for i, threshold in enumerate(self._jump_thresholds):
                if f"jump_{i}" in self.admitted:
                    sig.update(float(threshold).hex().encode())
        if any(name.startswith("regime_") for name in self.admitted):
            sig.update(repr(self._regime_pred).encode())
            if self._regime_pred and self._regime_pred[0] >= self._obs_dim:
                sig.update(self._lead_proj[:, self._regime_pred[0] - self._obs_dim].tobytes())
        return sig.hexdigest()

    def exit_distribution(self, source: str, state=None) -> dict[str, float]:
        """All observed exits, including unsafe and non-actionable ones."""
        counts = self.transition_counts.get(source, {})
        total = sum(counts.values())
        prior = {target: count / total for target, count in counts.items()}
        if state is None or not prior:
            return prior
        x = self._condition_inputs(np.asarray(state, dtype=float).reshape(1, -1))
        scores = {}
        for target, prob in prior.items():
            rule = self.exit_conditions.get((source, target))
            scores[target] = float(rule.probability(x)[0]) if rule else prob
        normalizer = sum(scores.values())
        return {k: v / normalizer for k, v in scores.items()} if normalizer else prior

    def _condition_inputs(self, states):
        base = self._extend_obs(states) if self._obs_dim else states
        x = base[:, :self._condition_width] if self._condition_width else base
        if self._shared is not None:
            x = np.column_stack((x, self._shared.columns(x)))
        return x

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
        if bool(signal.done):
            # The environment can return its reset observation on this step.
            # It cannot also be a physical jump or a regime crossing.
            return _TERMINAL_SIGNALS
        tags: list[str] = []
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

    def predicted_crossings(self, before, after, offset, *, target_signal=None):
        """First admitted observable signal, with the same priority as observe_step.

        A simulated state has no terminal label. Termination risk stays in
        the planner's risk model. No simulated crossing advances real memory.
        """
        closed = np.zeros(len(before), dtype=bool)
        target = closed.copy()
        if (self._last_cut_step is not None and
                self._step_index + offset - self._last_cut_step < self.min_cut_gap):
            return closed, target

        def mark(name, mask):
            if name in self.admitted:
                if name == (self.demand.stage_signal if target_signal is None else target_signal):
                    target[:] |= mask & ~closed
                closed[:] |= mask

        if self._jump_thresholds is not None:
            for i, threshold in enumerate(self._jump_thresholds):
                if f"jump_{i}" in self.admitted:
                    mark(f"jump_{i}", np.abs(after[:, i] - before[:, i]) > threshold)
        if self._regime_pred is not None:
            col, magnitude, threshold = self._regime_pred
            x, y = self._extend_obs(before)[:, col], self._extend_obs(after)[:, col]
            if magnitude:
                x, y = abs(x), abs(y)
            mark("regime_enter", (x <= threshold) & (y > threshold))
            mark("regime_exit", (y <= threshold) & (x > threshold))
        return closed, target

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
                if sigs and not row.signal.done:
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
            origin = None
            if rows and all(r.episode == ep and r.step == rows[0].step + i
                            for i, r in enumerate(rows)):
                origin = (int(ep), int(rows[0].step))
            trajs.append(Trajectory(tuple(steps), origin))
        return tuple(trajs)

    def _admit_boundaries(self, paths, columns):
        """Measure each moving observation once. Closure is a factual label."""
        cut = max(1, int(.7 * len(paths)))
        train = paths[:cut]
        holdout = paths[cut:] or train
        cuts = (admit_signals(train, holdout, columns, min_separation=self.min_separation)
                if columns else ())
        # Never infer terminal labels from motion (or from reset coordinates).
        physical = tuple(c for c in cuts if c.key_signal not in _TERMINAL_SIGNALS)
        if any(path.steps and path.steps[-1].role == "terminal" for path in paths):
            return (SignalCut("done", 0., 0., True),) + physical
        return physical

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
            output.append(Trajectory(tuple(steps), traj.origin))
        return tuple(output)

    def fit(self, transitions: Sequence[Transition], *, concepts=None) -> None:
        if self.event_memory is not None and self.read_only:
            raise RuntimeError("cannot fit event partitions in evaluation mode")
        if self.progress is not None:
            if self.read_only:
                raise RuntimeError("cannot fit stage progress in evaluation mode")
            self.progress.refit()
        rows = list(transitions)
        if len(rows) < 8:
            return
        grouped: dict[int, list[Transition]] = {}
        for row in rows:
            grouped.setdefault(int(row.episode), []).append(row)
        # A replay can contain a clipped head, but cannot connect a gap,
        # count an address twice or continue past an earlier terminal.
        # Filter before *all* fits, including the old detector's validation.
        grouped = intact_episodes(grouped, allow_clipped_heads=True)
        if sum(map(len, grouped.values())) < 8:
            return
        stream = self.rule_memory or self.partition_memory
        if stream is not None:
            if self.read_only:
                raise RuntimeError("cannot fit stage rules in evaluation mode")
            # This opt-in mode consumes a stream of increasing episode IDs.
            # Replaying an old window cannot advance or discard a generation.
            last = stream.last_episode
            if last is not None and max(grouped) <= last:
                return
        if self.rule_memory is not None:
            pending = self.rule_memory.before_fit(self, grouped)
        self.review_proposal = None  # A pending forecast cannot cross a refit.
        first = next(iter(grouped.values()))[0]
        self._obs_dim = int(np.asarray(first.obs, dtype=float).size)

        # Detect monotone drift channels first so coupled/regime views exclude them
        drift: set[int] = set()
        corroborated_drift: set[int] = set()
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
                if max(increasing, decreasing) >= 2:
                    corroborated_drift.add(col)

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

        # Keep the projection and threshold search on the earlier partition.
        ordered = [r for ep in sorted(grouped) for r in sorted(grouped[ep], key=lambda r: r.step)
                   if not r.signal.done]
        fit_episodes = set(sorted(grouped)[:max(1, int(.7 * len(grouped)))])
        split = sum(r.episode in fit_episodes for r in ordered)
        if len(grouped) == 1:
            split = int(.7 * len(ordered))
        non_term_obs = [
            np.asarray(row.obs, dtype=float).reshape(-1)[:self._obs_dim]
            for row in ordered
        ]
        non_term_nxt = [
            np.asarray(row.next_obs, dtype=float).reshape(-1)[:self._obs_dim]
            for row in ordered
        ]
        if split >= 16:
            X_obs = np.vstack(non_term_obs[:split])
            X_nxt = np.vstack(non_term_nxt[:split])
            dX = X_nxt - X_obs
            # Mask inputs before fitting. Removing only the projected clock
            # column still lets a clock explain every other velocity.
            X_obs[:, list(drift)] = 0.
            dX[:, list(drift)] = 0.
            reg = 1e-4 * np.eye(self._obs_dim)
            W_vel = np.linalg.solve(X_obs.T @ X_obs + reg, X_obs.T @ dX)
            self._lead_proj = np.eye(self._obs_dim) + self.lead_steps * W_vel
            self._lead_proj[list(drift), :] = 0.
        else:
            self._lead_proj = None

        # Returns are labels for the planning view only.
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
        self._jump_thresholds[list(drift)] = np.finfo(float).max
        physical_ids = tuple(i for i in range(self._obs_dim) if i not in drift)

        # First evaluate discrete jump/event cuts cleanly without regime cuts mixing into macro edges;
        # only if no jump_ signal is admitted on holdout, activate the continuous coupled regime view.
        self._regime_pred = None
        trajs_jump = self._build_trajectories(grouped, instant_ids)
        cuts_jump = self._admit_boundaries(trajs_jump, physical_ids)
        admitted_jump = _admitted(cuts_jump)
        has_jump = any(sig.startswith("jump_") for sig in admitted_jump)
        # The active bridge still applies its original priority. The event
        # comparison needs a motion proposal even when a jump is available.
        regime = None
        if (not has_jump or self.event_memory is not None) and self.use_regime and 0 < split < len(ordered):
            x, z = np.vstack(non_term_obs), np.vstack(non_term_nxt)
            regime = motion_split(
                self._extend_obs(x), self._extend_obs(z), z - x,
                np.asarray([r.action for r in ordered]), split, drift, self.min_support,
            )
        if self.event_memory is not None:
            self.event_memory.update(self, grouped, regime, concepts, drift=drift,
                                     corroborated=corroborated_drift)
        if has_jump:
            trajs = trajs_jump
            self.cuts = cuts_jump
            self.admitted = admitted_jump
        else:
            self._regime_pred = regime
            trajs = self._build_trajectories(grouped, instant_ids)
            self.cuts = self._admit_boundaries(trajs, physical_ids)
            self.admitted = _admitted(self.cuts)
        if self.partition_memory is not None and self.partition_memory.update(self, grouped, drift):
            # The proposal can differ from the deployed cut and projected column.
            # Rebuild all dependent training views before fitting exit conditions.
            E_all = self._extend_obs(E_all[:, :self._obs_dim])
            self._ext_dim = E_all.shape[1]
            instant_ids = tuple(range(self._ext_dim))
            trajs = self._build_trajectories(grouped, instant_ids)
        self.memory = build_passage_memory(
            self._gated_trajectories(trajs), self.admitted, instant_ids,
        )
        self.transition_counts = exit_counts(self.memory.segments)
        if self.transfer is not None:
            partial = {idx for idx, ep in enumerate(sorted(grouped))
                       if sorted(r.step for r in grouped[ep]) != list(range(len(grouped[ep])))}
            self.transfer.censor()
            self.transfer.fit(self.cut_schema(), self.memory.segments, self._obs_dim, partial)
        self._measure_arrivals(ret_list, trajs)
        medians = np.median(E_all, axis=0)
        cases: list[TransitionCase] = []
        arrivals, defaults = arrival_values(self.memory, trajs, self.stage_gamma)
        # A cached plan embeds the previous graph's thresholds and payoffs.
        # Retain learned credit, but never reapply that plan after a refit.
        self._validated_demand = None
        raw_macro: list[tuple[str, str, tuple[int, ...], bool, float]] = []
        for passage in self.memory.segments:
            before = dict(trajs[passage.trajectory_index].steps[passage.stop - 1].readings)
            factors = tuple(
                col if value >= medians[col] else col + self._ext_dim
                for col, value in before.items()
                if col % self._obs_dim not in drift
            )
            raw_macro.append((
                passage.source, passage.key_signal, factors,
                passage.reached, passage.native_return,
            ))
            cases.append(TransitionCase(factors, passage.reached))

        search_dim = self._obs_dim if any(sig.startswith("jump_") for sig in self.admitted) else self._ext_dim
        self._medians = medians.copy()
        # A coordinate that only advances by a fixed increment between
        # discontinuities can locate a boundary but cannot steer toward it.
        fixed, clocks = set(), set()
        for col in range(self._obs_dim):
            steps = [float(z[col] - x[col]) for x, z in zip(non_term_obs, non_term_nxt)
                     if abs(z[col] - x[col]) <= self._jump_thresholds[col]]
            if steps and np.ptp(steps) < 1e-6:
                fixed.add(col)
                if abs(np.mean(steps)) > 1e-6:
                    clocks.add(col)
        blocked = {i for i in range(search_dim) if i % self._obs_dim in (excluded | fixed)}
        alternatives = {} if self.prefer_validated_factor else None
        self._condition_width = search_dim
        self._shared = observable_concepts(concepts, self._obs_dim, blocked, excluded=drift)
        self.exit_conditions = exit_conditions(
            self.memory.segments, trajs, search_dim, blocked, self.min_support,
            alternatives=alternatives, features=self._shared)
        if self.rule_memory is not None:
            self.exit_conditions = self.rule_memory.select(
                self, grouped, pending, self.exit_conditions, blocked)
        self._build_stage_edges(raw_macro, medians, excluded, search_dim=search_dim,
                                arrivals=arrivals, conditions=self.exit_conditions,
                                alternatives=alternatives)

        self._boundary_goals = {}
        if len(cases) < 2 * self.min_support:
            self.demand = None
            self._default_demand = None
            self.ledger = None
            return

        def default_utility(name):
            estimate = defaults.get(name)
            if estimate is None or estimate.support < self.min_support:
                return 0.
            gain = estimate.advantage if self.value_mode == "legacy" else estimate.survival
            return max(0., self.bonus_scale * gain)

        regime_col = None if self._regime_pred is None else int(self._regime_pred[0])
        regime_allowed = (
            self.use_regime
            and self._regime_pred is not None
            and not any(sig.startswith("jump_") for sig in self.admitted)
            and self._regime_factor_allowed(regime_col, excluded | clocks)
        )
        if self.demand_review and regime_allowed:
            col, magnitude, threshold = self._regime_pred
            # Match the detector exactly: enter is strictly above the cut.
            # The ordinary factor operator is inclusive on either side.
            for name, above in (("regime_enter", True), ("regime_exit", False)):
                if name in self.admitted:
                    limit = float(np.nextafter(float(threshold), np.inf)) if above else threshold
                    self._boundary_goals[name] = (col, above, limit, magnitude)
        self._revalidate_credit(trajs)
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
            # Confidence in a proposed goal belongs to the planning view.
            attempts = sum(p.key_signal == name for p in self.memory.segments)
            confidence = min(1., support / max(1, attempts))
            # Pooled fallback estimates have no specific origin. The actual
            # source still scopes every committed evidence key.
            src_id = self._stage_id_for("pooled")
            ledger = StageLedger(
                nodes=nodes + (ScopedNode(src_id, "pooled", "stage", key_signal="pooled"),),
                compositions=(Composition(stage_id, (col,), support, confidence),),
                links=(StageLink(src_id, stage_id, (col,), support, 1., 1. - confidence),),
            )
            self.ledger = ledger
            self._default_demand = ActiveStageDemand(
                stage_id=stage_id,
                stage_signal=name,
                factor_id=col,
                threshold=thr,
                above=above,
                stage_value=estimate.value,
                confidence=confidence,
                ledger=ledger,
                magnitude=mag,
                utility=stage_val,
                pooled_survival=estimate.survival,
            )
            # Expose the pooled direction after fitting. begin_episode
            # selects a source-specific transition for the live cursor.
            self.demand = self.plan_stage("start") if self.demand_review else self._default_demand
            return

        if self.demand_review:
            # A pooled survival correlation has no named first hop.
            self._default_demand = None
            self.demand = self.plan_stage("start")
            self.ledger = self.demand.ledger if self.demand else None
            return
        best_fid = None
        best_gap = 0.0
        best_conf = 0.0
        case_tuple = tuple(cases)
        # The polarity offset belongs to the full representation even when
        # only the raw observation columns are eligible for a jump demand.
        for fid in range(2 * self._ext_dim):
            col = fid % self._ext_dim
            if col >= search_dim or col % self._obs_dim in (excluded | clocks):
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
            self._default_demand = None
            self.demand = self.plan_stage("start")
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
            base = 2 * max(self._obs_dim, 1) + MAX_SHARED
            self._stage_ids[stage_name] = base + len(self._stage_ids)
        return self._stage_ids[stage_name]

    def _build_stage_edges(
        self,
        raw_macro: list[tuple[str, str, tuple[int, ...], bool, float]],
        medians: np.ndarray,
        drift: set[int],
        search_dim: int | None = None,
        arrivals: dict[tuple[str, str], ArrivalValue] | None = None,
        conditions=None, alternatives=None,
    ) -> None:
        """Build abstract macro-transition graph ``src_stage -> dst_stage``."""
        self._stage_edges = {}
        self._continuations = {}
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
            condition = conditions.get((src, dst)) if conditions is not None else None
            for rule in (alternatives or {}).get((src, dst), ()):
                if self._edge_verified(src, dst, rule.column, rule.above, prob,
                                       rule.threshold, rule.magnitude, True, rule):
                    condition = rule
                    break
            col, above, threshold, magnitude = None, False, 0., False
            if condition is not None:
                col, above = condition.column, condition.above
                threshold, magnitude = condition.threshold, condition.magnitude
            elif conditions is None:
                # Explicit feature cases supplied without raw trajectories.
                src_cases = tuple(
                    TransitionCase(fids, d == dst)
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
                            and self._edge_verified(src, dst, col_i, fid < ext_dim, prob, medians[col_i])):
                        verified_gap = gap
                        verified_fid = fid
                if verified_fid is not None:
                    best_fid = verified_fid
                if best_fid is not None:
                    col = best_fid % ext_dim
                    above = best_fid < ext_dim
                    threshold = float(medians[col])
            mean_ret = float(np.mean([ret for _, _, ret in items]))
            edge = StageMacroEdge(
                src_stage=src,
                dst_stage=dst,
                factor_id=col,
                threshold=threshold,
                above=above,
                magnitude=magnitude,
                pre_exit=condition is not None,
                condition=condition,
                mean_return=mean_ret,
                success_prob=prob,
                support=len(items),
                source_support=len(by_src[src]),
                safe_support=safe,
                arrival=(arrivals or {}).get((src, dst)),
            )
            # Only the first hop must supply a local demand. A later
            # observed transition can carry downstream utility without
            # inventing a prerequisite from another route.
            graph = self._continuations if col is None else self._stage_edges
            graph.setdefault(src, []).append(edge)

    def _eval_readings(self, readings: dict[int, float], terms) -> bool | None:
        for col, above, magnitude, threshold in terms:
            if col not in readings:
                return None
            val = abs(readings[col]) if magnitude else readings[col]
            if not (val >= threshold if above else val <= threshold):
                return False
        return True

    def _segment_hit(self, segment, trajs, terms, *, pre_exit: bool) -> bool | None:
        steps = trajs[segment.trajectory_index].steps[segment.start:segment.stop]
        if not steps:
            return None
        if pre_exit:
            return self._eval_readings(dict(steps[-1].readings), terms)
        saw_valid = False
        for step in steps:
            hit = self._eval_readings(dict(step.readings), terms)
            if hit is True:
                return True
            if hit is False:
                saw_valid = True
        return False if saw_valid else None

    def _revalidate_credit(self, trajs: tuple[Trajectory, ...]) -> int:
        """Re-validate previously earned passage credit on new trajectories after refit.

        Never blindly copies old credit across a partition change: requires an
        already-verified old route for the same (src, dst), observable predicate
        agreement on the newly fitted passages, and confirmed conditional arrival
        lift above the new edge baseline.
        """
        if not self.passage_credit or not self.memory.segments:
            return 0
        sources = sorted(set(self._stage_edges) | set(self._continuations))
        by_src: dict[str, list] = {}
        for seg in self.memory.segments:
            by_src.setdefault(seg.source, []).append(seg)
        revalidated = 0
        for src in sources:
            segments = by_src.get(src)
            if not segments:
                continue
            for edge in self._entry_edges(src, None):
                if edge.factor_id is None:
                    continue
                new_key = self._route(
                    edge.src_stage, edge.dst_stage, edge.factor_id,
                    edge.above, edge.magnitude, edge.threshold,
                    edge.pre_exit, edge.condition,
                )
                existing = self.passage_credit.get(new_key)
                if existing is not None and existing.attempts >= self.min_factor_support:
                    continue
                new_terms = (
                    edge.condition.terms if edge.condition is not None
                    else ((int(edge.factor_id), bool(edge.above),
                           bool(edge.magnitude), float(edge.threshold)),)
                )
                old_candidates = [
                    (k, v) for k, v in list(self.passage_credit.items())
                    if k != new_key
                    and k.source == edge.src_stage
                    and k.target == edge.dst_stage
                    and not k.projection
                    and not k.expression
                    and 0 <= int(k.factor) < self._obs_dim
                    and v.attempts >= self.min_factor_support
                    and v.weight(edge.success_prob, self.min_factor_support) > 0.0
                ]
                if not old_candidates:
                    continue
                best_credit = None
                best_score = 0.0
                for old_key, old_credit in old_candidates:
                    old_terms = ((int(old_key.factor), bool(old_key.above),
                                  bool(old_key.magnitude), float(old_key.threshold)),)
                    new_hits = 0
                    new_arrivals = 0
                    both_hits = 0
                    union_hits = 0
                    for seg in segments:
                        n_hit = self._segment_hit(seg, trajs, new_terms, pre_exit=edge.pre_exit)
                        o_hit = self._segment_hit(seg, trajs, old_terms, pre_exit=old_key.pre_exit)
                        if n_hit is None or o_hit is None:
                            continue
                        if n_hit:
                            new_hits += 1
                            if seg.reached and seg.key_signal == edge.dst_stage:
                                new_arrivals += 1
                        if n_hit and o_hit:
                            both_hits += 1
                        if n_hit or o_hit:
                            union_hits += 1
                    if new_hits < self.min_support or union_hits == 0:
                        continue
                    overlap = both_hits / union_hits
                    new_cond = new_arrivals / new_hits
                    if overlap < 0.5 or new_cond <= edge.success_prob:
                        continue
                    attempts = min(old_credit.attempts, new_hits)
                    conservative_rate = min(old_credit.conditional_arrival, new_cond)
                    arrivals = int(round(conservative_rate * attempts))
                    candidate = PassageCredit(attempts, attempts, arrivals)
                    weight = candidate.weight(edge.success_prob, self.min_factor_support)
                    if weight > best_score:
                        best_score = weight
                        best_credit = candidate
                if best_credit is not None:
                    self.passage_credit[new_key] = best_credit
                    self.credit_revalidations += 1
                    revalidated += 1
        return revalidated

    def _entry_edges(self, source, observation):
        """Only request a change on an observed first hop from this source."""
        edges = list(self._stage_edges.get(source, ()))
        # A known crossing can be a goal in its own right. A continuation
        # without an observable destination predicate stays downstream only.
        # Never take the next stage's condition or pooled utility as our own.
        for edge in self._continuations.get(source, ()):
            predicate = self._boundary_goals.get(edge.dst_stage)
            if predicate is not None and edge.safe_support >= self.min_support:
                col, above, threshold, magnitude = predicate
                edges.append(replace(edge, factor_id=col, above=above,
                                     threshold=threshold, magnitude=magnitude))
        if observation is None:
            return edges
        state = np.asarray(observation, float).reshape(1, -1)
        return [edge for edge in edges if not self.test_demand(edge, state)[0]]

    def _review_unmet(self, obs, next_obs, signal, hits):
        """Reopen a lost condition once. Score only subsequent real facts."""
        closing = bool(hits or signal.done)
        trial = self.review_proposal
        if trial is None:
            if (closing or self.demand is not None or self._last_trace is not None
                    or self._passage_decision is not None):
                return
            edges = self._entry_edges(self._current_stage, None)
            if not edges:
                return
            states = np.stack((obs, next_obs))
            for edge in edges:
                before, after = self.test_demand(edge, states)
                if before and not after:
                    candidate = self.plan_stage(self._current_stage, observation=next_obs)
                    if candidate is not None:
                        self.review_proposal = ReviewForecast(candidate, self.return_key(candidate))
                    break
            return
        proposal = trial.proposal
        if self.return_key(proposal) != trial.route:
            self.review_proposal = None
            return
        if not closing:
            if not proposal.pre_exit and not trial.realized and self.test_demand(proposal, next_obs[None])[0]:
                self.review_proposal = replace(trial, realized=True)
            return
        # Settle a factual crossing, independently of its reward or pain.
        arrived = bool(not signal.done and hits and hits[0] == proposal.stage_signal)
        if proposal.pre_exit:
            realized = self.test_demand(proposal, obs[None])[0]
        else:
            realized = trial.realized or (
                arrived and self.test_demand(proposal, next_obs[None])[0])
        prior = self.review_evidence.get(trial.route, PassageCredit())
        self.review_evidence[trial.route] = prior.observe(realized, arrived)
        self.review_proposal = None

    def _edge_gain(self, edge, *, first):
        """Charge the source survival contrast once, never again on later hops.

        Only a supported choice between safe destinations can add another
        contrast. A lone safe exit can still transmit downstream evidence.
        """
        a = edge.arrival
        if a is not None and a.support < self.min_support:
            return 0.
        if self.value_mode == "legacy" or a is None or not a.safe_support:
            return edge.advantage
        contrast = a.within_safe if a.alternative_support >= self.min_support else 0.
        if not first:
            return contrast
        prior = self._default_demand
        if (a.survival > 0. and prior is not None and prior.pooled_survival is not None
                and not edge.pre_exit and edge.condition is None and edge.success_prob > 0.
                and edge.dst_stage in self._boundary_goals and edge.dst_stage == prior.stage_signal
                and prior.confidence >= self.min_stage_confidence):
            # Preserve the existing marginal price of this observable boundary.
            # Only survival is pooled. The source contrast and later hops stay
            # independent. plan_stage will apply first-hop reach exactly once.
            return prior.pooled_survival * prior.confidence / edge.success_prob + contrast
        return a.survival + contrast

    def plan_stage(self, current_stage: str, *, observation=None) -> ActiveStageDemand | None:
        """Multi-step pruned beam search on the stage graph; return 1st-step demand."""
        edges = (self._entry_edges(current_stage, observation) if self.demand_review
                 else self._stage_edges.get(current_stage))
        if not edges:
            return None if self.demand_review else self._default_demand
        # Each directed transition may supply evidence only once per plan.
        # Otherwise an A -> B -> A cycle can inflate a demand with depth.
        Path = tuple[str, StageMacroEdge | None, float, float, float, frozenset]

        beam: list[Path] = [
            (current_stage, None, 0.0, 1.0, 1.0, frozenset()),
        ]
        for hop in range(self.stage_horizon):
            cands: list[Path] = []
            for st_key, first_e, sc, prob, disc, used in beam:
                successors = list(edges if first_e is None else self._stage_edges.get(st_key, ()))
                if first_e is not None:
                    successors.extend(self._continuations.get(st_key, ()))
                out_edges = [e for e in successors
                             if (st_key, e.dst_stage) not in used]
                if not out_edges:
                    cands.append((st_key, first_e, sc, prob, disc, used))
                    continue
                for e in out_edges:
                    fe = e if first_e is None else first_e
                    # The current hop can be influenced by satisfying its
                    # guard. Future hops retain their marginal reach until
                    # the corresponding state is actually known.
                    reach = e.success_prob
                    if first_e is None and e.condition is not None:
                        reach = e.condition.lift * e.safe_support / e.support
                    new_prob = prob * reach
                    # Only the incremental advantage is additive across hops.
                    # Neither the passage sum nor the full return-to-go is.
                    gain = self._edge_gain(e, first=first_e is None)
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

        if self.demand_review:
            # At most one review per distinct first hop. The remaining hops
            # contribute utility only. An unverified proposal can collect
            # evidence, but stage_bonus still requires its own route credit.
            pending = None
            epistemic = None
            seen = set()
            for path in sorted(beam, key=lambda item: item[2], reverse=True):
                first = path[1]
                if first is None or path[2] <= 0. or first.dst_stage in seen:
                    continue
                seen.add(first.dst_stage)
                candidate = self._path_demand(path)
                if candidate.confidence < self.min_stage_confidence:
                    continue
                # Review eligibility independently of valuation. For a known
                # destination keep the fitted endpoint estimate. The path still
                # supplies its own source, predicate, ledger and credit key.
                prior = self._default_demand
                if (self.value_mode == "legacy" and prior is not None
                        and prior.utility is not None and not first.pre_exit
                        and first.dst_stage in self._boundary_goals
                        and first.dst_stage == prior.stage_signal
                        and prior.confidence >= self.min_stage_confidence
                        and candidate.confidence > 0.):
                    # stage_bonus multiplies by the first-hop confidence once.
                    # Keep that probability consistent with the source ledger.
                    price = prior.utility * prior.confidence
                    candidate = replace(candidate, utility=price / candidate.confidence)
                if self._low_return(candidate.stage_signal):
                    # Keep low-return routes eligible for epistemic credit
                    # accumulation while demand_price() still blocks bonus.
                    if epistemic is None:
                        epistemic = candidate
                    continue
                if current_stage == self._current_stage and self._credit_weight(candidate) > 0.:
                    return candidate
                if pending is None:
                    pending = candidate
            return pending if pending is not None else epistemic
        return self._path_demand(max(beam, key=lambda item: item[2]))

    def _path_demand(self, best):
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
        members = first_edge.condition.members if first_edge.condition else (col,)
        if first_edge.condition is not None:
            conf = first_edge.condition.present_rate * first_edge.safe_support / first_edge.support
        ext_dim = max(self._ext_dim or self._obs_dim, max(members) + 1)
        nodes = tuple(
            ScopedNode(col_i, "obs_%d" % col_i, "instant", state_start=col_i, state_stop=col_i + 1)
            for col_i in range(ext_dim)
        ) + (
            ScopedNode(stage_id, first_edge.dst_stage, "stage", key_signal=first_edge.dst_stage),
            ScopedNode(src_id, src_name, "stage", key_signal=src_name),
        )
        ledger = StageLedger(
            nodes=nodes,
            compositions=(Composition(stage_id, members, first_edge.support, conf),),
            links=(StageLink(src_id, stage_id, members, first_edge.support, 1.0, 1.0 - conf),),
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
            magnitude=first_edge.magnitude,
            pre_exit=first_edge.pre_exit,
            condition=first_edge.condition,
            stage_value=stage_val,
            confidence=conf,
            ledger=ledger,
            utility=utility,
            source_stage=first_edge.src_stage,
            source_rate=first_edge.success_prob,
        )

    def factor_satisfied(self, states: np.ndarray) -> np.ndarray:
        """Return boolean mask of states satisfying the active demanded factor."""
        return self.test_demand(self.demand, states)

    def test_demand(self, demand, states):
        """Also usable for a frozen demand after observe_step has moved on."""
        if demand is None or len(states) == 0:
            return np.zeros(len(states), dtype=bool)
        if demand.condition is not None:
            return demand.condition.match(self._condition_inputs(states))
        vals = self.factor_values(states, demand=demand)
        if vals is None:
            return np.zeros(len(states), dtype=bool)
        if self.demand_review and demand.above:
            # A float32 comparison would round a strict float64 bound back
            # to the inclusive threshold.
            vals = vals.astype(float, copy=False)
        if demand.above:
            return vals >= demand.threshold
        return vals <= demand.threshold

    def factor_values(self, states, *, demand=None):
        demand = self.demand if demand is None else demand
        if demand.condition is not None and demand.condition.extra:
            return demand.condition.margin(self._condition_inputs(states))
        if demand.condition is not None:
            ext = self._condition_inputs(states)
        else:
            ext = self._extend_obs(states) if self._obs_dim > 0 else states
        col = demand.factor_id
        if col >= ext.shape[1]:
            return None
        return np.abs(ext[:, col]) if demand.magnitude else ext[:, col]

    def _route(self, src, dst, col, above, magnitude, threshold, pre_exit=False, condition=None):
        from hashlib import sha256
        projection = expression = None
        columns = condition.members if condition else (col,)
        signatures = []
        for i in columns:
            if condition and self._shared is not None and i >= self._condition_width:
                signatures.append(self._shared.roots[i - self._condition_width])
            elif self._lead_proj is not None and i >= self._obs_dim:
                projection = sha256(self._lead_proj[:, i - self._obs_dim].tobytes()).hexdigest()
                signatures.append(projection)
        if condition and (condition.extra or signatures):
            expression = sha256(repr((condition.terms, signatures)).encode()).hexdigest()
        return EvidenceKey(src, dst, int(col), bool(above), bool(magnitude), float(threshold),
                           self.cut_schema(), projection, pre_exit, expression)

    def _prior(self, route, stage_id):
        if route in self._route_beliefs:
            return self._route_beliefs[route]
        # Explicit initial priors on manually constructed (unfitted) graphs.
        # Never import a previously settled factor from the diagnostic view.
        if self._medians is None and (stage_id, route.factor) not in self._predicates:
            return self.belief
        return WiringBelief()

    def factor_evidence(self, demand):
        route = self.return_key(demand)
        return self._prior(route, demand.stage_id).factor_of(demand.stage_id, demand.factor_id)

    def _verified(self, stage_id, route):
        prior = self._prior(route, stage_id)
        if route.expression:
            # Composite evidence is already scoped by the complete guard revision.
            factors = [f for f in prior.factors if f.stage_id == stage_id]
            return bool(factors) and all(f.support >= self.min_factor_support and f.credit > 0.
                                         for f in factors)
        factor = prior.factor_of(stage_id, route.factor)
        return (factor is not None and factor.support >= self.min_factor_support
                and factor.credit > 0.0)

    def _edge_verified(self, src, dst, col, above, probability, threshold, magnitude=False, pre_exit=False, condition=None):
        route = self._route(src, dst, col, above, magnitude, threshold, pre_exit, condition)
        if not self.split_credit:
            return self._verified(self._stage_ids[dst], route)
        item = self.passage_credit.get(route)
        return bool(item and item.weight(probability, self.min_factor_support) > 0.)

    def _credit_weight(self, demand):
        if demand.source_stage is not None and demand.source_stage != self._current_stage:
            return 0.
        key = self.return_key(demand)
        if not self.split_credit:
            return float(self._verified(demand.stage_id, key))
        # Synthetic defaults carry a heuristic confidence, not P(dst | src).
        if demand.source_stage != self._current_stage:
            return 0.
        item = self.passage_credit.get(key)
        prior = demand.source_rate if demand.source_rate is not None else demand.confidence
        return item.weight(prior, self.min_factor_support) if item else 0.

    def return_key(self, demand=None):
        d = demand or self.demand
        if d is None:
            return None
        return self._route(self._current_stage, d.stage_signal, d.factor_id,
                           d.above, d.magnitude, d.threshold, d.pre_exit, d.condition)

    def _demand_value(self) -> float:
        if self.demand.utility is not None:
            return self.demand.utility
        prior = self._prior(self.return_key(), self.demand.stage_id)
        return float(prior.value_of(self.demand.stage_id, self.demand.stage_value))

    def demand_price(self):
        """Price of a verified hit before frame-level cost conversion."""
        if (self.demand is None or self.demand.confidence < self.min_stage_confidence
                or self._low_return(self.demand.stage_signal)):
            return 0.
        weight = self._credit_weight(self.demand)
        return (max(0., self._demand_value() * self.demand.confidence * weight)
                if weight > 0. else 0.)

    def stage_bonus(self, states: np.ndarray) -> np.ndarray:
        """Apply either legacy credit or observed realization times arrival lift.

        Neither establishes a return advantage for changing the action.
        Delayed action evidence is screened separately in the planner.
        """
        if self.demand is None or len(states) == 0:
            return np.zeros(len(states), dtype=float)
        bonus = self.demand_price()
        if bonus <= 0.:
            return np.zeros(len(states), dtype=float)
        return np.where(self.factor_satisfied(states), bonus, 0.)

    def diagnostics(self) -> dict:
        """Read-only counters for quantity, quality, adoption and accuracy."""
        edges = []
        for src, items in sorted(self._stage_edges.items()):
            for edge in items:
                evidence = self.passage_credit.get(
                    self._route(src, edge.dst_stage, edge.factor_id, edge.above, edge.magnitude,
                                edge.threshold, edge.pre_exit, edge.condition), PassageCredit(),
                )
                edges.append({
                    "src": str(src),
                    "dst": str(edge.dst_stage),
                    "factor": int(edge.factor_id),
                    "above": edge.above,
                    "magnitude": edge.magnitude,
                    "verified": self._edge_verified(src, edge.dst_stage, edge.factor_id,
                                                    edge.above, edge.success_prob, edge.threshold, edge.magnitude, edge.pre_exit, edge.condition),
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
                "source_rate": self.demand.source_rate,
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
            "value_mode": self.value_mode,
            "event_forecasts": self.event_memory.report if self.event_memory else None,
            "progress": self.progress.diagnostics() if self.progress is not None else None,
            "arrival_contrasts": [
                dict(source=e.src_stage, target=e.dst_stage, support=e.arrival.support,
                     survival=e.arrival.survival, within_safe=e.arrival.within_safe,
                     alternative_support=e.arrival.alternative_support,
                     failed_support=e.arrival.failed_support,
                     first=self._edge_gain(e, first=True), later=self._edge_gain(e, first=False))
                for graph in (self._stage_edges, self._continuations)
                for items in graph.values() for e in items if e.arrival is not None
            ],
            "guard_stage_return": self.guard_stage_return,
            "credit_revalidations": int(self.credit_revalidations),
            "arrival_returns": {
                name: {"episodes": n, "relative_return": gain, "blocked": self._low_return(name)}
                for name, (n, gain) in self._arrival_stats.items()
            },
            "n_stage_names": len(self._stage_ids),
            "transition_counts": {src: dict(row) for src, row in self.transition_counts.items()},
            "n_stage_edges": len(edges),
            "continuations": [(src, e.dst_stage) for src, links in self._continuations.items()
                              for e in links],
            "exit_conditions": [dict(src=src, dst=dst, **vars(rule))
                                for (src, dst), rule in self.exit_conditions.items()],
            "stage_edges": edges,
            "split_credit": self.split_credit,
            "n_verified_edges": sum(int(edge["verified"]) for edge in edges),
            "within_passage_forecasts": {
                key: sum(getattr(e, key) for e in self.review_evidence.values())
                for key in ("attempts", "realized", "arrivals")
            },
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
        if self.event_memory is not None:
            event_cursors = self.event_memory.cursors
            trend_cursors = self.event_memory.trends.cursors
            self.event_memory.begin_episode()
        saved = (
            self.read_only, self._current_stage, self.demand, self._step_index,
            self._last_cut_step, self._last_trace, self._passage_decision,
            self._pending_return, self._pending_nodes, self._stage_ids, self.demand_met, self._hit_step,
            self._witness_step, self._observed_step, self.last_settlement,
            self._witness_route, self._planned_route,
            self._planned_contrast, self._pending_contrasts, self._action_evidence,
        )
        self.read_only = True
        self._stage_ids = self._stage_ids.copy()
        try:
            yield
        finally:
            if self.event_memory is not None:
                self.event_memory.cursors = event_cursors
                self.event_memory.trends.cursors = trend_cursors
            (
                self.read_only, self._current_stage, self.demand, self._step_index,
                self._last_cut_step, self._last_trace, self._passage_decision,
                self._pending_return, self._pending_nodes, self._stage_ids, self.demand_met, self._hit_step,
                self._witness_step, self._observed_step, self.last_settlement,
                self._witness_route, self._planned_route,
                self._planned_contrast, self._pending_contrasts, self._action_evidence,
            ) = saved

    def _clear_passage(self) -> None:
        if not self.read_only:
            self.review_proposal = None
        self._planned_contrast = self._action_evidence = None
        self._pending_contrasts = []
        self._witness_route = self._planned_route = None
        self._witness_step = self._observed_step = None
        self._hit_step = None
        self.demand_met = False
        self._last_trace = None
        self._passage_decision = None
        self._pending_return = 0.0
        self._pending_nodes = []

    def begin_episode(self, observation=None) -> None:
        self.last_settlement = None
        if self.event_memory is not None:
            self.event_memory.begin_episode()
        if self.progress is not None and not self.read_only:
            self.progress.reset_episode()
        if self.transfer is not None and not self.read_only:
            self.transfer.censor()
        if self.returns and not self.read_only:
            self.returns.reset_episode()
        self._clear_passage()
        self._current_stage = "start"
        self._step_index = 0
        self._last_cut_step = None
        if self.demand_review:
            self.demand = self.plan_stage(self._current_stage, observation=observation)
        elif not self._restore_validated_demand():
            self.demand = self.plan_stage(self._current_stage)

    def record_decision(
        self,
        state_vec: np.ndarray,
        action: int,
        next_states_by_action: dict[int, np.ndarray],
        hit_steps: dict[int, int] | None = None,
        contrast=None,
        progress=None,
    ) -> None:
        """Record a ``DemandTrace`` for the current decision using ``wire_factor_demand``."""
        if self.read_only:
            return
        if self.progress is not None:
            self.progress.pending = progress
        self._planned_contrast = contrast
        if self.demand is None or (self.reward_mode == "consume" and self.demand_met):
            self._last_trace = None
            self._hit_step = None
            return
        self._hit_step = hit_steps.get(action) if hit_steps is not None else None
        condition = self.demand.condition
        members = condition.members if condition else (self.demand.factor_id,)
        if condition:
            held = condition.held(self._condition_inputs(state_vec[None]))
        else:
            held = members if bool(self.factor_satisfied(state_vec[None])[0]) else ()
        successors = []
        for act, nxt in next_states_by_action.items():
            sat = (act in hit_steps if hit_steps is not None
                   else bool(self.factor_satisfied(nxt[None])[0]))
            successors.append(PredictedSuccessor(
                int(act),
                members if sat else (),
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
        self._planned_route = self.return_key()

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
        self.last_settlement = None
        step_index = self._step_index
        if not self.read_only and (self._last_trace is not None or self._passage_decision is not None):
            key = self.return_key()
            if ((self._last_trace is not None and self._planned_route != key)
                    or (self._passage_decision is not None and self._witness_route != key)):
                raise ValueError("demand definition changed during a committed passage")
        self._step_index += 1
        done = bool(done or signal.done)
        if done and not signal.done:
            signal = replace(signal, done=True)
        if self.event_memory is not None and not done:
            self.event_memory.advance(step_index, obs, next_obs, signal)
        admitted_hits = self._gate_cut_signals(
            self._detect_signals(obs, next_obs, signal), step_index, self._last_cut_step,
        )
        if self.demand_review and not self.read_only:
            self._review_unmet(obs, next_obs, signal, admitted_hits)
        if self.progress is not None and not self.read_only:
            self.progress.observe(self, action, next_obs, signal,
                                  admitted_hits[0] if admitted_hits else None, done)
        if self.returns and not self.read_only:
            committed = self._last_trace is not None and (action is None or action == self._last_action)
            self.returns.observe(
                self.return_key() if committed else None, self._last_action,
                self._hit_step, signal, bool(admitted_hits), done,
            )
            self._hit_step = None
        if not self.read_only and self.demand is not None:
            # A condition learned on the last pre-crossing state must
            # still hold there. Never credit the state created by the cut.
            closing = bool(admitted_hits or done)
            self._observe_commit(next_obs, signal, action, closing)
            if (closing and self.demand.pre_exit and self._pending_nodes
                    and not self.factor_satisfied(obs[None])[0]):
                self._release_condition()
            if (admitted_hits or done) and self._passage_decision is not None:
                self._settle_passage(signal, admitted_hits)
        # Only actual observations consume the request. The crossing state
        # also becomes the initial condition for the following passage.
        if admitted_hits or done:
            if self.transfer is not None and not self.read_only:
                if self._last_cut_step is not None:
                    self.transfer.settle(admitted_hits[0] if admitted_hits else "terminal",
                                         step_index - self._last_cut_step)
                if not done and self.transfer.schema is not None:
                    self.transfer.predict(self._current_stage, admitted_hits[0], obs, next_obs)
            self._clear_passage()
        elif self.reward_mode == "consume" and not self.demand_met and self.demand:
            self.demand_met = bool(self.factor_satisfied(np.stack((obs, next_obs))).any())
        if admitted_hits and not done:
            self._current_stage = admitted_hits[0]
            self._last_cut_step = step_index
            if self.demand_review:
                self.demand = self.plan_stage(self._current_stage, observation=next_obs)
            else:
                self.demand = self.plan_stage(self._current_stage)
                self._restore_validated_demand()
        return admitted_hits

    def _release_condition(self):
        # Keep the prediction open for a missing-factor correction. A
        # later wired decision may now take over as the passage witness.
        self._pending_nodes = []
        self._observed_step = None
        self._pending_contrasts = []
        self._action_evidence = None

    def _observe_commit(self, next_obs: np.ndarray, signal: Signal, action: int | None,
                        closing: bool = False) -> None:
        self._pending_return += float(signal.dopamine)
        trace, self._last_trace = self._last_trace, None
        pre_exit = self.demand.pre_exit
        if closing and pre_exit:
            # The closing action cannot change its own pre-action state.
            return
        if pre_exit and not closing and self._pending_nodes and not self.factor_satisfied(next_obs[None])[0]:
            self._release_condition()
        if self.action_contrast and not self._pending_nodes and not signal.done:
            planned, self._planned_contrast = self._planned_contrast, None
            if (trace is not None and planned is not None and action == self._last_action
                    and any(w.action == action for w in trace.wired)):
                self._pending_contrasts.append((self._step_index - 1, planned, None))
            if self._pending_contrasts:
                self._check_contrasts(action, bool(self.factor_satisfied(next_obs[None])[0]),
                                      float(self.factor_values(next_obs[None])[0]))
        # A new plan (or a random action) must not erase a prior committed
        # prediction. Keep one witness per passage, never one reward per frame.
        if trace is not None and (action is None or action == self._last_action):
            wired = any(w.action == self._last_action for w in trace.wired)
            if self._passage_decision is None or (
                wired and not self._pending_nodes
            ):
                self._passage_decision = (trace, self._last_action)
                self._witness_step = self._step_index - 1
                self._witness_route = self._planned_route
        if self._passage_decision is None or self._pending_nodes or signal.done:
            return
        witness, committed = self._passage_decision
        if (any(w.action == committed for w in witness.wired)
                and self.factor_satisfied(next_obs[None])[0]):
            self._pending_nodes.extend(w.factor_id for w in witness.wired if w.action == committed)
            self._observed_step = self._step_index - 1

    def _check_contrasts(self, action, reached, actual):
        """Retain older forecasts through replanning, at most one vote per passage."""
        pending = []
        for start, forecast, onset in self._pending_contrasts:
            age = self._step_index - start
            # A model difference below its own factual error is weak evidence.
            # This is a consistency check, not an observed counterfactual.
            resolved = False
            if forecast.estimates and action == forecast.controls[age - 1]:
                predicted, separation = forecast.estimates[age - 1]
                resolved = separation > max(2 * abs(predicted - actual),
                                            1e-7 + 1e-6 * abs(predicted))
                if onset is None and resolved:
                    onset = age
            if action != forecast.controls[age - 1]:
                reason = "changed_suffix"
            elif reached and age < len(forecast.controls):
                reason = "early"
            elif not reached and age < len(forecast.controls):
                pending.append((start, forecast, onset))
                continue
            elif not reached:
                reason = "miss"
            elif not forecast.distinguished:
                reason = "shared"
            else:
                reason = "matched"
            # A confirmed earlier prediction wins over an incidental later hit.
            if self._action_evidence is None or self._action_evidence["status"] != "matched":
                self._action_evidence = dict(
                    step=start, action=forecast.controls[0], controls=list(forecast.controls),
                    first_difference=forecast.first_difference,
                    supported_onset=onset, resolved_at_hit=bool(resolved and reason == "matched"),
                    alternatives=list(forecast.distinguished), status=reason, elapsed=age)
        self._pending_contrasts = pending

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
            stage_hit = bool(is_cut and not signal.done and demanded in ("pass", "cruise"))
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
        route = self._witness_route
        if (settled_demand.source_stage == self._current_stage
                and goal.factor_ids):
            evidence = self.passage_credit.get(route, PassageCredit())
            self.passage_credit[route] = evidence.observe(
                set(goal.factor_ids).issubset(goal.observed_nodes),
                observed_stage == goal.stage_id,
            )
        prior = self._prior(route, goal.stage_id)
        key = (goal.stage_id, settled_demand.factor_id)
        predicate = (settled_demand.above, settled_demand.magnitude)
        posterior, update = settle(prior, goal, rate=0.25, clip=1.0)
        contrast = self._action_evidence
        if (contrast is not None and update.applied
                and contrast["status"] in ("matched", "miss", "early")):
            for peer in contrast["alternatives"]:
                pair = (route, contrast["action"], peer)
                self.action_evidence[pair] = self.action_evidence.get(pair, PassageCredit()).observe(
                    contrast["status"] == "matched", observed_stage == goal.stage_id)
        self.last_settlement = dict(
            **route._asdict(),
            witness_step=self._witness_step, action=int(committed),
            observed_step=self._observed_step, applied=update.applied, reason=update.reason,
            predicted=update.predicted, delta=update.value_delta,
            contrast=contrast, required=list(goal.factor_ids),
        )
        if update.applied:
            factors = tuple(f for f in posterior.factors if f.stage_id == goal.stage_id)
            stages = tuple(s for s in posterior.stages if s.stage_id == goal.stage_id)
            self._route_beliefs[route] = WiringBelief(stages, factors)
            self.belief = self.belief.replace_factors(factors)
            for stage in stages:
                self.belief = self.belief.replace_stage(stage)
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
