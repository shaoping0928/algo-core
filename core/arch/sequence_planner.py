"""Batched receding-horizon sequence search planner with action-history rollout.

In delayed environments, the effect of an action arrives ``lag`` frames later,
so single-step lookahead cannot distinguish actions and greedy beam pruning over
early frames would drop delayed branches before their consequences appear.
``SequenceSearchPlanner`` branches independently at every single frame, prunes
in shallow ``chunk_size`` hops while reserving equal beam quota per initial
action, and adaptively deepens up to ``max_horizon`` when action margins are
close or risk is elevated.
"""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import replace
from hashlib import blake2b
from typing import NamedTuple, Sequence

import numpy as np

from .beam_trace import BeamTraceBuilder
from .score_policy import ScorePolicy
from .search_monitor import ACTION
from .stage_progress import ProgressFrontier
from .types import Plan, State


def _eval_batch_intensities(
    value,
    states: np.ndarray,
    template: State,
) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(value, "decision_batch"):
        return value.decision_batch(states)
    if hasattr(value, "predict_batch"):
        return value.predict_batch(states)
    n = len(states)
    pains = np.zeros(n, dtype=float)
    vals = np.zeros(n, dtype=float)
    for idx in range(n):
        st = State(
            states[idx],
            info=dict(template.info),
            node_ids=template.node_ids.copy(),
            observed_mask=template.observed_mask.copy(),
        )
        p, v = value.intensities(st)
        pains[idx] = float(p)
        vals[idx] = float(v)
    return pains, vals


def _predict_batch_states(
    world,
    states: np.ndarray,
    actions: np.ndarray,
    histories: np.ndarray | None,
    template: State,
    depth: int = 0,
) -> np.ndarray:
    if hasattr(world, "predict_batch"):
        if template.info.get("rule_warmup", 0) > depth:
            return world.predict_batch(states, actions, histories, rules_ready=False)
        return world.predict_batch(states, actions, histories)
    out = np.empty_like(states, dtype=float)
    for idx in range(len(states)):
        st = State(
            states[idx],
            info=dict(template.info),
            node_ids=template.node_ids.copy(),
            observed_mask=template.observed_mask.copy(),
        )
        hist = np.zeros(0, dtype=float) if histories is None else histories[idx]
        out[idx] = world.predict(st, int(actions[idx]), hist).as_array()
    return out


def _beam_path(ancestry, n_actions, index, end_frame, *, read_only=False):
    """Recover one survivor in physical frame order, including its terminal frame."""
    stop = end_frame[index] if end_frame is not None else 0
    reverse = []
    for survivors, controls, snapshots in reversed(ancestry):
        child = index if isinstance(survivors, slice) else int(survivors[index])
        for predicted, risks in reversed(snapshots):
            state = predicted[child].copy()
            if read_only:
                state.setflags(write=False)
            reverse.append((int(controls[child]), state, float(risks[child])))
        index = child // n_actions
    path = tuple(reversed(reverse))
    return path[:stop] if stop else path


class ActionContrast(NamedTuple):
    controls: tuple[int, ...]
    first_difference: int | None
    distinguished: tuple[int, ...]
    # Per frame: issued estimate and the nearest distinguished peer.
    estimates: tuple[tuple[float, float], ...] = ()


def _contrast_first_action(world, bridge, state, root_history, actions, controls):
    """Predict only through the selected hit. All peers share the suffix."""
    choices = np.asarray(actions, dtype=int)
    chosen = int(np.flatnonzero(choices == controls[0])[0])
    states = np.repeat(state.as_array()[None], len(choices), axis=0)
    history = np.repeat(root_history, len(choices), axis=0)
    ever = np.zeros(len(choices), dtype=bool)
    first = None
    predictions = []
    for step, control in enumerate(controls, 1):
        inputs = choices if step == 1 else np.full_like(choices, control)
        states = _predict_batch_states(world, states, inputs, history if history.size else None, state,
                                       depth=step - 1)
        if history.size:
            history[:, 1:] = history[:, :-1]
            history[:, 0] = inputs
        values = bridge.factor_values(states)
        if values is None or not np.isfinite(values).all():
            return None
        differs = ~np.isclose(values, values[chosen], atol=1e-7, rtol=1e-6)
        predictions.append(values.copy())
        if first is None and differs.any():
            first = step
        ever |= bridge.factor_satisfied(states)
        if ever[chosen] != (step == len(controls)):
            return None  # replay disagrees with the beam
    mask = ~ever & differs
    peers = tuple(int(a) for a in choices[mask])
    estimates = tuple((float(v[chosen]), float(np.min(np.abs(v[mask] - v[chosen]))))
                      for v in predictions) if peers else ()
    return ActionContrast(controls, first, peers, estimates)


class SequenceSearchPlanner:
    """Beam search over discrete macro-action sequences with frame-level risk."""

    def __init__(
        self,
        horizon: int = 10,
        step_stride: int = 2,
        beam_width: int = 64,
        max_history: int = 4,
        risk_weight: float = 100.0,
        sum_pain_weight: float = 0.5,
        value_weight: float = 1e-4,
        risk_stat: str = "max_plus_sum",
        value_aggregation: str = "blend",
        value_blend: float = 0.25,
        value_gamma: float | None = None,
        gamma: float = 0.98,
        stage_bridge=None,
        stage_bonus_weight: float = 0.05,
        stage_tie_break: bool = False,
        stage_tie_margin: float = 0.05,
        stage_veto: bool = False,
        risk_action_weight: float = 0.0,
        chunk_size: int = 2,
        max_horizon: int | None = None,
        adaptive_margin: float = 0.5,
        fine_steps: int | None = None,
        novelty_model=None,
        curiosity_weight: float = 0.0,
        decision_noise: float = 0.0,
        noise_seed: int | None = None,
        score_policy: ScorePolicy | None = None,
        hop_steps: int = 0,
        virtual_bridge=None,
        virtual_bridge_weight: float = 0.0,
        stage_risk_guard: float = 0.0,
        stage_cooldown_steps: int = 0,
        path_tie_break: bool = False,
        beam_tie_reserve: int = 0,
        event_guard=None,
    ):
        self.horizon = max(int(horizon), 1)
        self.step_stride = max(int(step_stride), 1)
        self.beam_width = max(int(beam_width), 0)
        self.max_history = max(int(max_history), 0)
        self.risk_weight = float(risk_weight)
        self.sum_pain_weight = float(sum_pain_weight)
        self.value_weight = float(value_weight)
        if risk_stat not in ("max", "sum", "max_plus_sum"):
            raise ValueError(
                "risk_stat must be 'max', 'sum', or 'max_plus_sum'"
            )
        if value_aggregation not in ("sum", "terminal", "blend", "path"):
            raise ValueError(
                "value_aggregation must be 'sum', 'terminal', 'blend' or 'path'"
            )
        self.path_tie_break = bool(path_tie_break)
        self.search_monitor = None
        self.beam_tie_reserve = max(0, int(beam_tie_reserve))
        self.risk_stat = str(risk_stat)
        self.value_aggregation = str(value_aggregation)
        self.value_blend = float(np.clip(value_blend, 0.0, 1.0))
        self.value_gamma = float(
            gamma if value_gamma is None else value_gamma
        )
        if not 0.0 <= self.value_gamma <= 1.0:
            raise ValueError("value_gamma must be in [0, 1]")
        self.gamma = float(gamma)
        self.stage_bridge = stage_bridge
        self.stage_bonus_weight = float(stage_bonus_weight)
        self.stage_tie_break = bool(stage_tie_break)
        self.stage_tie_margin = max(float(stage_tie_margin), 0.0)
        self.stage_veto = bool(stage_veto)
        self.risk_action_weight = float(risk_action_weight)
        self.stage_decisions = 0
        self.stage_changes = 0
        self.tie_break_decisions = 0
        self.tie_break_changes = 0
        self.veto_decisions = 0
        self.veto_changes = 0
        self.chunk_size = max(int(chunk_size), 1)
        self.max_horizon = (
            max(self.horizon, int(max_horizon))
            if max_horizon is not None
            else max(self.horizon, self.horizon * self.step_stride)
        )
        self.adaptive_margin = max(float(adaptive_margin), 0.0)
        self.fine_steps = None if fine_steps is None else max(int(fine_steps), 1)
        self.audit_sink = None
        self.selected_path_sink = None
        self.record_shadow_path = False
        self.record_shadow_branches = False
        self.continuation_demands = ()
        self.stage_action_sink = None
        self.novelty_model = novelty_model
        if curiosity_weight < 0.0:
            raise ValueError("curiosity_weight must be non-negative")
        if decision_noise < 0.0:
            raise ValueError("decision_noise must be non-negative")
        self.curiosity_weight = float(curiosity_weight)
        self.score_policy = (
            score_policy if score_policy is not None
            else ScorePolicy(
                risk_weight=self.risk_weight,
                sum_pain_weight=self.sum_pain_weight,
                value_weight=self.value_weight,
                risk_stat=self.risk_stat,
                value_aggregation=self.value_aggregation,
                value_blend=self.value_blend,
                stage_bonus_weight=self.stage_bonus_weight,
                curiosity_weight=self.curiosity_weight,
                stage_risk_guard=float(stage_risk_guard),
            )
        )
        self.stage_risk_guard = max(float(stage_risk_guard), 0.0)
        self.stage_cooldown_steps = max(int(stage_cooldown_steps), 0)
        self._stage_cooldown_left = 0
        self._stage_last_demand_key = None
        self.decision_noise = float(decision_noise)
        self.exploring = False
        self._noise_rng = np.random.default_rng(noise_seed)
        self.hop_steps = max(int(hop_steps), 0)
        self.virtual_bridge = virtual_bridge
        self.virtual_bridge_weight = float(virtual_bridge_weight)
        self.event_guard = event_guard

    @property
    def stage_bonus_weight(self) -> float:
        policy = getattr(self, "score_policy", None)
        return getattr(policy, "stage_bonus_weight", self.__dict__.get("stage_bonus_weight", 0.05))

    @stage_bonus_weight.setter
    def stage_bonus_weight(self, weight: float) -> None:
        # Keep the legacy fallback and the live scoring policy in sync.
        self.__dict__["stage_bonus_weight"] = float(weight)
        policy = getattr(self, "score_policy", None)
        if policy is not None:
            policy.stage_bonus_weight = float(weight)

    def begin_episode(self) -> None:
        self._stage_last_demand_key = None
        self._stage_cooldown_left = 0

    def _audit_frame(
        self,
        last_val: np.ndarray,
        sum_val: np.ndarray,
        sum_disc: np.ndarray,
        risk: np.ndarray,
        first_action: np.ndarray,
        max_pain: np.ndarray,
    ) -> None:
        """Append per-frame beam statistics for offline signal audits."""
        mean_val = sum_val / np.maximum(sum_disc, 1e-12)
        rec = {
            "n": int(len(last_val)),
            "risk_spread": float(np.ptp(risk)),
            "risk_min": float(np.min(risk)),
            "term_spread": float(np.ptp(last_val)),
            "mean_spread": float(np.ptp(mean_val)),
            "term_mean": float(np.mean(last_val)),
            "mean_mean": float(np.mean(mean_val)),
        }
        term_rank = np.argsort(np.argsort(last_val))
        mean_rank = np.argsort(np.argsort(mean_val))
        if float(np.std(term_rank)) > 0.0 and float(np.std(mean_rank)) > 0.0:
            rec["corr_tm"] = float(
                np.corrcoef(term_rank, mean_rank)[0, 1],
            )
        else:
            rec["corr_tm"] = 0.0
        blend = 0.75 * last_val + 0.25 * mean_val
        rec["top1_term"] = int(first_action[int(np.argmax(last_val))])
        rec["top1_mean"] = int(first_action[int(np.argmax(mean_val))])
        rec["top1_blend"] = int(first_action[int(np.argmax(blend))])
        safe = max_pain < 0.2
        rec["safe_n"] = int(np.count_nonzero(safe))
        if rec["safe_n"] >= 2:
            rec["safe_term_spread"] = float(np.ptp(last_val[safe]))
            rec["safe_mean_spread"] = float(np.ptp(mean_val[safe]))
            rec["safe_risk_spread"] = float(np.ptp(risk[safe]))
        self.audit_sink.append(rec)

    def _prune_indices(
        self,
        cost: np.ndarray,
        first_action: np.ndarray,
        actions: tuple[int, ...],
        *,
        path_value: np.ndarray | None = None,
        edge_return: np.ndarray | None = None,
        reserve: int = 0,
        preserve_quota_order: bool = False,
    ) -> np.ndarray:
        # Never trade a nonzero cost difference for a secondary preference.
        order = (np.argsort(cost, kind="stable") if path_value is None
                 else np.lexsort((-edge_return, -path_value, cost)))
        n_actions = len(actions)
        if self.beam_width <= 0 or len(cost) <= self.beam_width:
            return order
        if n_actions > self.beam_width:
            return order[:self.beam_width]
        quota = max(1, self.beam_width // n_actions)
        kept: list[int] = []
        used = np.zeros(len(cost), dtype=bool)
        for act in actions:
            taken = 0
            for idx in order:
                if int(first_action[idx]) == act:
                    kept.append(int(idx))
                    used[idx] = True
                    taken += 1
                    if taken >= quota:
                        break
        if len(kept) < self.beam_width:
            for idx in order:
                if not used[idx]:
                    kept.append(int(idx))
                    used[idx] = True
                    if len(kept) >= self.beam_width:
                        break
        if reserve > 0:
            # Give an exact tie at a per-action cutoff another expansion.
            # The reserve is shared across actions and never compounds.
            cutoff = {first_action[idx]: cost[idx] for idx in kept}
            for idx in order:
                if not used[idx] and cost[idx] == cutoff[first_action[idx]]:
                    used[idx] = True
                    kept.append(int(idx))
                    reserve -= 1
                    if not reserve:
                        break
            # Preserve the fallback order of existing survivors. Requesting
            # extra capacity alone must not reshuffle unrelated quota ties.
        if path_value is not None and not preserve_quota_order:
            return order[used[order]]
        kept_arr = np.asarray(kept, dtype=int)
        # An implicit monitor may resolve a tie, but when all its keys
        # agree, keep the same per-action fallback as ordinary pruning.
        sub_order = (np.argsort(cost[kept_arr], kind="stable") if path_value is None
                     else np.lexsort((-edge_return[kept_arr], -path_value[kept_arr], cost[kept_arr])))
        return kept_arr[sub_order]

    @staticmethod
    def _stage_candidates(local_cost, stage_bonus, first_action, actions, tie_keys):
        # Preserve the local winner of an exact tie when consulting a stage.
        pending = set(actions)
        result = []
        for idx in np.lexsort((*tie_keys, local_cost)):
            act = int(first_action[idx])
            if act in pending:
                pending.remove(act)
                result.append((act, float(local_cost[idx]), float(stage_bonus[idx]), int(idx)))
                if not pending:
                    break
        return result

    def _tie_break_choice(
        self,
        local_cost: np.ndarray,
        stage_bonus: np.ndarray,
        first_action: np.ndarray,
        actions: tuple[int, ...],
        tie_keys=(),
    ) -> int | None:
        """Choose stage only inside a non-zero local near-tie band.

        Exactly equal local costs are treated as unknown, not as permission
        for the stage prior to pick an action.  Clear local preferences also
        stay untouched.
        """
        per_action = self._stage_candidates(local_cost, stage_bonus, first_action, actions, tie_keys)
        if not per_action:
            return None
        local_best = per_action[0]
        if len(per_action) < 2:
            return local_best[3]
        spread = float(per_action[1][1] - local_best[1])
        if not (0.0 < spread <= self.stage_tie_margin):
            return local_best[3]
        near = [
            item for item in per_action
            if item[1] <= local_best[1] + self.stage_tie_margin
        ]
        chosen = max(near, key=lambda item: item[2])
        return chosen[3]

    def _veto_choice(
        self,
        local_cost: np.ndarray,
        stage_bonus: np.ndarray,
        first_action: np.ndarray,
        actions: tuple[int, ...],
        tie_keys=(),
    ) -> int | None:
        """Keep the local choice unless a satisfied factor offers an alternative."""
        per_action = self._stage_candidates(local_cost, stage_bonus, first_action, actions, tie_keys)
        if not per_action:
            return None
        local_best = per_action[0]
        holders = [item for item in per_action if item[2] > 0.0]
        return (holders[0] if holders else local_best)[3]

    def diagnostics(self) -> dict:
        return {
            "stage_decisions": int(self.stage_decisions),
            "stage_changes": int(self.stage_changes),
            "stage_change_rate": (
                float(self.stage_changes) / float(self.stage_decisions)
                if self.stage_decisions else 0.0
            ),
            "tie_break_decisions": int(self.tie_break_decisions),
            "tie_break_changes": int(self.tie_break_changes),
            "veto_decisions": int(self.veto_decisions),
            "veto_changes": int(self.veto_changes),
            "stage_tie_break": bool(self.stage_tie_break),
            "stage_tie_margin": float(self.stage_tie_margin),
            "stage_veto": bool(self.stage_veto),
            "stage_bonus_weight": float(self.stage_bonus_weight),
        }

    def plan(
        self,
        state: State,
        world,
        value,
        objective,
        action_space: Sequence[int],
        history: np.ndarray,
        *, _local_retry: bool = False, _shadow: bool = False,
    ) -> Plan:
        actions = tuple(int(a) for a in action_space)
        if not actions:
            raise ValueError("action_space cannot be empty")
        aggregate_path = getattr(getattr(self, "score_policy", None),
                                 "value_aggregation", self.value_aggregation) == "path"
        monitor = getattr(self, "search_monitor", None)
        observation = monitor.preview(world, state, actions, history) if monitor is not None else None
        requested_path = aggregate_path or getattr(self, "path_tie_break", False)
        # Without evidence, preserve even the caller's original tie order.
        # An explicitly requested path still needs both untrusted heads masked.
        value_weight = getattr(getattr(self, "score_policy", None), "value_weight", self.value_weight)
        controlled = False
        if observation is not None and monitor.can_control(observation.version):
            if observation.proposal is None:
                controlled = requested_path or (any(observation.modes) and value_weight > 0.)
            else:
                # Explicit path scoring already uses both action forecasts.
                # A no-op cannot qualify as exposure in the control review.
                changed = not requested_path or observation.modes != (ACTION, ACTION)
                controlled = changed and any(observation.modes) and value_weight > 0.
        use_path = requested_path or controlled
        original_actions = actions
        input_values = getattr(value, "input_values", None)
        root_inputs = (
            dict(input_values(state)) if callable(input_values) else {}
        )
        hist_dim = max(self.max_history, int(getattr(world, "history_dim", 0) or 0))
        states = state.as_array()[None].copy()
        beam_hist = np.zeros((1, hist_dim), dtype=float)
        if hist_dim and history is not None:
            hist_arr = np.asarray(history, dtype=float).reshape(-1)
            take = min(int(hist_arr.size), hist_dim)
            if take:
                beam_hist[0, :take] = hist_arr[:take]
        if use_path:
            if (not callable(getattr(world, "predict_signal_batch", None))
                    or not getattr(world, "outcomes", True)):
                raise ValueError("path scoring requires a batch transition signal head")
            # Only explicit path scoring changes the fallback tie order.
            # Monitoring a channel alone must not reshuffle identical forecasts.
            if requested_path:
                root = blake2b(states.astype("<f8").tobytes(), digest_size=16)
                root.update(beam_hist.astype("<f8").tobytes())
                salt = root.digest()
                actions = tuple(sorted(actions, key=lambda a: blake2b(
                    str(a).encode(), key=salt, digest_size=8).digest()))
            edge_return = np.zeros(1)
            survival = np.ones(1)
            if aggregate_path:
                end_frame = np.zeros(1, dtype=int)
        first_action = np.asarray([actions[0]], dtype=int)
        first_state = states.copy()
        provider = getattr(value, "feature_provider", None)
        circuit = None
        root_kwargs = {}
        if getattr(provider, "circuit_features", 0):
            circuit = provider.node_bank.circuit_field
            nodes = provider.feature_nodes
            coupling = circuit.coupling_matrix(nodes, provider.edge_bank)
            snapshot = state.info.get("circuit")
            if snapshot is None:
                snapshot = (circuit.snapshot() if circuit._initialized
                            else circuit.advance_batch(states, nodes, None)[0])
            beam_circuits = np.asarray(snapshot, dtype=float)[None]
            root_kwargs["circuits"] = beam_circuits
        max_pain = np.zeros(1, dtype=float)
        sum_pain = np.zeros(1, dtype=float)
        sum_val = np.zeros(1, dtype=float)
        sum_disc = np.zeros(1, dtype=float)
        last_val = np.zeros(1, dtype=float)
        stage_bonus = np.zeros(1, dtype=float)
        disc = 1.0
        disc_value = 1.0
        n_actions = len(actions)
        action_vec = np.asarray(actions, dtype=int)
        use_curiosity = bool(
            self.exploring
            and self.curiosity_weight > 0.0
            and self.novelty_model is not None
        )
        demand_key = (
            (
                getattr(self.stage_bridge.demand, "stage_signal", None),
                getattr(self.stage_bridge.demand, "factor_id", None),
                getattr(self.stage_bridge, "_last_cut_step", None),
            )
            if (self.stage_bridge is not None and getattr(self.stage_bridge, "demand", None) is not None)
            else None
        )
        if demand_key != getattr(self, "_stage_last_demand_key", None):
            self._stage_last_demand_key = demand_key
            self._stage_cooldown_left = 0
        cooldown_active = getattr(self, "_stage_cooldown_left", 0) > 0
        if cooldown_active:
            self._stage_cooldown_left -= 1
        mode = getattr(self.stage_bridge, "reward_mode", "repeat")
        stage_active = self.stage_bridge is not None and not cooldown_active
        directions = (getattr(self, "continuation_demands", ())
                      if stage_active and not _local_retry and self.stage_bonus_weight > 0
                      and not self.stage_tie_break and not self.stage_veto else ())
        demand = getattr(self.stage_bridge, "demand", None)
        pre_exit = bool(stage_active and getattr(demand, "pre_exit", False))
        if stage_active and (pre_exit or mode in ("first", "consume")):
            # wire_factor_demand excludes factors already held at the root.
            # Only consume remembers a hit after the factor disappears.
            stage_active = demand is not None and not (
                (mode == "consume" and not pre_exit and self.stage_bridge.demand_met)
                or self.stage_bridge.factor_satisfied(states)[0]
            )
        returns = getattr(self.stage_bridge, "returns", None)
        # A demand may score an intermediate frame and disappear by the
        # horizon. Credit must follow the selected path even without a veto.
        pre_exit = pre_exit and stage_active
        if pre_exit:
            closed = np.zeros(1, dtype=bool)
        track_hit = (
            pre_exit or
            returns is not None or getattr(self.stage_bridge, "split_credit", False)
            or (mode in ("first", "consume") and demand is not None)
        ) and not self.stage_bridge.read_only
        action_sink = getattr(self, "stage_action_sink", None) if stage_active else None
        trace_hit = track_hit or action_sink is not None
        compare = (track_hit and stage_active and demand is not None and n_actions > 1
                   and getattr(self.stage_bridge, "action_contrast", False)
                   and not self.stage_bridge._pending_nodes)
        if compare:
            root_history = beam_hist.copy()
            parents = []
        if action_sink is not None:
            earliest = {}
        if trace_hit:
            first_hit = np.zeros(1, dtype=int)
        delayed_guard = returns is not None and stage_active and not _local_retry
        eligible = set()
        if delayed_guard:
            eligible = {
                a for a in actions if returns.supported(
                    self.stage_bridge.return_key(), a,
                    self.stage_bridge.min_factor_support, actions,
                )
            }
        score_stage = stage_active and not _local_retry and (not delayed_guard or bool(eligible))
        scored = False
        guided = False
        # Fitted arrival advantages are in return units, like the value head.
        # Legacy direct bonuses are already in cost units.
        fitted = getattr(demand, "utility", None) is not None
        # The fitted contrast already prices the future from the crossing.
        # Equal crossings inside the beam need no additional race incentive.
        flat_hit = fitted and getattr(self.stage_bridge, "value_mode", "legacy") != "legacy"
        progress = None
        if (flat_hit and score_stage and not (_shadow or delayed_guard or self.stage_tie_break
                                              or self.stage_veto)
                and getattr(self.stage_bridge, "progress", None) is not None
                and getattr(self, "entry_advisor", None) is None
                and not getattr(self, "training_selector", None)
                and not (self.exploring and self.decision_noise > 0.)):
            progress = ProgressFrontier(self.stage_bridge, states, self.value_gamma)
            trace_hit = True
            first_hit = np.zeros(1, dtype=int)
        curio = np.zeros(1, dtype=float)
        cost = np.zeros(1, dtype=float)
        local_cost = np.zeros(1, dtype=float)
        q_map: dict[int, float] | None = None
        if self.risk_action_weight != 0.0 and hasattr(
            value, "predict_risk_actions"
        ):
            q_risk = np.asarray(
                value.predict_risk_actions(state.as_array()[None], **root_kwargs),
                dtype=float,
            ).reshape(-1)
            if q_risk.size != len(actions):
                raise ValueError(
                    "risk_action head returned %d columns for %d actions"
                    % (q_risk.size, len(actions))
                )
            value_actions = tuple(
                int(item) for item in getattr(value, "action_space", ())
            )
            if use_path and not value_actions:
                value_actions = original_actions
            if value_actions:
                if set(value_actions) != set(int(a) for a in actions):
                    raise ValueError(
                        "risk_action head action space %r does not match %r"
                        % (value_actions, tuple(actions))
                    )
                q_risk = q_risk[
                    [value_actions.index(int(action)) for action in actions]
                ]
            q_map = {
                int(action): float(q_risk[index])
                for index, action in enumerate(actions)
            }
        # Fine single-step branching in the near-term delay/control window, then
        # step_stride macro-steps to reach max_horizon without beam collapse.
        if self.step_stride == 1:
            fine_steps = self.max_horizon
        elif self.fine_steps is not None:
            fine_steps = min(self.fine_steps, self.max_horizon)
        else:
            fine_steps = min(self.max_horizon, max(hist_dim, 1))
        frame = 0
        step_idx = 0
        # Optional diagnostic. Keep ancestry through pruning, including all
        # physical frames of a stride. Inspect survivors after the decision.
        advisor = getattr(self, "entry_advisor", None) if self.stage_bridge is not None else None
        if advisor is not None and (not advisor.active or _local_retry or self.stage_tie_break
                                    or self.stage_veto or cooldown_active):
            advisor = None
        forecasts = getattr(self, "stage_forecasts", None) if demand is not None else None
        if forecasts is not None and not forecasts.collecting:
            forecasts = None
        record_path = getattr(self, "record_shadow_path", False) and not _shadow
        record_branches = getattr(self, "record_shadow_branches", False) and not _shadow
        emit_path = self.selected_path_sink is not None or forecasts is not None
        ancestry = [] if emit_path or record_path or record_branches or advisor is not None else None
        trace = None
        if observation is not None and monitor.collecting and monitor.operations and not _shadow:
            trace = BeamTraceBuilder(actions, state.observed_mask, self.value_gamma)
        while frame < self.max_horizon:
            stride = 1 if frame < fine_steps else self.step_stride
            stride = min(stride, self.max_horizon - frame)
            beam_n = len(states)
            cand_states = np.repeat(states, n_actions, axis=0)
            cand_hist = np.repeat(beam_hist, n_actions, axis=0)
            if circuit is not None:
                cand_circuits = np.repeat(beam_circuits, n_actions, axis=0)
                if step_idx:
                    cand_first_circuit = np.repeat(first_circuit, n_actions, axis=0)
            cand_actions = np.tile(action_vec, beam_n)
            if step_idx == 0:
                cand_first_action = cand_actions.copy()
                cand_first_state = np.empty_like(cand_states)
            else:
                cand_first_action = np.repeat(first_action, n_actions)
                cand_first_state = np.repeat(first_state, n_actions, axis=0)
            cand_max_pain = np.repeat(max_pain, n_actions)
            cand_sum_pain = np.repeat(sum_pain, n_actions)
            cand_sum_val = np.repeat(sum_val, n_actions)
            cand_sum_disc = np.repeat(sum_disc, n_actions)
            cand_last_val = np.repeat(last_val, n_actions)
            cand_stage = np.repeat(stage_bonus, n_actions)
            if progress is not None:
                progress.closed = np.repeat(progress.closed, n_actions)
            if pre_exit:
                cand_closed = np.repeat(closed, n_actions)
            if trace_hit:
                cand_hit = np.repeat(first_hit, n_actions)
            cand_curio = np.repeat(curio, n_actions)
            if use_path:
                cand_edges = np.repeat(edge_return, n_actions)
                cand_alive = np.repeat(survival, n_actions)
                if aggregate_path:
                    cand_end = np.repeat(end_frame, n_actions)

            if ancestry is not None:
                snapshots = []
            ev_guard = getattr(self, "event_guard", None)
            use_ev_guard = ev_guard is not None and ev_guard.control_allowed()
            for s_idx in range(stride):
                if controlled:
                    reward, done = monitor.signals(
                        observation, world, cand_states, cand_actions,
                        cand_hist if hist_dim else None, root=frame == 0,
                    )
                elif use_path:
                    reward, done = world.predict_signal_batch(
                        cand_states, cand_actions, cand_hist if hist_dim else None,
                    )
                if pre_exit or aggregate_path or progress is not None or use_ev_guard:
                    before = cand_states
                ev_prev_act = cand_hist[:, 0].copy() if (use_ev_guard and hist_dim) else None
                if use_curiosity:
                    prev_snapshot = cand_states.copy()
                if directions:
                    frontier_parent = cand_states
                cand_states = _predict_batch_states(
                    world,
                    cand_states,
                    cand_actions,
                    cand_hist if hist_dim else None,
                    state,
                    depth=frame,
                )
                if aggregate_path:
                    # Absorbing branches retain their terminal state in the
                    # rectangular beam. No future stage hits or path records.
                    stopped = cand_end > 0
                    if stopped.any():
                        cand_states[stopped] = before[stopped]
                    cand_end[~stopped & (done >= 1.)] = frame + 1
                if hist_dim:
                    if hist_dim > 1:
                        cand_hist[:, 1:] = cand_hist[:, :-1]
                    cand_hist[:, 0] = cand_actions
                if step_idx == 0 and s_idx == 0:
                    cand_first_state = cand_states.copy()
                if circuit is not None:
                    cand_circuits = circuit.advance_batch(cand_states, nodes, cand_circuits, coupling)
                    if step_idx == 0 and s_idx == 0:
                        cand_first_circuit = cand_circuits
                    p, v = value.decision_batch(cand_states, circuits=cand_circuits)
                else:
                    p, v = _eval_batch_intensities(value, cand_states, state)
                if use_ev_guard:
                    prev_act = (ev_prev_act if ev_prev_act is not None
                                else np.zeros(len(cand_actions), dtype=float))
                    ev_p = ev_guard.score_batch(before, cand_states, cand_actions, prev_act)
                    if np.any(ev_p > p):
                        p = np.maximum(p, ev_p)
                        ev_guard.intervened = True
                if trace is not None:
                    trace.frame(cand_states, v)
                if use_path:
                    # V(next) already contains the incoming reward. Bootstrap
                    # from V only on the last edge, replacing it with r when
                    # the edge is known to terminate. Advance for the next hop.
                    weight = disc_value * cand_alive
                    cand_path = cand_edges + weight * np.where(done >= 1., reward, v)
                    cand_edges = cand_edges + weight * reward
                    if aggregate_path:
                        p = p * cand_alive
                    cand_alive = cand_alive * (1. - done)
                if ancestry is not None:
                    snapshots.append((cand_states.copy(), p.copy()))
                cand_max_pain = np.maximum(cand_max_pain, p)
                cand_sum_pain += disc * p
                cand_sum_val += disc_value * v
                cand_last_val = disc_value * v
                cand_sum_disc += disc_value
                if use_curiosity:
                    nd = getattr(self.novelty_model, "feature_dim", None)
                    prev_q = (
                        prev_snapshot[:, :nd]
                        if nd is not None and prev_snapshot.shape[1] > nd
                        else prev_snapshot
                    )
                    next_q = (
                        cand_states[:, :nd]
                        if nd is not None and cand_states.shape[1] > nd
                        else cand_states
                    )
                    phi_prev = self.novelty_model.score_batch(prev_q)
                    phi_next = self.novelty_model.score_batch(next_q)
                    cand_curio += phi_prev - phi_next
                stage_states = cand_states
                query = state.info.get("stage_query") if frame == 0 else None
                if (query is not None and demand is not None and query.demand is demand
                        and score_stage and self.stage_bonus_weight > 0):
                    # Evaluate the same demand against a verified recollection.
                    # Keep physics, local cost, hazard and further rollout intact.
                    stage_states = query.stage_states(cand_states, cand_actions)
                if pre_exit:
                    # Keep one provisional bonus while held. Freeze it on
                    # the first target crossing, or revoke on any other exit.
                    crossing, target = self.stage_bridge.predicted_crossings(before, cand_states, frame)
                    active = ~cand_closed & ~crossing
                    lost = (active & ~self.stage_bridge.factor_satisfied(stage_states)
                            | (~cand_closed & crossing & ~target))
                    cand_stage[lost] = 0.
                    if trace_hit:
                        cand_hit[lost] = 0
                    cand_closed |= crossing
                if trace_hit and stage_active and frame < self.horizon:
                    reached = self.stage_bridge.factor_satisfied(stage_states)
                    if pre_exit:
                        reached &= active
                    if aggregate_path:
                        reached &= ~stopped
                    cand_hit[(cand_hit == 0) & reached] = frame + 1
                if progress is not None:
                    met = reached if frame < self.horizon else self.stage_bridge.factor_satisfied(cand_states)
                    progress.advance(before, cand_states, cand_first_action, v, frame, met)
                if score_stage and frame < self.horizon:
                    bonus = (1. if flat_hit else disc) * self.stage_bridge.stage_bonus(stage_states)
                    if pre_exit:
                        bonus[~active] = 0.
                    if aggregate_path:
                        bonus[stopped] = 0.
                    if action_sink is not None and len(earliest) < n_actions:
                        for a in np.unique(cand_first_action[bonus > 0]):
                            earliest.setdefault(int(a), frame + 1)
                    if not guided and np.any(bonus):
                        guided = True
                        scored = delayed_guard
                    # cand_stage follows its own path through expansion and pruning.
                    if mode == "repeat" and not pre_exit:
                        cand_stage += bonus
                    else:
                        np.copyto(cand_stage, bonus, where=cand_stage == 0.0)
                disc *= self.gamma
                disc_value *= self.value_gamma
                frame += 1

            stage_signal = (
                self.stage_bridge.demand.stage_signal
                if (
                    self.stage_bridge is not None
                    and self.stage_bridge.demand is not None
                )
                else ""
            )
            policy = getattr(self, "score_policy", None)
            if policy is None:
                policy = ScorePolicy(
                    risk_weight=self.risk_weight,
                    sum_pain_weight=self.sum_pain_weight,
                    value_weight=self.value_weight,
                    risk_stat=self.risk_stat,
                    value_aggregation=self.value_aggregation,
                    value_blend=self.value_blend,
                    stage_bonus_weight=self.stage_bonus_weight,
                    stage_risk_guard=getattr(self, "stage_risk_guard", 0.),
                    curiosity_weight=self.curiosity_weight,
                )
            else:
                policy.curiosity_weight = float(self.curiosity_weight)
            cand_cost, cand_local, cand_risk, cand_value = policy.score(
                cand_max_pain,
                cand_sum_pain,
                cand_last_val,
                cand_sum_val,
                cand_sum_disc,
                cand_stage * policy.value_weight if fitted else cand_stage,
                cand_curio if use_curiosity else None,
                stage_signal=stage_signal,
                **({"path_value": cand_path} if aggregate_path else {}),
            )
            vb = getattr(self, "virtual_bridge", None)
            vb_w = float(getattr(self, "virtual_bridge_weight", 0.0))
            if vb is not None and vb_w > 0.0:
                vb_scores = vb.score_batch(state.as_array(), cand_states)
                vb_bonus = np.where(cand_max_pain < 0.25, vb_w * vb_scores, 0.0)
                cand_cost = cand_cost - vb_bonus
                cand_local = cand_local - vb_bonus
            if self.audit_sink is not None:
                self._audit_frame(
                    cand_last_val, cand_sum_val, cand_sum_disc,
                    cand_risk, cand_first_action, cand_max_pain,
                )
            rank_cost = (
                cand_local
                if (self.stage_tie_break or self.stage_veto) else cand_cost
            )
            if (
                self.hop_steps <= 1
                or (step_idx + 1) % self.hop_steps == 0
                or frame >= self.max_horizon
            ):
                tie_options = {}
                if use_path and policy.value_weight > 0.:
                    tie_options.update(path_value=cand_path, edge_return=cand_edges)
                    if not requested_path:
                        tie_options["preserve_quota_order"] = True
                if frame < self.max_horizon and getattr(self, "beam_tie_reserve", 0):
                    tie_options["reserve"] = self.beam_tie_reserve
                keep: slice | np.ndarray = self._prune_indices(
                    rank_cost, cand_first_action, actions, **tie_options,
                )
            else:
                keep = slice(None)
            if trace is not None:
                trace.layer(rank_cost, keep, cand_end if aggregate_path else None)
            if ancestry is not None:
                ancestry.append((np.arange(len(cand_actions))[keep], cand_actions, snapshots))
            if compare:
                parents.append((keep, stride))
            states = cand_states[keep]
            beam_hist = cand_hist[keep]
            first_action = cand_first_action[keep]
            first_state = cand_first_state[keep]
            if circuit is not None:
                beam_circuits = cand_circuits[keep]
                first_circuit = cand_first_circuit[keep]
            max_pain = cand_max_pain[keep]
            sum_pain = cand_sum_pain[keep]
            sum_val = cand_sum_val[keep]
            sum_disc = cand_sum_disc[keep]
            last_val = cand_last_val[keep]
            if use_path:
                edge_return = cand_edges[keep]
                survival = cand_alive[keep]
                path_value = cand_path[keep]
                if aggregate_path:
                    end_frame = cand_end[keep]
            curio = cand_curio[keep]
            stage_bonus = cand_stage[keep]
            if progress is not None:
                progress.closed = progress.closed[keep]
            if pre_exit:
                closed = cand_closed[keep]
            if trace_hit:
                first_hit = cand_hit[keep]
            cost = cand_cost[keep]
            local_cost = cand_local[keep]
            step_idx += 1

            rank = (
                local_cost
                if (self.stage_tie_break or self.stage_veto) else cost
            )
            if q_map is not None:
                rank = rank + self.risk_action_weight * np.asarray(
                    [q_map[int(action)] for action in first_action],
                    dtype=float,
                )
            if frame >= self.horizon and frame < self.max_horizon and step_idx % self.chunk_size == 0:
                best_idx = int(np.argmin(rank))
                risk_safe = (
                    self.risk_weight <= 0.0
                    or float(max_pain[best_idx]) < 0.2
                )
                if n_actions > 1 and risk_safe:
                    act_bests = sorted(
                        float(np.min(rank[first_action == a]))
                        for a in actions
                        if np.any(first_action == a)
                    )
                    if len(act_bests) >= 2 and (act_bests[1] - act_bests[0]) >= self.adaptive_margin:
                        break

        ev_guard = getattr(self, "event_guard", None)
        if (ev_guard is not None and ev_guard.control_allowed()
                and getattr(ev_guard, "dyadic_preview", False) and len(states) > 0):
            pre_rank = local_cost if (self.stage_tie_break or self.stage_veto) else cost
            if q_map is not None:
                pre_rank = pre_rank + self.risk_action_weight * np.asarray(
                    [q_map[int(action)] for action in first_action], dtype=float,
                )
            pre_tie = (-edge_return, -path_value) if use_path and policy.value_weight > 0. else ()
            pre_best = (int(np.lexsort((*pre_tie, pre_rank))[0])
                        if pre_tie else int(np.argmin(pre_rank)))
            secondary_active = bool(
                self.stage_tie_break or self.stage_veto or advisor is not None
                or (self.exploring and self.decision_noise > 0.0)
            )
            macro_p = ev_guard.score_macro_frontier(
                states, beam_hist if hist_dim else None, max_pain,
                first_action=first_action,
                pre_best=None if secondary_active else pre_best,
            )
            if np.any(macro_p > 0.0):
                new_max = np.maximum(max_pain, macro_p)
                new_sum = sum_pain + disc * macro_p
                if policy.risk_stat == "max":
                    delta_risk = new_max - max_pain
                elif policy.risk_stat == "sum":
                    delta_risk = new_sum - sum_pain
                else:
                    delta_risk = (new_max - max_pain) + policy.sum_pain_weight * (new_sum - sum_pain)
                if np.any(delta_risk > 0.0):
                    max_pain = new_max
                    sum_pain = new_sum
                    delta_cost = policy.risk_weight * delta_risk
                    cost = cost + delta_cost
                    local_cost = local_cost + delta_cost
                    if delta_risk[pre_best] > 0.0 or secondary_active:
                        ev_guard.intervened = True

        rank = (
            local_cost
            if (self.stage_tie_break or self.stage_veto) else cost
        )
        if q_map is not None:
            risk_term = np.asarray(
                [q_map[int(action)] for action in first_action],
                dtype=float,
            )
            rank = rank + self.risk_action_weight * risk_term
        # The last hop may have stopped early or received a per-action risk
        # update. Reapply the secondary order only on exact ties.
        tie_keys = (-edge_return, -path_value) if use_path and policy.value_weight > 0. else ()

        def winner(scores):
            if not tie_keys:
                return int(np.argmin(scores))
            return int(np.lexsort((*tie_keys, scores))[0])

        local_best = winner(local_cost)
        entry_update = None
        if advisor is not None:
            entry_update = advisor.score(state.as_array(), ancestry, first_action, n_actions)
            if entry_update is not None:
                entry_update[max_pain >= .99] = 0.
                rank = rank - entry_update
                cost = cost - entry_update
        best = winner(rank)
        # Re-ranking survivors cannot recover a local path lost to guided
        # pruning or adaptive stopping. Replay only on active interventions.
        baseline = None
        if guided and self.stage_bonus_weight and not (self.stage_tie_break or self.stage_veto):
            shadow = copy(self)
            shadow.stage_bridge = shadow.audit_sink = shadow.selected_path_sink = None
            shadow._noise_rng = deepcopy(self._noise_rng)
            # Instance-level tracing hooks may close over the live planner.
            view = getattr(value, "shadow_readout", None)
            baseline = SequenceSearchPlanner.plan(
                shadow, state, world, view() if callable(view) else value, objective, original_actions, history,
                _shadow=True,
            )
        saved_noise = None
        decision_rank = rank
        if self.exploring and self.decision_noise > 0.0 and len(rank) > 1:
            if scored or baseline is not None:
                saved_noise = deepcopy(self._noise_rng.bit_generator.state)
            spread = float(
                np.percentile(rank, 75) - np.percentile(rank, 25),
            )
            sigma = self.decision_noise * max(spread, 1e-12)
            noisy = np.asarray(rank, dtype=float) + self._noise_rng.normal(
                0.0, sigma, size=len(rank),
            )
            best = int(np.argmin(noisy))
            decision_rank = noisy
        before_override = best
        # A separate, read-only parent forecast. Re-rank the actual survivors
        # once, keeping the unmodified local winner for attribution. Never
        # bypass a delayed veto or combine with another active intervention.
        exposure = stage_exposure = None
        continuation_applied = False
        if directions:
            from .continuation_demand import continuation_cost
            exposure, stage_exposure = continuation_cost(directions, states, frontier_parent[keep])
            if (not guided and not delayed_guard and entry_update is None
                    and not (self.exploring and self.decision_noise > 0.)
                    and max_pain[best] < .99 and exposure[best] > 0.):
                # No extra immediate risk may be traded for a distant estimate.
                eligible_path = ((max_pain <= max_pain[best]) & (sum_pain <= sum_pain[best]))
                if q_map is not None:
                    eligible_path &= risk_term <= risk_term[best]
                guard = getattr(policy, "stage_risk_guard", 0.)
                if guard > 0.:
                    eligible_path &= cand_risk[keep] - cand_risk.min() <= guard
                if eligible_path[best] and np.any(eligible_path & (exposure < exposure[best])):
                    continuation_applied = True
                    adjustment = self.stage_bonus_weight * exposure
                    rank = rank + adjustment
                    cost = cost + adjustment
                    best = winner(np.where(eligible_path, rank, np.inf))
        if guided and (self.stage_tie_break or self.stage_veto):
            # Reuse exactly the weighted, risk-filtered stage term from the
            # full frontier. A raw hit is not permission to override a guard.
            effective = local_cost - cost
            if q_map is not None:
                effective = np.where(risk_term <= risk_term[best], effective, 0.)
            if np.any(effective > 0.):
                choose = self._tie_break_choice if self.stage_tie_break else self._veto_choice
                override = choose(decision_rank, effective, first_action, actions, tie_keys)
                if override is not None:
                    best = override
        guided_action = int(first_action[best])
        # A temporary bonus can prune the best local path before expiring.
        # Do not change the action if the winner carries no actual guidance.
        entry_supported = (
            entry_update is not None
            and int(first_action[best]) != int(first_action[winner(rank + entry_update)])
        )
        unsupported = (
            baseline is not None
            and first_action[best] != baseline.first_action
            and cost[best] >= local_cost[best]
            and not entry_supported
        )
        if unsupported or (scored and int(first_action[best]) not in eligible):
            # Suppressing individual bonus terms would manufacture a new
            # preference. Rebuild the entire local beam, including pruning.
            if saved_noise is not None:
                self._noise_rng.bit_generator.state = saved_noise
            return SequenceSearchPlanner.plan(self, state, world, value, objective, original_actions, history,
                                              _local_retry=True, _shadow=_shadow)
        # A partial approach is considered only after the ordinary search
        # and only if no beam ever met the condition. It earns no hit credit.
        if progress is not None:
            progress.finish(states, frame, end_frame if aggregate_path else None)
            # Record both forecasts on the executed path. Charge at most
            # one, even when the displacement term did not flip the winner.
            adjustment = None if continuation_applied else progress.adjustment(
                best, max_pain, sum_pain, self.stage_bonus_weight * policy.value_weight,
                getattr(policy, "stage_risk_guard", 0.), cand_risk[keep],
                risk_term if q_map is not None else None, risk_floor=cand_risk.min())
            if adjustment is not None:
                prior_action = int(first_action[best])
                rank = rank - adjustment
                cost = cost - adjustment
                best = winner(rank)
                progress.changed = int(first_action[best]) != prior_action
        # A training experiment may explore a retained path. Select it before
        # recording the decision so credit follows the actually executed path.
        selector = getattr(self, "training_selector", None)
        if (selector is not None and self.exploring and self.stage_bridge is not None
                and not self.stage_bridge.read_only):
            best = selector(rank, first_action, best)
        override_executed = (int(first_action[best]) == guided_action
                             and guided_action != int(first_action[before_override]))
        continuation_change = continuation_applied and override_executed
        if self.stage_tie_break:
            self.tie_break_decisions += 1
            self.tie_break_changes += int(override_executed)
        elif self.stage_veto:
            self.veto_decisions += 1
            self.veto_changes += int(override_executed)
        self.stage_decisions += 1
        local_action = int(first_action[before_override])
        local_reference = float(local_cost[before_override])
        if baseline is not None:
            local_action = int(baseline.first_action)
            local_reference = baseline.components["local_cost"]
        changed = int(first_action[best]) != local_action
        if action_sink is not None and guided:
            by_action = {}
            for act in actions:
                indices = np.flatnonzero(first_action == act)
                if not len(indices):
                    continue
                idx = best if act == first_action[best] else indices[np.argmin(rank[indices])]
                by_action[act] = dict(
                    earliest=earliest.get(act), hit=int(first_hit[idx]) or None,
                    terminal=bool(self.stage_bridge.factor_satisfied(states[idx:idx+1])[0]),
                    survivors=int(len(indices)), hits=int(np.count_nonzero(first_hit[indices])),
                    local=float(local_cost[idx]), bonus=float(stage_bonus[idx]),
                    applied=float(local_cost[idx] - cost[idx]), rank=float(rank[idx]),
                )
            action_sink(dict(local=local_action, chosen=int(first_action[best]),
                             held=bool(self.stage_bridge.factor_satisfied(state.as_array()[None])[0]),
                             signal=stage_signal, branches=by_action))
        self.stage_changes += int(changed)
        if changed and getattr(self, "stage_cooldown_steps", 0) > 0:
            self._stage_cooldown_left = int(self.stage_cooldown_steps)
        if self.stage_bridge is not None and not getattr(self.stage_bridge, "read_only", False):
            horizon_by_action: dict[int, np.ndarray] = {}
            hit_steps = {}
            for act in actions:
                mask = first_action == act
                if np.any(mask):
                    act_indices = np.flatnonzero(mask)
                    pick = int(act_indices[int(np.argmin(rank[act_indices]))])
                    if track_hit and act == first_action[best]:
                        pick = best
                    horizon_by_action[act] = states[pick].copy()
                    if track_hit and first_hit[pick]:
                        hit_steps[int(act)] = int(first_hit[pick])
            if horizon_by_action:
                extra = {}
                chosen = int(first_action[best])
                if progress is not None:
                    extra["progress"] = progress.forecast(best, chosen, first_hit[best])
                if compare and chosen in hit_steps:
                    index = int(best)
                    reverse = []
                    for kept, stride in reversed(parents):
                        child = index if isinstance(kept, slice) else int(kept[index])
                        index, which = divmod(child, n_actions)
                        reverse.extend([int(actions[which])] * stride)
                    controls = tuple(reversed(reverse))[:hit_steps[chosen]]
                    extra["contrast"] = _contrast_first_action(
                        world, self.stage_bridge, state, root_history, actions, controls)
                self.stage_bridge.record_decision(
                    state.as_array(), chosen, horizon_by_action, **extra,
                    **({"hit_steps": hit_steps} if track_hit else {}),
                )
        if entry_update is not None:
            advisor.record(rank, entry_update, first_action, best, blocked=max_pain >= .99)
        branches = ()
        if record_branches:
            # Exploration or an override can choose a different survivor of
            # the same first action. Keep it even when its rank is worse.
            picks = {int(first_action[best]): int(best)}
            for idx in np.lexsort((*tie_keys, rank)):
                picks.setdefault(int(first_action[idx]), int(idx))
                if len(picks) == n_actions:
                    break
            branches = tuple(
                _beam_path(ancestry, n_actions, pick, end_frame if aggregate_path else None,
                           read_only=True)
                for pick in picks.values()
            )
        if emit_path or record_path:
            # Existing sinks keep their own writable copies.
            path = (branches[0] if branches and not emit_path else
                    _beam_path(ancestry, n_actions, int(best), end_frame if aggregate_path else None))
            if forecasts is not None:
                forecasts.path = path
            if self.selected_path_sink is not None:
                self.selected_path_sink(path)
        chosen_state = State(
            first_state[best],
            info={k: v for k, v in state.info.items()
                  if k not in ("stage_query", "stage_query_skip", "experience_view")},
            node_ids=state.node_ids.copy(),
            observed_mask=state.observed_mask.copy(),
            node_values=dict(state.node_values),
        )
        if circuit is not None:
            chosen_state.info["circuit"] = first_circuit[best].copy()
        if chosen_state.info.get("rule_warmup", 0) and getattr(world, "weights", None) is not None:
            chosen_state.info["rule_warmup"] -= 1
        annotate = getattr(value, "annotate_state", None)
        if callable(annotate):
            chosen_state = annotate(chosen_state)
        all_doomed = bool(
            actions
            and all(
                np.any(first_action == act)
                and float(np.min(max_pain[first_action == act])) >= 0.99
                for act in actions
            )
        )
        components = {
            "max_pain": float(max_pain[best]),
            "sum_pain": float(sum_pain[best]),
            "sum_value": float(sum_val[best]),
            "last_value": float(last_val[best]),
            "local_cost": float(local_cost[best]),
            "local_action": local_action,
            "retained_local_action": int(first_action[local_best]),
            "local_cost_gap": float(local_cost[best] - local_reference),
            "stage_bonus": float(stage_bonus[best]),
            "continuation_exposure": float(exposure[before_override]) if exposure is not None else 0.,
            "stage_exposure": float(stage_exposure[before_override]) if stage_exposure is not None else 0.,
            "continuation_applied": int(continuation_applied),
            "continuation_change": int(continuation_change),
            "all_doomed": 1.0 if all_doomed else 0.0,
        }
        if progress is not None:
            components.update(stage_progress=float(progress.fraction[best]),
                              stage_progress_applied=int(adjustment is not None),
                              stage_progress_change=int(progress.changed),
                              stage_progress_weight=float(progress.weight))
        if use_path:
            components.update(
                path_value=float(path_value[best]),
                edge_return=float(edge_return[best]),
                survival=float(survival[best]),
            )
        if observation is not None:
            if trace is not None:
                observation = replace(observation, trace=trace.finish(best, int(first_action[best])))
            components.update(monitor_reward_mode=observation.modes[0],
                              monitor_done_mode=observation.modes[1],
                              monitor_tied_actions=int(np.unique(first_action[rank == rank.min()]).size),
                              monitor_controlled=int(controlled))
        preview = state.info.get("stage_preview")
        if preview is not None:
            # Report what the root action predicts. No forecast here has a
            # validated return advantage, so none may rewrite the beam.
            components["stage_event_horizons"] = len(preview["events"])
            for h, forecasts_by_view in preview["events"].items():
                for name, probabilities in forecasts_by_view.items():
                    components[f"stage_event_{name}_{h}"] = float(probabilities[2])
            for h, item in preview["outcomes"].items():
                chosen = item["by_action"][int(first_action[best])]
                components[f"stage_terminal_{h}"] = chosen[2]
                if item["delta"] is not None:
                    components[f"stage_switch_{h}"] = chosen[1]
        for name in ("pain", "value", "risk"):
            if name in root_inputs:
                components["input_%s" % name] = float(root_inputs[name])
        return Plan(
            [int(first_action[best])],
            [chosen_state],
            cost=float(cost[best]),
            components=components,
            search_observation=observation,
            shadow_path=tuple((a, p) for a, _, p in path) if record_path else (),
            shadow_branches=branches,
        )
