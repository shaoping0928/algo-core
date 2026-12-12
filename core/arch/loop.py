"""The closed loop: collect -> fit -> plan -> evaluate.

The orchestrator is intentionally thin.  It owns the state composition
(encoder + memory), the episode boundaries and the order of the component
updates; it owns no learning rule of its own.  Swapping any component for a
different implementation is therefore a constructor change, not a rewrite of
the loop.

Memory can be a plain appended vector (`update`/`vector`) or a predictive
filter (`update` plus `correct`).  With a filter the loop predicts the next
state with the world model, steps the environment, and corrects the latent with
the observation error before composing the next state; the error is recorded on
the transition as the prediction-error feedback channel.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Callable, Dict, List, Sequence

import numpy as np

from .interfaces import BehaviorPolicy, Environment
from .local_error import LocalTransitionLearner
from .reference import EpsilonGreedy, PlannerPolicy
from .slot_growth import SlotUtilityGate
from .types import (
    Plan, State, StateTransition, Transition, advance_action_history,
)


def _with_terminal_signal(signal, done: bool):
    """Keep the explicit done flag and the learning signal in agreement."""
    terminal = bool(done or signal.done)
    if bool(signal.done) == terminal:
        return signal, terminal
    return replace(signal, done=terminal), terminal


def _td_residual(
    rows: Sequence[StateTransition],
    value,
    gamma: float,
    truncated: str = "bootstrap",
) -> float:
    """Relative mean-abs Bellman residual of the current value head.

    ``rows`` must be encoded transitions (``next_state`` available).  The
    target follows the value head's own training convention: bootstrap from
    ``V(s_next_next)`` when a successor row exists, keep the finite MC tail for
    terminal rows, and -- when the head trains truncated rows with a
    continuation bootstrap -- bootstrap from ``V(s_next)`` for rows the
    collector cut mid-episode.  The residual is normalized by ``mean |V|`` so a
    single threshold works across tasks with different return scales.
    """
    if not rows:
        return 0.0
    by_episode: Dict[int, List[StateTransition]] = {}
    for row in rows:
        by_episode.setdefault(int(row.episode), []).append(row)
    states: List[np.ndarray] = []
    next_states: List[np.ndarray | None] = []
    rewards: List[float] = []
    dones: List[bool] = []
    for items in by_episode.values():
        items = sorted(items, key=lambda r: int(r.step))
        for index, row in enumerate(items):
            states.append(row.next_state.as_array())
            rewards.append(float(row.signal.dopamine))
            dones.append(bool(row.signal.done))
            if index + 1 < len(items):
                next_states.append(items[index + 1].next_state.as_array())
            else:
                next_states.append(None)
    if not states:
        return 0.0
    values = np.asarray(value.predict_batch(np.asarray(states))[1], dtype=float)
    targets = np.empty(len(states), dtype=float)
    successor = [
        index for index, nxt in enumerate(next_states) if nxt is not None
    ]
    if successor:
        successor_states = np.asarray(
            [next_states[index] for index in successor], dtype=float,
        )
        successor_values = np.asarray(
            value.predict_batch(successor_states)[1], dtype=float,
        )
    else:
        successor_values = np.zeros(0, dtype=float)
    successor_index = 0
    for index, nxt in enumerate(next_states):
        reward = rewards[index]
        if nxt is not None:
            targets[index] = (
                reward
                + gamma * (0.0 if dones[index] else successor_values[successor_index])
            )
            successor_index += 1
        elif dones[index] or truncated == "mc":
            targets[index] = reward
        else:
            targets[index] = reward + gamma * values[index]
    error = float(np.mean(np.abs(targets - values)))
    denominator = max(float(np.mean(np.abs(values))), 1.0)
    return error / denominator


@dataclass
class SystemConfig:
    rounds: int = 3
    steps_per_round: int = 300
    max_episode_steps: int = 50
    horizon: int = 3
    gamma: float = 0.99
    epsilon: float = 0.2
    epsilon_decay: float = 0.5
    min_epsilon: float = 0.05
    seed: int = 0
    max_history: int = 4
    replay_size: int = 0
    edge_refresh: bool = False
    slot_growth: bool = False
    slot_growth_start_round: int = 0
    slot_growth_min_count: int = 20
    slot_growth_min_variance: float = 1e-4
    slot_growth_min_diff: float = 1e-4
    slot_gate: bool = False
    slot_gate_mode: str = "control"
    slot_gate_min_gain: float = 0.02
    slot_gate_ridge: float = 1e-3
    slot_control_worlds: int = 10
    slot_control_seed_base: int = 20_000
    slot_control_min_return: float = 0.01
    slot_control_min_prediction_gain: float = 0.02
    slot_control_min_wins: float = 0.6
    slot_control_world_tolerance: float = 1e-9
    slot_control_pain_tolerance: float = 0.0
    slot_control_max_group: int = 2
    slot_control_top_groups: int = 0
    slot_post_validate: bool = False
    local_error_correction: bool = False
    local_error_threshold: float = 0.05
    local_error_rate: float = 0.5
    local_trace_decay: float = 0.9
    local_trace_max: int = 256
    multi_step_planner: bool = False
    stage_wiring: bool = False
    stage_search: bool = False
    stage_min_cut_gap: int = 1
    adaptive_rounds: bool = False
    min_rounds: int = 4
    max_rounds: int = 8
    value_residual_threshold: float = 0.02
    value_residual_patience: int = 2
    curiosity_weight: float = 0.0
    curiosity_decay: float = 1.0
    decision_noise: float = 0.0
    # Convergence-aware adaptive stopping (opt-in).  When
    # ``convergence_validation_worlds > 0`` the run evaluates a small fixed
    # validation set each round and only stops when BOTH the Bellman residual
    # is below threshold AND the validation band over the last ``patience``
    # rounds is at most ``convergence_band`` of the episode cap.
    convergence_validation_worlds: int = 0
    convergence_band: float = 0.05
    failure_replay_fraction: float = 0.0
    failure_replay_tail_steps: int = 32
    convergence_seed_base: int = 9_000_000
    # Quality guard against stopping on a stable but collapsed plateau:
    # the validation window mean must be at least this fraction of the best
    # validation mean seen so far.
    convergence_min_ratio: float = 0.9


class FailurePreservingReplay:
    """Replay buffer reserving a fraction of capacity for terminal-pain tails."""

    def __init__(
        self,
        replay_size: int,
        *,
        failure_fraction: float = 0.25,
        tail_steps: int = 32,
        seed: int = 0,
    ) -> None:
        self.total_cap = max(int(replay_size), 1)
        frac = float(np.clip(failure_fraction, 0.0, 0.9))
        self.fail_cap = int(round(self.total_cap * frac))
        self.tail_steps = max(int(tail_steps), 1)
        self._rng = np.random.RandomState(int(seed))
        self._recent: List[Transition] = []
        self._fail_episodes: List[List[Transition]] = []

    def update(self, new_rows: Sequence[Transition]) -> List[Transition]:
        """Incorporate ``new_rows`` and return the combined replay window."""
        if self.fail_cap > 0 and new_rows:
            by_ep: Dict[int, List[Transition]] = {}
            for row in new_rows:
                by_ep.setdefault(int(row.episode), []).append(row)
            for ep_id in sorted(by_ep):
                items = sorted(by_ep[ep_id], key=lambda r: int(r.step))
                if items and float(items[-1].signal.pain) > 0.5:
                    self._fail_episodes.append(items[-self.tail_steps:])
            while (
                sum(len(ep) for ep in self._fail_episodes) > self.fail_cap
                and len(self._fail_episodes) > 1
            ):
                drop_idx = int(self._rng.randint(0, len(self._fail_episodes)))
                self._fail_episodes.pop(drop_idx)
            if len(self._fail_episodes) == 1 and len(self._fail_episodes[0]) > self.fail_cap:
                self._fail_episodes[0] = self._fail_episodes[0][-self.fail_cap:]

        self._recent.extend(new_rows)
        self._recent = self._recent[-self.total_cap:]

        fail_rows = [row for ep in self._fail_episodes for row in ep]
        fail_keys = {(int(row.episode), int(row.step)) for row in fail_rows}
        rec_budget = max(self.total_cap - len(fail_rows), 0)
        rec_filtered = [
            row for row in self._recent
            if (int(row.episode), int(row.step)) not in fail_keys
        ][-rec_budget:]
        return fail_rows + rec_filtered


class System:
    """Wire a task adapter, a state abstraction, a model, a value field and a planner."""

    def __init__(
        self,
        env_factory: Callable[[int], Environment],
        encoder,
        memory,
        world,
        value,
        planner,
        objective,
        config: SystemConfig | None = None,
        node_bank=None,
        edge_bank=None,
        termination=None,
        behavior=None,
        stage_bridge=None,
        novelty=None,
        virtual_bridge=None,
    ):
        self.env_factory = env_factory
        self.encoder = encoder
        self.memory = memory
        self.world = world
        self.value = value
        self.planner = planner
        self.objective = objective
        self.config = config or SystemConfig()
        self.node_bank = node_bank
        self.edge_bank = edge_bank
        self.termination = termination
        self.stage_bridge = stage_bridge
        self.novelty = novelty
        self.virtual_bridge = virtual_bridge
        if node_bank is not None:
            expected = int(encoder.dim) + int(memory.dim)
            if int(node_bank.dim) < expected:
                raise ValueError(
                    "node bank dim %d is smaller than encoder + memory dim %d"
                    % (int(node_bank.dim), expected)
                )
        self.predictive_memory = hasattr(memory, "correct")
        if self.config.slot_gate_mode not in ("prediction", "control"):
            raise ValueError(
                "slot_gate_mode must be 'prediction' or 'control'"
            )
        self.local_learner = None
        if self.config.local_error_correction:
            if node_bank is None or edge_bank is None:
                raise ValueError(
                    "local_error_correction requires node_bank and edge_bank"
                )
            self.local_learner = LocalTransitionLearner(
                node_bank, edge_bank,
                trace_max=int(self.config.local_trace_max),
                trace_decay=float(self.config.local_trace_decay),
                error_threshold=float(self.config.local_error_threshold),
                correction_rate=float(self.config.local_error_rate),
            )
        self.last_growth = {}
        self._candidate_keys = set()
        env = env_factory(self.config.seed)
        self.action_space = tuple(int(a) for a in env.action_space)
        self.policy = PlannerPolicy(
            planner, world, value, objective, self.action_space,
        )
        if behavior is not None:
            if getattr(behavior, "policy", None) is None and hasattr(behavior, "policy"):
                behavior.policy = self.policy
            self.behavior: BehaviorPolicy = behavior
        else:
            self.behavior = EpsilonGreedy(
                self.policy, self.action_space,
                self.config.epsilon, seed=self.config.seed,
            )
        self._episode_counter = 0

    # ---- state composition -------------------------------------------------
    def _observed(self, obs: np.ndarray, history: np.ndarray) -> np.ndarray:
        return self.encoder.encode(obs, history).as_array()

    def _predicted_observed(self, predicted: State) -> np.ndarray:
        mask = predicted.observed_mask
        if mask.size:
            return predicted.as_array()[mask]
        return predicted.as_array()[:self.encoder.dim]

    def _memory_state(self, state: State) -> State:
        """Trim padded fixed-slot coordinates before a belief correction."""
        width = int(self.encoder.dim) + int(self.memory.dim)
        if state.dim <= width:
            return state
        return State(
            state.as_array()[:width],
            info=dict(state.info),
            node_ids=(
                state.node_ids[:width]
                if state.node_ids.size else state.node_ids
            ),
            observed_mask=(
                state.observed_mask[:width]
                if state.observed_mask.size else state.observed_mask
            ),
        )

    def _annotate(self, state: State) -> State:
        if self.node_bank is None:
            return state
        return self.node_bank.annotate(state)

    def _apply_input_values(self, state: State, values) -> State:
        if not values or self.node_bank is None:
            return state
        annotate = getattr(self.node_bank, "annotate_inputs", None)
        if callable(annotate):
            return annotate(state, values)
        return state

    def _annotate_inputs(self, state: State, signal=None) -> State:
        annotate = getattr(self.value, "annotate_state", None)
        if callable(annotate):
            return annotate(state, signal=signal)
        return state

    def begin_training_round(self) -> None:
        """Start a new candidate epoch for one training pass.

        Candidate statistics are accumulated from training encodings only.
        The key set deduplicates repeated encodings of the same transition
        (for example a growth-gate pass followed by a fit pass), while a new
        round deliberately gives the current training set its own weight.
        """
        self._candidate_keys.clear()

    def _track_candidates(
        self, state: State, episode: int, step: int, role: int = 0,
    ) -> None:
        if self.node_bank is None:
            return
        track = getattr(self.node_bank, "track_candidates", None)
        if not callable(track):
            return
        key = (int(episode), int(step), int(role))
        if key in self._candidate_keys:
            return
        track(state)
        self._candidate_keys.add(key)

    def state(
        self,
        obs: np.ndarray,
        history: np.ndarray,
        signal=None,
        annotate_inputs: bool = True,
    ) -> State:
        encoded = self.encoder.encode(obs, history)
        belief = np.asarray(self.memory.vector(), dtype=float).reshape(-1)
        vector = encoded.as_array()
        if belief.size:
            vector = np.concatenate([vector, belief])
        if self.node_bank is not None and vector.size < self.node_bank.dim:
            vector = np.pad(
                vector, (0, int(self.node_bank.dim) - vector.size),
            )
        state = self._annotate(State(vector))
        if annotate_inputs:
            if self.node_bank is not None:
                snap_fn = getattr(self.node_bank, "circuit_snapshot", None)
                if callable(snap_fn):
                    snap = snap_fn()
                    if snap is not None:
                        state.info["circuit"] = snap
            annotate = getattr(self.value, "annotate_state", None)
            if callable(annotate):
                state = annotate(state, signal=signal)
        return state

    def _compose(self, observed: np.ndarray) -> State:
        belief = np.asarray(self.memory.vector(), dtype=float).reshape(-1)
        if belief.size:
            vector = np.concatenate([observed, belief])
        else:
            vector = np.asarray(observed, dtype=float)
        if self.node_bank is not None and vector.size < self.node_bank.dim:
            vector = np.pad(
                vector, (0, int(self.node_bank.dim) - vector.size),
            )
        return self._annotate(State(vector))

    def _reset_node_circuit(self, obs: np.ndarray) -> None:
        if self.node_bank is None:
            return
        reset_fn = getattr(self.node_bank, "reset_circuit", None)
        if callable(reset_fn):
            reset_fn()
        step_fn = getattr(self.node_bank, "step_circuit", None)
        if callable(step_fn):
            step_fn(self._compose(obs).as_array(), self.edge_bank)

    def _step_node_circuit(
        self,
        obs: np.ndarray,
        *,
        state: State | None = None,
        action: int | None = None,
        history: np.ndarray | None = None,
    ) -> None:
        if self.node_bank is None:
            return
        cf = getattr(self.node_bank, "circuit_field", None)
        if cf is None:
            return
        actual = self._compose(obs).as_array()
        if state is not None and action is not None and getattr(self.world, "weights", None) is not None:
            pred = self.world.predict(
                state, int(action), np.zeros(0, dtype=float) if history is None else history,
            ).as_array()
            node_err = np.asarray(
                [
                    float(np.mean(np.abs(actual[node.slice] - pred[node.slice])))
                    for node in self.node_bank.nodes
                ],
                dtype=float,
            )
            adapt_fn = getattr(self.node_bank, "adapt_circuit", None)
            if callable(adapt_fn):
                adapt_fn(node_err)
        step_fn = getattr(self.node_bank, "step_circuit", None)
        if callable(step_fn):
            step_fn(actual, self.edge_bank)

    # ---- collection --------------------------------------------------------
    def collect_round(self, steps: int | None = None) -> List[Transition]:
        budget = int(steps if steps is not None else self.config.steps_per_round)
        transitions: List[Transition] = []
        planner = getattr(self.policy, "planner", None)
        if planner is not None and hasattr(planner, "exploring"):
            planner.exploring = True
        novelty = self.novelty
        try:
            while len(transitions) < budget:
                episode = self._episode_counter
                # Keep training worlds distinct across rounds.  Episode IDs are
                # already globally increasing and also provide reproducible seeds.
                env = self.env_factory(self.config.seed + episode)
                self._episode_counter += 1
                obs = np.asarray(env.reset(), dtype=float)
                self.encoder.reset()
                self.memory.reset()
                self.memory.update(obs)
                self._reset_node_circuit(obs)
                if novelty is not None:
                    novelty.observe(obs)
                if self.local_learner is not None:
                    self.local_learner.reset()
                begin_ep = getattr(self.behavior, "begin_episode", None)
                if callable(begin_ep):
                    begin_ep()
                self._begin_stage_demand()
                history = np.zeros(0, dtype=float)
                last_signal = None
                last_transition = None
                for step in range(self.config.max_episode_steps):
                    state = self.state(obs, history, signal=last_signal)
                    if last_transition is not None:
                        last_transition.info["next_input_values"] = dict(
                            state.node_values
                        )
                    if hasattr(self.policy, "last_plan"):
                        self.policy.last_plan = None
                    action = int(self.behavior.act(state, history=history))
                    last_plan = getattr(self.policy, "last_plan", None)
                    predicted_doomed = bool(
                        last_plan is not None
                        and float(last_plan.components.get("all_doomed", 0.0)) > 0.5
                    )
                    predicted = (
                        self.world.predict(state, action, history)
                        if self.predictive_memory else None
                    )
                    local_prediction = (
                        self.local_learner.predict(state, action, real=True)
                        if self.local_learner is not None else None
                    )
                    next_obs, signal, done = env.step(action)
                    signal, done = _with_terminal_signal(signal, done)
                    last_signal = signal
                    next_obs = np.asarray(next_obs, dtype=float)
                    next_history = advance_action_history(history, action, self.config.max_history)
                    observed_next = self._observed(next_obs, next_history)
                    self._advance_stage_demand(next_obs)
                    if self.stage_bridge is not None:
                        self.stage_bridge.observe_step(obs, next_obs, signal, done, action=action)
                    prediction_error = 0.0
                    if self.predictive_memory:
                        self.memory.correct(
                            self._memory_state(predicted), observed_next,
                        )
                        predicted_observed = self._predicted_observed(predicted)
                        prediction_error = float(np.linalg.norm(
                            observed_next - predicted_observed
                        ))
                    else:
                        self.memory.update(next_obs, signal)
                    self._step_node_circuit(
                        next_obs, state=state, action=action, history=history,
                    )
                    next_circuit = (
                        self.node_bank.circuit_snapshot()
                        if self.node_bank is not None and hasattr(self.node_bank, "circuit_snapshot")
                        else None
                    )
                    if novelty is not None:
                        novelty.observe(next_obs)
                    if local_prediction is not None:
                        self.local_learner.observe(
                            local_prediction, self._compose(observed_next),
                        )
                    info = {
                        "predicted_doomed": predicted_doomed,
                        "input_values": dict(state.node_values),
                    }
                    cur_circuit = state.info.get("circuit")
                    if cur_circuit is not None:
                        info["circuit_values"] = cur_circuit
                    if next_circuit is not None:
                        info["next_circuit_values"] = next_circuit
                    transition = Transition(
                        obs=obs.copy(),
                        action=action,
                        next_obs=next_obs.copy(),
                        signal=signal,
                        episode=episode,
                        step=step,
                        history=history.copy(),
                        prediction_error=prediction_error,
                        info=info,
                    )
                    transitions.append(transition)
                    last_transition = transition
                    self.encoder.observe(transition)
                    history = next_history
                    obs = next_obs
                    if done or len(transitions) >= budget:
                        break
        finally:
            if planner is not None and hasattr(planner, "exploring"):
                planner.exploring = False
        return transitions

    # ---- abstraction of collected rows ------------------------------------
    def encode_transitions(
        self,
        transitions: Sequence[Transition],
        observe_regions: bool = True,
        observe_edges: bool = True,
        track_candidates: bool = False,
    ) -> List[StateTransition]:
        grouped: Dict[int, List[Transition]] = {}
        for row in transitions:
            grouped.setdefault(int(row.episode), []).append(row)
        encoded: List[StateTransition] = []
        for episode in sorted(grouped):
            rows = grouped[episode]
            self.encoder.reset()
            self.memory.reset()
            self.memory.update(rows[0].obs)
            last_signal = None
            for row in rows:
                state = self.state(
                    row.obs, row.history, annotate_inputs=False,
                )
                input_values = row.info.get("input_values")
                if input_values:
                    state = self._apply_input_values(state, input_values)
                elif observe_regions or observe_edges:
                    state = self._annotate_inputs(state, signal=last_signal)
                cur_circuit = row.info.get("circuit_values")
                if cur_circuit is not None:
                    state.info["circuit"] = cur_circuit
                if track_candidates:
                    self._track_candidates(
                        state, int(row.episode), int(row.step),
                    )
                next_history = advance_action_history(
                    row.history, row.action, self.config.max_history,
                )
                observed_next = self._observed(row.next_obs, next_history)
                prediction_error = 0.0
                predicted = None
                if self.predictive_memory:
                    predicted = self.world.predict(
                        state, int(row.action), row.history,
                    )
                    self.memory.correct(
                        self._memory_state(predicted), observed_next,
                    )
                    predicted_observed = self._predicted_observed(predicted)
                    prediction_error = float(np.linalg.norm(
                        observed_next - predicted_observed
                    ))
                else:
                    self.memory.update(row.next_obs, row.signal)
                next_state = self._compose(observed_next)
                next_input_values = row.info.get("next_input_values")
                if next_input_values:
                    next_state = self._apply_input_values(
                        next_state, next_input_values,
                    )
                next_circuit = row.info.get("next_circuit_values")
                if next_circuit is not None:
                    next_state.info["circuit"] = next_circuit
                elif observe_regions or observe_edges:
                    next_state = self._annotate_inputs(
                        next_state, signal=row.signal,
                    )
                if track_candidates:
                    self._track_candidates(
                        next_state, int(row.episode), int(row.step),
                        role=1,
                    )
                node_error = (
                    self.node_bank.errors(predicted, next_state)
                    if self.node_bank is not None and predicted is not None
                    else np.zeros(0, dtype=float)
                )
                transition_key = (int(row.episode), int(row.step))
                if (
                    observe_regions
                    and self.node_bank is not None
                    and node_error.size
                ):
                    self.node_bank.observe_regions(
                        state, node_error, row.signal,
                        key=transition_key,
                    )
                if (
                    observe_edges
                    and self.local_learner is None
                    and self.edge_bank is not None
                    and self.node_bank is not None
                ):
                    self.edge_bank.observe_state_transition(
                        self.node_bank, state, next_state,
                        int(row.action), row.signal,
                        key=transition_key,
                    )
                if row.info and "predicted_doomed" in row.info:
                    state.info["predicted_doomed"] = bool(row.info["predicted_doomed"])
                encoded.append(StateTransition(
                    state=state,
                    action=int(row.action),
                    next_state=next_state,
                    signal=row.signal,
                    episode=int(row.episode),
                    step=int(row.step),
                    prediction_error=prediction_error,
                    node_error=node_error,
                    history=np.asarray(row.history, dtype=float).reshape(-1).copy(),
                ))
                last_signal = row.signal
        if (
            observe_edges
            and self.edge_bank is not None
            and self.node_bank is not None
        ):
            region_bank = getattr(self.node_bank, "region_bank", None)
            if region_bank is not None:
                live = {
                    int(region.id)
                    for regions in region_bank.regions.values()
                    for region in regions
                }
                self.edge_bank.retain_regions(live)
        return encoded

    def _install_stage_wiring(self, transitions: Sequence[Transition]) -> None:
        from .stage_wire import WiredPlanner, wire_from_transitions

        inner = self.planner
        if isinstance(inner, WiredPlanner):
            inner = inner.inner
        wired = wire_from_transitions(
            inner, transitions, budget=int(self.config.max_episode_steps),
        )
        self.planner = wired
        self.policy.planner = wired

    def _begin_stage_demand(self) -> None:
        if self.stage_bridge is not None:
            self.stage_bridge.begin_episode()
        begin = getattr(self.planner, "begin_episode", None)
        if callable(begin):
            begin()

    def _advance_stage_demand(self, obs: np.ndarray) -> None:
        advance = getattr(self.planner, "advance", None)
        factors_in = getattr(self.planner, "factors_in", None)
        if callable(advance) and callable(factors_in):
            advance(factors_in(obs))

    def _request_feature_refit(self) -> None:
        request = getattr(self.value, "request_feature_refit", None)
        if callable(request):
            request()

    def _bind_state_map(self, value) -> None:
        state_map = getattr(value, "state_map", None)
        if state_map is None:
            return
        if hasattr(state_map, "node_bank"):
            state_map.node_bank = self.node_bank
        if hasattr(state_map, "edge_bank"):
            state_map.edge_bank = self.edge_bank

    def _bind_models(self, world, value, termination) -> None:
        """Install the fitted models that share one state representation."""
        self.world, self.value = world, value
        self.policy.world, self.policy.value = world, value
        if (self.termination is not None or termination is not None) and hasattr(
            self.planner, "termination",
        ):
            self.planner.termination = termination
        self.termination = termination

    def _evaluate_models(
        self, world, value, worlds: int, seed_base: int, *, termination=None,
    ):
        previous = self.world, self.value, self.termination
        previous_policy = self.policy.world, self.policy.value
        previous_head = getattr(self.planner, "termination", None)
        try:
            self._bind_models(world, value, termination)
            return self.evaluate(
                worlds=worlds, seed_base=seed_base, details=True,
            )
        finally:
            self._bind_models(*previous)
            self.policy.world, self.policy.value = previous_policy
            if hasattr(self.planner, "termination"):
                self.planner.termination = previous_head

    def _grow_slots_control(
        self, transitions, candidates, base_encoded=None,
    ):
        if not transitions or not candidates:
            return None
        worlds = max(int(self.config.slot_control_worlds), 1)
        if base_encoded is None:
            base_encoded = self.encode_transitions(
                transitions, observe_regions=False, observe_edges=False,
            )
        base_world = copy.deepcopy(self.world)
        base_value = copy.deepcopy(self.value)
        base_termination = copy.deepcopy(self.termination)
        self._bind_state_map(base_value)
        base_world.fit(base_encoded)
        base_value.fit(base_encoded)
        if base_termination is not None:
            base_termination.fit(base_encoded)
        base_metrics = self._evaluate_models(
            base_world, base_value, worlds,
            seed_base=int(self.config.slot_control_seed_base),
            termination=base_termination,
        )
        prediction_gate = SlotUtilityGate(
            ridge=float(self.config.slot_gate_ridge),
            min_gain=float(
                self.config.slot_control_min_prediction_gain
            ),
            risk_weight=float(getattr(
                self.value, "risk_weight",
                getattr(self.objective, "risk_weight", 1.0),
            )),
            goal_bonus=float(getattr(self.value, "goal_bonus", 0.0)),
        )
        slots = [int(item["slot"]) for item in candidates]
        max_group = max(
            1, min(int(self.config.slot_control_max_group), len(slots)),
        )
        groups = []
        for size in range(1, max_group + 1):
            groups.extend(combinations(slots, size))
        prepared = []
        prediction_rejected = 0
        for group in groups:
            reward_prediction = prediction_gate.evaluate_group(
                self.node_bank, group, base_encoded, target="reward",
            )
            state_prediction = prediction_gate.evaluate_group(
                self.node_bank, group, base_encoded,
                target="next_state",
            )
            if (
                not reward_prediction["accepted"]
                and not state_prediction["accepted"]
            ):
                prediction_rejected += 1
                continue
            prediction = (
                reward_prediction
                if reward_prediction["accepted"]
                else state_prediction
            )
            prediction["reward"] = reward_prediction
            prediction["next_state"] = state_prediction
            prepared.append((float(prediction["gain"]), group, prediction))
        prepared.sort(key=lambda item: item[0], reverse=True)
        top_groups = int(self.config.slot_control_top_groups)
        if top_groups > 0:
            prepared = prepared[:top_groups]
        results = []
        best = None
        for gain, group, prediction in prepared:
            with self.node_bank.trial_activation(group):
                candidate_encoded = self.encode_transitions(
                    transitions, observe_regions=False, observe_edges=False,
                )
                candidate_world = copy.deepcopy(base_world)
                candidate_value = copy.deepcopy(base_value)
                candidate_termination = copy.deepcopy(base_termination)
                self._bind_state_map(candidate_value)
                request = getattr(candidate_value, "request_feature_refit", None)
                if callable(request):
                    request()
                candidate_world.fit(candidate_encoded)
                candidate_value.fit(candidate_encoded)
                if candidate_termination is not None:
                    candidate_termination.fit(candidate_encoded)
                metrics = self._evaluate_models(
                    candidate_world, candidate_value, worlds,
                    seed_base=int(self.config.slot_control_seed_base),
                    termination=candidate_termination,
                )
            base_returns = list(base_metrics.get("world_returns", []))
            candidate_returns = list(metrics.get("world_returns", []))
            paired_rows = min(len(base_returns), len(candidate_returns))
            tolerance = float(
                self.config.slot_control_world_tolerance
            )
            wins = sum(
                candidate_returns[index]
                >= base_returns[index] - tolerance
                for index in range(paired_rows)
            )
            required = max(
                1,
                int(np.ceil(
                    float(self.config.slot_control_min_wins)
                    * paired_rows
                )),
            )
            paired = bool(
                paired_rows > 0 and wins >= required
            )
            accepted = bool(
                paired
                and metrics["mean_return"]
                >= base_metrics["mean_return"]
                + float(self.config.slot_control_min_return)
                and metrics["pain_rate"]
                <= base_metrics["pain_rate"]
                + float(self.config.slot_control_pain_tolerance)
            )
            result = dict(
                slots=list(group),
                accepted=accepted,
                base_return=float(base_metrics["mean_return"]),
                candidate_return=float(metrics["mean_return"]),
                base_pain=float(base_metrics["pain_rate"]),
                candidate_pain=float(metrics["pain_rate"]),
                wins=int(wins),
                paired_rows=int(paired_rows),
                required_wins=int(required),
                prediction=prediction,
                base_world_returns=base_returns,
                candidate_world_returns=candidate_returns,
            )
            results.append(result)
            candidate_key = (
                result["candidate_return"],
                float(result["prediction"].get("gain", 0.0)),
                len(result["slots"]),
            )
            best_key = (
                None if best is None else (
                    best["result"]["candidate_return"],
                    float(
                        best["result"]["prediction"].get("gain", 0.0)
                    ),
                    len(best["result"]["slots"]),
                )
            )
            if accepted and (best_key is None or candidate_key > best_key):
                best = dict(
                    result=result,
                    world=candidate_world,
                    value=candidate_value,
                    termination=candidate_termination,
                )
        self.last_growth = {
            "base": dict(base_metrics),
            "control_seed_base": int(
                self.config.slot_control_seed_base
            ),
            "control_worlds": int(worlds),
            "groups": results,
            "prediction_rejected": int(prediction_rejected),
            "evaluated_groups": int(len(prepared)),
            "accepted": (
                None if best is None else list(best["result"]["slots"])
            ),
        }
        if best is None:
            return None
        activated = None
        for slot in best["result"]["slots"]:
            activated = self.node_bank.activate(int(slot))
        self._bind_models(best["world"], best["value"], best["termination"])
        self._request_feature_refit()
        return activated

    def grow_slots(self, transitions: Sequence[Transition] | None = None):
        """Activate a fixed slot when its candidate statistics are usable."""
        if not self.config.slot_growth or self.node_bank is None:
            return None
        grow = getattr(self.node_bank, "grow_best", None)
        stats = getattr(self.node_bank, "candidate_stats", None)
        if grow is None or stats is None:
            return None
        encoded = None
        if transitions is not None:
            # This is training data, so it updates candidate statistics; the
            # fit pass that follows is deduplicated against the same rows.
            encoded = self.encode_transitions(
                transitions, observe_regions=False, observe_edges=False,
                track_candidates=True,
            )
        if not self.config.slot_gate:
            node = grow(
                min_count=int(self.config.slot_growth_min_count),
                min_variance=float(self.config.slot_growth_min_variance),
                min_diff=float(self.config.slot_growth_min_diff),
            )
            if node is not None:
                self._request_feature_refit()
            return node
        if encoded is None:
            return None
        candidates = [
            item for item in stats()
            if (
                int(item["count"]) >= int(
                    self.config.slot_growth_min_count
                )
                and float(item["variance"]) >= float(
                    self.config.slot_growth_min_variance
                )
                and float(item["diff_variance"]) >= float(
                    self.config.slot_growth_min_diff
                )
            )
        ]
        if not candidates:
            return None
        if self.config.slot_gate_mode == "control":
            return self._grow_slots_control(
                transitions, candidates, base_encoded=encoded,
            )
        gate = SlotUtilityGate(
            ridge=float(self.config.slot_gate_ridge),
            min_gain=float(self.config.slot_gate_min_gain),
            risk_weight=float(getattr(
                self.value, "risk_weight",
                getattr(self.objective, "risk_weight", 1.0),
            )),
            goal_bonus=float(getattr(self.value, "goal_bonus", 0.0)),
        )
        accepted, results = gate.select(
            self.node_bank,
            [int(item["slot"]) for item in candidates],
            encoded,
        )
        self.last_growth = {
            "candidates": results,
            "accepted": (
                None if accepted is None else int(accepted["slot"])
            ),
        }
        if accepted is None:
            return None
        activated = self.node_bank.activate(int(accepted["slot"]))
        self._request_feature_refit()
        return activated

    # ---- learning ----------------------------------------------------------
    def fit(self, transitions: Sequence[Transition]) -> List[StateTransition]:
        refresh_edges = bool(
            self.config.edge_refresh
            and self.local_learner is None
            and self.edge_bank is not None
            and self.node_bank is not None
        )
        encoded = self.encode_transitions(
            transitions, observe_edges=not refresh_edges,
            track_candidates=True,
        )
        self.world.fit(encoded)
        self.value.fit(encoded)
        if self.termination is not None:
            self.termination.fit(encoded)
        if refresh_edges:
            fresh = self.encode_transitions(
                transitions,
                observe_regions=False,
                observe_edges=False,
            )
            self.edge_bank.reset()
            for row in fresh:
                self.edge_bank.observe_state_transition(
                    self.node_bank, row.state, row.next_state,
                    int(row.action), row.signal,
                    key=(int(row.episode), int(row.step)),
                )
            region_bank = getattr(self.node_bank, "region_bank", None)
            if region_bank is not None:
                live = {
                    int(region.id)
                    for regions in region_bank.regions.values()
                    for region in regions
                }
                self.edge_bank.retain_regions(live)
        if self.config.stage_wiring:
            self._install_stage_wiring(transitions)
        if self.stage_bridge is not None:
            self.stage_bridge.fit(transitions)
        if getattr(self, "virtual_bridge", None) is not None:
            self.virtual_bridge.fit(transitions)
        if self.novelty is not None and getattr(self.novelty, "mask_drift", False) and transitions:
            from .static_features import _detect_monotone_drift
            obs_rows = [
                StateTransition(
                    state=State(np.asarray(r.obs, dtype=float)),
                    action=int(r.action),
                    next_state=State(np.asarray(r.next_obs, dtype=float)),
                    signal=r.signal,
                    episode=int(r.episode),
                    step=int(r.step),
                )
                for r in transitions
            ]
            drift = _detect_monotone_drift(obs_rows, int(obs_rows[0].state.dim), True)
            self.novelty.set_masked_cols(drift)
        mark_fitted = getattr(self.behavior, "mark_fitted", None)
        if callable(mark_fitted):
            mark_fitted()
        return encoded

    # ---- evaluation --------------------------------------------------------
    def evaluate(
        self, worlds: int = 20, seed_base: int = 10_000,
        details: bool = False,
    ) -> Dict[str, object]:
        success = 0
        pain = 0
        timeout = 0
        lengths = []
        returns = []
        errors = []
        world_returns = []
        world_pains = []
        stage_events = []
        with self.evaluation_mode():
            for world in range(int(worlds)):
                env = self.env_factory(seed_base + world)
                obs = np.asarray(env.reset(), dtype=float)
                self.encoder.reset()
                self.memory.reset()
                self.memory.update(obs)
                self._reset_node_circuit(obs)
                self._begin_stage_demand()
                history = np.zeros(0, dtype=float)
                last_signal = None
                steps = 0
                episode_return = 0.0
                world_pain = False
                for _ in range(self.config.max_episode_steps):
                    state = self.state(obs, history, signal=last_signal)
                    action = int(self.policy.act(state, history=history))
                    predicted = (
                        self.world.predict(state, action, history)
                        if self.predictive_memory else None
                    )
                    next_obs, signal, done = env.step(action)
                    signal, done = _with_terminal_signal(signal, done)
                    last_signal = signal
                    next_obs = np.asarray(next_obs, dtype=float)
                    self._advance_stage_demand(next_obs)
                    if self.stage_bridge is not None:
                        bridge = self.stage_bridge
                        demand = bridge.demand
                        hits = bridge.observe_step(obs, next_obs, signal, done)
                        plan = getattr(self.policy, "last_plan", None) if details else None
                        scores = plan.components if plan is not None else {}
                        if details and (hits or done or scores.get("local_action", action) != action):
                            stage_events.append({
                                "world": seed_base + world, "step": steps,
                                "target": demand.stage_signal if demand else None,
                                "factor": demand.factor_id if demand else None,
                                "action": action,
                                "local_action": scores.get("local_action"),
                                "stage_bonus": scores.get("stage_bonus", 0.0),
                                "local_cost_gap": scores.get("local_cost_gap"),
                                "hits": hits, "done": done,
                                "next_target": (
                                    bridge.demand.stage_signal
                                    if not done and bridge.demand else None
                                ),
                            })
                    steps += 1
                    episode_return += float(signal.dopamine)
                    if signal.pain > 0.5:
                        pain += 1
                        world_pain = True
                        break
                    if done and signal.dopamine > 0.5:
                        success += 1
                        break
                    next_history = advance_action_history(history, action, self.config.max_history)
                    observed_next = self._observed(next_obs, next_history)
                    if self.predictive_memory:
                        self.memory.correct(
                            self._memory_state(predicted), observed_next,
                        )
                        errors.append(float(np.linalg.norm(
                            observed_next - self._predicted_observed(predicted)
                        )))
                    else:
                        self.memory.update(next_obs, signal)
                    # Advance transient potentials without fitting R/C on eval data.
                    self._step_node_circuit(next_obs)
                    history = next_history
                    obs = next_obs
                    if done:
                        # The environment contract exposes only `done`, not a
                        # termination reason.  A neutral terminal is therefore
                        # counted as an unsuccessful terminal/timeout.
                        timeout += 1
                        break
                else:
                    timeout += 1
                lengths.append(steps)
                returns.append(episode_return)
                world_returns.append(float(episode_return))
                world_pains.append(1.0 if world_pain else 0.0)
            total = max(int(worlds), 1)
            result = dict(
                success_rate=success / total,
                pain_rate=pain / total,
                timeout_rate=timeout / total,
                mean_steps=float(np.mean(lengths)),
                mean_return=float(np.mean(returns)),
                mean_prediction_error=(
                    float(np.mean(errors)) if errors else 0.0
                ),
            )
            if details:
                result["world_returns"] = world_returns
                result["world_pains"] = world_pains
                if self.stage_bridge is not None:
                    result["stage_events"] = stage_events
            return result

    @contextmanager
    def evaluation_mode(self):
        """Shared by the standard evaluator and instrumented world replays."""
        bridge = self.stage_bridge
        value_read_only = bool(getattr(self.value, "read_only", False))
        self.value.read_only = True
        planner = getattr(self.policy, "planner", None)
        saved_curiosity = float(getattr(planner, "curiosity_weight", 0.0))
        saved_noise = float(getattr(planner, "decision_noise", 0.0))
        saved_exploring = bool(getattr(planner, "exploring", False))
        if planner is not None:
            planner.curiosity_weight = 0.0
            planner.decision_noise = 0.0
            planner.exploring = False
        try:
            with bridge.evaluation() if bridge is not None else nullcontext():
                yield
        finally:
            self.value.read_only = value_read_only
            if planner is not None:
                planner.curiosity_weight = saved_curiosity
                planner.decision_noise = saved_noise
                planner.exploring = saved_exploring

    # ---- the loop ----------------------------------------------------------
    def reset_run_state(self) -> None:
        """Reset per-run learner state so ``run()`` can be called again."""
        fitted = getattr(self.behavior, "fitted", None)
        if fitted is not None:
            self.behavior.fitted = False
        if hasattr(self.behavior, "_episode_probs"):
            self.behavior._episode_probs = None
        if hasattr(self.behavior, "_episode_count"):
            self.behavior._episode_count = 0
        value = self.value
        if hasattr(value, "_snapshots"):
            value._snapshots = []
        for attribute in (
            "_pain_packed", "_pre_packed", "_val_packed",
            "_risk_weights", "_risk_mean", "_risk_std",
        ):
            if hasattr(value, attribute):
                setattr(value, attribute, None)
        if hasattr(value, "_risk_bias"):
            value._risk_bias = 0.0
        if hasattr(value, "read_only"):
            value.read_only = False
        self._episode_counter = 0
        self._candidate_keys.clear()
        self.last_growth = {}

    def _value_residual(self, training: Sequence[Transition]) -> float:
        """Relative Bellman residual of the current value head on ``training``."""
        encoded = self.encode_transitions(
            training,
            observe_regions=False,
            observe_edges=False,
            track_candidates=False,
        )
        gamma = float(
            getattr(self.value, "value_gamma", None) or self.config.gamma
        )
        truncated = str(getattr(self.value, "value_td_truncated", "mc"))
        read_only = getattr(self.value, "read_only", None)
        if read_only is not None:
            self.value.read_only = True
        try:
            return _td_residual(encoded, self.value, gamma, truncated)
        finally:
            if read_only is not None:
                self.value.read_only = read_only

    def run(self) -> List[Dict[str, float]]:
        self.reset_run_state()
        history: List[Dict[str, float]] = []
        replay: List[Transition] = []
        fail_frac = float(getattr(self.config, "failure_replay_fraction", 0.0))
        fail_replay = (
            FailurePreservingReplay(
                self.config.replay_size,
                failure_fraction=fail_frac,
                tail_steps=int(getattr(self.config, "failure_replay_tail_steps", 32)),
                seed=int(self.config.seed),
            )
            if self.config.replay_size > 0 and fail_frac > 0.0
            else None
        )
        if self.config.adaptive_rounds:
            total_rounds = max(
                int(self.config.max_rounds), int(self.config.min_rounds),
            )
            min_rounds = max(int(self.config.min_rounds), 1)
        else:
            total_rounds = int(self.config.rounds)
            min_rounds = total_rounds
        round_index = 0
        previous_residual: float | None = None
        stalled_rounds = 0
        convergence_worlds = max(
            int(getattr(self.config, "convergence_validation_worlds", 0)), 0,
        )
        convergence_band = max(
            float(getattr(self.config, "convergence_band", 0.05)), 0.0,
        )
        convergence_min_ratio = min(
            max(float(getattr(self.config, "convergence_min_ratio", 0.9)), 0.0),
            1.0,
        )
        validation_means: list[float] = []
        while round_index < total_rounds:
            self.begin_training_round()
            if round_index > 0:
                self.behavior.epsilon = max(
                    self.config.min_epsilon,
                    self.config.epsilon
                    * (self.config.epsilon_decay ** round_index),
                )
            transitions = self.collect_round()
            if fail_replay is not None:
                training = fail_replay.update(transitions)
            elif self.config.replay_size > 0:
                replay.extend(transitions)
                while len(replay) > self.config.replay_size:
                    first_episode = int(replay[0].episode)
                    trimmed = [
                        row for row in replay
                        if int(row.episode) != first_episode
                    ]
                    if not trimmed:
                        break
                    replay = trimmed
                training = replay
            else:
                training = transitions
            pre_metrics = history[-1] if history else None
            if self.config.slot_post_validate and pre_metrics is None:
                pre_metrics = self.evaluate(
                    worlds=int(self.config.slot_control_worlds),
                )
            base_world = None
            base_value = None
            base_termination = None
            active_before = []
            if self.config.slot_post_validate:
                base_world = copy.deepcopy(self.world)
                base_value = copy.deepcopy(self.value)
                if self.termination is not None:
                    base_termination = copy.deepcopy(self.termination)
                if self.node_bank is not None:
                    active_before = [
                        int(node.id) for node in self.node_bank.nodes
                    ]
            node = None
            if round_index >= self.config.slot_growth_start_round:
                node = self.grow_slots(training)
            self.fit(training)
            if convergence_worlds > 0:
                metrics = self.evaluate(
                    worlds=convergence_worlds,
                    seed_base=int(self.config.convergence_seed_base),
                )
            else:
                metrics = self.evaluate()
            if (
                self.config.slot_post_validate
                and node is not None
                and pre_metrics is not None
            ):
                worse = bool(
                    metrics["mean_return"] < pre_metrics["mean_return"]
                    or metrics["pain_rate"]
                    > pre_metrics["pain_rate"]
                    + float(self.config.slot_control_pain_tolerance)
                )
                if worse:
                    if hasattr(self.node_bank, "deactivate"):
                        for active in list(self.node_bank.nodes):
                            if int(active.id) not in active_before:
                                self.node_bank.deactivate(int(active.id))
                    if base_world is not None and base_value is not None:
                        self._bind_models(base_world, base_value, base_termination)
                        self._bind_state_map(self.value)
                    self.fit(training)
                    metrics = self.evaluate()
                    metrics["post_growth_rejected"] = 1.0
            metrics["round"] = round_index
            metrics["transitions"] = len(transitions)
            metrics["training_rows"] = len(training)
            if self.node_bank is not None:
                metrics["active_nodes"] = len(self.node_bank.nodes)
            round_index += 1
            stop = False
            if self.config.adaptive_rounds and round_index >= min_rounds:
                residual = self._value_residual(training)
                metrics["value_residual"] = residual
                if convergence_worlds > 0:
                    validation_means.append(float(metrics["mean_steps"]))
                    patience = max(
                        int(self.config.value_residual_patience), 1,
                    )
                    window = validation_means[-patience:]
                    band = convergence_band * float(
                        self.config.max_episode_steps,
                    )
                    stable = bool(
                        len(window) >= patience
                        and (max(window) - min(window)) <= band
                    )
                    best_seen = max(validation_means)
                    window_mean = float(sum(window)) / float(len(window))
                    quality = bool(
                        best_seen <= 0.0
                        or window_mean >= convergence_min_ratio * best_seen
                    )
                    metrics["validation_stable"] = 1.0 if stable else 0.0
                    metrics["validation_quality"] = 1.0 if quality else 0.0
                    if (
                        residual < float(self.config.value_residual_threshold)
                        and stable
                        and quality
                    ):
                        stop = True
                elif residual < float(self.config.value_residual_threshold):
                    stop = True
                else:
                    if (
                        previous_residual is not None
                        and residual >= previous_residual
                    ):
                        stalled_rounds += 1
                    else:
                        stalled_rounds = 0
                    previous_residual = residual
                    if stalled_rounds >= max(
                        int(self.config.value_residual_patience), 0,
                    ):
                        stop = True
            history.append(metrics)
            if stop:
                break
        return history
