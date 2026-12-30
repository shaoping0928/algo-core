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
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Callable, Dict, List, Sequence

import numpy as np

from .action_decision import ActionDecision
from .adaptive_runtime import AdaptiveRuntime
from .decision_runtime import DecisionRuntime
from .experience_tree import ExperienceTree
from .interfaces import BehaviorPolicy, Environment
from .local_error import LocalTransitionLearner
from .node_reasoning import NodeReasoning, NodeReasoningConfig
from .reference import CircuitMemory, EpsilonGreedy, IdentityEncoder, PlannerPolicy, WindowMemory
from .self_observation import RecentObservations
from .decision_registers import DecisionRegisters
from .register_feedback import operation_predictions, prediction_support
from .slot_growth import SlotUtilityGate
from .targets import chronological, contiguous_spans
from .training_decision import TrainingStream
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
    states: List[np.ndarray] = []
    next_states: List[np.ndarray | None] = []
    rewards: List[float] = []
    dones: List[bool] = []
    for items in contiguous_spans(rows):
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
    # Legacy rollout settings are inert. Only max_group and prediction
    # gain govern control-mode selection on the collected stream.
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
    stage_transfer_shadow: bool = False
    adaptive_rounds: bool = False
    min_rounds: int = 4
    max_rounds: int = 8
    value_residual_threshold: float = 0.02
    value_residual_patience: int = 2
    curiosity_weight: float = 0.0
    curiosity_decay: float = 1.0
    decision_noise: float = 0.0
    # Positive values enable a stability check on collected net returns.
    # The fixed evaluation worlds provide reporting metrics only.
    convergence_validation_worlds: int = 0
    convergence_band: float = 0.05
    failure_replay_fraction: float = 0.0
    failure_replay_tail_steps: int = 32
    convergence_seed_base: int = 9_000_000
    # Quality guard against stopping on a stable but collapsed plateau:
    # relative tolerance is 1 - min_ratio, including negative returns.
    convergence_min_ratio: float = 0.9
    experience_tree: bool = False
    stage_entry_shadow: bool = False
    stage_entry_mode: str = "off"
    experience_frame_window: int = 0
    hierarchical_feedback: bool = True
    monitor_operations: bool = False
    node_reasoning: NodeReasoningConfig | None = None
    provenance: str | None = None
    provenance_capacity: int = 256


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
        recent = chronological([*self._recent, *new_rows])
        if self.fail_cap > 0 and new_rows:
            changed = {row.episode for row in new_rows}
            for items in contiguous_spans(recent):
                last = items[-1]
                if last.episode in changed and last.signal.done and float(last.signal.pain) > 0.5:
                    self._fail_episodes = [ep for ep in self._fail_episodes
                                           if ep[-1].episode != last.episode]
                    self._fail_episodes.append(items[-self.tail_steps:])
            while (
                sum(len(ep) for ep in self._fail_episodes) > self.fail_cap
                and len(self._fail_episodes) > 1
            ):
                drop_idx = int(self._rng.randint(0, len(self._fail_episodes)))
                self._fail_episodes.pop(drop_idx)
            if len(self._fail_episodes) == 1 and len(self._fail_episodes[0]) > self.fail_cap:
                self._fail_episodes[0] = self._fail_episodes[0][-self.fail_cap:]

        self._recent = recent[-self.total_cap:]

        fail_rows = [row for ep in self._fail_episodes for row in ep]
        fail_keys = {(int(row.episode), int(row.step)) for row in fail_rows}
        rec_budget = max(self.total_cap - len(fail_rows), 0)
        rec_filtered = [
            row for row in self._recent
            if (int(row.episode), int(row.step)) not in fail_keys
        ][-rec_budget:]
        return chronological(fail_rows + (rec_filtered if rec_budget else []))


class System:
    """Wire a task adapter, a state abstraction, a model, a value field and a planner."""

    action_decisions: DecisionRuntime | None = None
    training_decisions: AdaptiveRuntime | None = None
    training_provenance = None
    _training_score = None
    _training_inputs = None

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
        internal_transitions=None,
        unified_self=None,
        passive_attributes=None,
        component_registry=None,
        self_interface=None,
    ):
        self.env_factory = env_factory
        self.encoder = encoder
        self.memory = memory
        self.world = world
        self.value = value
        self._register_evidence = None
        self.planner = planner
        self.objective = objective
        self.config = config or SystemConfig()
        self._base_curiosity = getattr(planner, "curiosity_weight", None)
        self._training_round = 0
        self._reset_operation_monitors()
        if (self._reflection() is not None or self._world_rule_control() is not None
                or getattr(value, "fast_risk_control_review", False)
                or getattr(planner, "event_guard", None) is not None
                or getattr(stage_bridge, "progress", None) is not None):
            from .control_review import ReviewWorlds
            self._review_worlds = ReviewWorlds(self.config.seed)
        self.active_inquiry_explore = False
        self.active_inquiry_budget = 0
        self._active_inquiry_stats = {"offered": 0, "used": 0, "proactive_used": 0}
        self.event_guard = getattr(planner, "event_guard", None)
        self.event_rule_online_review = False
        self.event_rule_online_review_pairs = 12
        self.node_bank = node_bank
        self.internal_transitions = internal_transitions
        self.unified_self = unified_self
        self.edge_bank = edge_bank
        if passive_attributes is not None:
            from ..self_interface.passive import (
                PassiveAttributeConfig, PassiveAttributeField,
            )
            if isinstance(passive_attributes, PassiveAttributeConfig):
                if node_bank is None:
                    raise ValueError("passive attributes require a node bank")
                passive_attributes = PassiveAttributeField(
                    node_bank, passive_attributes, edge_bank,
                )
            if not (callable(getattr(passive_attributes, "issue", None))
                    and callable(getattr(passive_attributes, "settle", None))):
                raise TypeError("passive_attributes must be a config or passive field")
        self.passive_attributes = passive_attributes
        self.component_registry = component_registry
        self.self_interface = self_interface
        self.termination = termination
        self.stage_bridge = stage_bridge
        self.transition_shadow = None
        window = self.config.experience_frame_window
        hierarchical = self.config.hierarchical_feedback and stage_bridge is not None
        reasoning = self.config.node_reasoning
        self.experience_tree = (ExperienceTree(frame_window=window, trajectory=hierarchical)
                                if self.config.experience_tree or window or reasoning is not None else None)
        if self.config.provenance is not None:
            if self.experience_tree is None:
                raise ValueError("operation provenance requires an experience tree")
            self.experience_tree.enable_provenance(
                self.config.provenance, capacity=self.config.provenance_capacity)
        self.node_reasoning = None
        if reasoning is not None:
            # Match _predicted_observed. A vector-valued node can own several
            # consecutive coordinates. Latent and padding slots have no labels.
            ids = (range(encoder.dim) if node_bank is None else
                   node_bank.node_ids[node_bank.observed_mask])
            if len(ids) != encoder.dim:
                raise ValueError("node reasoning requires one observed slot per encoded coordinate")
            self.node_reasoning = NodeReasoning(ids, reasoning)
            self.experience_tree.enable_node_history(ids, capacity=reasoning.capacity)
        if hierarchical and self.experience_tree is not None:
            rules = getattr(getattr(value, "field", None), "_boundary_rules", None)
            if rules is not None:
                rules.provisional = True
        self.entry_advisor = None
        self.stage_entry_shadow = None
        if self.config.stage_entry_mode != "off":
            self.enable_stage_entry(self.config.stage_entry_mode)
        elif self.config.stage_entry_shadow:
            from .stage_entry import StageEntryShadow
            if (stage_bridge is None or self.experience_tree is None
                    or not getattr(world, "concept_growth", False)):
                raise ValueError("stage_entry_shadow requires stage search and concept growth")
            self.stage_entry_shadow = StageEntryShadow()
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

    def enable_action_decisions(self, runtime: DecisionRuntime | None) -> None:
        """Attach an action runtime, or pass None to restore the ordinary policy.

        Operators see the composed state as x0, x1, ..., named input nodes
        as input.<name> and an actions artifact listing legal choices.
        DecisionRuntime gets a proposed action as initial and the output.
        An autonomous runtime chooses first and can request the policy once
        via plan. Active inquiry and paired reviews keep their own control.
        With feedback enabled, runtime.feedback is the latest settled
        training outcome, even across episodes. Evaluation never advances it.
        """
        if self.action_decisions is not None and self.action_decisions.pending is not None:
            raise RuntimeError("settle or cancel the current action decision first")
        if runtime is not None:
            if runtime is self.training_decisions:
                raise ValueError("action and training decisions need separate streams")
            if runtime.pending is not None:
                raise RuntimeError("cannot attach a runtime with a pending decision")
            for name in (runtime.output, *runtime.retain):
                if (name in ("initial", "actions", "runtime.feedback") or name.startswith("input.")
                        or (self.training_decisions is not None and name.startswith("training."))
                        or (name.startswith("x") and name[1:].isdigit())):
                    raise ValueError("output and retained artifacts must be distinct from host inputs")
            if runtime.output in runtime.retain:
                raise ValueError("cannot retain an artifact with the action output name")
        self.action_decisions = runtime

    def enable_training_decisions(self, runtime: AdaptiveRuntime | None, *,
                                  score: Callable[[Sequence[Transition]], float] | None = None) -> None:
        """Let run() choose model updates. Direct fit() stays explicit.

        Use a separate runtime because a training request spans a full round
        of action decisions. A read-only scorer receives only the next fresh
        collection. The default is its mean net signal per step.
        """
        if self.training_decisions is not None and self.training_decisions.pending is not None:
            raise RuntimeError("settle or cancel the current training decision first")
        if runtime is not None:
            if not isinstance(runtime, AdaptiveRuntime):
                raise TypeError("training decisions require an adaptive runtime")
            if runtime is self.action_decisions:
                raise ValueError("action and training decisions need separate streams")
            if self.action_decisions is not None and any(
                    key.startswith("training.") for key in
                    (self.action_decisions.output, *self.action_decisions.retain)):
                raise ValueError("action outputs cannot shadow training observations")
            if runtime.pending is not None:
                raise RuntimeError("cannot attach a runtime with a pending decision")
        if score is not None and (runtime is None or not callable(score)):
            raise TypeError("a training score needs a runtime and a callable")
        self.training_decisions, self._training_score = runtime, score
        self._training_inputs = None

    # ---- state composition -------------------------------------------------
    def _observed(self, obs: np.ndarray, history: np.ndarray) -> np.ndarray:
        # A custom encoder may return a view of a reusable work buffer.
        return self.encoder.encode(obs, history).as_array().copy()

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
        if self._base_curiosity is not None and self.config.curiosity_decay != 1.0:
            self._search_planner().curiosity_weight = (
                self._base_curiosity * self.config.curiosity_decay ** self._training_round)
        self._training_round += 1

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
        return self._state_from_observed(self._observed(obs, history), signal, annotate_inputs)

    def _state_from_observed(self, observed, signal=None, annotate_inputs=True) -> State:
        """Reuse one causal encoding of each frame for the state and its feedback."""
        state = self._compose(observed)
        if getattr(self.world, "rule_bank", None) is not None and isinstance(self.memory, WindowMemory):
            # Zero-filled history slots are not observations. Simulated
            # branches acquire one more usable slot per predicted step.
            state.info["rule_warmup"] = self.memory.history - len(self.memory.frames)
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
            internal = getattr(self, "internal_transitions", None)
            if internal is not None and not getattr(self.value, "read_only", False):
                state = internal.annotate(state)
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

    def build_self_snapshot(
        self,
        state,
        *,
        clock: int = 0,
        version: int = 0,
        residuals=None,
        component_context=None,
        max_edges: int = 512,
        interface=None,
    ):
        """Build the read-only ISA snapshot view for the current V2 state."""
        from ..self_interface.adapters import build_snapshot_view
        active_interface = (
            getattr(self, "self_interface", None)
            if interface is None else interface
        )
        if residuals is None and active_interface is not None:
            residuals = active_interface.residuals.snapshot()
        program_attributes = (
            active_interface.attributes
            if active_interface is not None else None
        )
        program_edges = (
            active_interface.edges
            if active_interface is not None else None
        )
        return build_snapshot_view(
            state,
            clock=clock,
            version=version,
            node_bank=self.node_bank,
            components=getattr(self, "component_registry", None),
            component_context=component_context,
            passive=getattr(self, "passive_attributes", None),
            program_attributes=program_attributes,
            program_edges=program_edges,
            edge_bank=getattr(self, "edge_bank", None),
            residuals=residuals,
            max_edges=max_edges,
        )

    def execute_self_capability(
        self,
        state,
        capability_id: str,
        inputs=None,
        *,
        version: str | None = None,
        clock: int = 0,
        state_version: int = 0,
        residuals=None,
        predictor=None,
        component_context=None,
        max_edges: int = 512,
    ):
        """Run one registered ISA capability on a V2 state snapshot.

        This is an explicit opt-in facade; it does not alter the normal
        ``collect_round`` path or execute internal operations on its own.
        """
        interface = getattr(self, "self_interface", None)
        if interface is None:
            raise ValueError("self interface is not enabled")
        snapshot = self.build_self_snapshot(
            state,
            clock=clock,
            version=state_version,
            residuals=residuals,
            component_context=component_context,
            max_edges=max_edges,
        )
        return interface.execute_capability(
            capability_id,
            inputs,
            version=version,
            snapshot=snapshot,
            predictor=predictor,
            residuals=residuals,
        )

    def _start_episode(self, obs: np.ndarray, history: np.ndarray) -> np.ndarray:
        self.encoder.reset()
        self.memory.reset()
        observed = self._observed(obs, history)
        self.memory.update(observed)
        self._reset_node_circuit(observed)
        return observed

    def _reset_node_circuit(self, obs: np.ndarray) -> None:
        if self.node_bank is None:
            return
        reset_fn = getattr(self.node_bank, "reset_circuit", None)
        if callable(reset_fn):
            reset_fn()
        step_fn = getattr(self.node_bank, "step_circuit", None)
        if callable(step_fn):
            step_fn(self._compose(obs).as_array(), self.edge_bank)

    def _observe_world_residual(self, observed, predicted, baseline=None):
        bias = getattr(self.world, "residual_bias", None)
        if bias is None or predicted is None or self.world.weights is None:
            return None
        if baseline is None and getattr(self.world, "rule_bank", None) is not None:
            baseline = predicted.info.get("rule_baseline")
        if baseline is None:
            baseline = self._predicted_observed(predicted)
        raw = bias.observe(observed, baseline)
        return float(np.linalg.norm(raw))

    def _feedback_prediction(self, state, action, history):
        # Unfitted ridge models return an identity placeholder. Do not count
        # that as prediction evidence for node growth or RC adaptation.
        track = self.node_bank is not None or getattr(self.world, "rule_bank", None) is not None
        if self.predictive_memory or (track and getattr(self.world, "weights", True) is not None):
            return self.world.predict(state, int(action), history)
        return None

    def _recorded_forecast(self, state, action, history, predicted):
        """Freeze a fitted baseline without changing the main feedback path."""
        if getattr(self.world, "weights", True) is None:
            return None
        if predicted is None:
            # Without a node bank the reference loop normally skips the
            # post-action prediction. Only the opt-in study needs this read.
            if getattr(self, "node_reasoning", None) is None:
                return None
            predicted = self.world.predict(state, action, history)
        return self._predicted_observed(predicted).copy()

    def _attention_forecast(self, predicted):
        # Carry only an already issued, fitted forecast to the next frame.
        # The observer must never trigger an extra world-model call.
        if predicted is not None and getattr(self.world, "weights", True) is not None:
            return self._predicted_observed(predicted).copy()
        return None

    def _step_node_circuit(self, obs: np.ndarray, *, predicted=None) -> None:
        if self.node_bank is None or getattr(self.node_bank, "circuit_field", None) is None:
            return
        actual = self._compose(obs).as_array()
        # The committed frame uses the same RC parameters as its forecast.
        # Evidence from this transition can only change future dynamics.
        step_fn = getattr(self.node_bank, "step_circuit", None)
        if callable(step_fn):
            step_fn(actual, self.edge_bank)
        if predicted is not None and getattr(self.world, "weights", True) is not None:
            pred = predicted.as_array()
            node_err = np.asarray([
                float(np.mean(np.abs(actual[node.slice] - pred[node.slice]))) if node.active else 0.
                for node in self.node_bank.feature_nodes
            ])
            adapt_fn = getattr(self.node_bank, "adapt_circuit", None)
            if callable(adapt_fn):
                adapt_fn(node_err)

    # ---- collection --------------------------------------------------------
    def _register_model(self):
        mapping = getattr(self.value, "state_map", None)
        return mapping if isinstance(mapping, DecisionRegisters) else None

    def _reset_operation_monitors(self):
        self.operation_monitor = self.beam_monitor = None
        if not self.config.monitor_operations:
            return
        from .operation_monitor import OperationMonitor
        from .transition_kernel import TransitionKernel
        monitor = getattr(self._search_planner(), "search_monitor", None)
        # Register-based policies have no search planner. They still report
        # their factual operations to the same transition interface.
        kernel = monitor.kernel if monitor is not None else TransitionKernel()
        self.operation_monitor = OperationMonitor(kernel)
        if monitor is not None:
            from .beam_feedback import BeamFeedback
            monitor.operations = True
            self.beam_monitor = BeamFeedback(kernel)

    def _search_planner(self):
        # Stage wiring may wrap the sequence planner after the first fit.
        if self.config.stage_wiring:
            return getattr(self.planner, "inner", self.planner)
        return self.planner

    def _reflection(self):
        monitor = getattr(self._search_planner(), "search_monitor", None)
        return getattr(monitor, "reflection", None)

    def _world_rule_control(self):
        return getattr(getattr(self.world, "rule_bank", None), "control", None)

    def _preview_stages(self, state, obs):
        memory = getattr(self.stage_bridge, "event_memory", None)
        if memory is not None and memory.last_episode is not None:
            state.info["stage_preview"] = memory.preview(obs, self.action_space)

    def _replay_snapshot(self):
        """Capture the incoming private memory before the environment advances."""
        memory = self.memory
        if isinstance(memory, CircuitMemory):
            return {"rc_memory": (memory.v_cap.copy(), memory.v_int.copy())}
        if (self.experience_tree is None and isinstance(memory, WindowMemory)
                and memory.history > 1):
            return {"past_window": memory.vector()[memory.obs_dim:].copy()}
        return {}

    def collect_round(self, steps: int | None = None, *,
                      register_observer=None, register_slots=8, register_trace=None) -> List[Transition]:
        budget = int(steps if steps is not None else self.config.steps_per_round)
        transitions: List[Transition] = []
        planner = self._search_planner()
        saved_exploring = getattr(planner, "exploring", False)
        if planner is not None and hasattr(planner, "exploring"):
            planner.exploring = True
        tree = self.experience_tree
        reasoning = getattr(self, "node_reasoning", None)
        layout = reasoning.passive_layout(self.node_bank, self.edge_bank) if reasoning else None
        search = self._search_planner()
        shadow = getattr(self, "transition_shadow", None)
        monitor = getattr(search, "search_monitor", None)
        operations = getattr(self, "operation_monitor", None)
        internal = getattr(self, "internal_transitions", None)
        unified = getattr(self, "unified_self", None)
        passive = getattr(self, "passive_attributes", None)
        components = getattr(self, "component_registry", None)
        interface = getattr(self, "self_interface", None)
        replay_enabled = bool(
            interface is not None
            and getattr(getattr(interface, "replay", None), "enabled", False)
        )
        beam = getattr(self, "beam_monitor", None)
        reflection = self._reflection()
        if reflection is not None:
            reflection.approved_version = None
        control = self._world_rule_control()
        if control is not None:
            control.approved_version = None
        progress = getattr(self.stage_bridge, "progress", None)
        if progress is not None:
            progress.control = False
        if monitor is not None:
            monitor.collecting = True
        recall = getattr(search, "stage_recall", None)
        forecasts = getattr(search, "stage_forecasts", None)
        if forecasts is not None:
            forecasts.version += 1
            forecasts.collecting = True
        online = getattr(getattr(self.world, 'replay_gate', None), 'online', None)
        schema = self.stage_bridge.cut_schema() if tree is not None and self.stage_bridge else ""
        novelty = self.novelty
        bias = getattr(self.world, "residual_bias", None)
        rules = getattr(self.world, "rule_bank", None)
        if rules is not None and self.world.weights is None:
            rules = None
        action_decision = None
        autonomous = getattr(self.action_decisions, "autonomous", False)
        attention = getattr(self.action_decisions, "attention", None)
        try:
            while len(transitions) < budget:
                if tree is not None:
                    tree.truncate()
                    self._episode_counter = max(self._episode_counter, tree.next_episode)
                episode = self._episode_counter
                if interface is not None and getattr(interface, "has_lifecycle", False):
                    interface.end_episode(reason="episode_change")
                seed = self.config.seed + episode
                if hasattr(self, "_review_worlds"):
                    seed = self._review_worlds.training_seed(episode)
                if reflection is not None:
                    reflection.refresh(monitor, operations, beam)
                registers = self._register_model()
                session = (registers.episode(episode, seed=[self.config.seed, episode])
                           if registers is not None else None)
                observer = (RecentObservations(episode, register_slots, register_observer)
                            if register_observer is not None and session is None else None)
                # Keep training worlds distinct across rounds.  Episode IDs are
                # already globally increasing and also provide reproducible seeds.
                env = self.env_factory(seed)
                self._episode_counter += 1
                obs = np.array(env.reset(), dtype=float, copy=True)
                history = np.zeros(0, dtype=float)
                observed = self._start_episode(obs, history)
                snapshot_history = getattr(self.encoder, "snapshot_history", None)
                incoming_history = None
                if bias is not None:
                    bias.reset()
                if novelty is not None:
                    novelty.observe(observed)
                if self.local_learner is not None:
                    self.local_learner.reset()
                begin_ep = getattr(self.behavior, "begin_episode", None)
                if callable(begin_ep):
                    begin_ep()
                self._begin_stage_demand(observed)
                fast = getattr(self.value, "arrival_feedback", lambda: None)()
                last_signal = None
                last_transition = None
                attention_forecast = None
                inquiry_budget = int(getattr(self, "active_inquiry_budget", 0))
                for step in range(self.config.max_episode_steps):
                    self_next_state = None
                    self_step_report = None
                    self_snapshot = None
                    snapshot = self._replay_snapshot()
                    if incoming_history is not None:
                        snapshot["encoder_history"] = incoming_history
                    state = self._state_from_observed(observed, signal=last_signal)
                    if observer is not None:
                        observer.observe(state)
                    if session is not None:
                        state, decision = session.decide(state, register_observer)
                        register_q = tuple(map(float, self.value.q_values(state)))
                        if register_trace is not None:
                            register_trace(decision)
                        if last_transition is not None:
                            last_transition.info["next_register_read"] = decision.read
                            last_transition.info["next_register_second_read"] = decision.second_read
                    if components is not None:
                        state = components.annotate(state, {
                            "state": state,
                            "episode": episode,
                            "step": step,
                        })
                    if last_transition is not None:
                        last_transition.info["next_input_values"] = dict(
                            state.node_values
                        )
                    if interface is not None and (
                        getattr(interface, "has_lifecycle", False)
                        or replay_enabled
                    ):
                        self_snapshot = self.build_self_snapshot(
                            state,
                            clock=interface.clock,
                            version=interface.clock,
                            component_context={
                                "state": state,
                                "episode": episode,
                                "step": step,
                            },
                        )
                        if getattr(interface, "has_lifecycle", False):
                            self_step_report = interface.begin_step(self_snapshot)
                    if hasattr(self.policy, "last_plan"):
                        self.policy.last_plan = None
                    self._preview_stages(state, observed)
                    query = (recall.prepare(tree, episode, state, self.stage_bridge.demand)
                             if recall else None)
                    inquiry_active = (getattr(self, "active_inquiry_explore", False)
                                      and shadow is not None and shadow.scenes is not None
                                      and shadow.scenes.anchor is not None)
                    # Inquiry needs the host's exploration state and safety
                    # plan. Otherwise autonomous calls start with no proposal.
                    action = (None if autonomous and not inquiry_active else
                              int(self.behavior.act(state, history=history)))
                    inquiry_action = False
                    if inquiry_active:
                        explored_step = bool(getattr(
                            self.behavior, "last_explored",
                            getattr(self.policy, "last_plan", None) is None,
                        ))
                        if explored_step:
                            # Replace blind random exploration steps with a safe,
                            # controlled-variable discriminating action.
                            plan_view = self._stage_review_view(planning_only=True)
                            probe_plan = plan_view.planner.plan(
                                state, plan_view.world, plan_view.value,
                                plan_view.objective, plan_view.action_space,
                                history=history,
                            )
                            suggested = shadow.suggest_inquiry_action(
                                self._predicted_observed(state), history, probe_plan,
                            )
                            if suggested is not None:
                                self._active_inquiry_stats["offered"] += 1
                                if suggested != action:
                                    self._active_inquiry_stats["used"] += 1
                                action = suggested
                                inquiry_action = True
                        elif inquiry_budget > 0:
                            # Bounded safe proactive test on unresolved direct rivals
                            # reusing the plan already computed by behavior.act().
                            cur_plan = getattr(self.policy, "last_plan", None)
                            if (cur_plan is not None and cur_plan.first_action == action
                                    and float(cur_plan.components.get("max_pain", 0.0)) < 0.25):
                                suggested = shadow.suggest_inquiry_action(
                                    self._predicted_observed(state), history, cur_plan,
                                    require_open_rivals=True,
                                )
                                if suggested is not None and suggested != action:
                                    inquiry_budget -= 1
                                    self._active_inquiry_stats["offered"] += 1
                                    self._active_inquiry_stats["used"] += 1
                                    self._active_inquiry_stats["proactive_used"] += 1
                                    action = suggested
                                    inquiry_action = True
                    if (self.action_decisions is not None and not inquiry_action
                            and not (autonomous and inquiry_active)):
                        action_decision = ActionDecision.issue(
                            self, state, action, history=history, learn=True,
                            forecast=attention_forecast,
                            start=last_transition is None or "action_decision" not in last_transition.info)
                        action = action_decision.action
                        if query is not None and not action_decision.used_plan:
                            query.action_changed = True
                    if query is not None:
                        state.info.pop("stage_query", None)
                    predictions = None
                    if (session is not None and registers.config.feedback != "off"
                            and self.value.weights is not None):
                        # Use the same factual head for every read prefix. The
                        # projected decision head rarely saw partial reads.
                        evidence = self._register_evidence or self.value
                        final_q = register_q if evidence is self.value else tuple(
                            map(float, evidence.q_values(state)))
                        predictions = operation_predictions(
                            evidence, state, decision, final_q, action)
                        supported = prediction_support(
                            registers.feedback_support, state, decision, action,
                            width=registers.evidence_width)
                    last_plan = getattr(self.policy, "last_plan", None)
                    observation = None
                    if monitor is not None:
                        observation = getattr(last_plan, "search_observation", None)
                        planned = observation is not None and last_plan.first_action == action
                        if not planned:
                            # Exploration also exposes a real label, but cannot
                            # be credited as a choice made by the monitor.
                            observation = monitor.preview(self.world, state, self.world.action_space, history)
                    predicted_doomed = bool(
                        last_plan is not None
                        and float(last_plan.components.get("all_doomed", 0.0)) > 0.5
                    )
                    # Planning and replay can revisit any branch. Only the
                    # chosen action earns evidence from the next observation.
                    if rules is not None:
                        predicted = self.world.predict(state, action, history, learn_rules=True)
                    else:
                        predicted = self._feedback_prediction(state, action, history)
                    local_prediction = (
                        self.local_learner.predict(state, action, real=True)
                        if self.local_learner is not None else None
                    )
                    if tree is not None:
                        demand = self.stage_bridge.demand if self.stage_bridge else None
                        local = None
                        if last_plan is not None and last_plan.first_action == action:
                            local = last_plan.components.get("local_action")
                        forecast = self._recorded_forecast(state, action, history, predicted)
                        if reasoning is not None and forecast is not None:
                            # Shadow only. The deployed forecast remains the tree baseline.
                            reasoning.issue(tree, episode, self._predicted_observed(state),
                                            action, forecast, learn=True, layout=layout,
                                            circuit=state.info.get("circuit"))
                    if query is not None:
                        query.begin(action, forecast)
                    if forecasts is not None:
                        forecasts.issue(tree, self.stage_bridge, episode, step,
                                        self._predicted_observed(state), action)
                    if reflection is not None and observation is not None:
                        reflection.issue(observation)
                    if shadow is not None:
                        shadow.issue(tree, episode, step, self._predicted_observed(state),
                                     history, action, forecast, last_plan)
                    if attention is not None:
                        attention_forecast = self._attention_forecast(predicted)
                    if passive is not None:
                        # Issue passive attributes from the frozen pre-action
                        # core state, using V2's own prediction for this step.
                        passive_prediction = predicted
                        if passive_prediction is None:
                            passive_prediction = self.world.predict(
                                state, action, history,
                            )
                        passive.issue(
                            state, episode=episode, step=step, action=action,
                            history=history, prediction=passive_prediction,
                        )
                    next_obs, signal, done = env.step(action)
                    signal, done = _with_terminal_signal(signal, done)
                    last_signal = signal
                    # The environment is free to reuse this buffer at the next step.
                    next_obs = np.array(next_obs, dtype=float, copy=True)
                    next_history = advance_action_history(history, action, self.config.max_history)
                    if snapshot_history is not None:
                        incoming_history = snapshot_history()
                    observed_next = self._observed(next_obs, next_history)
                    baseline = rule_feedback = None
                    if rules is not None and rules.baseline is not None:
                        # Credit each upstream correction against its own
                        # forecast, even when an active rule replaced it.
                        baseline = rules.baseline
                        if done and self.world.drop_terminal:
                            rules.cancel()
                        else:
                            if getattr(rules, "share", False):
                                rule_feedback = rules.settle(observed_next, tree=tree, episode=episode)
                            else:
                                rule_feedback = rules.settle(observed_next, episode=episode)
                    patches = getattr(self.world, "patches", None)
                    if patches is not None and predicted is not None:
                        if baseline is None:
                            baseline = self._predicted_observed(predicted)
                        patches.observe((episode, step), self.world.concept_inputs(state.as_array()[None]),
                                        action, baseline, observed_next)
                    self._advance_stage_demand(observed_next)
                    hits = ()
                    if self.entry_advisor is not None:
                        self.entry_advisor.observe(observed, observed_next, signal, done)
                    if self.stage_bridge is not None:
                        hits = self.stage_bridge.observe_step(observed, observed_next, signal, done, action=action)
                    prediction_error = 0.0
                    if self.predictive_memory:
                        self.memory.correct(
                            self._memory_state(predicted), observed_next,
                        )
                    else:
                        self.memory.update(observed_next, signal)
                    if predicted is not None:
                        prediction_error = float(np.linalg.norm(
                            observed_next - self._predicted_observed(predicted)
                        ))
                    self_supervised_gain = None
                    if session is not None and registers.config.self_observed_control:
                        self_supervised_gain = session.settle_self_supervised(
                            state, action, self._compose(observed_next).as_array(),
                            discount=float(getattr(self.value, "gamma", 1.0)),
                        )
                    raw_error = self._observe_world_residual(observed_next, predicted, baseline)
                    self._step_node_circuit(observed_next, predicted=predicted)
                    next_circuit = (
                        self.node_bank.circuit_snapshot()
                        if self.node_bank is not None and hasattr(self.node_bank, "circuit_snapshot")
                        else None
                    )
                    if novelty is not None:
                        novelty.observe(observed_next)
                    if local_prediction is not None:
                        self.local_learner.observe(
                            local_prediction, self._compose(observed_next),
                        )
                    passive_report = None
                    if passive is not None:
                        passive_report = passive.settle(
                            self._annotate(self._compose(observed_next))
                        )
                    if components is not None:
                        components.settle({
                            "episode": episode,
                            "step": step,
                            "action": int(action),
                            "signal": signal,
                            "prediction_error": float(prediction_error),
                        })
                    info = {
                        "predicted_doomed": predicted_doomed,
                        "prediction_available": predicted is not None and getattr(
                            self.world, "weights", True) is not None,
                        "input_values": dict(state.node_values),
                    }
                    info.update(snapshot)
                    if self_step_report is not None:
                        info["self_interface"] = {
                            "clock": self_step_report.clock,
                            "triggered": len(self_step_report.results),
                            "failed": len(self_step_report.failures),
                            "settled": len(self_step_report.residuals),
                            "issued_predictions": self_step_report.issued_predictions,
                            "committed_attributes": self_step_report.committed_attributes,
                        }
                        if self_step_report.control_report is not None:
                            info["self_interface"]["control_mode"] = (
                                self_step_report.control_report.mode
                            )
                            info["self_interface"]["control_receipts"] = len(
                                self_step_report.control_report.receipts
                            )
                            info["self_interface"]["control_selected"] = len(
                                self_step_report.control_report.selected
                            )
                        if self_step_report.graph_report is not None:
                            info["self_interface"]["graph_receipts"] = len(
                                self_step_report.graph_report.receipts
                            )
                            info["self_interface"]["graph_applied"] = sum(
                                1 for receipt in self_step_report.graph_report.receipts
                                if receipt.status == "applied"
                            )
                    if autonomous and inquiry_active:
                        info["action_decision_skip"] = "active_inquiry"
                    if rule_feedback is not None:
                        info["rule_feedback"] = rule_feedback
                    if passive_report is not None:
                        info["passive_attributes"] = {
                            key: passive_report[key]
                            for key in (
                                "clock", "episode", "step", "nodes",
                                "prediction_mae", "memory_mae",
                                "persistence_mae", "memory_match",
                                "memory_size",
                            )
                        }
                    if "stage_preview" in state.info:
                        from .stage_outcomes import executed
                        info["stage_outcomes"] = executed(state.info["stage_preview"], action)
                    if observation is not None:
                        operation = last_plan.components if planned else {}
                        info["search_feedback"] = observation.feedback(
                            action, signal, planned=planned,
                            controlled=bool(operation.get("monitor_controlled", False)),
                            tied_actions=operation.get("monitor_tied_actions", 0))
                        if beam is not None:
                            info["search_feedback"]["beam"] = beam.match(
                                episode, step, action, observation.trace if planned else None,
                                self._predicted_observed(state), observed_next, planned)
                    if session is not None:
                        info["register_step"] = decision
                        info["register_q"] = register_q
                        if registers.config.self_observed_control:
                            info["register_self_supervised_gain"] = (
                                self_supervised_gain
                            )
                        if predictions is not None:
                            info["register_predictions"] = predictions
                            info["register_supported"] = supported
                    if raw_error is not None:
                        info["raw_prediction_error"] = raw_error
                    cur_circuit = state.info.get("circuit")
                    if cur_circuit is not None:
                        info["circuit_values"] = cur_circuit
                    if next_circuit is not None:
                        info["next_circuit_values"] = next_circuit
                    if recall is not None and "stage_query_skip" in state.info:
                        info["stage_recall_skip"] = dict(state.info["stage_query_skip"])
                    transition = Transition(
                        obs=obs,
                        action=action,
                        next_obs=next_obs.copy(),
                        signal=signal,
                        episode=episode,
                        step=step,
                        history=history.copy(),
                        prediction_error=prediction_error,
                        info=info,
                    )
                    internal_frame = None
                    batch = None
                    if tree is not None:
                        transfer = getattr(self.stage_bridge, "transfer", None)
                        committed = tree.append(
                            replace(transition, obs=self._predicted_observed(state), next_obs=observed_next),
                            cut=hits[0] if hits else None, schema=schema, prediction=forecast,
                            local_action=int(local) if local is not None else None,
                            demand=demand.stage_signal if demand else None,
                            factor=int(demand.factor_id) if demand else None,
                            settlement=self.stage_bridge.last_settlement if self.stage_bridge else None,
                            transfer_forecast=transfer.pending if transfer and hits and not done else None,
                        )
                        if committed and tree.provenance is not None:
                            batch = tree.provenance.collect(len(tree.frames) - 1)
                        if reasoning is not None and forecast is not None:
                            if committed:
                                info["node_reasoning"] = reasoning.settle(tree, provenance=batch)
                            else:
                                reasoning.cancel()
                        if committed and query is not None:
                            internal_frame = (
                                internal.frame(state, external_action=action)
                                if internal is not None else None
                            )
                            query.settle(tree.frames[-1], internal_frame=internal_frame, provenance=batch)
                            if action_decision is not None and not action_decision.used_plan and query.audit:
                                # A factual forecast can still learn. The
                                # planner did not choose the revised action.
                                query.audit["applied"] = False
                            info["stage_recall"] = dict(query.trace)
                            info["stage_recall_audit"] = query.audit
                        if committed and online is not None:
                            frame = tree.frames[-1]
                            if rule_feedback and rule_feedback.get("selected"):
                                # The online update changes the ridge weights.
                                # Keep the deployed forecast in the tree.
                                frame = replace(frame, prediction=baseline.tolist(),
                                                error=float(np.linalg.norm(observed_next - baseline)))
                            online.observe(frame, state, history, self.world)
                        if committed and forecasts is not None:
                            forecasts.observe(tree, self.stage_bridge)
                        if shadow is not None:
                            if committed:
                                shadow.observe(tree.frames[-1], tree)
                                if (self.stage_bridge is not None
                                        and getattr(self.stage_bridge, "dyadic_view", None) is not None):
                                    f_last = tree.frames[-1]
                                    self.stage_bridge.dyadic_view.observe_step(
                                        f_last.before, f_last.after, f_last.action, history, f_last.done,
                                    )
                            else:
                                shadow.cancel()
                        if done or len(transitions) + 1 >= budget or step + 1 == self.config.max_episode_steps:
                            if forecasts is not None:
                                forecasts.close()
                            if shadow is not None:
                                shadow.close()
                            tree.truncate()
                    if tree is None or committed:
                        decision_record = None
                        if internal is not None:
                            decision_record = internal.advance(internal_frame)
                            if decision_record is not None:
                                info["internal_decision"] = decision_record
                            if internal.latest:
                                # Terminal rows and truncated batches may not have
                                # a later frame to supply next_input_values.
                                info["internal_next_inputs"] = dict(internal.latest)
                        if unified is not None:
                            # Bound both task state and system input nodes in the
                            # same factual transition.  When an internal decision
                            # was proposed, its pre-action readings belong to the
                            # input state so the model can condition on the
                            # concrete candidate, not only on the action name.
                            input_unified = state
                            if (decision_record is not None and internal_frame is not None
                                    and internal_frame.pre_values):
                                input_unified = internal_frame.input_state()
                            next_unified = self._state_from_observed(
                                observed_next, signal=signal,
                            )
                            if components is not None:
                                next_unified = components.annotate(next_unified, {
                                    "state": next_unified,
                                    "episode": episode,
                                    "step": step + 1,
                                })
                            self_next_state = next_unified
                            unified.observe(
                                input_unified, action,
                                (decision_record["action"]
                                 if decision_record is not None else "none"),
                                next_unified, signal=signal,
                                episode=episode, step=step,
                            )
                        if fast is not None:
                            arrival = self._compose(observed_next)
                            if next_circuit is not None:
                                arrival.info["circuit"] = next_circuit
                            fast.observe(arrival, signal)
                        if observation is not None:
                            close = done or len(transitions) + 1 >= budget or step + 1 == self.config.max_episode_steps
                            record = (tree.frames[-1].search_feedback if reflection is not None
                                      else info["search_feedback"])
                            monitor.observe(episode, step, record, close=close)
                            if beam is not None:
                                beam.commit(episode, step, action, observation.trace if planned else None,
                                            info["search_feedback"]["beam"], signal, close=close)
                        if action_decision is not None:
                            info["action_decision"] = action_decision.settle(transition, batch)
                            action_decision = None
                        if operations is not None:
                            operations.observe(episode, step, dict(info, action=action))
                        if batch is not None:
                            from .host_provenance import record_host
                            record_host(batch, tree, info)
                            tree.provenance.commit(batch)
                            info["fact_ref"] = batch.fact
                    else:
                        if action_decision is not None:
                            action_decision.cancel()
                            action_decision = None
                        if reflection is not None:
                            reflection.cancel()
                    if interface is not None and (
                        self_step_report is not None or replay_enabled
                    ):
                        next_state = self_next_state
                        if next_state is None:
                            next_state = self._state_from_observed(
                                observed_next, signal=signal,
                            )
                            if components is not None:
                                next_state = components.annotate(next_state, {
                                    "state": next_state,
                                    "episode": episode,
                                    "step": step + 1,
                                })
                        next_clock = interface.clock + 1
                        next_snapshot = self.build_self_snapshot(
                            next_state,
                            clock=next_clock,
                            version=next_clock,
                            component_context={
                                "state": next_state,
                                "episode": episode,
                                "step": step + 1,
                            },
                        )
                        settled = interface.finish_step(next_snapshot)
                        if self_step_report is not None and settled:
                            info["self_interface_settled"] = tuple({
                                "target": report.target,
                                "status": report.status,
                                "error": report.error,
                                "baseline_error": report.baseline_error,
                                "gain": report.gain,
                            } for report in settled)
                        if replay_enabled and self_snapshot is not None:
                            interface.replay.record(
                                episode=episode,
                                step=step,
                                action=int(action),
                                signal=signal,
                                before=self_snapshot,
                                after=next_snapshot,
                                seed=seed,
                                observation=obs,
                                next_observation=next_obs,
                            )
                    transitions.append(transition)
                    if (done and registers is not None and
                            (registers.config.explore_pairs or registers.config.accumulate)):
                        registers.observe_episode(
                            r.info["register_step"] for r in transitions[-(step+1):])
                    last_transition = transition
                    self.encoder.observe(transition)
                    history = next_history
                    obs = next_obs
                    observed = observed_next
                    if done or len(transitions) >= budget:
                        if interface is not None and getattr(interface, "has_lifecycle", False):
                            interface.end_episode(reason="episode_end")
                        break
        finally:
            if action_decision is not None:
                action_decision.cancel()
            if monitor is not None:
                monitor.collecting = False
            if reflection is not None:
                reflection.cancel()
                reflection.refresh(monitor, operations, beam)
            if beam is not None:
                beam.cancel()
            if rules is not None and rules.baseline is not None:
                rules.cancel()
            if reasoning is not None and reasoning.pending is not None:
                reasoning.cancel()
            if shadow is not None:
                shadow.cancel()
            if forecasts is not None:
                forecasts.collecting = False
                forecasts.close(commit=False)
            if progress is not None:
                progress.reset_episode()
            if recall is not None:
                recall.rules.pending = None
            if bias is not None:
                bias.reset()
            if passive is not None:
                passive.cancel()
            if interface is not None and getattr(interface, "has_lifecycle", False):
                interface.end_episode(reason="collect_round_end")
            if planner is not None and hasattr(planner, "exploring"):
                planner.exploring = saved_exploring
        return transitions

    # ---- abstraction of collected rows ------------------------------------
    def encode_transitions(
        self,
        transitions: Sequence[Transition],
        observe_regions: bool = True,
        observe_edges: bool = True,
        track_candidates: bool = False,
    ) -> List[StateTransition]:
        encoded: List[StateTransition] = []
        for rows in contiguous_spans(transitions):
            episode = int(rows[0].episode)
            self.encoder.reset()
            self.memory.reset()
            stop = int(rows[0].step)
            if stop and "encoder_history" in rows[0].info:
                restore = getattr(self.encoder, "restore_history", None)
                if restore is not None:
                    restore(rows[0].info["encoder_history"])
            observed = self._observed(rows[0].obs, rows[0].history)
            missing = stop if self.memory.dim else 0
            if isinstance(self.memory, WindowMemory):
                missing = min(stop, self.memory.history - 1)
                tree = self.experience_tree
                if missing and tree is not None:
                    try:
                        indices = tree.frame_range(episode, stop-missing, stop)
                    except (KeyError, ValueError):
                        indices = ()
                    for idx in indices:
                        self.memory.update(np.asarray(tree.frames[idx].before))
                        missing -= 1
                if missing and "past_window" in rows[0].info:
                    past = np.asarray(rows[0].info["past_window"]).reshape(-1, self.memory.obs_dim)
                    for frame in past[:missing][::-1]:
                        self.memory.update(frame)
                        missing -= 1
            if isinstance(self.memory, CircuitMemory) and "rc_memory" in rows[0].info:
                cap, integral = rows[0].info["rc_memory"]
                self.memory.restore(cap, integral)
                missing = 0
            else:
                self.memory.update(observed)
            last_signal = None
            for row in rows:
                state = self._state_from_observed(observed, annotate_inputs=False)
                if missing:
                    state.info["history_truncated"] = True
                    if isinstance(self.memory, WindowMemory):
                        missing = max(0, self.memory.history - len(self.memory.frames) - 1)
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
                predicted = self._feedback_prediction(state, row.action, row.history)
                if self.predictive_memory:
                    self.memory.correct(
                        self._memory_state(predicted), observed_next,
                    )
                else:
                    self.memory.update(observed_next, row.signal)
                if predicted is not None:
                    prediction_error = float(np.linalg.norm(
                        observed_next - self._predicted_observed(predicted)
                    ))
                next_state = self._compose(observed_next)
                decision = row.info.get("register_step")
                if decision is not None:
                    if decision.before != (row.episode, row.step):
                        raise ValueError("register decision belongs to a different step")
                    state.info["register_step"] = decision
                    state.info["register_q"] = row.info.get("register_q")
                    if "register_predictions" in row.info:
                        state.info["register_predictions"] = row.info["register_predictions"]
                        state.info["register_supported"] = row.info["register_supported"]
                    state.info["register_read"] = decision.read
                    state.info["register_second_read"] = decision.second_read
                    next_state.info["register_read"] = row.info.get("next_register_read", ())
                    next_state.info["register_second_read"] = row.info.get("next_register_second_read", ())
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
                if "internal_next_inputs" in row.info:
                    next_state = self._apply_input_values(next_state, row.info["internal_next_inputs"])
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
                if "fact_ref" in row.info:
                    state.info["fact_ref"] = row.info["fact_ref"]
                feedback = row.info.get("rule_feedback")
                if feedback and feedback.get("selected"):
                    # Carry only the pre-action forecasts needed by replay.
                    state.info["rule_baselines"] = {
                        int(i): entry["baseline"] for i, entry in feedback["selected"].items()
                    }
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
                    and self.edge_bank is not None
                    and self.node_bank is not None
                ):
                    # Local correction already wrote action deltas during
                    # collection. Co-change is separate factual evidence.
                    self.edge_bank.observe_state_transition(
                        self.node_bank, state, next_state,
                        int(row.action), row.signal,
                        key=transition_key,
                        associations_only=self.local_learner is not None,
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
                observed = observed_next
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

    def enable_stage_entry(self, mode, *, trace=False):
        """Install before collection. Planning only reads credit settled by real observations."""
        from .entry_advisor import EntryAdvisor
        from .stage_entry import StageEntryShadow
        if (self.stage_bridge is None or self.experience_tree is None
                or not getattr(self.world, "concept_growth", False)):
            raise ValueError("stage entry requires stage search and concept growth")
        if self.experience_tree.frames:
            raise ValueError("enable stage entry before collecting experience")
        self.entry_advisor = EntryAdvisor(self, mode, trace=trace)
        self.planner.entry_advisor = self.entry_advisor
        self.stage_entry_shadow = StageEntryShadow()
        return self.entry_advisor

    def _begin_stage_demand(self, obs=None) -> None:
        if self.stage_bridge is not None:
            if getattr(self.stage_bridge, "demand_review", False):
                self.stage_bridge.begin_episode(obs)
            else:
                self.stage_bridge.begin_episode()
        if self.entry_advisor is not None:
            self.entry_advisor.begin()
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

    def _grow_slots_control(self, transitions, candidates, base_encoded=None):
        """Rank groups on later real episodes without interacting with a new world."""
        if not transitions or not candidates:
            return None
        if base_encoded is None:
            base_encoded = self.encode_transitions(
                transitions, observe_regions=False, observe_edges=False,
            )
        unique = {(int(r.episode), int(r.step)): r for r in base_encoded}
        base_encoded = [unique[k] for k in sorted(unique)]
        prediction_gate = SlotUtilityGate(
            ridge=float(self.config.slot_gate_ridge),
            min_gain=float(
                self.config.slot_control_min_prediction_gain
            ),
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
            state_prediction = prediction_gate.evaluate_group(
                self.node_bank, group, base_encoded, target="next_state",
            )
            reconstruction = prediction_gate.evaluate_group(
                self.node_bank, group, base_encoded, target="history",
            )
            if not reconstruction["accepted"] and not state_prediction["accepted"]:
                prediction_rejected += 1
                continue
            gain = sum(float(result["gain"]) for result in
                       (reconstruction, state_prediction) if result["accepted"])
            prepared.append(dict(slots=list(group), gain=gain,
                                 history=reconstruction, next_state=state_prediction))
        prepared.sort(key=lambda item: (-item["gain"], len(item["slots"])))
        chosen = prepared[0]["slots"] if prepared else None
        self.last_growth = dict(selection="heldout_episodes", control_worlds=0,
                                prediction_rejected=prediction_rejected,
                                groups=prepared, accepted=chosen)
        if not chosen:
            return None
        for slot in chosen:
            activated = self.node_bank.activate(slot)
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
        )
        accepted, results = gate.select(
            self.node_bank,
            [int(item["slot"]) for item in candidates],
            encoded, target="next_state",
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
    def fit(self, transitions: Sequence[Transition], *, value_rows=None) -> List[StateTransition]:
        transitions = chronological(transitions)
        if value_rows is not None:
            value_rows = chronological(value_rows)
        reflection = self._reflection()
        if reflection is not None:
            reflection.approved_version = None
        control = self._world_rule_control()
        if control is not None:
            control.approved_version = None
        progress = getattr(self.stage_bridge, "progress", None)
        if progress is not None:
            progress.control = False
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
        gate = getattr(self.world, "replay_gate", None)
        if gate is not None:
            gate.review(self.experience_tree, encoded, self.world)
        pools = []
        registers = self._register_model()
        capacity = registers.config.value_concepts if registers is not None else 0
        bank = self.node_bank if getattr(self.node_bank, "concept_capacity", 0) else None
        if getattr(self.world, "concept_growth", False):
            from .concepts import learn_concepts
            if bank is not None:
                if self.stage_entry_shadow is not None:
                    bank.register_concepts(self.stage_entry_shadow.qualified_observations(),
                                           self.encoder.dim, "stage")
                self.world.shared_concepts = bank.stage_concepts(None, self.encoder.dim)
            self.world.concepts = learn_concepts(
                self.experience_tree, encoded, self.world,
                on_pool=pools.append if self.stage_entry_shadow is not None or capacity else None)
            if bank is not None:
                bank.register_concepts(self.world.concepts, self.encoder.dim, "frame")
        if gate is None:
            self.world.fit(encoded)
        else:
            self.world.fit(encoded, replay_gate=gate)
            rounds = self.experience_tree.concept_rounds
            if (self.world.retained is not None and rounds
                    and rounds[-1]["stop"] == len(self.experience_tree.frames)):
                cols, graph, _ = self.world.retained
                rounds[-1].update(retained_columns=list(cols), retained_graph=graph.snapshot(graph.roots))
        if refresh_edges:
            # Freeze this replay's graph into the new value feature map.
            # The previous map still holds its own layout for MC tails.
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
        # Failure-biased sampling belongs to value/risk only.
        value_encoded = encoded if value_rows is None else self.encode_transitions(
            value_rows, observe_regions=False, observe_edges=False,
        )
        if registers is not None and registers.config.reinterpret:
            # Estimate the operating policy solely from actual reads. The
            # external Q head gets one row per position in the new view.
            # Its weights cannot flow back into the operating-policy review.
            if self._register_evidence is None or (
                    capacity and self._register_evidence.state_map is registers):
                evidence = copy.copy(self.value)
                if getattr(evidence, "local_value_capacity", 0):
                    # Keep local decision residuals out of register credit.
                    evidence.local_value_capacity = 0
                    evidence.local_residuals = {}
                # FittedQ.fit mutates weight arrays in place. Detach them so
                # fitting the factual evidence head can never alias the
                # externally reinterpreted value head.
                evidence.weights = (
                    None if evidence.weights is None
                    else [column.copy() for column in evidence.weights]
                )
                evidence.target_weights = (
                    None if evidence.target_weights is None
                    else [column.copy() for column in evidence.target_weights]
                )
                evidence.pain_weights = (
                    None if evidence.pain_weights is None
                    else evidence.pain_weights.copy()
                )
                if capacity:
                    # Factual operation credit must not see a new value basis.
                    evidence.state_map = DecisionRegisters(
                        registers.config, registers.axes, registers.quadratic,
                        action_space=registers.action_space)
                self._register_evidence = evidence
            self._register_evidence.fit(encoded)
            registers.review(self._register_evidence, encoded)
            if capacity and pools and value_encoded:
                from .value_concepts import select_value_concepts
                registers.value_graph, registers.value_report = select_value_concepts(
                    pools[-1], registers.value_graph, self.experience_tree, encoded,
                    self.value, self.world, capacity, recursive=registers.config.recursive_value)
            projected = registers.reinterpret(value_encoded)
            if projected:
                # Earlier target weights refer to the previous binding policy.
                self.value.weights = self.value.target_weights = None
                self.value.fit(projected)
        else:
            if self._register_evidence is not None:
                self.value.weights = self._register_evidence.weights
                self.value.target_weights = self._register_evidence.target_weights
                self._register_evidence = None
            self.value.fit(value_encoded)
            if registers is not None:
                registers.review(self.value, encoded, fitted_rows=value_encoded)
        if self.termination is not None:
            self.termination.fit(encoded)
        # Search, stage cuts and novelty all see encoded coordinates online.
        # Reuse the matching replay states; the original records stay raw.
        if type(self.encoder) is not IdentityEncoder and (
            self.config.stage_wiring or self.stage_bridge is not None
            or getattr(self, "virtual_bridge", None) is not None
            or getattr(self.novelty, "mask_drift", False)
        ):
            transitions = [
                replace(raw, obs=self._predicted_observed(row.state),
                        next_obs=self._predicted_observed(row.next_state))
                for raw, row in zip(transitions, encoded)
            ]
        if self.config.stage_wiring:
            self._install_stage_wiring(transitions)
        if self.stage_bridge is not None:
            concepts = getattr(self.world, "concepts", None)
            if bank is not None and bank.derived_graph is not None:
                concepts = bank.stage_concepts(concepts, self.encoder.dim)
            aligned = (concepts is not None or bool(pools)) and all(
                np.array_equal(r.obs, e.state.as_array()[:len(r.obs)])
                for r, e in zip(transitions, encoded))
            if concepts is not None and aligned:
                self.stage_bridge.fit(transitions, concepts=concepts)
            else:
                self.stage_bridge.fit(transitions)
            if (pools and self.stage_entry_shadow is not None and aligned
                    and self.stage_bridge.memory is not None):
                self.stage_entry_shadow.advance(self.stage_bridge, self.experience_tree,
                                                pools.pop(), self.world.concept_lag)
                if self.entry_advisor is not None:
                    self.entry_advisor.refresh()
            if (self.experience_tree is not None and self.experience_tree.duration_probe
                    and len(transitions) >= 8):
                memory = self.stage_bridge.memory
                if memory is not None:
                    self.experience_tree.index_duration_spans(
                        self.stage_bridge.cut_schema(), memory.segments, transitions,
                        episode_ids=memory.episode_ids)
        properties = getattr(getattr(self.world, "rule_bank", None), "properties", None)
        if properties is not None and getattr(self.world, "concept_growth", False):
            # Bind after this batch's independent stage validation. Only
            # subsequent proposals can consume the newly qualified roots.
            lag = self.world.concept_lag
            stage = (self.stage_entry_shadow.qualified_rule_inputs(self.encoder.dim, lag)
                     if self.stage_entry_shadow is not None else None)
            properties.bind_concepts(self.encoder.dim * (1 + lag), self.world.concepts,
                                     bank.derived_graph if bank is not None else None, stage)
        if getattr(self, "virtual_bridge", None) is not None:
            self.virtual_bridge.fit(transitions)
        if (self.stage_bridge is not None and self.experience_tree is not None
                and self.experience_tree.trajectory is not None):
            from .continuation_demand import compile_demands
            self._search_planner().continuation_demands = compile_demands(
                self.experience_tree.trajectory, self.stage_bridge.cut_schema(), self.value)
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
        refresh_scale = getattr(self.novelty, "refresh_scale", None)
        if callable(refresh_scale):
            refresh_scale()
        if getattr(self, "transition_shadow", None) is not None:
            self.transition_shadow.fit(self.experience_tree)
            if (self.stage_bridge is not None
                    and getattr(self.stage_bridge, "dyadic_view", None) is not None
                    and getattr(self.transition_shadow, "jumps", None) is not None):
                self.stage_bridge.dyadic_view.fit(
                    self.transition_shadow.jumps.model,
                    self.experience_tree.frames,
                    min_separation=self.stage_bridge.min_separation,
                    min_support=self.stage_bridge.min_support,
                )
        unified = getattr(self, "unified_self", None)
        if unified is not None:
            unified.fit()
        mark_fitted = getattr(self.behavior, "mark_fitted", None)
        if callable(mark_fitted):
            mark_fitted()
        return encoded

    # ---- evaluation --------------------------------------------------------
    def review_event_rule_control(self, *, seed_base: int, pairs_per_window: int = 8,
                                  confidence: float = 2.):
        """Authorize localized event-rule risk guard on two disjoint factual windows."""
        from .event_control import review_event_rule_control
        return review_event_rule_control(self, seed_base, pairs_per_window, confidence)

    def review_fast_risk_control(self, *, seed_base: int, pairs_per_window: int = 8,
                                 confidence: float = 2., calibration_worlds: int = 4):
        """Calibrate a frozen risk predictor separately from testing action authority."""
        from .risk_control import review_fast_risk
        return review_fast_risk(self, seed_base, pairs_per_window, confidence, calibration_worlds)

    def review_world_rule_control(self, *, seed_base: int, pairs_per_window: int = 8,
                                  confidence: float = 2.):
        """Compare the frozen background and rule-corrected planner on fresh worlds."""
        control = self._world_rule_control()
        if control is None:
            raise ValueError("requires world_rule_review=True")
        frozen = self._stage_review_view()

        def run_world(seed):
            return frozen._evaluate(1, seed, False, review=True, rule_review=control)

        return control.review(self.world.rule_bank.learners, self._review_worlds, run_world,
                              seed_base=seed_base, pairs_per_window=pairs_per_window, confidence=confidence)

    def review_search_control(self, *, seed_base: int, pairs_per_window: int = 8, confidence: float = 2.):
        """Explicit validation on fresh worlds, separate from ordinary evaluation."""
        reflection = self._reflection()
        if reflection is None:
            raise ValueError("requires SearchMonitorConfig(reflection=True)")
        frozen = self._stage_review_view()

        def run_world(seed):
            return frozen._evaluate(1, seed, False, review=True)

        return reflection.review(self.world.signal_version, self._review_worlds, run_world,
                                 seed_base=seed_base, pairs_per_window=pairs_per_window, confidence=confidence)

    def _stage_review_view(self, *, planning_only=False):
        """Separate episode cursors and use counters while sharing fitted weights."""
        frozen = copy.copy(self)
        # A comparison plan only reads the already encoded root. It never
        # advances memory or observes a hypothetical environment transition.
        if not planning_only:
            frozen.memory = copy.deepcopy(self.memory)
            frozen.encoder = copy.deepcopy(self.encoder)
        frozen.policy = copy.copy(self.policy)
        frozen.planner = frozen.policy.planner = copy.copy(self.planner)
        if self._search_planner() is not self.planner:
            frozen.planner.inner = copy.copy(self._search_planner())
        planner = frozen._search_planner()
        if hasattr(planner, "score_policy"):
            planner.score_policy = copy.copy(planner.score_policy)
            planner.audit_sink = planner.selected_path_sink = planner.stage_action_sink = None
            planner.stage_forecasts = None
            planner.exploring = False
        if getattr(planner, "event_guard", None) is not None:
            guard = copy.copy(planner.event_guard)
            planner.event_guard = frozen.event_guard = guard
        if getattr(planner, "stage_recall", None) is not None:
            planner.stage_recall = copy.copy(planner.stage_recall)
            planner.stage_recall.skips = planner.stage_recall.skips.copy()
        if frozen.entry_advisor is not None:
            advisor = frozen.entry_advisor = planner.entry_advisor = copy.copy(self.entry_advisor)
            advisor.system, advisor.planner = frozen, planner
            advisor.stats = advisor.stats.copy()
            advisor.trace = False
        if not planning_only and getattr(self.node_bank, "circuit_field", None) is not None:
            frozen.node_bank = copy.copy(self.node_bank)
            frozen.node_bank.circuit_field = copy.deepcopy(self.node_bank.circuit_field)
        # Read-only prediction still counts fast residuals on the readout.
        value = frozen.value = frozen.policy.value = copy.copy(self.value)
        if hasattr(value, "field"):
            value.field = copy.copy(value.field)
            value.node_bank = frozen.node_bank
            if getattr(value, "feature_provider", None) is not None:
                provider = value.feature_provider = copy.copy(value.feature_provider)
                provider.node_bank = frozen.node_bank
                if hasattr(provider, "_edge_cache"):
                    provider._edge_cache = provider._edge_cache.copy()
        return frozen

    def maybe_review_event_control(
        self,
        *,
        pairs_per_window: int | None = None,
        confidence: float = 2.0,
        seed_hint: int | None = None,
        max_episode_steps: int | None = None,
        allow_horizon_complete: bool = False,
        max_workers: int = 1,
    ) -> dict | None:
        """Run disjoint two-window review for the current event-guard version if ready."""
        guard = getattr(self, "event_guard", None)
        if guard is None or not guard.has_verified_rules():
            return None
        if getattr(self, "_event_review_version", None) == guard.version:
            return getattr(self, "event_rule_review", None)
        from .event_control import review_event_rule_control
        pairs = (int(self.event_rule_online_review_pairs)
                 if pairs_per_window is None else int(pairs_per_window))
        hint = (20_000_000 + int(self.config.seed) * 1000
                if seed_hint is None else int(seed_hint))
        seed_base = self._review_worlds.next_free(hint, 4 * pairs)
        return review_event_rule_control(
            self, seed_base=seed_base, pairs_per_window=pairs, confidence=confidence,
            max_episode_steps=max_episode_steps,
            allow_horizon_complete=allow_horizon_complete,
            max_workers=max_workers,
        )

    def review_stage_progress_control(self, *, seed_base: int, pairs_per_window: int = 8,
                                      confidence: float = 2.):
        """Review a frozen progress policy on two disjoint windows of real episodes."""
        from .control_review import review_control

        progress = getattr(self.stage_bridge, "progress", None)
        if progress is None:
            raise ValueError("requires stage_value_mode='validated'")
        if progress.review is not None or progress.trial is not None:
            raise RuntimeError("this stage progress policy has already been reviewed")
        frozen = self._stage_review_view()

        def reserve(start, count):
            self._review_worlds.reserve(start, count)
            # A failed trial also consumes these worlds and this opportunity.
            progress.control = False
            progress.review = dict(approved=False, reason="interrupted", seed_base=start)

        def rollout(seed, enabled):
            progress.trial = enabled
            try:
                return frozen._evaluate(1, seed, False, review=True, stage_review=True)
            finally:
                progress.trial = None

        result = review_control(rollout, seed_base=seed_base, pairs_per_window=pairs_per_window,
                                confidence=confidence, reserve=reserve)
        progress.review = copy.deepcopy(result)
        progress.control = result["approved"]
        return result

    def evaluate(
        self, worlds: int = 20, seed_base: int = 10_000,
        details: bool = False, *, register_observer=None, register_slots=8, register_trace=None,
    ) -> Dict[str, object]:
        """Run each world until done or the step limit.

        Pain rate counts worlds with any pain above 0.5, including worlds
        that later succeed or time out. Returns sum dopamine as before.
        Net returns subtract all pain, including values below the threshold.
        """
        if hasattr(self, "_review_worlds"):
            self._review_worlds.evaluate(seed_base, worlds)
        return self._evaluate(worlds, seed_base, details, register_observer=register_observer,
                              register_slots=register_slots, register_trace=register_trace)

    def _evaluate(self, worlds, seed_base, details, *, register_observer=None, register_slots=8,
                  register_trace=None, review=False, rule_review=None, stage_review=False,
                  risk_review=False, risk_calibration=False, event_review=False):
        success = 0
        timeout = 0
        lengths = []
        errors = []
        world_returns = []
        world_net_returns = []
        world_pains = []
        stage_events = []
        # Paired control reviews isolate the component under test.
        decide_action = self.action_decisions is not None and not review
        autonomous = decide_action and getattr(self.action_decisions, "autonomous", False)
        attention = getattr(self.action_decisions, "attention", None) if decide_action else None
        action_count = action_changes = plan_calls = 0
        action_cost = 0.
        action_operations = Counter()
        shadow = getattr(self, "transition_shadow", None) if details and not review else None
        reasoning = (getattr(self, "node_reasoning", None)
                     if details and not review and getattr(self.world, "weights", True) is not None
                     else None)
        node_count = node_changed = 0
        node_loss = base_loss = 0.
        layout = reasoning.passive_layout(self.node_bank, self.edge_bank) if reasoning else None
        workload = Counter()
        if shadow is not None:
            shadow = shadow.frozen()
        shadow_interface = None
        diagnostic = None
        interface = getattr(self, "self_interface", None)
        if (
            details and not review and interface is not None
            and getattr(interface, "triggers", ())
            and callable(getattr(interface, "evaluation_shadow", None))
        ):
            shadow_interface = interface.evaluation_shadow()
            diagnostic = {
                "worlds": 0,
                "steps": 0,
                "triggered": 0,
                "failed": 0,
                "issued_predictions": 0,
                "committed_attributes": 0,
                "reports": 0,
                "settled_predictions": 0,
                "valid_predictions": 0,
                "improved_predictions": 0,
                "invalid_predictions": 0,
                "cancelled_predictions": 0,
                "error_sum": 0.0,
                "baseline_error_count": 0,
                "baseline_error_sum": 0.0,
                "gain_count": 0,
                "gain_sum": 0.0,
                "control_selected": 0,
                "control_receipts": 0,
                "graph_receipts": 0,
                "audit_events": 0,
                "failure_samples": [],
            }

        def record_diagnostic_reports(reports):
            if diagnostic is None:
                return
            for report in reports:
                diagnostic["reports"] += 1
                if report.status == "settled":
                    diagnostic["settled_predictions"] += 1
                    if report.error is not None:
                        diagnostic["valid_predictions"] += 1
                        diagnostic["error_sum"] += float(report.error)
                        if report.improved:
                            diagnostic["improved_predictions"] += 1
                    if report.baseline_error is not None:
                        diagnostic["baseline_error_count"] += 1
                        diagnostic["baseline_error_sum"] += float(
                            report.baseline_error
                        )
                    if report.gain is not None:
                        diagnostic["gain_count"] += 1
                        diagnostic["gain_sum"] += float(report.gain)
                elif report.status == "invalid":
                    diagnostic["invalid_predictions"] += 1
                elif report.status == "cancelled":
                    diagnostic["cancelled_predictions"] += 1

        with self.evaluation_mode():
            bias = getattr(self.world, "residual_bias", None)
            for world in range(int(worlds)):
                registers = self._register_model()
                session = registers.episode(world) if registers is not None else None
                observer = (RecentObservations(world, register_slots, register_observer)
                            if register_observer is not None and session is None else None)
                if shadow_interface is not None:
                    shadow_interface.reset_runtime_state()
                env = self.env_factory(seed_base + world)
                obs = np.asarray(env.reset(), dtype=float)
                history = np.zeros(0, dtype=float)
                observed = self._start_episode(obs, history)
                if bias is not None:
                    bias.reset()
                self._begin_stage_demand(observed)
                recall = getattr(self._search_planner(), "stage_recall", None)
                scratch = ExperienceTree() if recall or reasoning is not None else None
                last_signal = None
                steps = 0
                controlled = interventions = 0
                compare = False
                calibration = self.value.arrival_feedback(calibrate=True) if risk_calibration else None
                if event_review:
                    compare = (self.event_guard is not None
                               and self.event_guard.trial_version is not None)
                    search = self._search_planner()
                elif risk_review:
                    compare = self.value.fast_risk_trial_version is not None
                    search = self._search_planner()
                elif review and not stage_review and not risk_calibration:
                    gate = rule_review if rule_review is not None else self._reflection()
                    compare = gate is not None and gate.trial_version is not None
                    search = self._search_planner()
                done = False
                episode_return = 0.0
                net_return = 0.0
                world_pain = False
                attention_forecast = None
                attention_scratch = (copy.deepcopy(self.action_decisions.signals)
                                     if attention is not None else None)
                for _ in range(self.config.max_episode_steps):
                    if risk_review:
                        self.value.fast_risk_intervened = False
                    if event_review and self.event_guard is not None:
                        self.event_guard.intervened = False
                    state = self._state_from_observed(observed, signal=last_signal)
                    components = getattr(self, "component_registry", None)
                    if components is not None:
                        state = components.annotate(state, {
                            "state": state, "episode": world, "step": steps,
                        })
                    if observer is not None:
                        observer.observe(state)
                    if session is not None:
                        state, decision = session.decide(state, register_observer)
                        if register_trace is not None:
                            register_trace(decision)
                    if shadow_interface is not None:
                        eval_snapshot = self.build_self_snapshot(
                            state,
                            clock=shadow_interface.clock,
                            version=shadow_interface.clock,
                            component_context={
                                "state": state,
                                "episode": world,
                                "step": steps,
                            },
                            interface=shadow_interface,
                        )
                        shadow_step_report = shadow_interface.begin_step(
                            eval_snapshot,
                        )
                        diagnostic["steps"] += 1
                        diagnostic["triggered"] += len(
                            shadow_step_report.results
                        )
                        diagnostic["failed"] += len(
                            shadow_step_report.failures
                        )
                        for capability_id, error_text in (
                            shadow_step_report.failures
                        ):
                            if len(diagnostic["failure_samples"]) < 4:
                                diagnostic["failure_samples"].append((
                                    capability_id, error_text,
                                ))
                        diagnostic["issued_predictions"] += (
                            shadow_step_report.issued_predictions
                        )
                        diagnostic["committed_attributes"] += (
                            shadow_step_report.committed_attributes
                        )
                        if shadow_step_report.control_report is not None:
                            diagnostic["control_selected"] += len(
                                shadow_step_report.control_report.selected
                            )
                            diagnostic["control_receipts"] += len(
                                shadow_step_report.control_report.receipts
                            )
                        if shadow_step_report.graph_report is not None:
                            diagnostic["graph_receipts"] += len(
                                shadow_step_report.graph_report.receipts
                            )
                        record_diagnostic_reports(
                            shadow_step_report.residuals,
                        )
                    self._preview_stages(state, observed)
                    query = (recall.prepare(scratch, world, state, self.stage_bridge.demand)
                             if recall else None)
                    if rule_review is not None:
                        # Only predictions inside this plan count. The ordinary
                        # post-action forecast can also query the rule bank.
                        rule_review.intervened = False
                    if review:
                        self.policy.last_plan = None
                    if compare:
                        cursor = {k: getattr(search, k) for k in
                                  ("_stage_last_demand_key", "_stage_cooldown_left") if hasattr(search, k)}
                    action = None if autonomous else int(self.policy.act(state, history=history))
                    if review:
                        plan = getattr(self.policy, "last_plan", None)
                        if plan is not None and plan.first_action == action:
                            if stage_review:
                                changed = bool(plan.components.get("stage_progress_change", False))
                                interventions += int(plan.components.get("stage_progress_applied", changed))
                                controlled += int(changed)
                            elif compare and (self.event_guard.intervened if event_review
                                              else self.value.fast_risk_intervened if risk_review
                                              else rule_review.intervened if rule_review is not None
                                              else plan.components.get("monitor_controlled", 0)):
                                from .control_review import reference_action
                                interventions += 1
                                reference = reference_action(self, state, history, cursor,
                                                             world_rule=rule_review is not None,
                                                             fast_risk=risk_review,
                                                             event_rule=event_review,
                                                             signal=last_signal)
                                controlled += int(reference != action)
                    if decide_action:
                        selection = ActionDecision.issue(
                            self, state, action, history=history, learn=False, start=steps == 0,
                            forecast=attention_forecast, scratch=attention_scratch)
                        action = selection.action
                        if details:
                            action_count += 1
                            action_changes += int(selection.changed)
                            plan_calls += int(selection.initial is not None)
                            action_cost += selection.run.trace.cost
                            action_operations.update(selection.operations)
                    if query is not None:
                        state.info.pop("stage_query", None)
                    predicted = self._feedback_prediction(state, action, history)
                    if attention is not None:
                        attention_forecast = self._attention_forecast(predicted)
                    if reasoning is not None:
                        baseline = self._recorded_forecast(state, action, history, predicted)
                        if baseline is not None:
                            study = reasoning.issue(scratch, world, self._predicted_observed(state),
                                                    action, baseline, learn=False, layout=layout,
                                                    circuit=state.info.get("circuit"))
                            if layout is not None or reasoning.config.internal_sensing != "off":
                                workload.update(study.workload())
                    if shadow is not None:
                        forecast = self._predicted_observed(predicted) if predicted is not None else None
                        shadow.issue(self.experience_tree, world, steps, self._predicted_observed(state),
                                     history, action, forecast, getattr(self.policy, "last_plan", None))
                    next_obs, signal, done = env.step(action)
                    signal, done = _with_terminal_signal(signal, done)
                    last_signal = signal
                    next_obs = np.asarray(next_obs, dtype=float)
                    next_history = advance_action_history(history, action, self.config.max_history)
                    observed_next = self._observed(next_obs, next_history)
                    if reasoning is not None and baseline is not None:
                        node_count += 1
                        node_changed += int(not np.array_equal(study.prediction, baseline))
                        node_loss += float(np.mean((observed_next - study.prediction) ** 2))
                        base_loss += float(np.mean((observed_next - baseline) ** 2))
                    self._advance_stage_demand(observed_next)
                    hits = ()
                    if self.stage_bridge is not None:
                        bridge = self.stage_bridge
                        demand = bridge.demand
                        if self.entry_advisor is not None:
                            self.entry_advisor.observe(observed, observed_next, signal, done)
                        hits = bridge.observe_step(observed, observed_next, signal, done)
                        plan = getattr(self.policy, "last_plan", None) if details else None
                        scores = plan.components if plan is not None else {}
                        has_progress = "stage_progress" in scores and plan.first_action == action
                        if details and (hits or done or scores.get("local_action", action) != action
                                        or (has_progress and scores.get("stage_progress_change"))
                                        or (query and query.trace)):
                            stage_events.append({
                                **({"stage_recall": dict(query.trace)} if query else {}),
                                **(dict(stage_progress=scores["stage_progress"],
                                        stage_progress_change=bool(scores.get("stage_progress_change", False)),
                                        stage_progress_weight=scores.get("stage_progress_weight", 0.))
                                   if has_progress else {}),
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
                    if scratch is not None:
                        scratch.append(Transition(
                            self._predicted_observed(state), action,
                            observed_next, signal, world, steps),
                            cut=hits[0] if hits else None,
                            prediction=baseline if reasoning is not None else None)
                    steps += 1
                    reward = float(signal.dopamine)
                    pain = float(signal.pain)
                    episode_return += reward
                    net_return += reward - pain
                    world_pain = world_pain or pain > 0.5
                    if shadow is not None:
                        shadow.observe_frozen(observed_next, signal)
                    if self.predictive_memory:
                        self.memory.correct(
                            self._memory_state(predicted), observed_next,
                        )
                    else:
                        self.memory.update(observed_next, signal)
                    if shadow_interface is not None:
                        next_eval_state = self._state_from_observed(
                            observed_next, signal=signal,
                        )
                        if components is not None:
                            next_eval_state = components.annotate(
                                next_eval_state,
                                {
                                    "state": next_eval_state,
                                    "episode": world,
                                    "step": steps,
                                },
                            )
                        next_eval_snapshot = self.build_self_snapshot(
                            next_eval_state,
                            clock=shadow_interface.clock + 1,
                            version=shadow_interface.clock + 1,
                            component_context={
                                "state": next_eval_state,
                                "episode": world,
                                "step": steps,
                            },
                            interface=shadow_interface,
                        )
                        record_diagnostic_reports(
                            shadow_interface.finish_step(
                                next_eval_snapshot,
                            ),
                        )
                    if predicted is not None:
                        errors.append(float(np.linalg.norm(
                            observed_next - self._predicted_observed(predicted)
                        )))
                    self._observe_world_residual(observed_next, predicted)
                    # Advance transient potentials without fitting R/C on eval data.
                    self._step_node_circuit(observed_next)
                    if calibration is not None:
                        arrival = self._compose(observed_next)
                        snapshot = getattr(self.node_bank, "circuit_snapshot", None)
                        if snapshot is not None:
                            arrival.info["circuit"] = snapshot()
                        calibration.observe(arrival, signal)
                    history = next_history
                    observed = observed_next
                    if done:
                        # Terminal pain takes precedence over reward. Without
                        # a termination reason, neutral endings count as timeouts.
                        if pain <= 0.5:
                            if reward > 0.5:
                                success += 1
                            else:
                                timeout += 1
                        break
                else:
                    timeout += 1
                if shadow_interface is not None:
                    record_diagnostic_reports(
                        shadow_interface.end_episode(
                            reason="evaluation_world_end",
                        ),
                    )
                    diagnostic["audit_events"] += len(
                        shadow_interface.audit
                    )
                    diagnostic["worlds"] += 1
                lengths.append(steps)
                if shadow is not None:
                    shadow.close()
                world_returns.append(episode_return)
                world_net_returns.append(net_return)
                world_pains.append(1.0 if world_pain else 0.0)
                if review:
                    return net_return, bool(done), controlled, interventions
            total = max(int(worlds), 1)
            result = dict(
                success_rate=success / total,
                pain_rate=sum(world_pains) / total,
                timeout_rate=timeout / total,
                mean_steps=float(np.mean(lengths)),
                mean_return=float(np.mean(world_returns)),
                mean_net_return=float(np.mean(world_net_returns)),
                mean_prediction_error=(
                    float(np.mean(errors)) if errors else 0.0
                ),
            )
            if details:
                if decide_action:
                    result["action_decision"] = dict(
                        decisions=action_count, changed=action_changes,
                        cost=action_cost, operations=dict(action_operations))
                    if autonomous:
                        result["action_decision"].update(
                            plan_calls=plan_calls, direct=action_count - plan_calls)
                if node_count:
                    result["node_reasoning"] = dict(
                        predictions=node_count, changed=node_changed,
                        mse=node_loss / node_count, baseline_mse=base_loss / node_count, **workload,
                    )
                if shadow is not None:
                    result["transition_shadow"] = shadow.report()
                if diagnostic is not None:
                    valid = diagnostic["valid_predictions"]
                    result["self_interface"] = {
                        "mode": "shadow",
                        "worlds": diagnostic["worlds"],
                        "steps": diagnostic["steps"],
                        "triggered": diagnostic["triggered"],
                        "failures": diagnostic["failed"],
                        "failure_samples": list(
                            diagnostic["failure_samples"]
                        ),
                        "issued_predictions": diagnostic[
                            "issued_predictions"
                        ],
                        "committed_attributes": diagnostic[
                            "committed_attributes"
                        ],
                        "reports": diagnostic["reports"],
                        "settled_predictions": diagnostic[
                            "settled_predictions"
                        ],
                        "valid_predictions": valid,
                        "improved_predictions": diagnostic[
                            "improved_predictions"
                        ],
                        "improved_rate": (
                            diagnostic["improved_predictions"] / valid
                            if valid else 0.0
                        ),
                        "invalid_predictions": diagnostic[
                            "invalid_predictions"
                        ],
                        "cancelled_predictions": diagnostic[
                            "cancelled_predictions"
                        ],
                        "mean_error": (
                            diagnostic["error_sum"] / valid
                            if valid else 0.0
                        ),
                        "mean_baseline_error": (
                            diagnostic["baseline_error_sum"]
                            / diagnostic["baseline_error_count"]
                            if diagnostic["baseline_error_count"]
                            else 0.0
                        ),
                        "mean_gain": (
                            diagnostic["gain_sum"]
                            / diagnostic["gain_count"]
                            if diagnostic["gain_count"] else 0.0
                        ),
                        "control_selected": diagnostic[
                            "control_selected"
                        ],
                        "control_receipts": diagnostic[
                            "control_receipts"
                        ],
                        "graph_receipts": diagnostic["graph_receipts"],
                        "audit_events": diagnostic["audit_events"],
                    }
                result["world_steps"] = lengths
                result["world_returns"] = world_returns
                result["world_net_returns"] = world_net_returns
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
        planner = self._search_planner()
        saved_curiosity = float(getattr(planner, "curiosity_weight", 0.0))
        saved_noise = float(getattr(planner, "decision_noise", 0.0))
        saved_exploring = bool(getattr(planner, "exploring", False))
        saved_cooldown = {
            key: getattr(planner, key)
            for key in ("_stage_last_demand_key", "_stage_cooldown_left")
            if hasattr(planner, key)
        }
        if planner is not None:
            planner.curiosity_weight = 0.0
            planner.decision_noise = 0.0
            planner.exploring = False
        saved_bias = getattr(self.world, "residual_bias", None)
        if saved_bias is not None:
            self.world.residual_bias = copy.deepcopy(saved_bias)
            self.world.residual_bias.reset()
        try:
            advisor = self.entry_advisor
            with (bridge.evaluation() if bridge is not None else nullcontext(),
                  advisor.evaluation() if advisor is not None else nullcontext()):
                yield
        finally:
            if saved_bias is not None:
                self.world.residual_bias = saved_bias
            self.value.read_only = value_read_only
            if planner is not None:
                planner.curiosity_weight = saved_curiosity
                planner.decision_noise = saved_noise
                planner.exploring = saved_exploring
                for key, value in saved_cooldown.items():
                    setattr(planner, key, value)

    # ---- the loop ----------------------------------------------------------
    def reset_run_state(self) -> None:
        """Reset per-run learner state so ``run()`` can be called again."""
        self._training_inputs = None
        if getattr(self, "internal_transitions", None) is not None:
            self.internal_transitions.reset()
        if getattr(self, "unified_self", None) is not None:
            self.unified_self.reset()
        if getattr(self, "passive_attributes", None) is not None:
            self.passive_attributes.reset()
        interface = getattr(self, "self_interface", None)
        if interface is not None:
            reset_runtime = getattr(interface, "reset_runtime_state", None)
            if callable(reset_runtime):
                reset_runtime()
            else:
                reset_audit = getattr(interface, "reset_audit", None)
                if callable(reset_audit):
                    reset_audit()
        control = self._world_rule_control()
        if control is not None:
            control.approved_version = None
        progress = getattr(self.stage_bridge, "progress", None)
        if progress is not None:
            progress.control = False
            progress.reset_episode()
        monitor = getattr(self._search_planner(), "search_monitor", None)
        if monitor is not None:
            monitor.reset()
            self.world.signal_weights = self.world.signal_reference = None
            self.world.signal_version = 0
        self._reset_operation_monitors()
        registers = self._register_model()
        if registers is not None and registers.config.rolling_validation:
            # Episode IDs restart below. A pending fence from the previous
            # run must not consume or suppress any evidence in the new run.
            registers.pending_policy = registers.active_policy = None
            registers.accumulation_report = None
        fitted = getattr(self.behavior, "fitted", None)
        if fitted is not None:
            self.behavior.fitted = False
        if hasattr(self.behavior, "_episode_probs"):
            self.behavior._episode_probs = None
        if hasattr(self.behavior, "_episode_count"):
            self.behavior._episode_count = 0
        value = self.value
        if callable(getattr(value, "reset_head", None)):
            value.reset_head()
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
        self._training_round = 0
        if (self.experience_tree is None or not self.experience_tree.frames) and self.stage_bridge is not None:
            self.stage_bridge.reset_stream()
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
        registers = self._register_model()
        if registers is not None and registers.config.reinterpret:
            encoded = registers.reinterpret(encoded)
        if hasattr(self.value, "bellman_residual"):
            return self.value.bellman_residual(encoded)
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

    def _fit_round(self, training, value_rows, grow):
        # Slot activation changes the feature layout. Its refit is indivisible.
        if grow:
            self.grow_slots(training)
        if value_rows is None:
            self.fit(training)
        else:
            self.fit(training, value_rows=value_rows)
        if getattr(self, "event_rule_online_review", False):
            self.maybe_review_event_control()

    def run(self) -> List[dict]:
        if self.training_decisions is None:
            return self._run_rounds(None)
        stream = TrainingStream(self)
        try:
            return self._run_rounds(stream)
        finally:
            # The last real update stands. It has no later training sample
            # to give it credit, even if a held-out evaluation was run.
            stream.cancel()

    def _run_rounds(self, stream: TrainingStream | None) -> List[dict]:
        self.reset_run_state()
        history = []
        replay: List[Transition] = []
        tree_replay = (self.experience_tree.replay_window(self.config.replay_size)
                       if self.config.experience_frame_window and self.config.replay_size > 0 else None)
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
        training_means: list[float] = []
        while round_index < total_rounds:
            self.begin_training_round()
            if round_index > 0:
                self.behavior.epsilon = max(
                    self.config.min_epsilon,
                    self.config.epsilon
                    * (self.config.epsilon_decay ** round_index),
                )
            transitions = self.collect_round()
            if stream is not None:
                stream.observe(round_index, transitions)
            value_rows = fail_replay.update(transitions) if fail_replay is not None else None
            if tree_replay is not None:
                tree_replay.extend(transitions)
                training = list(tree_replay)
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
            if stream is None:
                self._fit_round(training, value_rows, round_index >= self.config.slot_growth_start_round)
            else:
                decision = stream.train(self, round_index, transitions, training, value_rows)
            if convergence_worlds > 0:
                metrics = self.evaluate(
                    worlds=convergence_worlds,
                    seed_base=int(self.config.convergence_seed_base),
                )
            else:
                metrics = self.evaluate()
            metrics["round"] = round_index
            metrics["transitions"] = len(transitions)
            if stream is None:
                metrics["training_rows"] = len(training)
            else:
                metrics["training_decision"] = decision
                metrics["training_rows"] = sum(decision["targets"].values())
                metrics["replay_rows"] = len(training)
            if self.node_bank is not None:
                metrics["active_nodes"] = len(self.node_bank.nodes)
            round_index += 1
            stop = False
            if self.config.adaptive_rounds and round_index >= min_rounds:
                # Keep convergence on the common replay population. Selecting
                # no work (or a very easy subset) cannot imply zero residual.
                residual = self._value_residual(training)
                metrics["value_residual"] = residual
                if convergence_worlds > 0:
                    # Only complete episodes from this collection count. Do not
                    # reward longer episodes or double-count replay rows.
                    totals = {}
                    completed = []
                    for row in transitions:
                        ep = row.episode
                        totals[ep] = totals.get(ep, 0.) + float(row.signal.dopamine) - float(row.signal.pain)
                        if row.signal.done or row.step + 1 >= self.config.max_episode_steps:
                            completed.append(totals.pop(ep))
                    if completed:
                        training_means.append(float(np.mean(completed)))
                    patience = max(
                        int(self.config.value_residual_patience), 1,
                    )
                    window = training_means[-patience:]
                    best_seen = max(training_means, default=0.)
                    scale = max(abs(best_seen), 1e-8)
                    stable = bool(
                        completed and len(window) >= patience
                        and max(window) - min(window) <= convergence_band * scale
                    )
                    quality = bool(
                        completed and window and np.mean(window)
                        >= best_seen - (1. - convergence_min_ratio) * scale
                    )
                    metrics["training_mean_return"] = float(np.mean(completed)) if completed else None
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
