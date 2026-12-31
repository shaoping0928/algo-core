"""Standalone self-interface runtime and control loop.

This module is the new-package implementation path: it does not import the
legacy ``core.arch.System``, does not use ``System.fit``/``collect_round`` and
does not require the V2 host loop.  It owns the environment interaction loop,
a task-agnostic learned transition/risk model built on the package's
``LayeredTransitionPredictor``, and the package's ISA/component/attribute/
residual/control/graph/replay runtime.

Only the environment adapter and the legacy ``Flappy`` environment are imported
by the probe; all learning and self-interface bookkeeping lives here.
"""
from __future__ import annotations

from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..arch.decision_improvement import Decision, DecisionImprover
from .adapters import one_step_actions
from .attributes import ProgramAttributeStore
from .audit import ProgramAuditLog
from .capabilities import CapabilityLibrary
from .control import InternalControlConfig, InternalController
from .graph import ProgramGraphStore
from .interface import SelfInterface
from .isa import Effect, Instruction, OperandRef, ProgramSpec, ValueType
from .intrinsics import SnapshotView
from .machine import ProgramRuntime
from .programs import passive_prediction_program
from .protocol import (
    ActionSpec,
    ChannelSpec,
    ComponentAdapter,
    ComponentRegistry,
    ComponentSpec,
)
from .replay import ReplayLog, ReplaySignal
from .residual import ResidualTracker
from .session import InternalOperation, ProgramTrigger
from .unified import LayeredTransitionPredictor


class OnlineLinearModel:
    """Recursive-least-squares model updated on every real environment frame."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        forgetting: float = 0.999,
        initial_covariance: float = 1.0,
        min_samples: int = 64,
    ) -> None:
        if forgetting <= 0.0 or forgetting > 1.0:
            raise ValueError("forgetting must lie in (0, 1]")
        if initial_covariance <= 0.0:
            raise ValueError("initial_covariance must be positive")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.forgetting = float(forgetting)
        self.min_samples = int(min_samples)
        self.dimension = self.input_dim + 1  # extra bias coordinate
        self.weights = np.zeros((self.dimension, self.output_dim), dtype=float)
        self.covariance = float(initial_covariance) * np.eye(
            self.dimension, dtype=float,
        )
        self.updates = 0

    @property
    def ready(self) -> bool:
        return self.updates >= self.min_samples

    @staticmethod
    def _augmented(features) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2:
            raise ValueError("features must be 1-D or 2-D")
        return np.column_stack((np.ones(len(x), dtype=float), x))

    def predict(self, features) -> np.ndarray:
        x = self._augmented(features)
        if x.shape[1] != self.dimension:
            raise ValueError("prediction shape mismatch")
        if not np.isfinite(x).all():
            raise ValueError("prediction inputs must be finite")
        return x @ self.weights

    def update(self, feature, target) -> None:
        x = self._augmented(feature)[0]
        y = np.asarray(target, dtype=float).reshape(-1)
        if x.shape[0] != self.dimension or y.shape[0] != self.output_dim:
            raise ValueError("online update shape mismatch")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("online update data must be finite")
        predicted = float(0.0) + x @ self.weights
        error = y - predicted
        px = self.covariance @ x
        denom = self.forgetting + float(x @ px)
        gain = px / denom
        candidate = self.weights + np.outer(gain, error)
        cov = (
            self.covariance - np.outer(gain, px)
        ) / self.forgetting
        if not (np.isfinite(candidate).all() and np.isfinite(cov).all()):
            return
        self.weights = candidate
        self.covariance = 0.5 * (cov + cov.T)
        self.updates += 1


class OnlineMLPResidualModel:
    """Online linear skip + ``LayeredTransitionPredictor`` MLP residual.

    The linear skip is updated with recursive least squares whenever an
    episode's Monte Carlo hazard labels arrive.  The MLP residual is updated
    online by ``LayeredTransitionPredictor.online_update`` on mini-batches
    drawn from a bounded replay buffer; ``step`` is called on every real
    environment frame, so no periodic batch re-fit is required.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dims: Sequence[int] = (32, 16),
        learning_rate: float = 0.004,
        batch_size: int = 64,
        steps_per_frame: int = 2,
        min_updates: int = 512,
        forgetting: float = 0.999,
        weight_decay: float = 1e-3,
        seed: int = 0,
        buffer_capacity: int = 5000,
        min_x_scale: float = 0.05,
        min_y_scale: float = 0.02,
    ) -> None:
        if input_dim < 1 or output_dim < 1:
            raise ValueError("input_dim and output_dim must be positive")
        if learning_rate <= 0.0 or not isfinite(float(learning_rate)):
            raise ValueError("learning_rate must be positive and finite")
        if batch_size < 1 or steps_per_frame < 1 or min_updates < 1:
            raise ValueError("batch_size, steps_per_frame and min_updates must be positive")
        if forgetting <= 0.0 or forgetting > 1.0:
            raise ValueError("forgetting must lie in (0, 1]")
        if weight_decay < 0.0 or not isfinite(float(weight_decay)):
            raise ValueError("weight_decay must be finite and nonnegative")
        if buffer_capacity < 1:
            raise ValueError("buffer_capacity must be positive")
        if min_x_scale <= 0.0 or min_y_scale <= 0.0:
            raise ValueError("minimum normalization scales must be positive")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.steps_per_frame = int(steps_per_frame)
        self.min_updates = int(min_updates)
        self.forgetting = float(forgetting)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.capacity = int(buffer_capacity)
        self.min_x_scale = float(min_x_scale)
        self.min_y_scale = float(min_y_scale)
        self.rng = np.random.RandomState(self.seed + 7)

        self.predictor = LayeredTransitionPredictor(
            self.input_dim,
            self.output_dim,
            self.hidden_dims,
            learning_rate=self.learning_rate,
            epochs=1,
            batch_size=self.batch_size,
            weight_decay=self.weight_decay,
            seed=self.seed,
        )
        self.dimension = self.input_dim + 1
        self.linear_weights = np.zeros(
            (self.dimension, self.output_dim), dtype=float,
        )
        self.linear_covariance = np.eye(self.dimension, dtype=float)
        self.linear_updates = 0

        self.buffer_x = np.zeros((self.capacity, self.input_dim), dtype=float)
        self.buffer_y = np.zeros((self.capacity, self.output_dim), dtype=float)
        self.buffer_count = 0
        self.buffer_pos = 0
        self.updates = 0
        self.frames_observed = 0
        self.last_loss = 0.0
        self.last_batch_size = 0

    @property
    def ready(self) -> bool:
        return self.updates >= self.min_updates

    def _linear(self, features: np.ndarray) -> np.ndarray:
        augmented = np.column_stack((
            np.ones(len(features), dtype=float), features,
        ))
        return augmented @ self.linear_weights

    def _sync_predictor_normalization(self) -> None:
        if self.buffer_count < 2:
            return
        features = self.buffer_x[:self.buffer_count]
        targets = self.buffer_y[:self.buffer_count]
        x_mean = features.mean(axis=0)
        x_std = features.std(axis=0)
        x_scale = np.maximum(x_std, self.min_x_scale)
        linear = self._linear(features)
        residual = targets - linear
        residual_std = residual.std(axis=0)
        y_scale = np.maximum(residual_std, self.min_y_scale)
        self.predictor.configure_online_normalization(
            x_mean,
            x_scale,
            np.zeros(self.output_dim, dtype=float),
            y_scale,
        )

    def enqueue_labeled(self, features, targets) -> int:
        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        if y.ndim == 1:
            y = y[None, :]
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("features and targets must be two-dimensional")
        if len(x) != len(y):
            raise ValueError("features and targets must have equal length")
        if x.shape[1:] != (self.input_dim,) or y.shape[1:] != (self.output_dim,):
            raise ValueError("labeled batch shape mismatch")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("labeled batch must be finite")
        for feature, target in zip(x, y):
            augmented = np.concatenate(([1.0], feature))
            error = target - augmented @ self.linear_weights
            covariance_times_x = self.linear_covariance @ augmented
            denominator = self.forgetting + float(
                augmented @ covariance_times_x
            )
            gain = covariance_times_x / denominator
            candidate = self.linear_weights + np.outer(gain, error)
            covariance = (
                self.linear_covariance
                - np.outer(gain, covariance_times_x)
            ) / self.forgetting
            if np.isfinite(candidate).all() and np.isfinite(covariance).all():
                self.linear_weights = candidate
                self.linear_covariance = 0.5 * (covariance + covariance.T)
            self.linear_updates += 1

            self.buffer_x[self.buffer_pos] = feature
            self.buffer_y[self.buffer_pos] = target
            self.buffer_pos = (self.buffer_pos + 1) % self.capacity
            self.buffer_count = min(self.buffer_count + 1, self.capacity)
            self.frames_observed += 1
        self._sync_predictor_normalization()
        return len(x)

    def _sample_batch(self) -> tuple[np.ndarray, np.ndarray]:
        batch = min(self.batch_size, self.buffer_count)
        indices = self.rng.randint(0, self.buffer_count, size=batch)
        return self.buffer_x[indices], self.buffer_y[indices]

    def step(self) -> bool:
        if self.buffer_count < 2:
            return False
        for _ in range(self.steps_per_frame):
            features, targets = self._sample_batch()
            residual = targets - self._linear(features)
            self.last_loss = self.predictor.online_update(
                features, residual, learning_rate=self.learning_rate,
            )
            self.last_batch_size = len(features)
            self.updates += 1
        return True

    def predict(self, features) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError("prediction shape mismatch")
        if not np.isfinite(x).all():
            raise ValueError("prediction inputs must be finite")
        output = self._linear(x)
        if self.predictor.fitted_:
            output = output + self.predictor.predict(x)
        return output


class OnlineTransitionModel:
    """Small linear + neural transition/risk model inside the new package."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dims: Sequence[int] = (32, 16),
        epochs: int = 16,
        batch_size: int = 64,
        learning_rate: float = 0.01,
        weight_decay: float = 1e-4,
        linear_ridge: float = 0.5,
        seed: int = 0,
    ) -> None:
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dims = tuple(hidden_dims)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.linear_ridge = float(linear_ridge)
        self.seed = int(seed)
        self.updates = 0
        self.predictor: LayeredTransitionPredictor | None = None
        self.linear_mean_x: np.ndarray | None = None
        self.linear_scale_x: np.ndarray | None = None
        self.linear_mean_y: np.ndarray | None = None
        self.linear_weights: np.ndarray | None = None

    @property
    def ready(self) -> bool:
        return self.predictor is not None and self.predictor.fitted_

    def _linear(self, features: np.ndarray) -> np.ndarray:
        if self.linear_weights is None:
            return np.zeros((len(features), self.output_dim), dtype=float)
        normalized = (
            features - self.linear_mean_x
        ) / self.linear_scale_x
        return normalized @ self.linear_weights + self.linear_mean_y

    def learn(self, features, targets) -> None:
        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) == 0:
            raise ValueError("features and targets must be equal-shape nonzero 2-D arrays")
        if x.shape[1] != self.input_dim or y.shape[1] != self.output_dim:
            raise ValueError("training shape mismatch")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("training data must be finite")
        self.linear_mean_x = x.mean(axis=0)
        std = x.std(axis=0)
        self.linear_scale_x = np.where(std > 1e-6, std, 1.0)
        normalized = (x - self.linear_mean_x) / self.linear_scale_x
        self.linear_mean_y = y.mean(axis=0)
        centered = y - self.linear_mean_y
        gram = normalized.T @ normalized
        gram += max(self.linear_ridge, 1e-8) * np.eye(gram.shape[0])
        self.linear_weights = np.linalg.solve(
            gram, normalized.T @ centered,
        )
        residual = y - self._linear(x)
        predictor = LayeredTransitionPredictor(
            self.input_dim,
            self.output_dim,
            self.hidden_dims,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            batch_size=self.batch_size,
            weight_decay=self.weight_decay,
            seed=self.seed + self.updates,
        )
        predictor.fit(x, residual)
        self.predictor = predictor
        self.updates += 1

    def predict(self, features) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError("prediction shape mismatch")
        if not self.ready:
            return np.zeros((len(x), self.output_dim), dtype=float)
        return self._linear(x) + self.predictor.predict(x)


def _one_hot(action: int, action_space: Sequence[int]) -> np.ndarray:
    values = np.zeros(len(action_space), dtype=float)
    values[tuple(action_space).index(int(action))] = 1.0
    return values


def _reset_env(env) -> np.ndarray:
    obs = env.reset()
    if obs is None:
        obs = env.obs()
    return np.asarray(obs, dtype=float).reshape(-1).copy()


@dataclass
class TrainingFrame:
    obs: np.ndarray
    action: int
    next_obs: np.ndarray
    pain: float
    dopamine: float
    hazard: float = 0.0
    episode: int = 0
    step: int = 0
    operations: tuple[InternalOperation, ...] = ()


class PolicyRuntimeComponent(ComponentAdapter):
    """Expose measured forecast reliability and a bounded planner readout."""

    def __init__(self, name: str = "policy") -> None:
        self.prediction_ready = 0.0
        self.model_updates = 0.0
        self.ticks = 0
        self.linear_dynamics = False
        self.linear_gain = 0.0
        spec = ComponentSpec(
            name,
            channels=(
                ChannelSpec("prediction_ready", 1, "self"),
                ChannelSpec("model_updates", 1, "self"),
                ChannelSpec("ticks", 1, "self"),
                ChannelSpec("linear_gain", 1, "self"),
                ChannelSpec("linear_dynamics", 1, "self"),
            ),
            actions=(
                ActionSpec("tick", 0.0, "bounded internal monitor tick"),
                ActionSpec("use_full", 0.0, "plan with the full dynamics"),
                ActionSpec("use_linear", 0.0, "plan with the linear dynamics"),
            ),
            description="standalone policy bridge",
        )
        super().__init__(spec, self._read, self._invoke)

    def _read(self, context=None):
        return {
            "prediction_ready": float(self.prediction_ready),
            "model_updates": float(self.model_updates),
            "ticks": float(self.ticks),
            "linear_gain": self.linear_gain,
            "linear_dynamics": float(self.linear_dynamics),
        }

    def _invoke(self, action, context=None):
        if action in ("use_full", "use_linear"):
            old = self.linear_dynamics
            self.linear_dynamics = action == "use_linear"
            return {"action": action, "changed": old != self.linear_dynamics}
        if action != "tick":
            raise ValueError(f"unknown policy action: {action}")
        self.ticks += 1
        return {"action": action, "ticks": self.ticks, "changed": True}

    def sync(self, *, ready: bool, updates: int) -> None:
        self.prediction_ready = 1.0 if ready else 0.0
        self.model_updates = float(updates)


def _persistence_prediction_program():
    return ProgramSpec(
        "persistence_prediction",
        inputs=(("value", ValueType("scalar")),),
        outputs=(("out", ValueType("scalar")),),
        instructions=(
            Instruction("copy", (OperandRef.input("value"),), ("forecast",)),
            Instruction(
                "emit_prediction",
                (OperandRef.temp("forecast"),),
                ("emitted",),
                {"target": "core:0", "source": "passive", "horizon": 1},
            ),
            Instruction("copy", (OperandRef.temp("forecast"),), ("out",)),
        ),
        output_map={"out": OperandRef.temp("out")},
        max_effect=Effect.EMIT,
        max_fuel=8,
    )


def _proposal_program(operation="tick"):
    return ProgramSpec(
        f"propose_policy_{operation}",
        inputs=(("score", ValueType("scalar")),),
        outputs=(("ok", ValueType("scalar")),),
        instructions=(
            Instruction(
                "propose_operation",
                (OperandRef.input("score"),),
                ("ok",),
                {"component": "policy", "operation": operation, "params": {}},
            ),
        ),
        output_map={"ok": OperandRef.temp("ok")},
        max_effect=Effect.PROPOSE,
        max_fuel=4,
    )


def _bind_program():
    return ProgramSpec(
        "bind_standalone_edge",
        inputs=(("weight", ValueType("scalar")),),
        outputs=(("ok", ValueType("scalar")),),
        instructions=(
            Instruction(
                "bind_edge",
                (
                    OperandRef.key("0"),
                    OperandRef.key("1"),
                    OperandRef.key("association"),
                    OperandRef.input("weight"),
                ),
                ("ok",),
            ),
        ),
        output_map={"ok": OperandRef.temp("ok")},
        max_effect=Effect.PROPOSE,
        max_fuel=4,
    )


@dataclass(frozen=True)
class _ForecastTrial:
    """One vote bound to two specific forecasts issued for the same action."""

    clock: int
    action: int
    full: int
    linear: int
    vote: Decision | None


class SelfInterfaceRuntime:
    """New-package-only runtime: owns triggers, attributes, residuals, control,
    graph edits and replay over real environment steps.

    With forecast_choice, matched one-step errors can train a proposal rule.
    Set forecast_experience=False to use the original moving average alone.
    """

    def __init__(
        self,
        *,
        audit_capacity: int = 256,
        attribute_capacity: int = 128,
        residual_capacity: int = 128,
        max_pending_predictions: int = 64,
        replay_capacity: int = 512,
        control_mode: str = "live",
        forecast_choice: bool = False,
        forecast_experience: bool = True,
    ) -> None:
        if type(forecast_experience) is not bool:
            raise TypeError("forecast_experience must be a boolean")
        self.components = ComponentRegistry()
        self.policy_component = PolicyRuntimeComponent("policy")
        self.components.register(self.policy_component)
        runtime = ProgramRuntime()
        capabilities = CapabilityLibrary(runtime)
        self.interface = SelfInterface(
            components=self.components,
            runtime=runtime,
            capabilities=capabilities,
            audit=ProgramAuditLog(audit_capacity),
            attributes=ProgramAttributeStore(attribute_capacity),
            residuals=ResidualTracker(
                capacity=residual_capacity,
                max_pending=max_pending_predictions,
            ),
            control=InternalController(InternalControlConfig(
                mode=control_mode,
                max_candidates=4,
                max_executions_per_step=1,
                max_step_cost=1.0,
                history_capacity=128,
            )),
            edges=ProgramGraphStore(capacity=64, history_capacity=64),
            max_graph_edits_per_step=2,
            replay=ReplayLog(capacity=replay_capacity),
            triggers=(
                ProgramTrigger("monitor"),
                ProgramTrigger("predict", input_refs={"value": "core:0"}),
                ProgramTrigger("propose", inputs={"score": 1.0}),
                ProgramTrigger("binder", inputs={"weight": 0.25}),
            ),
        )
        capabilities.register_program(
            _self_monitor_program(), capability_id="monitor", authority="none",
        )
        capabilities.register_program(
            _persistence_prediction_program(), capability_id="predict",
            authority="none",
        )
        capabilities.register_program(
            _proposal_program(), capability_id="propose",
            authority="propose_only",
        )
        capabilities.register_program(
            _bind_program(), capability_id="binder",
            authority="propose_only",
        )
        self._forecast_heads = {}
        self.forecast_gate = None
        self._forecast_trial: _ForecastTrial | None = None
        self._previous_errors = (0., 0.)
        self._changed_suggestions = 0
        self._suggested_gain_sum = 0.
        if forecast_choice:
            # The old tick and fixed example edge are diagnostics only. This
            # arm competes on the entire observation without privileged axes.
            self.interface.clear_triggers()
            self.interface.register_trigger(ProgramTrigger("monitor"))
            for head in ("full", "linear"):
                name = f"forecast_{head}"
                spec = capabilities.register_program(
                    passive_prediction_program(
                        "core:observation", name=name, head=head, source="candidate",
                    ), capability_id=name, authority="none",
                )
                self._forecast_heads[(spec.capability_id, spec.version)] = head
                self.interface.register_trigger(ProgramTrigger(
                    name, version=spec.version, input_refs={"action": "self:policy.planned_action"},
                ))
                operation = f"use_{head}"
                capabilities.register_program(
                    _proposal_program(operation), capability_id=operation,
                    authority="propose_only",
                )
            if forecast_experience:
                self.forecast_gate = DecisionImprover((
                    "planned_action", "linear_gain", "linear_dynamics", "prediction_ready",
                    "previous_full_error", "previous_linear_error",
                ))
            score = "linear_score" if forecast_experience else "linear_gain"
            self.interface.register_trigger(ProgramTrigger("use_full", inputs={"score": 0.0}))
            self.interface.register_trigger(ProgramTrigger(
                "use_linear", input_refs={"score": f"self:policy.{score}"},
            ))
        self.triggered = 0
        self.failures = 0
        self.operations: tuple[InternalOperation, ...] = ()
        self.operation_counts = Counter()
        self.paired_forecasts = 0
        self.paired_gain_sum = 0.0

    @property
    def clock(self) -> int:
        return self.interface.clock

    @property
    def linear_dynamics(self) -> bool:
        """A proposal without execution cannot grant authority or renew it."""
        return (
            self.interface.control.mode == "live"
            and self.policy_component.linear_dynamics
            and any(op.executed and op.action == "policy.use_linear" for op in self.operations)
        )

    def snapshot(self, obs: np.ndarray, *, planned_action=None, clock=None) -> SnapshotView:
        return self._snapshot_and_vote(obs, planned_action=planned_action, clock=clock)[0]

    def _snapshot_and_vote(self, obs, *, planned_action=None, clock=None):
        clock = self.clock if clock is None else clock
        channels = self.components.read()
        if planned_action is not None:
            channels["policy.planned_action"] = int(planned_action)
        vote = None
        if self.forecast_gate is not None:
            gain = channels["policy.linear_gain"]
            channels["policy.linear_score"] = gain
            if planned_action is not None and self.interface.control.mode != "off":
                # Both heads and the external action are still fixed. Only the
                # proposal score may change, with the normal authority check.
                vote = self.forecast_gate.decide((
                    channels["policy.planned_action"], gain, channels["policy.linear_dynamics"],
                    channels["policy.prediction_ready"], *self._previous_errors,
                ), gain > 0.)
                if vote.suggested != vote.initial:
                    channels["policy.linear_score"] = 1. if vote.suggested else -1.
                channels["policy.forecast_revision"] = vote.revision
        core = {str(i): float(value) for i, value in enumerate(obs)}
        core["observation"] = np.array(obs, dtype=float, copy=True)
        return SnapshotView(
            clock=clock,
            version=clock,
            core=core,
            channels=channels,
            attributes=dict(self.interface.attributes.as_mapping()),
            residuals=self.interface.residuals.snapshot(),
            edges=self.interface.edges.snapshot_edges(),
        ), vote

    def _issued_pair(self, snapshot, previous, vote):
        action = snapshot.channels.get("policy.planned_action")
        if action is None:
            return None
        ids = {}
        for pending in self.interface.residuals.pending:
            head = self._forecast_heads.get((pending.capability_id, pending.capability_version))
            if (not head or pending.prediction_id in previous
                    or pending.issued_clock != snapshot.clock or pending.state_version != snapshot.version
                    or pending.source != "candidate" or pending.target != "core:observation"
                    or pending.horizon != 1 or pending.action_id != action):
                continue
            if head in ids:
                return None
            ids[head] = pending.prediction_id
        if "full" in ids and "linear" in ids:
            return _ForecastTrial(snapshot.clock, action, ids["full"], ids["linear"], vote)
        return None

    def begin(self, obs: np.ndarray, *, planned_action=None, predictor=None) -> SnapshotView:
        snapshot, vote = self._snapshot_and_vote(obs, planned_action=planned_action)
        previous = {p.prediction_id for p in self.interface.residuals.pending} if self._forecast_heads else ()
        report = self.interface.begin_step(snapshot, predictor=predictor)
        if self._forecast_heads:
            self._forecast_trial = self._issued_pair(snapshot, previous, vote)
        self.operations = report.operations
        self.operation_counts.update(f"{o.action}/{o.status}" for o in report.operations)
        self.triggered += len(report.results)
        self.failures += len(report.failures)
        return snapshot

    def finish(self, next_obs: np.ndarray, *, executed_action: int | None = None) -> SnapshotView:
        snapshot = self.snapshot(next_obs, clock=self.clock + 1)
        facts = self.interface.finish_step(snapshot, executed_action=executed_action)
        trial, self._forecast_trial = self._forecast_trial, None
        if trial is None or trial.action != executed_action or snapshot.clock != trial.clock + 1:
            return snapshot
        errors = {}
        for report in facts:
            head = self._forecast_heads.get((report.capability_id, report.capability_version))
            if (head and report.status == "settled" and report.target == "core:observation"
                    and report.prediction_id == (trial.full if head == "full" else trial.linear)
                    and report.action_id == trial.action and report.source == "candidate"
                    and report.issued_clock == trial.clock and report.due_clock == snapshot.clock
                    and report.settled_clock == snapshot.clock):
                errors[head] = report.error
        if "full" in errors and "linear" in errors:
            gain = errors["full"] - errors["linear"]
            self._previous_errors = errors["full"], errors["linear"]
            if trial.vote is not None and self.interface.control.mode != "off":
                self.forecast_gate = self.forecast_gate.updated(trial.vote, gain)
                # Same-action forecast advantage over the EMA proposal. This
                # does not measure the outcome of a different external action.
                change = trial.vote.suggested - trial.vote.initial
                self._changed_suggestions += abs(change)
                self._suggested_gain_sum += change * gain
            self.paired_gain_sum += gain
            rate = self.interface.residuals.ema_rate if self.paired_forecasts else 1.0
            self.policy_component.linear_gain += rate * (gain - self.policy_component.linear_gain)
            self.paired_forecasts += 1
        return snapshot

    def end_episode(self, reason: str = "episode_end") -> None:
        self.interface.end_episode(reason)
        self._forecast_trial = None

    def record_step(
        self,
        *,
        episode: int,
        step: int,
        action: int,
        before: SnapshotView,
        after: SnapshotView,
        obs: np.ndarray,
        next_obs: np.ndarray,
        pain: float,
        dopamine: float,
        done: bool,
        seed: int,
    ) -> None:
        self.interface.replay.record(
            episode=int(episode),
            step=int(step),
            action=int(action),
            signal=ReplaySignal(
                dopamine=float(dopamine), pain=float(pain), done=bool(done),
            ),
            before=before,
            after=after,
            seed=int(seed),
            continued_env=episode > 0,
            observation=obs,
            next_observation=next_obs,
            operations=self.operations,
        )

    def summary(self) -> dict[str, Any]:
        reports = self.interface.residuals.reports
        statuses = Counter(r.status for r in reports)
        errors = [float(r.error) for r in reports
                  if r.status == "settled" and r.error is not None]
        return {
            "triggers": len(self.interface.triggers),
            "triggered": int(self.triggered),
            "failures": int(self.failures),
            "audit_entries": len(self.interface.audit),
            "attributes": len(self.interface.attributes),
            "residual_reports": len(reports),
            "residual_statuses": dict(statuses),
            "valid_predictions": len(errors),
            "mean_residual_error": (
                float(np.mean(errors)) if errors else 0.0
            ),
            "control_receipts": len(self.interface.control.receipts),
            "control_statuses": dict(Counter(
                r.status for r in self.interface.control.receipts
            )),
            "graph_receipts": len(self.interface.edges.receipts),
            "graph_statuses": dict(Counter(
                r.status for r in self.interface.edges.receipts
            )),
            "graph_overlay_edges": len(self.interface.edges),
            "replay_entries": len(self.interface.replay),
            "replay_capacity": self.interface.replay.capacity,
            "clock": self.interface.clock,
            "policy_ticks": self.policy_component.ticks,
            "operation_counts": dict(self.operation_counts),
            "paired_forecasts": self.paired_forecasts,
            "mean_linear_gain": self.paired_gain_sum / max(self.paired_forecasts, 1),
            **({"forecast_experience": {
                "pairs": self.forecast_gate.count,
                "changed_suggestions": self._changed_suggestions,
                "mean_suggested_gain": self._suggested_gain_sum / max(self.forecast_gate.count, 1),
                "rule": self.forecast_gate.active.expression if self.forecast_gate.active else None,
                "events": deepcopy(self.forecast_gate.events),
            }} if self.forecast_gate is not None else {}),
        }


def _self_monitor_program():
    from .programs import self_monitor_program

    return self_monitor_program(
        "self:policy.prediction_ready",
        name="monitor",
        attribute_key="prediction_ready",
        confidence=0.8,
    )


class OnlineSelfController:
    """Task-agnostic online transition/risk learner + planner in new package."""

    def __init__(
        self,
        *,
        action_space: Sequence[int] = (0, 1),
        obs_dim: int = 6,
        hidden_dims: Sequence[int] = (32, 16),
        epochs: int = 16,
        seed: int = 0,
        max_plan_sequences: int = 32,
        update_mode: str = "batch",
        forgetting: float = 0.999,
        online_learning_rate: float = 0.004,
        online_batch_size: int = 64,
        online_steps_per_frame: int = 2,
        online_min_updates: int = 512,
        online_weight_decay: float = 1e-3,
    ) -> None:
        if update_mode not in ("batch", "online"):
            raise ValueError("update_mode must be batch or online")
        self.action_space = tuple(int(a) for a in action_space)
        self.obs_dim = int(obs_dim)
        self.input_dim = self.obs_dim + len(self.action_space)
        self.output_dim = self.obs_dim + 1
        self.update_mode = update_mode
        if update_mode == "online":
            self.model = OnlineMLPResidualModel(
                self.input_dim,
                self.output_dim,
                hidden_dims=hidden_dims,
                learning_rate=online_learning_rate,
                batch_size=online_batch_size,
                steps_per_frame=online_steps_per_frame,
                min_updates=online_min_updates,
                forgetting=forgetting,
                weight_decay=online_weight_decay,
                seed=seed,
            )
        else:
            self.model = OnlineTransitionModel(
                self.input_dim,
                self.output_dim,
                hidden_dims=hidden_dims,
                epochs=epochs,
                seed=seed,
            )
        self.replay: deque[TrainingFrame] = deque(maxlen=5000)
        self.pending_episode: list[TrainingFrame] = []
        self.rng = np.random.RandomState(int(seed))
        self.learn_updates = 0
        self.online_updates = 0
        self.episodes = 0
        self.linear_dynamics = False
        # An unobserved axis has no known step scale. The first real movement
        # supplies one, independently of the units and origin of that axis.
        self._step_extent = np.zeros(self.obs_dim)
        n_actions = max(len(self.action_space), 1)
        horizon = 1
        while (
            horizon < 8
            and n_actions ** (horizon + 1) <= int(max_plan_sequences)
        ):
            horizon += 1
        self.plan_horizon = horizon

    def features(self, obs: np.ndarray, action: int) -> np.ndarray:
        return np.concatenate((
            np.asarray(obs, dtype=float).reshape(-1),
            _one_hot(action, self.action_space),
        ))

    def _transition_batch(self, features: np.ndarray, *, head: str, with_hazard=False):
        """One causal successor contract for planning and factual scoring."""
        if head not in ("full", "linear"):
            raise ValueError(f"unknown dynamics head: {head!r}")
        full = self.model.predict(features) if with_hazard or head == "full" else None
        prediction = full if head == "full" else self.model._linear(features)
        # Constrain only simulated movement. Raw facts, including the targets
        # for learning a new range of motion, never go through this projection.
        bound = np.where(self._step_extent > 0., self._step_extent, np.inf)
        delta = np.clip(prediction[:, :self.obs_dim], -bound, bound)
        successor = features[:, :self.obs_dim] + delta
        hazard = np.clip(full[:, self.obs_dim], 0., 2.) if with_hazard else None
        return successor, hazard

    def forecast(self, snapshot, action, *, targets=None, horizon=1, head="full"):
        """Read a one-step observation forecast without consuming RNG or training."""
        actions = one_step_actions(self.action_space, action, horizon)
        obs = np.asarray([snapshot.core[str(i)] for i in range(self.obs_dim)])
        features = np.stack([self.features(obs, a) for a in actions])
        successors, _ = self._transition_batch(features, head=head)
        future = successors.mean(axis=0)
        values = {f"core:{i}": float(value) for i, value in enumerate(future)}
        values["core:observation"] = future
        return values if targets is None else {target: values[target] for target in targets}

    def choose_action(self, obs: np.ndarray, *, explore: bool = True,
                      epsilon: float = 0.0, horizon: int | None = None, rng=None) -> int:
        rng = self.rng if rng is None else rng
        if not self.model.ready or (explore and rng.rand() < epsilon):
            return int(self.action_space[rng.randint(len(self.action_space))])
        if horizon is None:
            horizon = self.plan_horizon
        horizon = max(int(horizon), 1)
        sequences = [(int(a),) for a in self.action_space]
        for _ in range(1, horizon):
            sequences = [seq + (int(a),) for seq in sequences
                         for a in self.action_space]
        actions0 = sorted({seq[0] for seq in sequences})
        # Evaluate first-action branches by rolling each sequence with the
        # learned dynamics and minimizing predicted discounted hazard.
        best_action = actions0[0]
        best_score = float("inf")
        cur_all = np.repeat(np.asarray(obs, dtype=float)[None, :], len(sequences), axis=0)
        risk = np.zeros(len(sequences), dtype=float)
        for depth in range(horizon):
            actions = np.asarray([seq[depth] for seq in sequences], dtype=int)
            feats = np.empty((len(sequences), self.input_dim), dtype=float)
            for index, action in enumerate(actions):
                feats[index] = self.features(cur_all[index], int(action))
            # Only the predicted state changes. The task objective, learned
            # hazard and branch budget stay identical across both readouts.
            cur_all, hazard = self._transition_batch(
                feats, head="linear" if self.linear_dynamics else "full", with_hazard=True,
            )
            risk += (0.6 ** depth) * hazard
        first = np.asarray([seq[0] for seq in sequences], dtype=int)
        for action in actions0:
            mask = first == action
            score = float(np.min(risk[mask])) if np.any(mask) else float("inf")
            if score < best_score:
                best_score = score
                best_action = action
        return int(best_action)

    def begin_episode(self) -> None:
        self.pending_episode = []

    def observe_step(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        *,
        pain: float,
        dopamine: float,
        step: int,
        operations: tuple[InternalOperation, ...] = (),
    ) -> None:
        before = np.asarray(obs, dtype=float).reshape(self.obs_dim).copy()
        after = np.asarray(next_obs, dtype=float).reshape(self.obs_dim).copy()
        if not np.isfinite(before).all() or not np.isfinite(after).all():
            raise ValueError("transition observations must be finite")
        self._step_extent = np.maximum(self._step_extent, np.abs(after - before))
        self.pending_episode.append(TrainingFrame(
            obs=before,
            action=int(action),
            next_obs=after,
            pain=float(pain),
            dopamine=float(dopamine),
            episode=self.episodes,
            step=int(step),
            operations=operations,
        ))

    def end_episode(self, *, gamma: float = 0.85) -> None:
        if not self.pending_episode:
            return
        frames = self.pending_episode
        running = 0.0
        for frame in reversed(frames):
            running = max(frame.pain, gamma * running)
            frame.hazard = float(running)
        self.replay.extend(frames)
        if self.update_mode == "online":
            features = np.stack([
                self.features(frame.obs, frame.action) for frame in frames
            ])
            targets = np.stack([
                np.concatenate((
                    frame.next_obs - frame.obs,
                    np.asarray([frame.hazard]),
                ))
                for frame in frames
            ])
            self.model.enqueue_labeled(features, targets)
        self.pending_episode = []
        self.episodes += 1

    def learn_if_ready(self, min_frames: int = 32) -> bool:
        if self.update_mode == "online":
            return False
        if len(self.replay) < min_frames:
            return False
        frames = list(self.replay)
        features = np.stack([
            self.features(frame.obs, frame.action) for frame in frames
        ])
        targets = np.stack([
            np.concatenate((
                frame.next_obs - frame.obs,
                np.asarray([frame.hazard]),
            ))
            for frame in frames
        ])
        self.model.learn(features, targets)
        self.learn_updates += 1
        return True

    def _online_update(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        *,
        pain: float,
        done: bool,
        gamma: float,
    ) -> None:
        if self.update_mode != "online":
            return
        if self.model.step():
            self.online_updates += 1

    def train(
        self,
        env,
        *,
        total_frames: int = 5000,
        runtime: SelfInterfaceRuntime | None = None,
        fit_every: int = 500,
        gamma: float = 0.85,
        seed: int = 0,
        max_episode_steps: int = 500,
    ) -> dict[str, Any]:
        runtime = runtime or SelfInterfaceRuntime()
        if int(fit_every) < 1:
            raise ValueError("fit_every must be positive")
        self.linear_dynamics = False
        obs = _reset_env(env)
        if obs.size != self.obs_dim:
            raise ValueError("observation dimension mismatch")
        frame_count = 0
        episode = 0
        step_in_episode = 0
        next_update_at = int(fit_every)
        episode_rows: list[dict[str, float]] = []

        def sync_policy():
            runtime.policy_component.sync(
                ready=self.model.ready,
                updates=int(getattr(self.model, "updates", self.learn_updates)),
            )

        sync_policy()
        while frame_count < int(total_frames):
            # Recheck live permission at the point of use, including revocation
            # between the previous internal decision and this external action.
            self.linear_dynamics = runtime.linear_dynamics
            eps = max(0.05, 0.25 * (0.65 ** (frame_count // 500)))
            action = self.choose_action(
                obs, explore=True, epsilon=eps,
            )
            before = runtime.begin(
                obs, planned_action=action, predictor=self.forecast,
            )
            next_obs, reward, done = env.step(action)
            next_obs = np.asarray(next_obs, dtype=float).reshape(-1).copy()
            feedback = env.feedback() if hasattr(env, "feedback") else {}
            pain = float(feedback.get("pain", 0.0))
            dopamine = float(feedback.get("dopamine", 0.0))
            self._online_update(
                obs, action, next_obs,
                pain=pain, done=bool(done), gamma=gamma,
            )
            self.observe_step(
                obs, action, next_obs, pain=pain, dopamine=dopamine,
                step=step_in_episode, operations=runtime.operations,
            )
            frame_count += 1
            episode_end = bool(done or step_in_episode + 1 >= int(max_episode_steps))
            training_end = frame_count == int(total_frames)
            if episode_end or training_end:
                self.end_episode(gamma=gamma)
                if frame_count >= next_update_at or training_end:
                    self.learn_if_ready()
                    while next_update_at <= frame_count:
                        next_update_at += int(fit_every)
            # The model update is observable now. Feedback computed by finish
            # itself (e.g. the paired gain) first appears in the next decision.
            sync_policy()
            after = runtime.finish(next_obs, executed_action=action)
            runtime.record_step(
                episode=episode, step=step_in_episode, action=action,
                before=before, after=after, obs=obs, next_obs=next_obs,
                pain=pain, dopamine=dopamine, done=bool(done), seed=int(seed),
            )
            step_in_episode += 1
            episode_rows.append({
                "reward": float(reward),
                "pain": pain,
                "dopamine": dopamine,
            })
            if episode_end:
                runtime.end_episode("episode_end")
                episode += 1
                step_in_episode = 0
                if not training_end:
                    obs = _reset_env(env)
            elif training_end:
                runtime.end_episode("training_end")
            else:
                obs = next_obs
        self.linear_dynamics = runtime.linear_dynamics
        return {
            "frames": int(frame_count),
            "episodes": int(episode),
            "episode_rows": episode_rows,
            "runtime": runtime.summary(),
            "update_mode": self.update_mode,
            "online_updates": int(self.online_updates),
            "online_gradient_steps": int(
                getattr(self.model, "updates", 0)
                if self.update_mode == "online" else 0
            ),
        }

    def evaluate(
        self,
        env_factory: Callable[[int], Any],
        *,
        seeds: Sequence[int],
        max_steps: int = 500,
    ) -> dict[str, Any]:
        rows = []
        # A cold model still samples. Never seed decisions from the test world
        # or spend the controller's subsequent training draws on evaluation.
        options = {} if self.model.ready else {"rng": deepcopy(self.rng)}
        for env_seed in seeds:
            env = env_factory(int(env_seed))
            obs = _reset_env(env)
            steps = 0
            total_pain = 0.0
            total_dopamine = 0.0
            while steps < int(max_steps):
                action = self.choose_action(obs, explore=False, **options)
                obs, _reward, done = env.step(action)
                obs = np.asarray(obs, dtype=float).reshape(-1)
                feedback = env.feedback() if hasattr(env, "feedback") else {}
                total_pain += float(feedback.get("pain", 0.0))
                total_dopamine += float(feedback.get("dopamine", 0.0))
                steps += 1
                if done:
                    break
            rows.append({
                "seed": int(env_seed),
                "steps": int(steps),
                "passed": int(getattr(env, "passed", 0)),
                "pain": float(total_pain),
                "dopamine": float(total_dopamine),
            })
        steps = [row["steps"] for row in rows]
        passed = [row["passed"] for row in rows]
        return {
            "worlds": len(rows),
            "mean_steps": float(np.mean(steps)) if steps else 0.0,
            "median_steps": float(np.median(steps)) if steps else 0.0,
            "max_steps": int(max(steps)) if steps else 0,
            "mean_passed": float(np.mean(passed)) if passed else 0.0,
            "max_passed": int(max(passed)) if passed else 0,
            "rows": rows,
        }


OnlineFlappyController = OnlineSelfController
