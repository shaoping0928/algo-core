"""Opt-in unified self/state transition model.

The model keeps the system's own bounded node values in the same input/output
space as the task state:

    unified state = task state phi + every bound input node
    unified action = (task action, internal operation)
    prediction = next unified state

Task-state values keep their ``NodeBank`` slices; input nodes keep their stable
negative ids.  No task id, task-specific feature or separate internal/external
action clock is introduced.  All nodes and both action channels are consumed
and predicted by one transition model.

This module is experimental and opt-in.  It does not change default systems
unless a ``UnifiedSelfConfig`` is explicitly attached.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, replace
from math import isfinite, sqrt
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from ..arch.types import Signal, State
from .session import InternalOperation


def _finite_vector(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    return array


@dataclass(frozen=True)
class UnifiedSelfConfig:
    """Bounded settings for the multi-layer unified transition predictor."""

    hidden_dims: tuple[int, ...] = (32, 16)
    learning_rate: float = 0.01
    epochs: int = 120
    batch_size: int = 128
    weight_decay: float = 1e-4
    linear_ridge: float = 1.0
    capacity: int = 4096
    seed: int = 0
    # Internal-operation authority: off keeps the host policy unchanged.
    # shadow predicts a choice without changing the committed action.
    # live lets the unified model override the host policy after warmup.
    control_mode: str = "off"
    control_warmup: int = 64
    control_margin: float = 0.005

    def __post_init__(self) -> None:
        dims = tuple(self.hidden_dims)
        if any(type(dim) is not int or dim < 1 for dim in dims):
            raise ValueError("hidden_dims must contain positive integers")
        if type(self.learning_rate) not in (int, float) or not isfinite(
            float(self.learning_rate)
        ) or float(self.learning_rate) <= 0.0:
            raise ValueError("learning_rate must be positive and finite")
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(self.weight_decay) not in (int, float) or not isfinite(
            float(self.weight_decay)
        ) or float(self.weight_decay) < 0.0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if type(self.linear_ridge) not in (int, float) or not isfinite(
            float(self.linear_ridge)
        ) or float(self.linear_ridge) < 0.0:
            raise ValueError("linear_ridge must be finite and nonnegative")
        if type(self.capacity) is not int or self.capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.control_mode not in ("off", "shadow", "live"):
            raise ValueError("control_mode must be 'off', 'shadow' or 'live'")
        if type(self.control_warmup) is not int or self.control_warmup < 0:
            raise ValueError("control_warmup must be a nonnegative integer")
        if type(self.control_margin) not in (int, float) or not isfinite(
            float(self.control_margin)
        ) or float(self.control_margin) < 0.0:
            raise ValueError("control_margin must be finite and nonnegative")
        object.__setattr__(self, "hidden_dims", dims)
        object.__setattr__(self, "learning_rate", float(self.learning_rate))
        object.__setattr__(self, "weight_decay", float(self.weight_decay))
        object.__setattr__(self, "linear_ridge", float(self.linear_ridge))
        object.__setattr__(self, "control_margin", float(self.control_margin))

    def __setstate__(self, state) -> None:
        defaults = dict(
            hidden_dims=(32, 16), learning_rate=0.01, epochs=120,
            batch_size=128, weight_decay=1e-4, linear_ridge=1.0,
            capacity=4096, seed=0, control_mode="off",
            control_warmup=64, control_margin=0.005,
        )
        for key, value in defaults.items():
            state.setdefault(key, value)
        for key, value in state.items():
            object.__setattr__(self, key, value)


@dataclass(frozen=True)
class UnifiedTransition:
    """One factual unified transition used for fitting or held-out scoring."""

    state: State
    next_state: State
    external_action: int
    internal_action: str
    signal: Signal
    episode: int = 0
    step: int = 0
    operations: tuple[InternalOperation, ...] = ()

    @property
    def action_set(self) -> tuple[str, ...]:
        """Inputs are invocations, never their measured effect or later reward."""
        return tuple(dict.fromkeys((
            self.internal_action, *(o.action for o in self.operations if o.executed),
        )))


class UnifiedNodeGraph:
    """Flatten a ``NodeBank`` and all bound input nodes into one vector.

    Regular state nodes occupy ``[0, node_bank.dim)``.  Every input node
    (including nodes previously marked ``internal_only``) follows in the same
    order as ``node_bank.input_nodes``.  Encoding and decoding are exact, so
    one model input/output can contain both task and system variables.
    """

    def __init__(self, node_bank) -> None:
        self.node_bank = node_bank
        self.state_dim = int(node_bank.dim)
        self.input_nodes = tuple(getattr(node_bank, "input_nodes", ()))
        self.input_dim = len(self.input_nodes)
        self.dim = self.state_dim + self.input_dim
        self._input_ids = tuple(int(node.id) for node in self.input_nodes)
        self._input_names = tuple(str(node.name) for node in self.input_nodes)
        self._state_names = tuple(str(node.name) for node in node_bank.nodes)
        self._state_slices = {
            int(node.id): slice(int(node.start), int(node.stop))
            for node in node_bank.nodes
        }

    @property
    def names(self) -> tuple[str, ...]:
        return self._state_names + self._input_names

    @property
    def input_names(self) -> tuple[str, ...]:
        return self._input_names

    @property
    def state_names(self) -> tuple[str, ...]:
        return self._state_names

    def encode(self, state: State) -> np.ndarray:
        if not isinstance(state, State):
            raise TypeError("expected a State")
        if state.dim != self.state_dim:
            raise ValueError(
                "state dim %d does not match node bank dim %d"
                % (state.dim, self.state_dim)
            )
        values = _finite_vector(state.as_array(), "state")
        inputs = np.asarray(
            [state.node_values.get(node_id, 0.0) for node_id in self._input_ids],
            dtype=float,
        )
        if inputs.size != self.input_dim or not np.isfinite(inputs).all():
            raise ValueError("input node values must be finite")
        return np.concatenate((values, inputs), axis=0)

    def decode(self, values, template: State | None = None) -> State:
        flat = _finite_vector(values, "unified values")
        if flat.size != self.dim:
            raise ValueError(
                "unified vector size %d does not match graph dim %d"
                % (flat.size, self.dim)
            )
        vector = flat[:self.state_dim].copy()
        node_values = {
            node_id: float(flat[self.state_dim + offset])
            for offset, node_id in enumerate(self._input_ids)
        }
        if template is None:
            return State(vector, node_values=node_values)
        node_ids = template.node_ids.copy()
        observed_mask = template.observed_mask.copy()
        return State(
            vector,
            info=dict(template.info),
            node_ids=node_ids,
            observed_mask=observed_mask,
            node_values=node_values,
        )

    def split(self, values) -> tuple[np.ndarray, np.ndarray]:
        flat = _finite_vector(values, "unified values")
        if flat.size != self.dim:
            raise ValueError("unified vector width mismatch")
        return flat[:self.state_dim].copy(), flat[self.state_dim:].copy()


class LayeredTransitionPredictor:
    """Small deterministic tanh MLP trained by mini-batch Adam.

    The predictor supports one-shot batch ``fit`` and persistent per-step
    ``online_update`` calls.  It standardizes inputs and targets, uses a linear
    output and at least one tanh hidden layer, and exposes only finite float
    predictions.  It is intentionally compact so the controller can be used on
    CPU during a running host stream.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int] = (32, 16),
        *,
        learning_rate: float = 0.01,
        epochs: int = 120,
        batch_size: int = 128,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> None:
        if type(input_dim) is not int or input_dim < 1:
            raise ValueError("input_dim must be a positive integer")
        if type(output_dim) is not int or output_dim < 1:
            raise ValueError("output_dim must be a positive integer")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        if any(h < 1 for h in self.hidden_dims):
            raise ValueError("hidden layer sizes must be positive")
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.x_mean = np.zeros(self.input_dim, dtype=float)
        self.x_scale = np.ones(self.input_dim, dtype=float)
        self.y_mean = np.zeros(self.output_dim, dtype=float)
        self.y_scale = np.ones(self.output_dim, dtype=float)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.fitted_ = False
        self._online_steps = 0
        self._online_first_moments: list[np.ndarray] = []
        self._online_second_moments: list[np.ndarray] = []
        self._init_weights()
        self._reset_online_optimizer()

    def _dims(self) -> list[int]:
        return [self.input_dim, *self.hidden_dims, self.output_dim]

    def _init_weights(self) -> None:
        rng = np.random.RandomState(self.seed)
        dims = self._dims()
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            limit = sqrt(6.0 / max(1, fan_in + fan_out))
            self.weights.append(rng.uniform(-limit, limit, (fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out, dtype=float))

    def _reset_online_optimizer(self) -> None:
        params = list(self.weights) + list(self.biases)
        self._online_first_moments = [np.zeros_like(p) for p in params]
        self._online_second_moments = [np.zeros_like(p) for p in params]
        self._online_steps = 0

    def _scale_for(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        scale = np.where(std > 1e-6, std, 1.0)
        return mean, scale

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        activations = [x]
        current = x
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            pre = current @ weight + bias
            if index < len(self.weights) - 1:
                current = np.tanh(pre)
            else:
                current = pre
            activations.append(current)
        return current, activations

    def fit(self, inputs, targets) -> "LayeredTransitionPredictor":
        x = np.asarray(inputs, dtype=float)
        y = np.asarray(targets, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        if y.ndim == 1:
            y = y[None, :]
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("inputs and targets must be two-dimensional")
        if len(x) != len(y) or len(x) == 0:
            raise ValueError("inputs and targets must have equal nonzero length")
        if x.shape[1] != self.input_dim or y.shape[1] != self.output_dim:
            raise ValueError("input or target width does not match predictor")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("training arrays must be finite")
        self.x_mean, self.x_scale = self._scale_for(x)
        self.y_mean, self.y_scale = self._scale_for(y)
        xs = (x - self.x_mean) / self.x_scale
        ys = (y - self.y_mean) / self.y_scale
        self._init_weights()
        self._reset_online_optimizer()

        params = list(self.weights) + [b for b in self.biases]
        first_moments = [np.zeros_like(param) for param in params]
        second_moments = [np.zeros_like(param) for param in params]
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        rng = np.random.RandomState(self.seed + 1)
        step = 0
        count = len(xs)
        batch_size = min(max(self.batch_size, 1), count)
        for _epoch in range(self.epochs):
            order = rng.permutation(count)
            for start in range(0, count, batch_size):
                indices = order[start:start + batch_size]
                xb, yb = xs[indices], ys[indices]
                prediction, activations = self._forward(xb)
                delta = (2.0 / (len(xb) * self.output_dim)) * (
                    prediction - yb
                )
                weight_grads = [None] * len(self.weights)
                bias_grads = [None] * len(self.biases)
                for layer in range(len(self.weights) - 1, -1, -1):
                    previous = activations[layer]
                    weight_grads[layer] = previous.T @ delta
                    bias_grads[layer] = delta.sum(axis=0)
                    if layer:
                        delta = (
                            delta @ self.weights[layer].T
                        ) * (1.0 - previous * previous)
                step += 1
                params = list(self.weights) + list(self.biases)
                grads = list(weight_grads) + list(bias_grads)
                for index, (param, grad) in enumerate(zip(params, grads)):
                    if index < len(self.weights) and self.weight_decay:
                        grad = grad + self.weight_decay * param
                    first_moments[index] = (
                        beta1 * first_moments[index] + (1.0 - beta1) * grad
                    )
                    second_moments[index] = (
                        beta2 * second_moments[index] + (1.0 - beta2) * grad * grad
                    )
                    m_hat = first_moments[index] / (1.0 - beta1 ** step)
                    v_hat = second_moments[index] / (1.0 - beta2 ** step)
                    param -= self.learning_rate * m_hat / (
                        np.sqrt(v_hat) + epsilon
                    )
                self.weights = params[:len(self.weights)]
                self.biases = params[len(self.weights):]
        self.fitted_ = True
        return self

    def configure_online_normalization(
        self,
        x_mean,
        x_scale,
        y_mean,
        y_scale,
    ) -> None:
        """Set running input/target statistics for incremental updates."""
        values = []
        for raw, width, name in (
            (x_mean, self.input_dim, "x_mean"),
            (x_scale, self.input_dim, "x_scale"),
            (y_mean, self.output_dim, "y_mean"),
            (y_scale, self.output_dim, "y_scale"),
        ):
            array = np.asarray(raw, dtype=float).reshape(-1)
            if array.size != width:
                raise ValueError(f"{name} width does not match predictor")
            if not np.isfinite(array).all():
                raise ValueError(f"{name} must contain finite values")
            values.append(array.copy())
        x_mean_value, x_scale_value, y_mean_value, y_scale_value = values
        if np.any(x_scale_value <= 0.0) or np.any(y_scale_value <= 0.0):
            raise ValueError("normalization scales must be positive")
        self.x_mean = x_mean_value
        self.x_scale = x_scale_value
        self.y_mean = y_mean_value
        self.y_scale = y_scale_value

    def online_update(
        self,
        inputs,
        targets,
        *,
        learning_rate: float | None = None,
    ) -> float:
        """Apply one mini-batch Adam step without resetting learned weights."""
        x = np.asarray(inputs, dtype=float)
        y = np.asarray(targets, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        if y.ndim == 1:
            y = y[None, :]
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("inputs and targets must be two-dimensional")
        if len(x) != len(y) or len(x) == 0:
            raise ValueError("inputs and targets must have equal nonzero length")
        if x.shape[1] != self.input_dim or y.shape[1] != self.output_dim:
            raise ValueError("input or target width does not match predictor")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("online update data must be finite")
        lr = self.learning_rate if learning_rate is None else float(learning_rate)
        if not isfinite(lr) or lr <= 0.0:
            raise ValueError("learning_rate must be positive and finite")
        if (
            not hasattr(self, "_online_steps")
            or len(self._online_first_moments) != len(self.weights) + len(self.biases)
            or len(self._online_second_moments) != len(self.weights) + len(self.biases)
        ):
            self._reset_online_optimizer()

        xs = (x - self.x_mean) / self.x_scale
        ys = (y - self.y_mean) / self.y_scale
        prediction, activations = self._forward(xs)
        delta = (2.0 / (len(xs) * self.output_dim)) * (prediction - ys)
        weight_grads = [None] * len(self.weights)
        bias_grads = [None] * len(self.biases)
        for layer in range(len(self.weights) - 1, -1, -1):
            previous = activations[layer]
            weight_grads[layer] = previous.T @ delta
            bias_grads[layer] = delta.sum(axis=0)
            if layer:
                delta = (
                    delta @ self.weights[layer].T
                ) * (1.0 - previous * previous)
        self._online_steps += 1
        step = self._online_steps
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        params = list(self.weights) + list(self.biases)
        grads = list(weight_grads) + list(bias_grads)
        for index, (param, grad) in enumerate(zip(params, grads)):
            if index < len(self.weights) - 1 and self.weight_decay:
                grad = grad + self.weight_decay * param
            first = (
                beta1 * self._online_first_moments[index]
                + (1.0 - beta1) * grad
            )
            second = (
                beta2 * self._online_second_moments[index]
                + (1.0 - beta2) * grad * grad
            )
            self._online_first_moments[index] = first
            self._online_second_moments[index] = second
            m_hat = first / (1.0 - beta1 ** step)
            v_hat = second / (1.0 - beta2 ** step)
            param -= lr * m_hat / (np.sqrt(v_hat) + epsilon)
        self.weights = params[:len(self.weights)]
        self.biases = params[len(self.weights):]
        self.fitted_ = True
        return float(np.mean((prediction - ys) ** 2))

    def predict(self, inputs) -> np.ndarray:
        x = np.asarray(inputs, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError("input shape does not match predictor")
        if not np.isfinite(x).all():
            raise ValueError("prediction inputs must be finite")
        if not self.fitted_:
            return np.zeros((len(x), self.output_dim), dtype=float)
        scaled = (x - self.x_mean) / self.x_scale
        out, _ = self._forward(scaled)
        return out * self.y_scale + self.y_mean

    def score(self, inputs, targets) -> float:
        x = np.asarray(inputs, dtype=float)
        y = np.asarray(targets, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        if y.ndim == 1:
            y = y[None, :]
        if len(x) != len(y) or x.shape[1] != self.input_dim or y.shape[1] != self.output_dim:
            raise ValueError("input or target shape does not match predictor")
        error = self.predict(x) - y
        return float(np.mean(error * error))


class UnifiedSelfModel:
    """One transition model over task state and system input nodes.

    ``external_action`` is the host's task action.  ``internal_action`` is a
    finite named operation on the system itself.  Both condition the same
    next-unified-state prediction.  ``"none"`` is always accepted to represent
    a step without an internal operation.
    """

    GRAPH_ACTIONS = ("graph.bind", "graph.unbind", "graph.update")

    def __init__(
        self,
        node_bank,
        edge_bank=None,
        external_actions: Sequence[int] = (),
        internal_actions: Sequence[str] = (),
        config: UnifiedSelfConfig | None = None,
    ) -> None:
        self.graph = UnifiedNodeGraph(node_bank)
        self.edge_bank = edge_bank
        self.external_actions = tuple(int(a) for a in external_actions)
        if len(set(self.external_actions)) != len(self.external_actions):
            raise ValueError("external actions must be distinct")
        names = tuple(str(name) for name in internal_actions)
        if any(not name for name in names):
            raise ValueError("internal action names must be nonempty")
        if len(set(names)) != len(names):
            raise ValueError("internal actions must be distinct")
        if "none" not in names:
            names = (*names, "none")
        self.internal_actions = names
        self.config = config or UnifiedSelfConfig()
        self._replay: deque[UnifiedTransition] = deque(maxlen=self.config.capacity)
        self.predictor: LayeredTransitionPredictor | None = None
        self.linear_weights: np.ndarray | None = None
        self.linear_mean_x: np.ndarray | None = None
        self.linear_scale_x: np.ndarray | None = None
        self.linear_mean_y: np.ndarray | None = None
        self.count = 0
        self.fitted = False

    def __setstate__(self, state) -> None:
        self.__dict__.update(state)
        # Checkpoints predating isolated replay stored the deque under 'replay'.
        legacy = self.__dict__.pop("replay", None)
        if "_replay" not in self.__dict__:
            self._replay = deque(legacy or (), maxlen=self.config.capacity)
        self.__dict__.setdefault("predictor", None)
        self.__dict__.setdefault("linear_weights", None)
        self.__dict__.setdefault("linear_mean_x", None)
        self.__dict__.setdefault("linear_scale_x", None)
        self.__dict__.setdefault("linear_mean_y", None)
        self.__dict__.setdefault("count", len(self._replay))
        self.__dict__.setdefault("fitted", self.predictor is not None)

    @property
    def replay(self) -> deque[UnifiedTransition]:
        """Return a detached snapshot, including the mutable states and metadata."""
        return deepcopy(self._replay)

    # ---- action encoding -------------------------------------------------
    def _external_index(self, action: int) -> int:
        action = int(action)
        try:
            return self.external_actions.index(action)
        except ValueError as exc:
            raise ValueError(f"unknown external action: {action!r}") from exc

    def _internal_index(self, action: str | None) -> int:
        name = "none" if action is None else str(action)
        try:
            return self.internal_actions.index(name)
        except ValueError as exc:
            raise ValueError(f"unknown internal action: {name!r}") from exc

    def validate_program_actions(self, proposals, components, updates, edits) -> None:
        """Check the live batch before a component or graph can change.

        The controller rejects unregistered operations without invoking them.
        A registered program binding can itself emit any supported graph edit.
        """
        if updates:
            self._internal_index("graph.update")
        for edit in edits:
            self._internal_index(f"graph.{edit['op']}")
        if components is not None and proposals:
            registered = components.actions
            for proposal in proposals:
                name = f"{proposal['component']}.{proposal['operation']}"
                if name in registered:
                    self._internal_index(name)
                    if components.action_program(name) is not None:
                        for action in self.GRAPH_ACTIONS:
                            self._internal_index(action)

    def action_onehot(
        self, external_action: int, internal_action: str | tuple[str, ...] | None,
    ) -> np.ndarray:
        """One external choice and a multi-hot set of co-executed operations."""
        external = np.zeros(len(self.external_actions), dtype=float)
        internal = np.zeros(len(self.internal_actions), dtype=float)
        external[self._external_index(external_action)] = 1.0
        names = internal_action if isinstance(internal_action, tuple) else (internal_action,)
        for name in names or ("none",):
            internal[self._internal_index(name)] = 1.0
        return np.concatenate((external, internal), axis=0)

    def _features(self, state: State, external_action: int,
                  internal_action: str | tuple[str, ...] | None) -> np.ndarray:
        values = self.graph.encode(state)
        return np.concatenate(
            (values, self.action_onehot(external_action, internal_action)),
            axis=0,
        )

    # ---- data ------------------------------------------------------------
    def observe(
        self,
        state: State,
        external_action: int,
        internal_action: str | None,
        next_state: State,
        *,
        signal: Signal | None = None,
        episode: int = 0,
        step: int = 0,
        operations: Sequence[InternalOperation] = (),
    ) -> UnifiedTransition:
        self._external_index(external_action)
        operations = tuple(operations)
        invoked = [op.action for op in operations if op.executed]
        for name in invoked:
            self._internal_index(name)
        internal_name = "none" if internal_action is None else str(internal_action)
        if internal_name == "none" and invoked:
            internal_name = invoked[0]
        self._internal_index(internal_name)
        self.graph.encode(state)
        self.graph.encode(next_state)
        record = UnifiedTransition(
            state=deepcopy(state),
            next_state=deepcopy(next_state),
            external_action=int(external_action),
            internal_action=internal_name,
            signal=deepcopy(signal) if signal is not None else Signal(),
            episode=int(episode),
            step=int(step),
            operations=operations,
        )
        self._replay.append(record)
        self.count += 1
        return deepcopy(record)

    def reset(self) -> None:
        self._replay.clear()
        self.predictor = None
        self.linear_weights = None
        self.linear_mean_x = None
        self.linear_scale_x = None
        self.linear_mean_y = None
        self.count = 0
        self.fitted = False

    def set_control_mode(self, mode: str) -> None:
        if mode not in ("off", "shadow", "live"):
            raise ValueError("control_mode must be 'off', 'shadow' or 'live'")
        self.config = replace(self.config, control_mode=mode)

    def ready(self) -> bool:
        """Whether enough factual replay supports a counterfactual choice."""
        return bool(
            self.fitted
            and self.predictor is not None
            and len(self._replay) >= self.config.control_warmup
        )

    def _fit_linear_skip(self, features: np.ndarray, target: np.ndarray) -> np.ndarray:
        mean_x = features.mean(axis=0)
        std_x = features.std(axis=0)
        scale_x = np.where(std_x > 1e-6, std_x, 1.0)
        normalized = (features - mean_x) / scale_x
        mean_y = target.mean(axis=0)
        centered = target - mean_y
        gram = normalized.T @ normalized
        gram += max(self.config.linear_ridge, 1e-8) * np.eye(gram.shape[0])
        weights = np.linalg.solve(gram, normalized.T @ centered)
        self.linear_mean_x = mean_x
        self.linear_scale_x = scale_x
        self.linear_mean_y = mean_y
        self.linear_weights = weights
        return normalized @ weights + mean_y

    def _linear_skip(self, features: np.ndarray) -> np.ndarray:
        if self.linear_weights is None:
            return np.zeros((len(features), self.graph.dim), dtype=float)
        normalized = (
            features - self.linear_mean_x
        ) / self.linear_scale_x
        return normalized @ self.linear_weights + self.linear_mean_y

    def fit(self, rows: Iterable[UnifiedTransition] | None = None) -> "UnifiedSelfModel":
        data = list(self._replay if rows is None else rows)
        if not data:
            return self
        features = np.stack([
            self._features(
                row.state, row.external_action, row.action_set,
            )
            for row in data
        ])
        current = np.stack([self.graph.encode(row.state) for row in data])
        actual = np.stack([self.graph.encode(row.next_state) for row in data])
        if not (np.isfinite(features).all() and np.isfinite(actual).all()):
            raise ValueError("unified transition data must be finite")
        target = actual - current
        linear = self._fit_linear_skip(features, target)
        residual = target - linear
        self.predictor = LayeredTransitionPredictor(
            features.shape[1],
            target.shape[1],
            self.config.hidden_dims,
            learning_rate=self.config.learning_rate,
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            weight_decay=self.config.weight_decay,
            seed=self.config.seed,
        )
        self.predictor.fit(features, residual)
        self.fitted = True
        return self

    # ---- prediction ------------------------------------------------------
    def predict_values(
        self, state: State, external_action: int, internal_action: str | tuple[str, ...] | None,
    ) -> np.ndarray:
        current = self.graph.encode(state)
        if self.predictor is None or not self.fitted:
            return current
        features = self._features(state, external_action, internal_action)[None, :]
        delta = self._linear_skip(features)[0] + self.predictor.predict(features)[0]
        result = current + delta
        if not np.isfinite(result).all():
            raise ValueError("unified prediction is non-finite")
        return result

    def predict(
        self, state: State, external_action: int, internal_action: str | tuple[str, ...] | None,
    ) -> State:
        return self.graph.decode(
            self.predict_values(state, external_action, internal_action),
            template=state,
        )

    def predict_counterfactuals(
        self,
        state: State,
        external_action: int,
        internal_actions: Sequence[str] | None = None,
    ) -> dict[str, State]:
        choices = self.internal_actions if internal_actions is None else tuple(internal_actions)
        result = {}
        for action in choices:
            result[action] = self.predict(state, external_action, action)
        return result

    def choose_internal_action(
        self,
        state: State,
        external_action: int,
        candidates: Sequence[str],
        *,
        utility: Callable[[State], float],
        costs: Mapping[str, float] | Callable[[str], float] | None = None,
        candidate_states: Mapping[str, State] | None = None,
    ) -> dict:
        """Rank internal operations by predicted state utility minus cost.

        ``utility`` is supplied by the caller/objective and receives the
        predicted unified state.  This keeps task objectives out of the
        transition model while allowing one model to evaluate self operations.
        ``candidate_states`` may supply an action-specific pre-action state
        (for example, a proposal reading that differs by candidate).
        """
        choices = tuple(candidates)
        if not choices:
            raise ValueError("at least one internal action is required")
        if len(set(choices)) != len(choices):
            raise ValueError("candidate internal actions must be distinct")
        def cost_of(name: str) -> float:
            if costs is None:
                return 0.0
            value = costs(name) if callable(costs) else costs.get(name, 0.0)
            value = float(value)
            if not isfinite(value):
                raise ValueError("internal action cost must be finite")
            return value

        scores: dict[str, float] = {}
        predictions: dict[str, State] = {}
        for name in choices:
            input_state = state if candidate_states is None else candidate_states.get(name, state)
            predicted = self.predict(input_state, external_action, name)
            value = float(utility(predicted))
            if not isfinite(value):
                raise ValueError("utility must return a finite value")
            predictions[name] = predicted
            scores[name] = value - cost_of(name)
        best = max(choices, key=lambda name: scores[name])
        return {
            "action": best,
            "scores": scores,
            "predictions": predictions,
        }

    # ---- diagnostics -----------------------------------------------------
    def evaluate(self, rows: Iterable[UnifiedTransition] | None = None) -> dict:
        data = list(self._replay if rows is None else rows)
        if not data:
            return {"count": 0, "fitted": bool(self.fitted)}
        predicted_values = []
        current_values = []
        actual_values = []
        for row in data:
            current_values.append(self.graph.encode(row.state))
            actual_values.append(self.graph.encode(row.next_state))
            predicted_values.append(self.predict_values(
                row.state, row.external_action, row.action_set,
            ))
        predicted = np.stack(predicted_values)
        current = np.stack(current_values)
        actual = np.stack(actual_values)
        state_dim = self.graph.state_dim

        def mae(left: np.ndarray, right: np.ndarray, start: int, stop: int) -> float:
            if stop <= start:
                return 0.0
            return float(np.mean(np.abs(left[:, start:stop] - right[:, start:stop])))

        return {
            "count": len(data),
            "fitted": bool(self.fitted),
            "state_mae": mae(predicted, actual, 0, state_dim),
            "input_mae": mae(predicted, actual, state_dim, self.graph.dim),
            "all_mae": mae(predicted, actual, 0, self.graph.dim),
            "state_baseline_mae": mae(current, actual, 0, state_dim),
            "input_baseline_mae": mae(current, actual, state_dim, self.graph.dim),
            "all_baseline_mae": mae(current, actual, 0, self.graph.dim),
        }
