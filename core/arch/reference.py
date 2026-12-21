"""A minimal reference stack for the architecture layer.

These implementations are deliberately simple: they exist to make the loop
runnable and the contracts testable, not to compete with the research stack.
The world model is a ridge one-step predictor over the shared state, the value
model is a Monte-Carlo regression over the same state, and the planner is a
short exhaustive rollout against the scalar objective.
"""
from __future__ import annotations

import itertools
from collections import deque
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from .local_value import design_key, fit_local_residuals

from .types import (
    Plan, Signal, State, StateTransition, Transition, advance_action_history,
)


class IdentityEncoder:
    """State = observation.  A valid encoder with no learned content."""

    def __init__(self, obs_dim: int):
        self.obs_dim = int(obs_dim)

    @property
    def dim(self) -> int:
        return self.obs_dim

    def reset(self) -> None:
        pass

    def encode(self, obs: np.ndarray, history: np.ndarray) -> State:
        return State(np.asarray(obs, dtype=float).reshape(-1))

    def observe(self, transition: Transition) -> None:
        pass

    def fit(self, transitions: Sequence[Transition]) -> None:
        pass


class NullMemory:
    """No working memory: the belief channel has width zero."""

    @property
    def dim(self) -> int:
        return 0

    def reset(self) -> None:
        pass

    def update(self, obs: np.ndarray, signal: Signal | None = None) -> None:
        pass

    def vector(self) -> np.ndarray:
        return np.zeros(0, dtype=float)


class BeliefFilter:
    """Alpha-beta working memory: model prediction blended with the difference.

    The observed part is differentiated to get an observation-based latent
    estimate (``gain`` is the inverse time step), and the world model predicts
    the next latent; ``alpha`` blends the two.  Unlike a plain window, the
    latent is a state variable the world model carries forward.
    """

    def __init__(self, obs_dim: int, latent_dim: int, gain: float = 1.0,
                 alpha: float = 0.5, observed_mask=None):
        self.obs_dim = int(obs_dim)
        self.latent_dim = int(latent_dim)
        self.gain = float(gain)
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.observed_mask = (
            None
            if observed_mask is None
            else np.asarray(observed_mask, dtype=bool).reshape(-1)
        )
        if self.observed_mask is not None:
            if self.observed_mask.size != self.obs_dim + self.latent_dim:
                raise ValueError(
                    "observed_mask must cover the full observed + latent state"
                )
            if int(self.observed_mask.sum()) != self.obs_dim:
                raise ValueError(
                    "observed_mask count must match obs_dim"
                )
            if int((~self.observed_mask).sum()) != self.latent_dim:
                raise ValueError(
                    "observed_mask latent count must match latent_dim"
                )
        self.belief = np.zeros(self.latent_dim, dtype=float)
        self.prev_obs = None

    @property
    def dim(self) -> int:
        return self.latent_dim

    def reset(self) -> None:
        self.belief = np.zeros(self.latent_dim, dtype=float)
        self.prev_obs = None

    def _observed(self, values: np.ndarray, mask=None) -> np.ndarray:
        values = np.asarray(values, dtype=float).reshape(-1)
        if mask is not None:
            if values.size == mask.size:
                return values[mask]
            if values.size == int(mask.sum()):
                return values
            raise ValueError(
                "observed values size %d does not match mask"
                % values.size
            )
        return values[:self.obs_dim]

    def update(self, obs: np.ndarray, signal: Signal | None = None) -> None:
        observed = self._observed(obs, self.observed_mask)
        if self.prev_obs is None or self.prev_obs.size != observed.size:
            self.prev_obs = observed.copy()

    def vector(self) -> np.ndarray:
        return self.belief.copy()

    def correct(self, predicted_state: State, actual_obs: np.ndarray) -> None:
        predicted = predicted_state.as_array()
        mask = (
            predicted_state.observed_mask
            if predicted_state.observed_mask.size
            else self.observed_mask
        )
        if mask is not None:
            if mask.size != predicted.size:
                raise ValueError(
                    "observed_mask must cover the predicted state"
                )
            latent_indices = np.flatnonzero(~mask)
            predicted_latent = predicted[latent_indices]
        else:
            latent_indices = np.arange(
                self.obs_dim, self.obs_dim + self.latent_dim,
            )
            predicted_latent = predicted[latent_indices]
        actual_observed = self._observed(actual_obs, mask)
        if actual_observed.size != self.obs_dim:
            raise ValueError(
                "observed values size %d does not match obs_dim %d"
                % (actual_observed.size, self.obs_dim)
            )
        if predicted_latent.size != self.latent_dim:
            raise ValueError(
                "predicted latent size %d does not match latent_dim %d"
                % (predicted_latent.size, self.latent_dim)
            )
        if self.prev_obs is None or self.prev_obs.size != actual_observed.size:
            self.prev_obs = actual_observed.copy()
        observed_change = (
            actual_observed - self.prev_obs
        ) * self.gain
        if self.latent_dim == self.obs_dim:
            observed_latent = observed_change
        elif self.latent_dim == 1:
            observed_latent = np.asarray([float(np.mean(observed_change))])
        else:
            observed_latent = np.resize(observed_change, self.latent_dim)
        self.belief = (
            (1.0 - self.alpha) * predicted_latent
            + self.alpha * observed_latent
        )
        self.prev_obs = actual_observed.copy()


class WindowMemory:
    """The last ``history`` observations, newest first, zero padded."""

    def __init__(self, obs_dim: int, history: int = 2):
        self.obs_dim = int(obs_dim)
        self.history = max(int(history), 1)
        self.frames = deque(maxlen=self.history)

    @property
    def dim(self) -> int:
        return self.obs_dim * self.history

    def reset(self) -> None:
        self.frames.clear()

    def update(self, obs: np.ndarray, signal: Signal | None = None) -> None:
        self.frames.append(np.asarray(obs, dtype=float).reshape(-1).copy())

    def advance_window(self, memory, next_obs):
        """Shift each simulated branch without writing the real deque."""
        return np.column_stack((next_obs, memory[:, :-self.obs_dim]))

    def vector(self) -> np.ndarray:
        parts = list(reversed(self.frames))
        while len(parts) < self.history:
            parts.append(np.zeros(self.obs_dim, dtype=float))
        return np.concatenate(parts).astype(float)


class CircuitMemory:
    """Dynamical RC integrator/differentiator working memory over observations.

    Ported from ``core.legacy.memory.circuit_field.ElectronicCircuitNodeField``
    into the ``Memory`` protocol: maintains a fast capacitor potential ``v_cap``,
    a slow low-pass integrator ``v_int``, and a high-pass differentiator
    ``v_diff = v_cap - v_int`` (onset / acceleration / surprise).
    """

    def __init__(
        self,
        obs_dim: int,
        *,
        dt: float = 0.25,
        resistance: float = 4.0,
        capacitance: float = 2.5,
        alpha_int: float = 0.12,
        include_cap: bool = False,
        include_int: bool = True,
        include_diff: bool = True,
    ):
        self.obs_dim = max(int(obs_dim), 1)
        self.dt = float(dt)
        self.resistance = max(float(resistance), 1e-6)
        self.capacitance = max(float(capacitance), 1e-6)
        self.alpha_int = float(np.clip(alpha_int, 1e-4, 1.0))
        self.include_cap = bool(include_cap)
        self.include_int = bool(include_int)
        self.include_diff = bool(include_diff)
        if not (self.include_cap or self.include_int or self.include_diff):
            raise ValueError("at least one circuit channel must be enabled")
        self.v_cap = np.zeros(self.obs_dim, dtype=float)
        self.v_int = np.zeros(self.obs_dim, dtype=float)
        self._initialized = False

    @property
    def dim(self) -> int:
        channels = (
            int(self.include_cap)
            + int(self.include_int)
            + int(self.include_diff)
        )
        return self.obs_dim * channels

    def reset(self) -> None:
        self.v_cap.fill(0.0)
        self.v_int.fill(0.0)
        self._initialized = False

    def restore(self, cap, integral) -> None:
        """Resume an already observed prefix without integrating its last frame twice."""
        if np.shape(cap) != self.v_cap.shape or np.shape(integral) != self.v_int.shape:
            raise ValueError("circuit memory width changed")
        self.v_cap[:] = cap
        self.v_int[:] = integral
        self._initialized = True

    def update(self, obs: np.ndarray, signal: Signal | None = None) -> None:
        del signal
        x = np.asarray(obs, dtype=float).reshape(-1)
        if x.size != self.obs_dim:
            raise ValueError(
                f"CircuitMemory expected obs_dim={self.obs_dim}, got {x.size}"
            )
        if not self._initialized:
            self.v_cap[:] = x
            self.v_int[:] = x
            self._initialized = True
            return
        leak = float(np.clip(
            self.dt / (self.resistance * self.capacitance), 1e-4, 1.0,
        ))
        self.v_cap = (1.0 - leak) * self.v_cap + leak * x
        self.v_int = (
            (1.0 - self.alpha_int) * self.v_int
            + self.alpha_int * self.v_cap
        )

    def vector(self) -> np.ndarray:
        parts = []
        if self.include_cap:
            parts.append(self.v_cap.copy())
        if self.include_int:
            parts.append(self.v_int.copy())
        if self.include_diff:
            parts.append(self.v_cap - self.v_int)
        return np.concatenate(parts).astype(float)

    def step_batch(
        self, mem_batch: np.ndarray, next_obs_batch: np.ndarray,
    ) -> np.ndarray:
        """Advance batched memory vectors deterministically from predicted ``next_obs``."""
        mem_batch = np.asarray(mem_batch, dtype=float)
        next_obs_batch = np.asarray(next_obs_batch, dtype=float)
        d = self.obs_dim
        if self.include_cap:
            v_cap = mem_batch[:, :d]
            v_int = mem_batch[:, d:2 * d] if self.include_int else v_cap
        elif self.include_int and self.include_diff:
            v_int = mem_batch[:, :d]
            v_cap = v_int + mem_batch[:, d:2 * d]
        else:
            return mem_batch.copy()
        leak = float(np.clip(
            self.dt / (self.resistance * self.capacitance), 1e-4, 1.0,
        ))
        next_v_cap = (1.0 - leak) * v_cap + leak * next_obs_batch
        next_v_int = (1.0 - self.alpha_int) * v_int + self.alpha_int * next_v_cap
        parts = []
        if self.include_cap:
            parts.append(next_v_cap)
        if self.include_int:
            parts.append(next_v_int)
        if self.include_diff:
            parts.append(next_v_cap - next_v_int)
        return np.concatenate(parts, axis=1)


def _eval_q_values(value, state: State, history: np.ndarray | None = None) -> np.ndarray:
    """Query Q values, passing history only when the value model consumes it."""
    if getattr(value, "history_dim", 0) > 0:
        return np.asarray(value.q_values(state, history=history), dtype=float)
    return np.asarray(value.q_values(state), dtype=float)


def _eval_intensities(value, state: State, history: np.ndarray | None = None) -> Tuple[float, float]:
    """Query (pain, value), passing history only when the value model consumes it."""
    if getattr(value, "history_dim", 0) > 0:
        return value.intensities(state, history=history)
    return value.intensities(state)


class ResidualBias:
    """One transient offset per observed channel, based on actual steps only."""

    def __init__(self, width: int):
        self.offset = np.zeros(width, dtype=float)
        self.previous = np.zeros(width, dtype=float)

    def reset(self):
        self.offset.fill(0.)
        self.previous.fill(0.)

    def observe(self, actual, prediction):
        # Recover the innovation of the uncorrected model. Otherwise a
        # successful correction would cancel itself on the next step.
        raw = np.asarray(actual) - np.asarray(prediction) + self.offset
        same = (np.sign(raw) == np.sign(self.previous))
        stable = np.abs(raw - self.previous) < .1 * np.abs(raw)
        self.offset[:] = np.where(same & stable, raw, 0.)
        self.previous[:] = raw
        return raw

    def apply(self, prediction):
        prediction[:, :len(self.offset)] += self.offset
        return prediction


class RidgeWorldModel:
    """One-step least-squares predictor over ``[state, action one-hot, history, 1]``."""

    def __init__(
        self,
        state_dim: int,
        action_space: Sequence[int],
        ridge: float = 1e-6,
        outcomes: bool = False,
        outcome_ridge: float = 1e-3,
        positive_weight: float = 5.0,
        history_dim: int = 0,
        select_history: bool = True,
        drop_terminal: bool = False,
        robust_mad: float = 0.0,
        obs_dim: int | None = None,
        memory_step_fn=None,
        use_gpu: bool = False,
        gpu_min_batch: int = 1024,
        residual_width: int = 0,
        transition_patches: bool = False,
        outcome_rule_kb: bool = False,
    ):
        self._state_dim = int(state_dim)
        if not 0 <= residual_width <= (obs_dim or state_dim):
            raise ValueError("residual_width must fit the observed state")
        self.residual_bias = ResidualBias(residual_width) if residual_width else None
        self.rule_bank = None
        self.include_memory_features = False
        self.concept_growth = False
        self.concept_lag = 0  # Number of past frames, excluding the current observation.
        self.concepts = None
        self.retained = None
        self.transition_patches = transition_patches
        self.patches = None
        self.action_space = tuple(int(a) for a in action_space)
        self.history_dim = max(int(history_dim), 0)
        self.active_history_dim = self.history_dim
        self.select_history = bool(select_history)
        self.drop_terminal = bool(drop_terminal)
        self.robust_mad = float(robust_mad)
        self.obs_dim = (
            int(obs_dim)
            if obs_dim is not None and 0 < int(obs_dim) < self._state_dim
            else None
        )
        self.memory_step_fn = memory_step_fn if self.obs_dim is not None else None
        self.ridge = float(ridge)
        self.outcomes = bool(outcomes)
        self.outcome_rule_kb = bool(outcome_rule_kb)
        self._outcome_kb = None
        self.outcome_ridge = float(outcome_ridge)
        self.positive_weight = float(positive_weight)
        self.weights = None
        self.signal_weights = None
        self.signal_reference = None
        self.signal_version = 0
        self.use_gpu = bool(use_gpu)
        self.gpu_min_batch = max(int(gpu_min_batch), 1)
        if self.use_gpu:
            from .node_circuit import _load_opencl_accelerator
            self.gpu = _load_opencl_accelerator()
        else:
            self.gpu = None

    def __copy__(self):
        """A same-process planning view shares GPU resources and graph bindings."""
        view = object.__new__(type(self))
        view.__dict__.update(self.__dict__)
        return view

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["gpu"] = None
        if self.rule_bank is not None:
            state["_rule_graph"] = self.rule_bank.association_graph
        return state

    def __setstate__(self, state: dict) -> None:
        graph = state.pop("_rule_graph", None)
        self.__dict__.update(state)
        if graph is not None:
            self.rule_bank.restore_associations(graph)
        self.__dict__.setdefault("residual_bias", None)
        self.__dict__.setdefault("rule_bank", None)
        self.__dict__.setdefault("signal_reference", None)
        self.__dict__.setdefault("signal_version", 0)
        self.__dict__.setdefault("include_memory_features", False)
        self.__dict__.setdefault("concept_growth", False)
        self.__dict__.setdefault("concept_lag", 0)
        self.__dict__.setdefault("concepts", None)
        self.__dict__.setdefault("retained", None)
        self.__dict__.setdefault("transition_patches", False)
        self.__dict__.setdefault("patches", None)
        self.__dict__.setdefault("use_gpu", False)
        self.__dict__.setdefault("gpu_min_batch", 1024)
        if self.__dict__.get("use_gpu", False):
            from .node_circuit import _load_opencl_accelerator
            self.gpu = _load_opencl_accelerator()
        else:
            self.gpu = None

    def _matmul(self, features: np.ndarray, weights: np.ndarray) -> np.ndarray:
        gpu = getattr(self, "gpu", None)
        if gpu is not None and len(features) >= getattr(self, "gpu_min_batch", 1024):
            m, k = features.shape
            n = weights.shape[1]
            b_A = gpu.create_buffer_from_array(np.ascontiguousarray(features, dtype=np.float32), read_only=True)
            b_B = gpu.create_buffer_from_array(np.ascontiguousarray(weights, dtype=np.float32), read_only=True)
            b_C = gpu.create_empty_buffer(m * n * 4)
            try:
                gpu.launch_sgemm(m, n, k, b_A, b_B, b_C, sync=True)
                out = np.empty((m, n), dtype=np.float32)
                gpu.read_buffer(b_C, out)
            finally:
                gpu.release_buffer(b_A)
                gpu.release_buffer(b_B)
                gpu.release_buffer(b_C)
            return out.astype(float)
        return np.asarray(features @ weights, dtype=float)

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def _history_block(self, histories, count: int) -> np.ndarray:
        block = np.zeros((count, self.history_dim), dtype=float)
        if self.history_dim == 0 or histories is None:
            return block
        if isinstance(histories, np.ndarray) and histories.ndim == 2:
            take = min(int(histories.shape[1]), self.history_dim)
            if take:
                block[:, :take] = histories[:, :take]
            return block
        hdim = self.history_dim
        for index, history in enumerate(histories):
            if history is None:
                continue
            if isinstance(history, np.ndarray):
                size = int(history.size)
                if size:
                    take = min(size, hdim)
                    block[index, :take] = history.reshape(-1)[:take]
            else:
                values = np.asarray(history, dtype=float).reshape(-1)
                take = min(int(values.size), hdim)
                if take:
                    block[index, :take] = values[:take]
        return block

    def concept_inputs(self, states):
        if self.concept_lag:
            d = self.obs_dim
            # WindowMemory begins with a second copy of the current observation.
            stop = (2 + int(self.concept_lag)) * d
            if states.shape[1] < stop:
                raise ValueError("missing concept history in state")
            return np.column_stack((states[:, :d], states[:, 2*d:stop]))
        return states[:, :self.obs_dim]

    def _features(
        self, states: np.ndarray, actions: np.ndarray, histories=None,
        include_history: bool = True, include_concepts: bool = True, *, basis=None,
    ) -> np.ndarray:
        states = np.asarray(states, dtype=float).reshape(len(states), -1)
        actions = np.asarray(actions, dtype=int).reshape(-1)
        onehot = np.zeros((len(actions), len(self.action_space)), dtype=float)
        for column, action in enumerate(self.action_space):
            onehot[actions == action, column] = 1.0
        observed_only = self.memory_step_fn is not None and not self.include_memory_features
        parts = [states[:, :self.obs_dim] if observed_only else states, onehot]
        basis = self.concepts if basis is None else basis
        if include_concepts and basis is not None and basis.roots:
            parts.append(basis.columns(self.concept_inputs(states), actions))
        if include_history and self.history_dim:
            parts.append(self._history_block(histories, len(actions)))
        parts.append(np.ones((len(actions), 1)))
        return np.concatenate(parts, axis=1)

    def _signal_features(
        self, states: np.ndarray, actions: np.ndarray, histories=None,
    ) -> np.ndarray:
        """State, action, their interaction, and active history when supported."""
        states = np.asarray(states, dtype=float).reshape(len(states), -1)
        actions = np.asarray(actions, dtype=int).reshape(-1)
        onehot = np.zeros((len(actions), len(self.action_space)), dtype=float)
        for column, action in enumerate(self.action_space):
            onehot[actions == action, column] = 1.0
        interactions = (
            states[:, :, None] * onehot[:, None, :]
        ).reshape(len(states), -1)
        parts = [states, onehot, interactions]
        if self.active_history_dim > 0:
            parts.append(self._history_block(histories, len(actions)))
        parts.append(np.ones((len(states), 1)))
        return np.concatenate(parts, axis=1)

    def _solve_ridge(self, features: np.ndarray, targets: np.ndarray) -> np.ndarray:
        gram = features.T @ features + self.ridge * np.eye(features.shape[1])
        return np.linalg.solve(gram, features.T @ targets)

    def _solve_signal_column(self, features, targets, weights):
        weighted = features * weights[:, None]
        gram = features.T @ weighted + self.outcome_ridge * np.eye(features.shape[1])
        return np.linalg.solve(gram, features.T @ (weights * targets))

    def _embed_no_history_weights(
        self, weights_no_hist: np.ndarray, base_cols: int,
    ) -> np.ndarray:
        if self.history_dim == 0:
            return weights_no_hist
        full_rows = base_cols + self.history_dim + 1
        embedded = np.zeros((full_rows, weights_no_hist.shape[1]), dtype=float)
        embedded[:base_cols] = weights_no_hist[:base_cols]
        embedded[-1] = weights_no_hist[-1]
        return embedded

    def _fit_weights_only(self, fit_rows: Sequence[StateTransition]) -> None:
        states = np.asarray(
            [row.state.as_array() for row in fit_rows], dtype=float,
        )
        actions = np.asarray([row.action for row in fit_rows], dtype=int)
        targets = np.asarray(
            [row.next_state.as_array() for row in fit_rows], dtype=float,
        )
        if self.obs_dim is not None and self.memory_step_fn is not None:
            targets = targets[:, :self.obs_dim]
        histories = [getattr(row, "history", None) for row in fit_rows]
        full_features = self._features(states, actions, histories, include_history=True)
        use_history = self.history_dim > 0
        if use_history and self.select_history and len(fit_rows) >= 16:
            cut = max(4, int(0.8 * len(fit_rows)))
            if cut < len(fit_rows):
                no_hist_features = self._features(
                    states, actions, None, include_history=False,
                )
                w_hist = self._solve_ridge(full_features[:cut], targets[:cut])
                w_no = self._solve_ridge(no_hist_features[:cut], targets[:cut])
                mse_hist_col = np.mean(
                    (full_features[cut:] @ w_hist - targets[cut:]) ** 2, axis=0,
                )
                mse_no_col = np.mean(
                    (no_hist_features[cut:] @ w_no - targets[cut:]) ** 2, axis=0,
                )
                var_col = np.maximum(np.var(targets[cut:], axis=0), 1e-12)
                max_var_gain = float(np.max((mse_no_col - mse_hist_col) / var_col))
                mse_hist = float(np.mean(mse_hist_col))
                mse_no = float(np.mean(mse_no_col))
                use_history = (mse_hist < 0.99 * mse_no) and (max_var_gain > 0.01)
        if use_history:
            self.active_history_dim = self.history_dim
            self.weights = self._solve_ridge(full_features, targets)
        elif self.history_dim > 0:
            self.active_history_dim = 0
            no_hist_features = self._features(
                states, actions, None, include_history=False,
            )
            w_no = self._solve_ridge(no_hist_features, targets)
            base_cols = no_hist_features.shape[1] - 1
            self.weights = self._embed_no_history_weights(w_no, base_cols)
        else:
            self.active_history_dim = 0
            self.weights = self._solve_ridge(full_features, targets)

    def fit(self, transitions: Sequence[StateTransition], *, replay_gate=None) -> None:
        if not transitions:
            return
        if self.rule_bank is not None:
            self.rule_bank.check_refit()
        control = getattr(self.rule_bank, "control", None)
        if control is not None:
            control.approved_version = None
        if self.residual_bias is not None:
            self.residual_bias.reset()
        self.retained = None
        previous_patches = self.patches
        self.patches = None
        fit_rows = list(transitions)
        if self.drop_terminal:
            kept = [row for row in fit_rows if not bool(row.signal.done)]
            if kept:
                fit_rows = kept
        self._fit_weights_only(fit_rows)
        if self.robust_mad > 0.0 and len(fit_rows) >= 20 and self.weights is not None:
            states = np.asarray(
                [row.state.as_array() for row in fit_rows], dtype=float,
            )
            actions = np.asarray([row.action for row in fit_rows], dtype=int)
            targets = np.asarray(
                [row.next_state.as_array() for row in fit_rows], dtype=float,
            )
            histories = [getattr(row, "history", None) for row in fit_rows]
            mask = np.ones(len(fit_rows), dtype=bool)
            for _ in range(2):
                pred = self._predict_background(states, actions, histories)
                if self.obs_dim is not None and self.memory_step_fn is not None:
                    err = np.abs(pred[:, :self.obs_dim] - targets[:, :self.obs_dim])
                else:
                    err = np.abs(pred - targets)
                med = np.median(err[mask], axis=0)
                mad = np.median(np.abs(err[mask] - med), axis=0)
                thr = np.maximum(med + self.robust_mad * mad, 1e-3)
                new_mask = np.all(err <= thr, axis=1)
                if int(new_mask.sum()) < max(16, int(0.5 * len(fit_rows))):
                    break
                mask = new_mask
                self._fit_weights_only([fit_rows[idx] for idx in np.flatnonzero(mask)])
        if replay_gate is not None:
            replay_gate.apply(self, fit_rows)
        if self.transition_patches:
            from .transition_patches import TransitionPatches
            # A repeated replay position supplies no additional support.
            real = list({(r.episode, r.step): r for r in fit_rows}.values())
            states = np.stack([r.state.as_array() for r in real])
            actions = np.array([r.action for r in real])
            observed = np.stack([r.next_state.as_array() for r in real])[:, :self.obs_dim]
            pred = self._predict_background(states, actions, [r.history for r in real])
            self.patches = TransitionPatches()
            self.patches.fit(self.concept_inputs(states), actions,
                             observed - pred[:, :self.obs_dim], self.concepts, previous_patches)
        if self.outcomes:
            all_states = np.asarray(
                [row.state.as_array() for row in transitions], dtype=float,
            )
            all_actions = np.asarray([row.action for row in transitions], dtype=int)
            all_histories = [getattr(row, "history", None) for row in transitions]
            signals = np.asarray(
                [
                    [
                        float(row.signal.dopamine),
                        float(row.signal.pain),
                        float(bool(row.signal.done)),
                    ]
                    for row in transitions
                ],
                dtype=float,
            )
            weights = np.ones_like(signals)
            weights[:, 1] = np.where(
                signals[:, 1] > 0.5, self.positive_weight, 1.0,
            )
            weights[:, 2] = np.where(
                signals[:, 2] > 0.5, self.positive_weight, 1.0,
            )
            signal_features = self._signal_features(
                all_states, all_actions, all_histories,
            )
            self._outcome_kb = None
            if self.outcome_rule_kb:
                from .peer_knowledge import OutcomeRuleHead

                # A replay sampler can repeat real transitions. Keep only one
                # copy during rule discovery and validation, including the ridge
                # comparison. Hand-built rows may lack episode/step identifiers.
                unique = {(r.episode, r.step): i for i, r in enumerate(transitions)}
                if len(unique) == 1 and (0, 0) in unique:
                    unique = {id(r): i for i, r in enumerate(transitions)}
                real_idx = np.fromiter(unique.values(), dtype=int)

                def fit_gate_ridge(fit_idx, gate_idx):
                    train = real_idx[fit_idx]
                    coef = self._solve_signal_column(
                        signal_features[train], signals[train, 0], weights[train, 0],
                    )
                    return signal_features[real_idx[gate_idx]] @ coef

                head = OutcomeRuleHead(max_depth=4)
                head.fit(
                    all_states[real_idx], all_actions[real_idx], signals[real_idx, 0],
                    fit_gate_ridge=fit_gate_ridge,
                )
                if head.active:
                    self._outcome_kb = head

            # Deployment still uses the original full replay fit for every signal.
            self.signal_weights = np.zeros(
                (signal_features.shape[1], 3), dtype=float,
            )
            for column in range(3):
                self.signal_weights[:, column] = self._solve_signal_column(
                    signal_features, signals[:, column], weights[:, column],
                )
            self.signal_reference = (float(signals[:, 0].mean()), float(signals[:, 2].mean()))
            self.signal_version += 1
        if control is not None:
            # One version for the full fit, including robust and replay refits.
            control.version += 1
        if self.rule_bank is not None:
            self.rule_bank.refit()

    def predict_signal_batch(self, states, actions, histories=None):
        """Predict edge reward and terminal probability without opening a trial.

        Pain is handled separately by the planner's existing risk readout.
        """
        if not self.outcomes or self.signal_weights is None:
            return np.zeros(len(states)), np.zeros(len(states))
        x = self._signal_features(states, actions, histories)
        raw = x @ self.signal_weights
        rew = np.maximum(raw[:, 0], 0.)
        if self._outcome_kb is not None and self._outcome_kb.active:
            rew = self._outcome_kb.apply_batch(states, actions, rew)
        return rew, np.clip(raw[:, 2], 0., 1.)

    def predict_signal(
        self, state: State, action: int, history: np.ndarray,
    ) -> Signal:
        if not self.outcomes or self.signal_weights is None:
            return Signal()
        features = self._signal_features(
            state.as_array()[None], np.asarray([int(action)]), [history],
        )
        raw = (features @ self.signal_weights).reshape(-1)
        dop = max(0.0, float(raw[0]))
        if self._outcome_kb is not None and self._outcome_kb.active:
            dop = float(
                self._outcome_kb.apply_batch(
                    state.as_array()[None], np.asarray([int(action)]), np.asarray([dop]),
                )[0]
            )
        return Signal(
            dopamine=dop,
            pain=float(np.clip(raw[1], 0.0, 1.0)),
            done=bool(raw[2] >= 0.5),
        )

    def _predict_background(self, states, actions, histories):
        """Prediction before rule selection and deterministic memory updates."""
        features = self._features(states, actions, histories)
        result = self._matmul(features, self.weights)
        if self.retained is not None:
            cols, basis, weights = self.retained
            result[:, cols] = self._features(states, actions, histories, basis=basis) @ weights
        if self.patches is not None:
            self.patches.apply(self.concept_inputs(states), actions, result)
        if self.residual_bias is not None:
            self.residual_bias.apply(result)
        return result

    def predict_batch(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        histories: np.ndarray | None = None,
        *,
        learn_rules: bool = False,
        rules_ready: bool = True,
        _baseline_out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Forecast branches read-only unless issuing one factual rule trial."""
        states = np.asarray(states, dtype=float)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        if self.weights is None:
            return states.copy()
        result = self._predict_background(states, actions, histories)
        if self.rule_bank is not None and rules_ready:
            if _baseline_out is not None:
                _baseline_out[:] = result[0, :len(_baseline_out)]
            actions = np.asarray(actions, dtype=int).reshape(-1)
            self.rule_bank.apply(self.concept_inputs(states), actions, result, learn=learn_rules)
        if self.obs_dim is not None and self.memory_step_fn is not None:
            next_mem = np.asarray(self.memory_step_fn(states[:, self.obs_dim:], result), dtype=float)
            return np.concatenate([result, next_mem], axis=1)
        return result

    def predict(
        self, state: State, action: int, history: np.ndarray, *, learn_rules: bool = False,
    ) -> State:
        info = dict(state.info)
        if self.weights is None:
            vector = state.as_array().copy()
        else:
            baseline = None
            warmup = info.get("rule_warmup", 0)
            if warmup:
                info["rule_warmup"] = warmup - 1
            if self.rule_bank is not None and self.residual_bias is not None and not (learn_rules or warmup):
                # Evaluation adapts its private bias against the background,
                # without opening a trial or writing to the shared rule bank.
                baseline = np.empty_like(self.residual_bias.offset)
            vector = self.predict_batch(
                state.as_array()[None], np.asarray([int(action)]), [history],
                learn_rules=learn_rules, rules_ready=not warmup, _baseline_out=baseline,
            )[0]
            if baseline is not None:
                baseline.setflags(write=False)
                info["rule_baseline"] = baseline
        return State(
            vector,
            info=info,
            node_ids=state.node_ids.copy(),
            observed_mask=state.observed_mask.copy(),
        )


class MonteCarloValue:
    """Monte-Carlo ``(pain, value)`` regression over the shared state.

    ``value`` is the discounted dopamine return including the signal of the
    entered state; ``pain`` is the pain of that entry.  Both are fitted as
    linear fields over the state, so a state the planner imagines still gets
    an intensity instead of a support miss.
    """

    def __init__(self, state_dim: int, gamma: float = 0.99,
                 ridge: float = 1e-4, quadratic: bool = False):
        self._state_dim = int(state_dim)
        self.gamma = float(gamma)
        self.ridge = float(ridge)
        self.quadratic = bool(quadratic)
        self.value_weights = None
        self.pain_weights = None
        self.pain_bias = 0.0

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def _design(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float).reshape(len(states), -1)
        parts = [states]
        if self.quadratic:
            width = states.shape[1]
            for first in range(width):
                for second in range(first, width):
                    parts.append(
                        (states[:, first] * states[:, second])[:, None]
                    )
        parts.append(np.ones((len(states), 1)))
        return np.concatenate(parts, axis=1)

    def fit(self, transitions: Sequence[StateTransition],
            imagined: Sequence[StateTransition] = ()) -> None:
        rows = list(transitions) + list(imagined)
        if not rows:
            return
        returns = self._episode_returns(rows)
        states = np.asarray(
            [row.next_state.as_array() for row in rows], dtype=float,
        )
        design = self._design(states)
        values = np.asarray(returns, dtype=float)
        pains = np.asarray(
            [float(row.signal.pain) for row in rows], dtype=float,
        )
        gram = design.T @ design + self.ridge * np.eye(design.shape[1])
        self.value_weights = np.linalg.solve(gram, design.T @ values)
        self.pain_weights = np.linalg.solve(gram, design.T @ pains)

    def _episode_returns(self, rows: List[StateTransition]) -> List[float]:
        returns = [0.0] * len(rows)
        running = 0.0
        previous_episode = None
        for index in range(len(rows) - 1, -1, -1):
            row = rows[index]
            if previous_episode is not None and row.episode != previous_episode:
                running = 0.0
            running = float(row.signal.dopamine) + self.gamma * running
            returns[index] = running
            previous_episode = row.episode
        return returns

    def intensities(self, state: State) -> Tuple[float, float]:
        if self.value_weights is None:
            return 0.0, 0.0
        design = self._design(state.as_array()[None])
        value = float((design @ self.value_weights).reshape(-1)[0])
        pain = float((design @ self.pain_weights).reshape(-1)[0])
        return float(np.clip(pain, 0.0, 1.0)), max(0.0, value)


class FittedQ:
    """Per-action least-squares Bellman backup (fitted Q iteration).

    ``Q_a(φ)`` is fitted to ``r + γ max_a' Q_a'(φ')`` with a target network
    (the previous inner iterate).  Unlike the Monte-Carlo value, this targets
    the Bellman fixed point of the current data policy, which is what the
    convergence loop needs.
    """

    # Older serialized heads have no local table.
    local_value_capacity = 0

    def __init__(self, state_dim: int, action_space: Sequence[int],
                 gamma: float = 0.99, ridge: float = 1e-4,
                 quadratic: bool = False, inner_iters: int = 8,
                 tau: float = 0.5, risk_weight: float = 0.0,
                 goal_bonus: float = 0.0,
                 normalize: bool = False, feature_map=None,
                 error_weighting: bool = False, state_map=None,
                 history_dim: int = 0, clip_z: float | None = None,
                 local_value_capacity: int = 0):
        if type(local_value_capacity) is not int or local_value_capacity < 0:
            raise ValueError("local value capacity must be a nonnegative integer")
        self.local_value_capacity = local_value_capacity
        self.local_residuals = {}
        self._state_dim = int(state_dim)
        self.action_space = tuple(int(a) for a in action_space)
        self.gamma = float(gamma)
        self.ridge = float(ridge)
        self.quadratic = bool(quadratic)
        self.inner_iters = max(int(inner_iters), 1)
        self.tau = float(np.clip(tau, 0.0, 1.0))
        self.risk_weight = float(risk_weight)
        self.goal_bonus = float(goal_bonus)
        self.normalize = bool(normalize)
        self.feature_map = feature_map
        self.state_map = state_map
        self.error_weighting = bool(error_weighting)
        self.history_dim = max(int(history_dim), 0)
        self.clip_z = None if clip_z is None else float(clip_z)
        self.state_mean = None
        self.state_std = None
        self.weights = None
        self.target_weights = None
        self.pain_weights = None
        self._refit_features = False

    def request_feature_refit(self) -> None:
        """Ask the next fit to rebuild basis centers for new slots."""
        self._refit_features = True

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def _history_block(self, histories, count: int) -> np.ndarray:
        block = np.zeros((count, self.history_dim), dtype=float)
        if self.history_dim == 0 or histories is None:
            return block
        if isinstance(histories, np.ndarray) and histories.ndim == 2:
            take = min(int(histories.shape[1]), self.history_dim)
            if take:
                block[:, :take] = histories[:, :take]
            return block
        hdim = self.history_dim
        for index, history in enumerate(histories):
            if history is None:
                continue
            if isinstance(history, np.ndarray):
                size = int(history.size)
                if size:
                    take = min(size, hdim)
                    block[index, :take] = history.reshape(-1)[:take]
            else:
                values = np.asarray(history, dtype=float).reshape(-1)
                take = min(int(values.size), hdim)
                if take:
                    block[index, :take] = values[:take]
        return block

    def _prepare(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float).reshape(len(states), -1)
        if self.normalize and self.state_mean is not None:
            states = (states - self.state_mean) / self.state_std
        if self.clip_z is not None:
            limit = float(self.clip_z)
            states = np.clip(states, -limit, limit)
        return states

    def _design(self, states: np.ndarray) -> np.ndarray:
        states = self._prepare(states)
        if self.feature_map is not None:
            return self.feature_map.transform(states)
        parts = [states]
        if self.quadratic:
            width = states.shape[1]
            for first in range(width):
                for second in range(first, width):
                    parts.append(
                        (states[:, first] * states[:, second])[:, None]
                    )
        parts.append(np.ones((len(states), 1)))
        return np.concatenate(parts, axis=1)

    def _state_design(
        self, state: State, history: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.state_map is not None:
            vector = np.asarray(
                self.state_map.transform(state), dtype=float,
            ).reshape(1, -1)
            return vector
        vec = state.as_array()[None]
        if self.history_dim:
            vec = np.concatenate(
                [vec, self._history_block([history], 1)], axis=1,
            )
        return self._design(vec)

    def _q_design(self, design: np.ndarray, weights=None) -> np.ndarray:
        weights = self.weights if weights is None else weights
        return np.stack(
            [design @ column for column in weights], axis=1,
        )

    def _reward(self, signal):
        return (float(signal.dopamine) - self.risk_weight * float(signal.pain)
                + self.goal_bonus * float(signal.done and signal.dopamine > 0.5))

    def bellman_residual(self, rows):
        """Action-conditioned residual with the same state map as training."""
        if not rows:
            return 0.
        positions = {a: i for i, a in enumerate(self.action_space)}
        error = magnitude = 0.
        for row in rows:
            q = self.q_values(row.state, row.history)[positions[row.action]]
            target = self._reward(row.signal)
            if not row.signal.done:
                history = advance_action_history(row.history, row.action, self.history_dim)
                target += self.gamma * float(np.max(self.q_values(row.next_state, history)))
            error += abs(target - q)
            magnitude += abs(q)
        return float(error / max(len(rows), magnitude))

    def fit(self, transitions: Sequence[StateTransition],
            imagined: Sequence[StateTransition] = ()) -> None:
        rows = list(transitions) + list(imagined)
        if not rows:
            return
        states = np.asarray(
            [row.state.as_array() for row in rows], dtype=float,
        )
        next_states = np.asarray(
            [row.next_state.as_array() for row in rows], dtype=float,
        )
        if self.history_dim and self.state_map is None:
            cur_hist = [getattr(row, "history", None) for row in rows]
            nxt_hist = [
                advance_action_history(
                    np.asarray(
                        np.zeros(0) if row.history is None else row.history,
                        dtype=float,
                    ).reshape(-1),
                    int(row.action),
                    self.history_dim,
                )
                for row in rows
            ]
            states = np.concatenate(
                [states, self._history_block(cur_hist, len(rows))], axis=1,
            )
            next_states = np.concatenate(
                [next_states, self._history_block(nxt_hist, len(rows))], axis=1,
            )
        combined = np.concatenate([states, next_states], axis=0)
        old_design = None
        if self.weights is not None:
            try:
                if self.state_map is not None:
                    old_design = np.stack([
                        self.state_map.transform(row.state)
                        for row in rows
                    ] + [
                        self.state_map.transform(row.next_state)
                        for row in rows
                    ])
                elif (
                    self.feature_map is None
                    or getattr(self.feature_map, "centers", None) is not None
                ):
                    old_design = self._design(combined)
            except (RuntimeError, ValueError):
                old_design = None
        if self.state_map is not None:
            self.state_map.fit(rows)
            self._refit_features = False
            design = np.stack(
                [self.state_map.transform(row.state) for row in rows]
            )
            next_design = np.stack(
                [self.state_map.transform(row.next_state) for row in rows]
            )
        else:
            if self.normalize:
                self.state_mean = combined.mean(axis=0)
                self.state_std = combined.std(axis=0) + 1e-6
            if self.feature_map is not None:
                centers = getattr(self.feature_map, "centers", None)
                if centers is None or self._refit_features:
                    self.feature_map.fit(self._prepare(combined))
                    self._refit_features = False
            design = self._design(states)
            next_design = self._design(next_states)
        new_design = np.concatenate([design, next_design], axis=0)
        basis_changed = (
            old_design is None
            or old_design.shape != new_design.shape
            or not np.allclose(old_design, new_design, rtol=1e-8, atol=1e-10)
        )
        if self.weights is not None and basis_changed:
            # Coefficients belong to a particular feature basis. Reusing them
            # after RBF centers, node normalization, or state normalization
            # changes silently assigns old weights to different features.
            self.weights = [
                np.zeros(design.shape[1], dtype=float)
                for _ in self.action_space
            ]
            self.target_weights = [
                column.copy() for column in self.weights
            ]
        actions = np.asarray([row.action for row in rows], dtype=int)
        rewards = np.asarray([self._reward(row.signal) for row in rows], dtype=float)
        done = np.asarray([bool(row.signal.done) for row in rows])
        pains = np.asarray(
            [float(row.signal.pain) for row in rows], dtype=float,
        )
        if self.error_weighting:
            errors = np.asarray(
                [float(row.prediction_error) for row in rows], dtype=float,
            )
            sample_weights = 1.0 / (1.0 + errors)
            sample_weights = sample_weights / max(
                float(sample_weights.mean()), 1e-12,
            )
        else:
            sample_weights = np.ones(len(rows), dtype=float)
        if self.weights is None:
            self.weights = [
                np.zeros(design.shape[1], dtype=float)
                for _ in self.action_space
            ]
            self.target_weights = [column.copy() for column in self.weights]
        weighted_next = next_design * sample_weights[:, None]
        gram_pain = (
            next_design.T @ weighted_next
            + self.ridge * np.eye(next_design.shape[1])
        )
        self.pain_weights = np.linalg.solve(
            gram_pain, next_design.T @ (sample_weights * pains),
        )
        for _ in range(self.inner_iters):
            next_values = np.max(
                self._q_design(next_design, self.target_weights), axis=1,
            )
            targets = rewards + np.where(
                done, 0.0, self.gamma * next_values,
            )
            for index, action in enumerate(self.action_space):
                mask = actions == action
                if not np.any(mask):
                    continue
                subset = design[mask]
                weights = sample_weights[mask]
                gram = (
                    subset.T @ (subset * weights[:, None])
                    + self.ridge * np.eye(subset.shape[1])
                )
                self.weights[index] = np.linalg.solve(
                    gram, subset.T @ (weights * targets[mask]),
                )
            self.target_weights = [
                (1.0 - self.tau) * target + self.tau * column
                for target, column in zip(
                    self.target_weights, self.weights,
                )
            ]

        # Keep this readout outside the target network. It cannot bootstrap
        # its own evidence or turn simulated branches into local support.
        self.local_residuals = fit_local_residuals(
            transitions, design, targets, self.weights, self.action_space,
            self.local_value_capacity)

    def q_values(
        self, state: State, history: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.weights is None:
            return np.zeros(len(self.action_space), dtype=float)
        design = self._state_design(state, history=history)
        values = np.asarray(
            [float((design @ weights).reshape(-1)[0])
             for weights in self.weights],
            dtype=float,
        )
        if self.local_value_capacity:
            values += self.local_residuals.get(design_key(design), 0.)
        return values

    def local_value_diagnostics(self, rows) -> Dict[str, float]:
        """Measure exact-design cache coverage and action-order changes."""
        base = dict(
            capacity=int(self.local_value_capacity),
            groups=len(self.local_residuals),
            queries=0, hits=0, hit_rate=0.0, flipped=0, flipped_rate=0.0,
        )
        if not self.local_value_capacity or self.weights is None:
            return base
        queries = hits = flipped = 0
        for row in rows:
            queries += 1
            design = self._state_design(
                row.state, history=getattr(row, "history", None),
            )
            offset = self.local_residuals.get(design_key(design))
            if offset is None:
                continue
            hits += 1
            shared = np.asarray(
                [float((design @ weights).reshape(-1)[0])
                 for weights in self.weights],
                dtype=float,
            )
            if int(shared.argmax()) != int((shared + offset).argmax()):
                flipped += 1
        return dict(
            capacity=int(self.local_value_capacity),
            groups=len(self.local_residuals),
            queries=queries,
            hits=hits,
            hit_rate=hits / queries if queries else 0.0,
            flipped=flipped,
            flipped_rate=flipped / queries if queries else 0.0,
        )

    def intensities(
        self, state: State, history: np.ndarray | None = None,
    ) -> Tuple[float, float]:
        q_values = self.q_values(state, history=history)
        value = max(0.0, float(np.max(q_values)))
        if self.pain_weights is None:
            return 0.0, value
        design = self._state_design(state, history=history)
        pain = float((design @ self.pain_weights).reshape(-1)[0])
        return float(np.clip(pain, 0.0, 1.0)), value


class QPlanner:
    """Greedy action from the fitted Q values."""

    def plan(
        self,
        state: State,
        world,
        value,
        objective,
        action_space: Sequence[int],
        history: np.ndarray,
    ) -> Plan:
        action_space = tuple(int(a) for a in action_space)
        if hasattr(value, "q_values"):
            q_values = _eval_q_values(value, state, history)
            index = int(np.argmax(q_values))
            action = int(action_space[index])
            return Plan([action], [state], float(-q_values[index]))
        action = int(action_space[0])
        return Plan([action], [state], 0.0)


class RiskAwareQPlanner:
    """World lookahead over a Q prior, with a risk veto.

    The Q field proposes the action values.  With ``horizon=1`` the world
    predicts the next state for each candidate, the predicted Q is blended with
    the prior, and the predicted pain is subtracted.  With ``horizon>1`` the
    planner rolls the greedy Q policy through the world for that many steps and
    uses the final Q as the bootstrap. The one-step outcome head provides
    immediate dopamine. A ``termination`` model can supply one-step done,
    pain and goal estimates. Crossing ``veto_threshold`` vetoes the action.
    """

    def __init__(
        self,
        blend: float = 0.5,
        risk_weight: float = 0.0,
        veto_threshold: float = 1.1,
        veto_penalty: float = 1e3,
        goal_bonus: float = 0.0,
        horizon: int = 1,
        termination=None,
        max_history: int | None = None,
    ):
        self.blend = float(np.clip(blend, 0.0, 1.0))
        self.risk_weight = float(risk_weight)
        self.veto_threshold = float(veto_threshold)
        self.veto_penalty = float(veto_penalty)
        self.goal_bonus = float(goal_bonus)
        self.horizon = max(int(horizon), 1)
        self.termination = termination
        self.max_history = max_history

    def _termination_risk(
        self,
        state: State,
        action: int,
        history: np.ndarray | None = None,
        horizon: int = 1,
    ):
        if self.termination is None:
            return None
        predict = getattr(self.termination, "predict", None)
        if not callable(predict):
            return None
        if getattr(self.termination, "history_dim", 0) > 0:
            preds = predict(state, action, history=history) or {}
        else:
            preds = predict(state, action) or {}
        if int(horizon) in preds:
            return preds[int(horizon)]
        return preds.get(1)

    def _outcome(
        self, state: State, action: int, next_state: State, world, value,
        history: np.ndarray,
    ):
        """Return one-step ``(dopamine, pain, done, goal)`` estimates."""
        risk = self._termination_risk(state, action, history=history, horizon=1)
        predicted = (
            world.predict_signal(state, action, history)
            if getattr(world, "outcomes", False)
            and getattr(world, "signal_weights", None) is not None
            else None
        )
        dopamine = float(predicted.dopamine) if predicted is not None else 0.0
        if risk is not None:
            pain = float(risk.get("pain", 0.0))
            done = float(risk.get("done", 0.0))
            goal = float(risk.get("goal", 0.0))
            return dopamine, pain, done, goal
        if predicted is not None:
            pain = float(predicted.pain)
            done = 1.0 if bool(predicted.done) else 0.0
            goal = (
                1.0
                if bool(predicted.done) and float(predicted.dopamine) > 0.5
                else 0.0
            )
            return dopamine, pain, done, goal
        next_history = advance_action_history(history, action, self.max_history)
        pain, _value = _eval_intensities(value, next_state, next_history)
        return dopamine, float(pain), 0.0, 0.0

    def _plan_one_step(
        self, state, world, value, objective, actions, history,
    ) -> Plan:
        gamma = float(getattr(objective, "gamma", 0.99))
        q_current = _eval_q_values(value, state, history)
        best_action = actions[0]
        best_state = state
        best_score = -np.inf
        next_history_cache = {}
        for index, action in enumerate(actions):
            next_state = world.predict(state, action, history)
            next_hist = next_history_cache.setdefault(
                action, advance_action_history(history, action, self.max_history),
            )
            q_next = _eval_q_values(value, next_state, next_hist)
            dopamine, pain_next, done, goal = self._outcome(
                state, action, next_state, world, value, history,
            )
            lookahead = (
                dopamine + gamma * (1.0 - done) * float(np.max(q_next))
                - self.risk_weight * float(pain_next)
                + self.goal_bonus * float(goal)
            )
            score = (
                (1.0 - self.blend) * float(q_current[index])
                + self.blend * lookahead
            )
            if float(pain_next) >= self.veto_threshold:
                score -= self.veto_penalty
            if score > best_score:
                best_score = score
                best_action = action
                best_state = next_state
        return Plan([best_action], [best_state], float(-best_score))

    def _rollout(
        self, state, first_action, world, value, objective, actions, history,
    ):
        gamma = float(getattr(objective, "gamma", 0.99))
        current = state
        action = int(first_action)
        sequence = []
        states = []
        total = 0.0
        discount = 1.0
        max_pain = 0.0
        if self.horizon > 1 and self.termination is not None:
            multi = self._termination_risk(
                state, action, history=history, horizon=self.horizon,
            )
            if multi is not None:
                max_pain = max(max_pain, float(multi.get("pain", 0.0)))
        branch_history = np.array(history, dtype=float, copy=True)
        for step in range(self.horizon):
            next_state = world.predict(current, action, branch_history)
            dopamine, pain, done, goal = self._outcome(
                current, action, next_state, world, value, branch_history,
            )
            total += discount * (
                dopamine - self.risk_weight * float(pain)
                + self.goal_bonus * float(goal)
            )
            max_pain = max(max_pain, float(pain))
            sequence.append(action)
            states.append(next_state)
            current = next_state
            discount *= gamma * (1.0 - done)
            if done >= 1.0:
                break
            if step + 1 < self.horizon:
                branch_history = advance_action_history(
                    branch_history, action, self.max_history,
                )
                q_values = _eval_q_values(value, current, branch_history)
                action = int(actions[int(np.argmax(q_values))])
        if discount != 0.0:
            next_history = advance_action_history(
                branch_history, action, self.max_history,
            )
            q_values = _eval_q_values(value, current, next_history)
            total += discount * float(np.max(q_values))
        return total, sequence, states, max_pain

    def _plan_horizon(
        self, state, world, value, objective, actions, history,
    ) -> Plan:
        q_current = _eval_q_values(value, state, history)
        best_action = actions[0]
        best_sequence = [best_action]
        best_states = [state]
        best_score = -np.inf
        for index, action in enumerate(actions):
            rollout, sequence, states, max_pain = self._rollout(
                state, action, world, value, objective, actions, history,
            )
            score = (
                (1.0 - self.blend) * float(q_current[index])
                + self.blend * float(rollout)
            )
            if max_pain >= self.veto_threshold:
                score -= self.veto_penalty
            if score > best_score:
                best_score = score
                best_action = action
                best_sequence = sequence
                best_states = states
        return Plan(
            [int(item) for item in best_sequence],
            list(best_states),
            float(-best_score),
        )

    def plan(
        self,
        state: State,
        world,
        value,
        objective,
        action_space: Sequence[int],
        history: np.ndarray,
    ) -> Plan:
        actions = tuple(int(a) for a in action_space)
        if not hasattr(value, "q_values"):
            return Plan([actions[0]], [state], 0.0)
        if self.horizon <= 1:
            return self._plan_one_step(
                state, world, value, objective, actions, history,
            )
        return self._plan_horizon(
            state, world, value, objective, actions, history,
        )


class EdgeAwareQPlanner:
    """Q prior plus an action-conditioned edge forecast.

    For each candidate action, region-conditioned action edges provide a local
    mean delta and outcome.  The planner predicts the next node values from the
    current state plus that delta, evaluates the Q/pain field there, and blends
    the forecast with the Q prior by the edge support confidence.  No edge
    means the action keeps its Q prior.
    """

    def __init__(
        self,
        node_bank,
        edge_bank,
        blend: float = 0.5,
        risk_weight: float = 0.0,
        outcome_weight: float = 0.0,
        prefer_cross: bool = True,
        shrink: float = 5.0,
    ):
        self.node_bank = node_bank
        self.edge_bank = edge_bank
        self.blend = float(np.clip(blend, 0.0, 1.0))
        self.risk_weight = float(risk_weight)
        self.outcome_weight = float(outcome_weight)
        self.prefer_cross = bool(prefer_cross)
        self.shrink = max(float(shrink), 0.0)

    def _region(self, node, local):
        region_bank = getattr(self.node_bank, "region_bank", None)
        if region_bank is None:
            return None
        regions = region_bank.regions.get(node.id, [])
        if not regions:
            return None
        nearest = min(
            regions,
            key=lambda region: float(np.linalg.norm(region.center - local)),
        )
        return int(nearest.id)

    def _source_regions(self, values: np.ndarray):
        return {
            node.id: self._region(node, values[node.slice])
            for node in self.node_bank.nodes
        }

    def _matching_edges(self, target, action, source_regions, cross):
        edges = []
        for edge in self.edge_bank.edges_of(
            kind="action", target=target.id, action=action,
        ):
            if edge.mean_delta is None or edge.support <= 0:
                continue
            if (edge.source != target.id) != bool(cross):
                continue
            region = source_regions.get(edge.source)
            if region is None:
                if edge.region is not None:
                    continue
            elif edge.region != region:
                continue
            edges.append(edge)
        return edges

    def _shrunk_delta(self, edge, action):
        family = [
            item for item in self.edge_bank.edges_of(
                kind="action", source=edge.source,
                target=edge.target, action=action,
            )
            if item.mean_delta is not None and item.support > 0
        ]
        total = float(sum(item.support for item in family))
        if total <= 0.0:
            return edge.mean_delta, 1.0
        global_delta = sum(
            item.mean_delta * float(item.support) for item in family
        ) / total
        alpha = (
            float(edge.support) / (float(edge.support) + self.shrink)
            if self.shrink > 0.0 else 1.0
        )
        return global_delta + alpha * (edge.mean_delta - global_delta), alpha

    def plan(
        self,
        state: State,
        world,
        value,
        objective,
        action_space: Sequence[int],
        history: np.ndarray,
    ) -> Plan:
        actions = tuple(int(a) for a in action_space)
        if not hasattr(value, "q_values"):
            return Plan([actions[0]], [state], 0.0)
        gamma = float(getattr(objective, "gamma", 0.99))
        q_current = np.asarray(value.q_values(state), dtype=float)
        values = state.as_array()
        source_regions = self._source_regions(values)
        best_action = actions[0]
        best_state = state
        best_score = -np.inf
        for index, action in enumerate(actions):
            predicted = values.copy()
            support = 0.0
            pain = 0.0
            dopamine = 0.0
            for target in self.node_bank.nodes:
                if self.prefer_cross:
                    edges = self._matching_edges(
                        target, action, source_regions, cross=True,
                    )
                    if not edges:
                        edges = self._matching_edges(
                            target, action, source_regions, cross=False,
                        )
                else:
                    edges = self._matching_edges(
                        target, action, source_regions, cross=False,
                    )
                if not edges:
                    continue
                delta_total = 0.0
                delta_weight = 0.0
                node_support = 0.0
                for edge in edges:
                    delta, alpha = self._shrunk_delta(edge, action)
                    weight = float(edge.support) * float(alpha)
                    if weight <= 0.0:
                        continue
                    delta_total += delta * weight
                    delta_weight += weight
                    node_support += float(edge.support)
                    pain += (
                        float(edge.outcome.get("pain", 0.0))
                        * float(edge.support)
                    )
                    dopamine += (
                        float(edge.outcome.get("dopamine", 0.0))
                        * float(edge.support)
                    )
                if delta_weight <= 0.0:
                    continue
                predicted[target.slice] += delta_total / delta_weight
                support += node_support
            predicted_state = State(
                predicted,
                info=dict(state.info),
                node_ids=state.node_ids.copy(),
                observed_mask=state.observed_mask.copy(),
            )
            q_next = np.asarray(value.q_values(predicted_state), dtype=float)
            pain_next, _ = value.intensities(predicted_state)
            confidence = support / (1.0 + support) if support > 0.0 else 0.0
            edge_score = (
                gamma * float(np.max(q_next))
                - self.risk_weight * float(pain_next)
            )
            if support > 0.0:
                edge_score += self.outcome_weight * (
                    dopamine / support - self.risk_weight * pain / support
                )
            blend = self.blend * confidence
            score = (
                (1.0 - blend) * float(q_current[index])
                + blend * edge_score
            )
            if score > best_score:
                best_score = score
                best_action = action
                best_state = predicted_state
        return Plan([best_action], [best_state], float(-best_score))


class ScalarObjective:
    """``score = sum_t gamma^t * (risk * pain - value_weight * value)``."""

    def __init__(self, gamma: float = 0.99, risk_weight: float = 1.0,
                 value_weight: float = 1.0):
        self.gamma = float(gamma)
        self.risk_weight = float(risk_weight)
        self.value_weight = float(value_weight)

    def step_cost(self, pain: float, value: float, step: int) -> float:
        return (self.gamma ** int(step)) * (
            self.risk_weight * float(pain)
            - self.value_weight * float(value)
        )

    def score(self, plan: Plan) -> float:
        return float(plan.cost)


class RolloutPlanner:
    """Exhaustive short-horizon rollout against the world/value field."""

    def __init__(self, horizon: int = 3, max_history: int | None = None):
        self.horizon = max(int(horizon), 1)
        self.max_history = max_history

    def plan(
        self,
        state: State,
        world,
        value,
        objective,
        action_space: Sequence[int],
        history: np.ndarray,
    ) -> Plan:
        actions = tuple(int(a) for a in action_space)
        best = None
        for sequence in itertools.product(actions, repeat=self.horizon):
            current = state
            branch_history = np.array(history, dtype=float, copy=True)
            states = []
            cost = 0.0
            for step, action in enumerate(sequence):
                current = world.predict(current, action, branch_history)
                pain, val = value.intensities(current)
                cost += objective.step_cost(pain, val, step)
                states.append(current)
                if step + 1 < self.horizon:
                    branch_history = advance_action_history(
                        branch_history, action, self.max_history,
                    )
            plan = Plan(list(sequence), states, float(cost))
            if best is None or plan.cost < best.cost:
                best = plan
        assert best is not None
        return best


class PlannerPolicy:
    """Deterministic policy: the first action of the planner's plan."""

    def __init__(self, planner, world, value, objective,
                 action_space: Sequence[int]):
        self.planner = planner
        self.world = world
        self.value = value
        self.objective = objective
        self.action_space = tuple(int(a) for a in action_space)
        self.history = np.zeros(0, dtype=float)
        self.last_plan = None

    def act(self, state: State, history: np.ndarray | None = None) -> int:
        plan = self.planner.plan(
            state, self.world, self.value, self.objective,
            self.action_space, self.history if history is None else history,
        )
        self.last_plan = plan
        return plan.first_action


class EpsilonGreedy:
    """Exploration wrapper around a deterministic policy."""

    def __init__(self, policy, action_space: Sequence[int], epsilon: float,
                 seed: int = 0):
        self.policy = policy
        self.action_space = tuple(int(a) for a in action_space)
        self.epsilon = float(np.clip(epsilon, 0.0, 1.0))
        self.rng = np.random.RandomState(int(seed))
        self.last_explored = False

    def act(self, state: State, history: np.ndarray | None = None) -> int:
        if self.rng.rand() < self.epsilon:
            self.last_explored = True
            return int(self.action_space[self.rng.randint(len(self.action_space))])
        self.last_explored = False
        if history is None:
            return int(self.policy.act(state))
        return int(self.policy.act(state, history=history))


class DiverseColdStartBehavior:
    """Before any model fit, sample varied per-episode action rates; then epsilon-greedy."""

    def __init__(
        self,
        policy,
        action_space: Sequence[int],
        epsilon: float,
        seed: int = 0,
        low: float = 0.02,
        high: float = 0.35,
        mode: str = "random",
    ):
        self.inner = EpsilonGreedy(policy, action_space, epsilon, seed=seed)
        self.action_space = self.inner.action_space
        self.rng = np.random.RandomState(int(seed))
        self.favored_index: int | None = None
        if mode not in ("random", "first", "alternate"):
            raise ValueError("mode must be 'random', 'first', or 'alternate'")
        self.mode = str(mode)
        self._episode_count = 0
        self.low = float(low)
        self.high = float(high)
        self.fitted = False
        self._episode_probs: np.ndarray | None = None
        self.last_explored = False

    @property
    def policy(self):
        return self.inner.policy

    @policy.setter
    def policy(self, value) -> None:
        self.inner.policy = value

    @property
    def epsilon(self) -> float:
        return self.inner.epsilon

    @epsilon.setter
    def epsilon(self, value: float) -> None:
        self.inner.epsilon = float(np.clip(value, 0.0, 1.0))

    def begin_episode(self) -> None:
        if self.fitted:
            return
        n_actions = len(self.action_space)
        if n_actions == 2:
            prob = float(self.rng.uniform(self.low, self.high))
            probs = np.asarray([1.0 - prob, prob], dtype=float)
            # The minority action must not always be the same index; otherwise
            # every cold-start episode favours action 0 and the initial world /
            # value / risk data is systematically biased toward one side.
            if self.favored_index is None:
                if self.mode == "first":
                    favored = 0
                elif self.mode == "alternate":
                    favored = self._episode_count % 2
                    self._episode_count += 1
                else:
                    favored = None
            else:
                favored = int(self.favored_index)
            if favored is None:
                if float(self.rng.rand()) < 0.5:
                    probs = probs[::-1]
            elif int(favored) == 1:
                probs = probs[::-1]
            self._episode_probs = probs
        else:
            self._episode_probs = self.rng.dirichlet(np.full(n_actions, 0.5))

    def mark_fitted(self) -> None:
        self.fitted = True

    def act(self, state: State, history: np.ndarray | None = None) -> int:
        if not self.fitted:
            self.last_explored = True
            if self._episode_probs is None:
                self.begin_episode()
            index = int(self.rng.choice(len(self.action_space), p=self._episode_probs))
            return int(self.action_space[index])
        action = self.inner.act(state, history=history)
        self.last_explored = self.inner.last_explored
        return action
