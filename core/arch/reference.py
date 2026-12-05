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

    def vector(self) -> np.ndarray:
        parts = list(reversed(self.frames))
        while len(parts) < self.history:
            parts.append(np.zeros(self.obs_dim, dtype=float))
        return np.concatenate(parts).astype(float)


class RidgeWorldModel:
    """One-step least-squares predictor over ``[state, action one-hot, 1]``."""

    def __init__(
        self,
        state_dim: int,
        action_space: Sequence[int],
        ridge: float = 1e-6,
        outcomes: bool = False,
        outcome_ridge: float = 1e-3,
        positive_weight: float = 5.0,
    ):
        self._state_dim = int(state_dim)
        self.action_space = tuple(int(a) for a in action_space)
        self.ridge = float(ridge)
        self.outcomes = bool(outcomes)
        self.outcome_ridge = float(outcome_ridge)
        self.positive_weight = float(positive_weight)
        self.weights = None
        self.signal_weights = None

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def _features(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float).reshape(len(states), -1)
        actions = np.asarray(actions, dtype=int).reshape(-1)
        onehot = np.zeros((len(actions), len(self.action_space)), dtype=float)
        for column, action in enumerate(self.action_space):
            onehot[actions == action, column] = 1.0
        return np.concatenate(
            [states, onehot, np.ones((len(states), 1))], axis=1,
        )

    def _signal_features(self, states: np.ndarray,
                         actions: np.ndarray) -> np.ndarray:
        """State, action and their interaction; outcomes are not additive."""
        states = np.asarray(states, dtype=float).reshape(len(states), -1)
        actions = np.asarray(actions, dtype=int).reshape(-1)
        onehot = np.zeros((len(actions), len(self.action_space)), dtype=float)
        for column, action in enumerate(self.action_space):
            onehot[actions == action, column] = 1.0
        interactions = (
            states[:, :, None] * onehot[:, None, :]
        ).reshape(len(states), -1)
        return np.concatenate(
            [states, onehot, interactions,
             np.ones((len(states), 1))],
            axis=1,
        )

    def fit(self, transitions: Sequence[StateTransition]) -> None:
        if not transitions:
            return
        states = np.asarray(
            [row.state.as_array() for row in transitions], dtype=float,
        )
        actions = np.asarray([row.action for row in transitions], dtype=int)
        targets = np.asarray(
            [row.next_state.as_array() for row in transitions], dtype=float,
        )
        features = self._features(states, actions)
        gram = features.T @ features + self.ridge * np.eye(features.shape[1])
        self.weights = np.linalg.solve(gram, features.T @ targets)
        if self.outcomes:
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
            signal_features = self._signal_features(states, actions)
            self.signal_weights = np.zeros(
                (signal_features.shape[1], 3), dtype=float,
            )
            for column in range(3):
                column_weights = weights[:, column]
                weighted = signal_features * column_weights[:, None]
                gram = (
                    signal_features.T @ weighted
                    + self.outcome_ridge
                    * np.eye(signal_features.shape[1])
                )
                self.signal_weights[:, column] = np.linalg.solve(
                    gram,
                    signal_features.T
                    @ (column_weights * signals[:, column]),
                )

    def predict_signal(
        self, state: State, action: int, history: np.ndarray,
    ) -> Signal:
        if not self.outcomes or self.signal_weights is None:
            return Signal()
        features = self._signal_features(
            state.as_array()[None], np.asarray([int(action)]),
        )
        raw = (features @ self.signal_weights).reshape(-1)
        return Signal(
            dopamine=max(0.0, float(raw[0])),
            pain=float(np.clip(raw[1], 0.0, 1.0)),
            done=bool(raw[2] >= 0.5),
        )

    def predict(
        self, state: State, action: int, history: np.ndarray,
    ) -> State:
        if self.weights is None:
            vector = state.as_array().copy()
        else:
            features = self._features(
                state.as_array()[None], np.asarray([int(action)]),
            )
            vector = np.asarray(features @ self.weights).reshape(-1)
        return State(
            vector,
            info=dict(state.info),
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

    def __init__(self, state_dim: int, action_space: Sequence[int],
                 gamma: float = 0.99, ridge: float = 1e-4,
                 quadratic: bool = False, inner_iters: int = 8,
                 tau: float = 0.5, risk_weight: float = 0.0,
                 goal_bonus: float = 0.0,
                 normalize: bool = False, feature_map=None,
                 error_weighting: bool = False, state_map=None):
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

    def _prepare(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float).reshape(len(states), -1)
        if self.normalize and self.state_mean is not None:
            states = (states - self.state_mean) / self.state_std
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

    def _state_design(self, state: State) -> np.ndarray:
        if self.state_map is not None:
            vector = np.asarray(
                self.state_map.transform(state), dtype=float,
            ).reshape(1, -1)
            return vector
        return self._design(state.as_array()[None])

    def _q_design(self, design: np.ndarray, weights=None) -> np.ndarray:
        weights = self.weights if weights is None else weights
        return np.stack(
            [design @ column for column in weights], axis=1,
        )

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
        rewards = np.asarray(
            [
                float(row.signal.dopamine)
                - self.risk_weight * float(row.signal.pain)
                + self.goal_bonus * float(
                    row.signal.done and row.signal.dopamine > 0.5
                )
                for row in rows
            ],
            dtype=float,
        )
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

    def q_values(self, state: State) -> np.ndarray:
        if self.weights is None:
            return np.zeros(len(self.action_space), dtype=float)
        design = self._state_design(state)
        return np.asarray(
            [float((design @ weights).reshape(-1)[0])
             for weights in self.weights],
            dtype=float,
        )

    def intensities(self, state: State) -> Tuple[float, float]:
        q_values = self.q_values(state)
        value = max(0.0, float(np.max(q_values)))
        if self.pain_weights is None:
            return 0.0, value
        design = self._state_design(state)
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
            q_values = np.asarray(value.q_values(state), dtype=float)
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

    def _termination_risk(self, state: State, action: int):
        if self.termination is None:
            return None
        predict = getattr(self.termination, "predict", None)
        if not callable(predict):
            return None
        return (predict(state, action) or {}).get(1)

    def _outcome(
        self, state: State, action: int, next_state: State, world, value,
        history: np.ndarray,
    ):
        """Return one-step ``(dopamine, pain, done, goal)`` estimates."""
        risk = self._termination_risk(state, action)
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
        pain, _value = value.intensities(next_state)
        return dopamine, float(pain), 0.0, 0.0

    def _plan_one_step(
        self, state, world, value, objective, actions, history,
    ) -> Plan:
        gamma = float(getattr(objective, "gamma", 0.99))
        q_current = np.asarray(value.q_values(state), dtype=float)
        best_action = actions[0]
        best_state = state
        best_score = -np.inf
        for index, action in enumerate(actions):
            next_state = world.predict(state, action, history)
            q_next = np.asarray(value.q_values(next_state), dtype=float)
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
                q_values = np.asarray(value.q_values(current), dtype=float)
                action = int(actions[int(np.argmax(q_values))])
        if discount != 0.0:
            q_values = np.asarray(value.q_values(current), dtype=float)
            total += discount * float(np.max(q_values))
        return total, sequence, states, max_pain

    def _plan_horizon(
        self, state, world, value, objective, actions, history,
    ) -> Plan:
        q_current = np.asarray(value.q_values(state), dtype=float)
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

    def act(self, state: State, history: np.ndarray | None = None) -> int:
        plan = self.planner.plan(
            state, self.world, self.value, self.objective,
            self.action_space, self.history if history is None else history,
        )
        return plan.first_action


class EpsilonGreedy:
    """Exploration wrapper around a deterministic policy."""

    def __init__(self, policy, action_space: Sequence[int], epsilon: float,
                 seed: int = 0):
        self.policy = policy
        self.action_space = tuple(int(a) for a in action_space)
        self.epsilon = float(np.clip(epsilon, 0.0, 1.0))
        self.rng = np.random.RandomState(int(seed))

    def act(self, state: State, history: np.ndarray | None = None) -> int:
        if self.rng.rand() < self.epsilon:
            return int(self.action_space[self.rng.randint(len(self.action_space))])
        if history is None:
            return int(self.policy.act(state))
        return int(self.policy.act(state, history=history))
