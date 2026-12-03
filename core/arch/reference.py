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

from .types import Plan, Signal, State, StateTransition, Transition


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
                 alpha: float = 0.5):
        self.obs_dim = int(obs_dim)
        self.latent_dim = int(latent_dim)
        self.gain = float(gain)
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.belief = np.zeros(self.latent_dim, dtype=float)
        self.prev_obs = None

    @property
    def dim(self) -> int:
        return self.latent_dim

    def reset(self) -> None:
        self.belief = np.zeros(self.latent_dim, dtype=float)
        self.prev_obs = None

    def update(self, obs: np.ndarray, signal: Signal | None = None) -> None:
        observed = np.asarray(obs, dtype=float).reshape(-1)
        if self.prev_obs is None:
            self.prev_obs = observed[:self.obs_dim].copy()

    def vector(self) -> np.ndarray:
        return self.belief.copy()

    def correct(self, predicted_state: State, actual_obs: np.ndarray) -> None:
        actual = np.asarray(actual_obs, dtype=float).reshape(-1)
        if self.prev_obs is None:
            self.prev_obs = actual[:self.obs_dim].copy()
        observed_change = (
            actual[:self.obs_dim] - self.prev_obs[:self.obs_dim]
        ) * self.gain
        if self.latent_dim == self.obs_dim:
            observed_latent = observed_change
        elif self.latent_dim == 1:
            observed_latent = np.asarray([float(np.mean(observed_change))])
        else:
            observed_latent = np.resize(observed_change, self.latent_dim)
        predicted = predicted_state.as_array()
        predicted_latent = predicted[
            self.obs_dim:self.obs_dim + self.latent_dim
        ]
        self.belief = (
            (1.0 - self.alpha) * predicted_latent
            + self.alpha * observed_latent
        )
        self.prev_obs = actual[:self.obs_dim].copy()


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
    ):
        self._state_dim = int(state_dim)
        self.action_space = tuple(int(a) for a in action_space)
        self.ridge = float(ridge)
        self.weights = None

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

    def predict(
        self, state: State, action: int, history: np.ndarray,
    ) -> State:
        if self.weights is None:
            return State(state.as_array().copy())
        features = self._features(
            state.as_array()[None], np.asarray([int(action)]),
        )
        return State(features @ self.weights)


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
                 tau: float = 0.5):
        self._state_dim = int(state_dim)
        self.action_space = tuple(int(a) for a in action_space)
        self.gamma = float(gamma)
        self.ridge = float(ridge)
        self.quadratic = bool(quadratic)
        self.inner_iters = max(int(inner_iters), 1)
        self.tau = float(np.clip(tau, 0.0, 1.0))
        self.weights = None
        self.target_weights = None
        self.pain_weights = None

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

    def _q_batch(self, states: np.ndarray, weights=None) -> np.ndarray:
        design = self._design(states)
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
        actions = np.asarray([row.action for row in rows], dtype=int)
        rewards = np.asarray(
            [float(row.signal.dopamine) for row in rows], dtype=float,
        )
        done = np.asarray([bool(row.signal.done) for row in rows])
        pains = np.asarray(
            [float(row.signal.pain) for row in rows], dtype=float,
        )
        design = self._design(states)
        next_design = self._design(next_states)
        if self.weights is None:
            self.weights = [
                np.zeros(design.shape[1], dtype=float)
                for _ in self.action_space
            ]
            self.target_weights = [column.copy() for column in self.weights]
        gram_pain = (
            next_design.T @ next_design
            + self.ridge * np.eye(next_design.shape[1])
        )
        self.pain_weights = np.linalg.solve(
            gram_pain, next_design.T @ pains,
        )
        for _ in range(self.inner_iters):
            next_values = np.max(
                self._q_batch(next_states, self.target_weights), axis=1,
            )
            targets = rewards + np.where(
                done, 0.0, self.gamma * next_values,
            )
            for index, action in enumerate(self.action_space):
                mask = actions == action
                if not np.any(mask):
                    continue
                subset = design[mask]
                gram = (
                    subset.T @ subset
                    + self.ridge * np.eye(subset.shape[1])
                )
                self.weights[index] = np.linalg.solve(
                    gram, subset.T @ targets[mask],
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
        design = self._design(state.as_array()[None])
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
        design = self._design(state.as_array()[None])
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

    def __init__(self, horizon: int = 3):
        self.horizon = max(int(horizon), 1)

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
            states = []
            cost = 0.0
            for step, action in enumerate(sequence):
                current = world.predict(current, action, history)
                pain, val = value.intensities(current)
                cost += objective.step_cost(pain, val, step)
                states.append(current)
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

    def act(self, state: State) -> int:
        plan = self.planner.plan(
            state, self.world, self.value, self.objective,
            self.action_space, self.history,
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

    def act(self, state: State) -> int:
        if self.rng.rand() < self.epsilon:
            return int(self.action_space[self.rng.randint(len(self.action_space))])
        return int(self.policy.act(state))
