"""Multi-horizon termination/outcome model (``Tk``).

``RidgeWorldModel`` predicts the next state (``T1``).  This model predicts
whether an episode terminates within ``k`` steps, whether it terminates in
pain, and whether it terminates in a positive outcome, for a small set of
horizons.  The future actions are those the behavior policy actually took; the
model is therefore a survival/risk prior for the current behavior, not an
action-sequence planner.  The planner combines it with the one-step outcome
head and the value field.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .types import State, StateTransition


class TerminationModel:
    """Ridge risk heads for ``done``/``pain``/``goal`` within ``k`` steps."""

    def __init__(
        self,
        state_dim: int,
        action_space: Sequence[int],
        horizons: Sequence[int] = (1, 2, 4, 8),
        ridge: float = 1e-3,
        positive_weight: float = 5.0,
        history_dim: int = 0,
        nonlinear: bool = False,
    ):
        self.state_dim = int(state_dim)
        self.action_space = tuple(int(a) for a in action_space)
        self.horizons = tuple(sorted(set(int(k) for k in horizons)))
        if any(horizon < 1 for horizon in self.horizons):
            raise ValueError("termination horizons must be positive")
        self.ridge = float(ridge)
        self.positive_weight = float(positive_weight)
        self.history_dim = max(int(history_dim), 0)
        self.nonlinear = bool(nonlinear)
        self.state_mean: np.ndarray | None = None
        self.state_std: np.ndarray | None = None
        self.weights: Dict[int, np.ndarray] = {}

    def _history_block(self, histories, count: int) -> np.ndarray:
        block = np.zeros((count, self.history_dim), dtype=float)
        if self.history_dim == 0 or histories is None:
            return block
        for index, history in enumerate(histories):
            values = np.asarray(
                np.zeros(0) if history is None else history, dtype=float,
            ).reshape(-1)
            take = min(int(values.size), self.history_dim)
            if take:
                block[index, :take] = values[:take]
        return block

    def _features(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        histories=None,
    ) -> np.ndarray:
        states = np.asarray(states, dtype=float).reshape(len(states), -1)
        actions = np.asarray(actions, dtype=int).reshape(-1)
        onehot = np.zeros((len(actions), len(self.action_space)), dtype=float)
        for column, action in enumerate(self.action_space):
            onehot[actions == action, column] = 1.0
        if self.nonlinear and self.state_mean is not None:
            z = np.clip((states - self.state_mean) / self.state_std, -5.0, 5.0)
            interactions = (
                z[:, :, None] * onehot[:, None, :]
            ).reshape(len(states), -1)
            parts = [z, z * z, np.abs(z), onehot, interactions]
        else:
            interactions = (
                states[:, :, None] * onehot[:, None, :]
            ).reshape(len(states), -1)
            parts = [states, onehot, interactions]
        if self.history_dim:
            parts.append(self._history_block(histories, len(actions)))
        parts.append(np.ones((len(states), 1)))
        return np.concatenate(parts, axis=1)

    def fit(self, transitions: Sequence[StateTransition]) -> None:
        self.weights.clear()
        if self.nonlinear and transitions:
            raw_states = np.asarray(
                [row.state.as_array() for row in transitions], dtype=float,
            )
            self.state_mean = raw_states.mean(axis=0)
            std = raw_states.std(axis=0)
            self.state_std = np.where(std > 1e-6, std, 1.0)
        else:
            self.state_mean = None
            self.state_std = None
        grouped: Dict[int, list] = {}
        for row in transitions:
            grouped.setdefault(int(row.episode), []).append(row)
        buckets = {
            horizon: {"x": [], "y": []} for horizon in self.horizons
        }
        max_horizon = max(self.horizons, default=0)
        for rows in grouped.values():
            rows.sort(key=lambda row: int(row.step))
            for index, row in enumerate(rows):
                features = self._features(
                    row.state.as_array()[None],
                    np.asarray([int(row.action)]),
                    [getattr(row, "history", None)],
                )[0]
                window = []
                for offset, item in enumerate(rows[index:index + max_horizon]):
                    if int(item.step) != int(row.step) + offset:
                        break
                    window.append(item)
                    if item.signal.done:
                        break
                for horizon in self.horizons:
                    observed = window[:horizon]
                    done = bool(observed[-1].signal.done)
                    if len(observed) < horizon and not done:
                        continue
                    pain = max(float(item.signal.pain) for item in observed)
                    goal = done and float(observed[-1].signal.dopamine) > 0.5
                    buckets[horizon]["x"].append(features)
                    buckets[horizon]["y"].append(
                        [float(done), float(pain), float(goal)]
                    )
        for horizon, bucket in buckets.items():
            x = np.asarray(bucket["x"], dtype=float)
            y = np.asarray(bucket["y"], dtype=float)
            if len(x) == 0:
                continue
            weights = np.ones_like(y)
            for column in range(3):
                weights[:, column] = np.where(
                    y[:, column] > 0.5, self.positive_weight, 1.0,
                )
            heads = np.zeros((x.shape[1], 3), dtype=float)
            for column in range(3):
                column_weights = weights[:, column]
                gram = (
                    x.T @ (x * column_weights[:, None])
                    + self.ridge * np.eye(x.shape[1])
                )
                heads[:, column] = np.linalg.solve(
                    gram, x.T @ (column_weights * y[:, column]),
                )
            self.weights[horizon] = heads

    def predict(
        self,
        state: State,
        action: int,
        history: np.ndarray | None = None,
    ) -> Dict[int, Dict[str, float]]:
        if not self.weights:
            return {}
        features = self._features(
            state.as_array()[None],
            np.asarray([int(action)]),
            [history],
        )
        result: Dict[int, Dict[str, float]] = {}
        for horizon, heads in self.weights.items():
            raw = (features @ heads).reshape(-1)
            result[horizon] = {
                "done": float(np.clip(raw[0], 0.0, 1.0)),
                "pain": float(np.clip(raw[1], 0.0, 1.0)),
                "goal": float(np.clip(raw[2], 0.0, 1.0)),
            }
        return result
