"""Generic history/context construction for non-Markov state streams.

The component turns a raw observation/action stream into an augmented feature
matrix containing the current state and selected past states/actions.  It has no
task-specific feature names: callers choose numeric observation/action features,
and the lag set is a generic configuration.

This is an input adapter for ``PredictiveState``; it does not change the default
stack.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HistoryContextConfig:
    strides: tuple[int, ...] = (1, 2, 4)
    include_current: bool = True
    pad: str = "zero"


class HistoryContext:
    """Build current + lagged state/action features without crossing episodes."""

    def __init__(self, config: HistoryContextConfig | None = None):
        self.config = config or HistoryContextConfig()
        if self.config.pad not in ("zero", "edge"):
            raise ValueError("pad must be 'zero' or 'edge'")
        if any(int(lag) <= 0 for lag in self.config.strides):
            raise ValueError("strides must be positive")
        self.state_dim_: int | None = None
        self.action_dim_: int | None = None

    def fit(self, states, actions=None, episodes=None):
        states = np.asarray(states, dtype=float)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        self.state_dim_ = int(states.shape[1])
        if actions is not None:
            actions = np.asarray(actions, dtype=float)
            if actions.ndim == 1:
                actions = actions[:, None]
            if actions.ndim != 2:
                raise ValueError("actions must be 1D or 2D")
            self.action_dim_ = int(actions.shape[1])
        else:
            self.action_dim_ = 0
        if episodes is not None and len(episodes) != len(states):
            raise ValueError("episodes and states must have the same length")
        return self

    @property
    def dim(self) -> int:
        if self.state_dim_ is None:
            raise RuntimeError("fit must be called first")
        current = self.state_dim_ if self.config.include_current else 0
        lags = len(self.config.strides)
        return current + lags * self.state_dim_ + lags * self.action_dim_

    def feature_names(self) -> list[str]:
        if self.state_dim_ is None:
            raise RuntimeError("fit must be called first")
        names = []
        if self.config.include_current:
            names.extend("state_%d" % index for index in range(self.state_dim_))
        for lag in self.config.strides:
            names.extend(
                "state_lag_%d_%d" % (lag, index)
                for index in range(self.state_dim_)
            )
        for lag in self.config.strides:
            names.extend(
                "action_lag_%d_%d" % (lag, index)
                for index in range(self.action_dim_)
            )
        return names

    def transform(self, states, actions=None, episodes=None) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        if self.state_dim_ is None:
            self.fit(states, actions, episodes)
        if states.shape[1] != self.state_dim_:
            raise ValueError("state dimension changed after fit")
        if actions is None:
            action_matrix = np.zeros((len(states), 0), dtype=float)
        else:
            action_matrix = np.asarray(actions, dtype=float)
            if action_matrix.ndim == 1:
                action_matrix = action_matrix[:, None]
            if action_matrix.ndim != 2:
                raise ValueError("actions must be 1D or 2D")
            if action_matrix.shape[1] != self.action_dim_:
                raise ValueError("action dimension changed after fit")
        if episodes is None:
            episodes = np.zeros(len(states), dtype=int)
        else:
            episodes = np.asarray(episodes)
            if len(episodes) != len(states):
                raise ValueError("episodes and states must have the same length")

        groups: dict[int, list[int]] = {}
        for index, episode in enumerate(episodes):
            groups.setdefault(int(episode), []).append(index)

        columns = []
        if self.config.include_current:
            columns.append(states)
        for lag in self.config.strides:
            lagged = np.zeros_like(states)
            for indices in groups.values():
                indices = np.asarray(indices, dtype=int)
                for position in range(len(indices)):
                    if position - lag >= 0:
                        lagged[indices[position]] = states[indices[position - lag]]
                    elif self.config.pad == "edge":
                        lagged[indices[position]] = states[indices[0]]
            columns.append(lagged)
        for lag in self.config.strides:
            lagged = np.zeros_like(action_matrix)
            for indices in groups.values():
                indices = np.asarray(indices, dtype=int)
                for position in range(len(indices)):
                    if position - lag >= 0:
                        lagged[indices[position]] = action_matrix[
                            indices[position - lag]
                        ]
                    elif self.config.pad == "edge":
                        lagged[indices[position]] = action_matrix[indices[0]]
            columns.append(lagged)
        return np.column_stack(columns)
