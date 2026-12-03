"""A tiny analytic MDP for the architecture smoke test.

A one-dimensional walk: positions ``0 .. length-1``; ``0`` is the cliff
(pain), ``length-1`` is the goal (dopamine), the middle positions are neutral.
The observation is a one-hot position, so a linear world model and a linear
value field can represent the task exactly and the optimal values are known.
"""
from __future__ import annotations

import numpy as np

from .types import Signal


class LineWalk:
    """One-hot position, two actions (left/right), goal and cliff terminals."""

    def __init__(self, length: int = 5, seed: int = 0):
        self.length = max(int(length), 3)
        self.action_space = (0, 1)
        self.obs_dim = self.length
        self.goal = self.length - 1
        self.cliff = 0
        self.seed = int(seed)
        self.pos = self.length // 2
        self.reset()

    def reset(self) -> np.ndarray:
        rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self.pos = int(rng.randint(1, self.length - 1))
        return self.obs()

    def obs(self) -> np.ndarray:
        vector = np.zeros(self.length, dtype=float)
        vector[self.pos] = 1.0
        return vector

    def step(self, action: int):
        self.pos += 1 if int(action) == 1 else -1
        if self.pos >= self.goal:
            self.pos = self.goal
            return self.obs(), Signal(dopamine=1.0, done=True), True
        if self.pos <= self.cliff:
            self.pos = self.cliff
            return self.obs(), Signal(pain=1.0, done=True), True
        return self.obs(), Signal(), False

    def analytic_values(self, gamma: float = 0.99) -> np.ndarray:
        """Value of each position under the optimal (always-right) policy.

        The convention matches the reference value model: the value of a state
        includes the signal of entering it, so the goal is ``1`` and a middle
        position is ``gamma ** (goal - pos)``.
        """
        values = np.zeros(self.length, dtype=float)
        values[self.goal] = 1.0
        for pos in range(1, self.goal):
            values[pos] = float(gamma) ** (self.goal - pos)
        return values

    def optimal_action(self, pos: int) -> int:
        return 1 if 0 < pos < self.goal else 0
