"""Connect a simulated world to the architecture loop.

The loop needs three things: an observation in, an action out, and the
world's own dopamine / pain on the way back. This module only translates a
world that already speaks that triple. It does not read the observation.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .types import Signal


class ConnectedWorld:
    """One world, seen through the shared environment contract."""

    def __init__(self, world, action_space=(0, 1), lag: int = 0):
        self.world = world
        self.action_space = tuple(int(action) for action in action_space)
        if not self.action_space:
            raise ValueError("a world needs at least one action")
        self.lag = max(int(lag), 0)
        self._pending = deque(
            [self.action_space[0]] * (self.lag + 1), maxlen=self.lag + 1,
        )
        sample = np.asarray(world.obs(), dtype=float).reshape(-1)
        if sample.size == 0:
            raise ValueError("a world observation cannot be empty")
        self.obs_dim = int(sample.size)

    def reset(self) -> np.ndarray:
        self._pending = deque(
            [self.action_space[0]] * (self.lag + 1), maxlen=self.lag + 1,
        )
        out = self.world.reset()
        if out is None:
            out = self.world.obs()
        return np.asarray(out, dtype=float).reshape(-1)

    def step(self, action: int):
        self._pending.append(int(action))
        obs, reward, done = self.world.step(self._pending[0])
        done = bool(done)
        signal = _signal(self.world, reward, done)
        return np.asarray(obs, dtype=float).reshape(-1), signal, done


def connect_world(world, action_space=None, lag: int = 0) -> ConnectedWorld:
    """Return the world in the form ``System`` already collects."""
    if action_space is None:
        action_space = getattr(world, "action_space", (0, 1))
    return ConnectedWorld(world, action_space=action_space, lag=lag)


def make_flappy_env(max_t: int = 1200, lag: int = 0, **world_args):
    """Factory for the existing Flappy world. Only the seed reaches ``System``."""

    def factory(seed: int) -> ConnectedWorld:
        from core.legacy.env.flappy import Flappy

        world = Flappy(int(seed), max_t=int(max_t), **world_args)
        return connect_world(world, action_space=(0, 1), lag=lag)

    return factory


def _signal(world, reward, done: bool) -> Signal:
    if hasattr(world, "feedback"):
        feedback = world.feedback()
        return Signal(
            dopamine=float(feedback.get("dopamine", 0.0)),
            pain=float(feedback.get("pain", 0.0)),
            done=done,
        )
    value = float(reward)
    return Signal(
        dopamine=max(value, 0.0),
        pain=max(-value, 0.0),
        done=done,
    )
