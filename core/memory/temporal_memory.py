"""Temporal memory: the causal change, with a smoothed offline training signal.

The component appends the frame-to-frame change of the base observation to every
observation.  At decision time the change is causal:

    block_t = obs_t - obs_{t-1}

which is the change that *produced* frame ``t``.  During offline collection the
next observation is already available, so the rows used for fitting are
rewritten to the change that *leaves* each frame:

    block_t = obs_{t+1} - obs_t

This is a training-time smoothing pass over collected data only.  The deployed
policy never reads a future observation; it runs with the causal block.  The
component therefore supplies the same coordinates in both phases while the
training signal is one frame more current.

A terminal transition has no successor, so the smoothed target for its next
observation does not exist.  The adapter exposes ``world_drop_terminal`` and the
one-step world model is fitted without those rows; the runtime still trains on
the terminal row (its death signal is real), and the causal block is kept there.

Everything is algebraic and task-agnostic: the block is a difference of the
observation the adapter already produces, and no task constant enters it.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np


class TemporalMemoryEnv:
    """Append a change block; optionally rewrite collected rows to look ahead."""

    world_drop_terminal = True

    def __init__(self, env: Any, gain: float = 1.0):
        self.env = env
        self.gain = float(gain)
        self.base_dim = int(
            np.asarray(env.obs(), dtype=np.float64).reshape(-1).size
        )
        self._previous = None
        self._last_base = None
        self._last_out = None

    def __getattr__(self, name: str):
        return getattr(self.env, name)

    def _augment(self, base) -> np.ndarray:
        base = np.asarray(base, dtype=np.float64).reshape(-1)
        previous = base if self._previous is None else self._previous
        block = self.gain * (base - previous)
        return np.concatenate([base, block]).astype(np.float32)

    def _emit(self, base) -> np.ndarray:
        base = np.asarray(base, dtype=np.float64).reshape(-1)
        if self._last_base is not None and np.array_equal(base, self._last_base):
            return self._last_out
        out = self._augment(base)
        self._previous = base.copy()
        self._last_base = base.copy()
        self._last_out = out
        return out

    def reset(self):
        base = np.asarray(self.env.reset(), dtype=np.float64).reshape(-1)
        self._previous = base.copy()
        self._last_base = base.copy()
        self._last_out = self._augment(base)
        return self._last_out

    def obs(self) -> np.ndarray:
        return self._emit(self.env.obs())

    def step(self, action):
        result = self.env.step(action)
        out = self._emit(self.env.obs())
        if isinstance(result, tuple) and len(result) == 3:
            return out, result[1], result[2]
        return out

    def smooth_observations(self, rows) -> None:
        """Rewrite a collected stream to the change leaving each frame."""
        if not rows or self.base_dim <= 0:
            return
        episodes = []
        current = []
        for row in rows:
            current.append(row)
            if bool(row.get("done", False)):
                episodes.append(current)
                current = []
        if current:
            episodes.append(current)
        for sequence in episodes:
            for index, row in enumerate(sequence):
                obs = np.asarray(row["obs"], dtype=float).reshape(-1).copy()
                nxt = np.asarray(row["next_obs"], dtype=float).reshape(-1).copy()
                obs[self.base_dim:] = self.gain * (
                    nxt[:self.base_dim] - obs[:self.base_dim]
                )
                if index + 1 < len(sequence):
                    follow = sequence[index + 1]
                    nxt[self.base_dim:] = self.gain * (
                        np.asarray(follow["next_obs"], dtype=float)
                        [:self.base_dim]
                        - np.asarray(follow["obs"], dtype=float)[:self.base_dim]
                    )
                row["obs"] = obs
                row["next_obs"] = nxt


def wrap_env_factory_with_temporal_memory(
    env_factory: Callable,
    gain: float = 1.0,
) -> Callable:
    """Return a factory whose environments carry the temporal change block."""
    def factory(seed, spacing=None, gravity=None, flap=None, speed=None):
        return TemporalMemoryEnv(
            env_factory(
                seed, spacing=spacing, gravity=gravity, flap=flap, speed=speed,
            ),
            gain=gain,
        )

    return factory
