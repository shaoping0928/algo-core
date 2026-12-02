"""Online stage memory: compress the stream into stage nodes while it runs.

This is the frame-level counterpart of the offline stage compression tree.  The
memory keeps one open stage (its entry state, running mean and length) and a
small queue of closed stage nodes.  A stage closes and a new one opens when the
observation changes sharply relative to its own running delta scale, i.e. the
boundary is learned from the signal itself: no task names, no fixed dimensions
beyond the observation width.

The open stage's entry state is part of the memory vector, so a one-frame event
(the cue frame in the memory task) stays available while the following frames
do not re-show it.  This is what turns the compression tree into working
memory: the summary is produced online and read at every decision, instead of
being fitted offline and used only at plan endpoints.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Callable

import numpy as np


class LiveStageMemory:
    """Online stage segmentation with a fixed-width summary vector."""

    def __init__(
        self,
        obs_dim: int,
        recent_nodes: int = 2,
        threshold: float = 2.0,
        min_dwell: int = 2,
        ref_ema: float = 0.02,
        eps: float = 1e-6,
    ):
        self.obs_dim = max(int(obs_dim), 1)
        self.recent_nodes = max(int(recent_nodes), 0)
        self.threshold = float(threshold)
        self.min_dwell = max(int(min_dwell), 1)
        self.ref_ema = float(np.clip(ref_ema, 0.0, 1.0))
        self.eps = float(eps)
        self.reset()

    def reset(self, initial=None) -> None:
        self.closed = deque(maxlen=self.recent_nodes)
        self.current_entry = np.zeros(self.obs_dim, dtype=np.float64)
        self.current_sum = np.zeros(self.obs_dim, dtype=np.float64)
        self.current_count = 0
        self.prev = None
        self.ref_mean = np.zeros(self.obs_dim, dtype=np.float64)
        self.ref_var = np.zeros(self.obs_dim, dtype=np.float64)
        self.seen = 0
        self.boundaries = 0
        # Diagnostic: the score of the most recent frame.  It is written on
        # every observation and read only by the probes, never by a decision.
        self.last_score = 0.0
        if initial is not None:
            start = np.asarray(initial, dtype=np.float64).reshape(-1)
            self._start(start)
            self.prev = start.copy()

    def _start(self, obs) -> None:
        self.current_entry = obs.copy()
        self.current_sum = obs.copy()
        self.current_count = 1

    def _close(self, next_obs) -> None:
        mean = self.current_sum / max(self.current_count, 1)
        self.closed.append(dict(
            entry=self.current_entry.copy(),
            mean=mean,
            delta=np.asarray(next_obs, dtype=np.float64).reshape(-1)
            - self.current_entry,
            count=int(self.current_count),
        ))
        self.boundaries += 1

    def observe(self, obs) -> None:
        """Feed one new observation (once per frame)."""
        current = np.asarray(obs, dtype=np.float64).reshape(-1)
        if current.size != self.obs_dim:
            return
        if self.prev is None:
            self._start(current)
            self.prev = current
            return
        delta = np.abs(current - self.prev)
        # Normalise by the long-run observation scale, not by the recent delta
        # scale: the latter adapts to periodic events and would stop treating a
        # repeated cue as a boundary.
        self.seen += 1
        alpha = max(self.ref_ema, 1.0 / max(self.seen, 1))
        self.ref_mean = (1.0 - alpha) * self.ref_mean + alpha * current
        self.ref_var = (
            (1.0 - alpha) * self.ref_var
            + alpha * (current - self.ref_mean) ** 2
        )
        # A floor keeps an unseen dimension from turning every tiny change into
        # a boundary, and lets the first observed change still be surprising.
        scale = np.maximum(np.sqrt(np.maximum(self.ref_var, 0.0)), 0.05) + self.eps
        surprise = delta / scale
        score = float(np.max(surprise)) if surprise.size else 0.0
        self.last_score = score
        self.current_sum += current
        self.current_count += 1
        if score >= self.threshold and self.current_count >= self.min_dwell:
            # The previous frame is the last of the closing stage.
            self._close(current)
            self._start(current)
        self.prev = current

    def vector(self) -> np.ndarray:
        count_norm = min(self.current_count / 16.0, 1.0)
        parts = [
            self.current_entry,
            self.current_sum / max(self.current_count, 1),
        ]
        for stage in reversed(self.closed):
            parts.append(stage["entry"])
            parts.append(stage["mean"])
        while len(parts) < 2 + 2 * self.recent_nodes:
            parts.append(np.zeros(self.obs_dim, dtype=np.float64))
        parts.append(np.asarray([count_norm], dtype=np.float64))
        return np.concatenate(parts).astype(np.float32)

    @property
    def dim(self) -> int:
        return (2 + 2 * self.recent_nodes) * self.obs_dim + 1


class LiveStageMemoryEnvWrapper:
    """Append the online stage summary to every ``obs()``."""

    def __init__(
        self,
        env: Any,
        recent_nodes: int = 2,
        threshold: float = 2.0,
    ):
        self.env = env
        base = np.asarray(env.obs(), dtype=np.float64).reshape(-1)
        self._memory = LiveStageMemory(
            base.size, recent_nodes=recent_nodes, threshold=threshold,
        )
        self._memory.reset(initial=base)

    def __getattr__(self, name: str):
        return getattr(self.env, name)

    def reset(self):
        base = np.asarray(self.env.reset(), dtype=np.float64).reshape(-1)
        self._memory.reset(initial=base)
        return self._augment(base)

    def _augment(self, base) -> np.ndarray:
        base = np.asarray(base, dtype=np.float32).reshape(-1)
        return np.concatenate([base, self._memory.vector()]).astype(np.float32)

    def obs(self) -> np.ndarray:
        return self._augment(self.env.obs())

    def step(self, action):
        result = self.env.step(action)
        base = np.asarray(self.env.obs(), dtype=np.float64).reshape(-1)
        self._memory.observe(base)
        if isinstance(result, tuple) and len(result) == 3:
            _obs, dopamine, dead = result
            return self._augment(base), dopamine, dead
        return result


def wrap_env_factory_with_live_memory(
    env_factory: Callable,
    recent_nodes: int = 2,
    threshold: float = 2.0,
) -> Callable:
    """Wrap an ``env_factory`` so every spawned env exposes online stage memory."""
    def factory(seed, spacing=None, gravity=None, flap=None, speed=None):
        env = env_factory(
            seed, spacing=spacing, gravity=gravity, flap=flap, speed=speed,
        )
        return LiveStageMemoryEnvWrapper(
            env, recent_nodes=recent_nodes, threshold=threshold,
        )

    return factory
