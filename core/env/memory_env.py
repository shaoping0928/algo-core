"""Delayed cue-match task for testing state memory.

Each trial shows a cue for one frame, hides it for ``delay`` frames, and then
asks the agent to reproduce it with the action (``action == cue``).  The
observation carries the cue one-hot only on the cue frame; during the delay
the cue channels are zero, so answering correctly requires the learner to carry
the cue in its own state rather than read it from the current observation.

``visible=True`` keeps the cue one-hot in every frame of the trial.  That
variant needs no memory and is the control: if the control learns and the
hidden variant does not, the gap measures the memory mechanism rather than the
planner or the data path.

The episode has a fixed frame budget (like the sequence and text adapters), and
the score is the number of correct reproductions (``passed``).
"""
from __future__ import annotations

from collections import deque
import numpy as np


class DelayedCueMatchEnv:
    """Cue-delay-response task with an optional visible-cue control."""

    def __init__(
        self,
        seed: int = 0,
        cues: int = 4,
        delay: int = 3,
        lag: int = 0,
        cap: int = 120,
        visible: bool = False,
    ):
        self.seed = int(seed)
        self.cues = max(int(cues), 2)
        self.delay = max(int(delay), 1)
        self.lag = max(int(lag), 0)
        self.cap = max(int(cap), self.delay + 2)
        self.visible = bool(visible)
        self.action_space = tuple(range(self.cues))
        self.reset()

    def reset(self):
        self._rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self._q = deque([0] * (self.lag + 1), maxlen=self.lag + 1)
        self.t = 0
        self.dead = False
        self.passed = 0
        self._alive = 0.0
        self._start_trial()
        return self.obs()

    def _start_trial(self):
        self.cue = int(self._rng.randint(self.cues))
        self.phase = 0

    def pending(self):
        return list(self._q)[1:]

    def _responds_now(self) -> bool:
        return self.phase >= self.delay + 1

    def feedback(self) -> dict:
        if getattr(self, "_last_correct", False):
            return dict(dopamine=1.0, pain=0.0)
        return dict(dopamine=0.0, pain=0.0 if not self.dead else 1.0)

    def obs(self) -> np.ndarray:
        onehot = np.zeros(self.cues, dtype=np.float32)
        if self.visible or self.phase == 0:
            onehot[self.cue] = 1.0
        phase = float(self.phase) / float(self.delay + 1)
        return np.concatenate([
            onehot, np.asarray([phase, self._alive], dtype=np.float32),
        ])

    def step(self, action):
        self._q.append(int(action))
        eff_action = int(self._q[0])
        self._last_correct = False
        if self._responds_now():
            if eff_action == self.cue:
                self._last_correct = True
                self.passed += 1
            self._start_trial()
        else:
            self.phase += 1
        self.t += 1
        self.dead = self.t >= self.cap
        self._alive += 0.0 if self.dead else 1.0
        return self.obs(), 1.0 if self._last_correct else 0.0, self.dead


def make_memory_factory(
    cues: int = 4,
    delay: int = 3,
    lag: int = 0,
    cap: int = 120,
    visible: bool = False,
):
    """Return an ``env_factory(seed, **kwargs)`` compatible with the runner."""
    def _factory(seed, **_ignored):
        return DelayedCueMatchEnv(
            seed=int(seed), cues=int(cues), delay=int(delay),
            lag=int(lag), cap=int(cap), visible=bool(visible),
        )
    return _factory
