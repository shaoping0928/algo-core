"""Delayed cue-match task for testing state memory.

Each trial has four phases:

    0            cue frame (the cue one-hot is shown)
    1 .. delay   hidden frames (cue channels are zero)
    delay + 1    response frame (the agent answers with ``action == cue``)
    delay + 2    result frame (the old cue and the issued action are shown)

The next trial starts on the frame after the result.  The observation is
``[cue one-hot, last-action one-hot, phase, result, correct, alive]``.  The
result frame shows the old cue and the answer, so the transition that carries
the reward has a next state which depends on both.  Without that frame the next
observation would be the next (random) cue, independent of the answer, and a
next-state value readout could not rank the answers.

``visible=True`` keeps the cue one-hot on every frame of the trial.  That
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
        self.cap = max(int(cap), self.delay + 3)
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
        self._last_action = 0
        self._result_correct = 0.0
        self._start_trial()
        return self.obs()

    def _start_trial(self):
        self.cue = int(self._rng.randint(self.cues))
        self.phase = 0
        self._result_correct = 0.0

    def pending(self):
        return list(self._q)[1:]

    def _is_response(self) -> bool:
        return self.phase == self.delay + 1

    def _is_result(self) -> bool:
        return self.phase == self.delay + 2

    def feedback(self) -> dict:
        if getattr(self, "_last_correct", False):
            return dict(dopamine=1.0, pain=0.0)
        if getattr(self, "_last_wrong", False):
            # A miss costs something, like a wrong token in the sequence task;
            # otherwise the planner only has a positive channel to learn from.
            return dict(dopamine=0.0, pain=0.25)
        return dict(dopamine=0.0, pain=0.0 if not self.dead else 1.0)

    def obs(self) -> np.ndarray:
        cue = np.zeros(self.cues, dtype=np.float32)
        if self.visible or self.phase == 0 or self._is_result():
            cue[self.cue] = 1.0
        last = np.zeros(self.cues, dtype=np.float32)
        last[int(self._last_action)] = 1.0
        phase = float(self.phase) / float(self.delay + 2)
        result = 1.0 if self._is_result() else 0.0
        correct = float(self._result_correct) if self._is_result() else 0.0
        return np.concatenate([
            cue, last,
            np.asarray([phase, result, correct, self._alive], dtype=np.float32),
        ])

    def step(self, action):
        self._q.append(int(action))
        eff_action = int(self._q[0])
        self._last_action = eff_action
        self._last_correct = False
        self._last_wrong = False
        if self._is_response():
            correct = eff_action == self.cue
            if correct:
                self.passed += 1
                self._last_correct = True
            else:
                self._last_wrong = True
            self._result_correct = 1.0 if correct else 0.0
            self.phase = self.delay + 2
        elif self._is_result():
            self._start_trial()
        else:
            self.phase += 1
        self.t += 1
        self.dead = self.t >= self.cap
        self._alive += 0.0 if self.dead else 1.0
        return (
            self.obs(),
            1.0 if self._last_correct else 0.0,
            self.dead,
        )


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
