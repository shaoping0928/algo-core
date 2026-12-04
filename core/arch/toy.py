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

    def __init__(self, length: int = 5, seed: int = 0, scalar: bool = False):
        self.length = max(int(length), 3)
        self.scalar = bool(scalar)
        self.action_space = (0, 1)
        self.obs_dim = 1 if self.scalar else self.length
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
        if self.scalar:
            return np.asarray(
                [self.pos / float(self.length - 1)], dtype=float,
            )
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

    def analytic_q(self, gamma: float = 0.99):
        """Optimal action values and state values by value iteration."""
        values = np.zeros(self.length, dtype=float)
        q_values = np.zeros((self.length, 2), dtype=float)
        for _ in range(1000):
            for pos in range(1, self.goal):
                for action in (0, 1):
                    nxt = pos + (1 if action == 1 else -1)
                    if nxt == self.goal:
                        reward, done = 1.0, True
                    elif nxt == self.cliff:
                        reward, done = 0.0, True
                    else:
                        reward, done = 0.0, False
                    q_values[pos, action] = reward + (
                        0.0 if done else float(gamma) * values[nxt]
                    )
            updated = values.copy()
            for pos in range(1, self.goal):
                updated[pos] = float(np.max(q_values[pos]))
            if float(np.max(np.abs(updated - values))) < 1e-12:
                values = updated
                break
            values = updated
        return q_values, values


class CueWalk:
    """Cue -> delay -> side choice, with the cue hidden after the first frame.

    The observation is ``[cue0, cue1, phase, side]``; the cue is only visible
    at phase 0.  At phase 1 the agent chooses a side (action 1 = right); the
    cued side gives dopamine, the other gives pain.  A memory of the first
    frame is therefore necessary: without it the two cues are indistinguishable
    at the choice frame.
    """

    def __init__(self, seed: int = 0):
        self.action_space = (0, 1)
        self.obs_dim = 4
        self.seed = int(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self.cue = int(rng.randint(2))
        self.phase = 0
        self.side = 0
        return self.obs()

    def obs(self) -> np.ndarray:
        vector = np.zeros(4, dtype=float)
        if self.phase == 0:
            vector[self.cue] = 1.0
        vector[2] = float(self.phase)
        vector[3] = float(self.side)
        return vector

    def step(self, action: int):
        if self.phase == 0:
            self.phase = 1
            return self.obs(), Signal(), False
        if self.phase == 1:
            self.side = 1 if int(action) == 1 else -1
            correct = (
                (self.cue == 1 and self.side == 1)
                or (self.cue == 0 and self.side == -1)
            )
            self.phase = 2
            if correct:
                return self.obs(), Signal(dopamine=1.0, done=True), True
            return self.obs(), Signal(pain=1.0, done=True), True
        return self.obs(), Signal(done=True), True


class CueDelayWalk:
    """Cue -> variable delay -> side choice, with the cue hidden after frame 0.

    Same observation layout as :class:`CueWalk`, but the choice is delayed by
    ``delay`` frames.  A longer history is required to carry the cue to the
    choice frame and one frame beyond it.
    """

    def __init__(self, seed: int = 0, delay: int = 3):
        self.action_space = (0, 1)
        self.obs_dim = 4
        self.delay = max(int(delay), 1)
        self.seed = int(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self.cue = int(rng.randint(2))
        self.phase = 0
        self.side = 0
        return self.obs()

    def obs(self) -> np.ndarray:
        vector = np.zeros(4, dtype=float)
        if self.phase == 0:
            vector[self.cue] = 1.0
        vector[2] = float(self.phase)
        vector[3] = float(self.side)
        return vector

    def step(self, action: int):
        if self.phase < self.delay:
            self.phase += 1
            return self.obs(), Signal(), False
        self.side = 1 if int(action) == 1 else -1
        correct = (
            (self.cue == 1 and self.side == 1)
            or (self.cue == 0 and self.side == -1)
        )
        self.phase += 1
        if correct:
            return self.obs(), Signal(dopamine=1.0, done=True), True
        return self.obs(), Signal(pain=1.0, done=True), True


class MultiCueWalk:
    """Several sequential cue bits, then a parity choice.

    Each cue is visible for one frame only, so the choice needs every cue in
    history.  The reward depends on the majority of all cue bits, not on any
    single cue.
    """

    def __init__(self, seed: int = 0, cues: int = 3):
        self.action_space = (0, 1)
        self.cues = max(int(cues), 2)
        self.obs_dim = self.cues + 2
        self.seed = int(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self.cue = rng.randint(0, 2, size=self.cues)
        self.phase = 0
        self.side = 0
        return self.obs()

    def obs(self) -> np.ndarray:
        vector = np.zeros(self.obs_dim, dtype=float)
        if self.phase < self.cues:
            vector[self.phase] = float(self.cue[self.phase])
        vector[self.cues] = float(self.phase)
        vector[self.cues + 1] = float(self.side)
        return vector

    def step(self, action: int):
        if self.phase < self.cues:
            self.phase += 1
            return self.obs(), Signal(), False
        target = int(np.sum(self.cue) >= (self.cues // 2 + 1))
        self.side = 1 if int(action) == 1 else -1
        correct = (
            (target == 1 and self.side == 1)
            or (target == 0 and self.side == -1)
        )
        self.phase += 1
        if correct:
            return self.obs(), Signal(dopamine=1.0, done=True), True
        return self.obs(), Signal(pain=1.0, done=True), True


class RegimeBandit:
    """One-step contextual bandit: the regime bit selects the correct action."""

    def __init__(self, seed: int = 0):
        self.action_space = (0, 1)
        self.obs_dim = 1
        self.seed = int(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self.regime = int(rng.randint(2))
        return self.obs()

    def obs(self) -> np.ndarray:
        return np.asarray([float(self.regime)], dtype=float)

    def step(self, action: int):
        correct = int(action) == self.regime
        if correct:
            return self.obs(), Signal(dopamine=1.0, done=True), True
        return self.obs(), Signal(done=True), True


class RegimeGoalMass:
    """PointMass whose goal side is selected by a hidden regime bit.

    The observation includes position and regime.  The goal is ``+1`` or ``-1``
    depending on the regime, so without the regime slot the same position and
    velocity are rewarded or punished differently across episodes.
    """

    def __init__(self, seed: int = 0, dt: float = 0.1, cap: int = 30):
        self.action_space = (0, 1, 2)
        self.obs_dim = 2
        self.dt = float(dt)
        self.cap = int(cap)
        self.seed = int(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self.p = 0.0
        self.v = 0.0
        self.regime = 1.0 if rng.randint(2) else -1.0
        self.goal = self.regime
        self.t = 0
        return self.obs()

    def obs(self) -> np.ndarray:
        return np.asarray([self.p, self.regime], dtype=float)

    def step(self, action: int):
        force = (-1.0, 0.0, 1.0)[int(action)]
        self.v += force * self.dt
        self.p += self.v * self.dt
        self.t += 1
        if abs(self.p) > 2.0:
            return self.obs(), Signal(pain=1.0, done=True), True
        if abs(self.p - self.goal) < 0.1 and abs(self.v) < 0.2:
            return self.obs(), Signal(dopamine=1.0, done=True), True
        if self.t >= self.cap:
            return self.obs(), Signal(done=True), True
        reward = max(
            0.0, 1.0 - abs(self.p - self.goal) - 0.2 * abs(self.v),
        )
        return self.obs(), Signal(dopamine=reward), False


class RegimePointMass:
    """PointMass whose action force is flipped by a hidden regime bit.

    The observation contains position and the regime bit, but the node layout
    can initially mask the regime slot.  With the regime hidden, the same action
    accelerates or decelerates depending on the episode; with it visible, the
    dynamics are learnable.
    """

    def __init__(self, seed: int = 0, dt: float = 0.1, cap: int = 30):
        self.action_space = (0, 1, 2)
        self.obs_dim = 2
        self.dt = float(dt)
        self.cap = int(cap)
        self.seed = int(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self.p = 1.0
        self.v = 0.0
        self.regime = 1.0 if rng.randint(2) else -1.0
        self.t = 0
        return self.obs()

    def obs(self) -> np.ndarray:
        return np.asarray([self.p, self.regime], dtype=float)

    def step(self, action: int):
        force = (-1.0, 0.0, 1.0)[int(action)] * self.regime
        self.v += force * self.dt
        self.p += self.v * self.dt
        self.t += 1
        if abs(self.p) > 2.0:
            return self.obs(), Signal(pain=1.0, done=True), True
        if abs(self.p) < 0.1 and abs(self.v) < 0.2:
            return self.obs(), Signal(dopamine=1.0, done=True), True
        if self.t >= self.cap:
            return self.obs(), Signal(done=True), True
        reward = max(0.0, 1.0 - abs(self.p) - 0.2 * abs(self.v))
        return self.obs(), Signal(dopamine=reward), False


class PointMass:
    """A one-dimensional point mass with a hidden velocity.

    The observation is the position only; the action is a force.  The dense
    signal rewards being close to the origin with a small velocity, so the
    optimal policy has to infer the velocity from the recent positions - the
    minimal test for the memory/belief channel.
    """

    def __init__(self, seed: int = 0, dt: float = 0.1, cap: int = 30):
        self.action_space = (0, 1, 2)
        self.obs_dim = 1
        self.dt = float(dt)
        self.cap = int(cap)
        self.seed = int(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        self.p = 1.0
        self.v = 0.0
        self.t = 0
        return self.obs()

    def obs(self) -> np.ndarray:
        return np.asarray([self.p], dtype=float)

    def step(self, action: int):
        force = (-1.0, 0.0, 1.0)[int(action)]
        self.v += force * self.dt
        self.p += self.v * self.dt
        self.t += 1
        if abs(self.p) > 2.0:
            return self.obs(), Signal(pain=1.0, done=True), True
        if abs(self.p) < 0.1 and abs(self.v) < 0.2:
            return self.obs(), Signal(dopamine=1.0, done=True), True
        if self.t >= self.cap:
            return self.obs(), Signal(done=True), True
        reward = max(0.0, 1.0 - abs(self.p) - 0.2 * abs(self.v))
        return self.obs(), Signal(dopamine=reward), False


class PointMassGoal(PointMass):
    """Point mass with a terminal goal bonus that dominates dense reward.

    This changes only the environment objective: position remains the sole
    observation, velocity remains hidden, and actions/dynamics are inherited
    from :class:`PointMass`. Initial states vary by seed. Reaching the goal
    emits a large dopamine bonus; intermediate reward retains the base task's
    smooth state feedback. Crossing the state boundary emits pain.
    """

    def reset(self) -> np.ndarray:
        rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self.p = float(rng.uniform(0.8, 1.2))
        self.v = float(rng.uniform(-0.05, 0.05))
        self.t = 0
        return self.obs()

    def step(self, action: int):
        force = (-1.0, 0.0, 1.0)[int(action)]
        self.v += force * self.dt
        self.p += self.v * self.dt
        self.t += 1
        if abs(self.p) > 2.0:
            return self.obs(), Signal(pain=1.0, done=True), True
        if abs(self.p) < 0.1 and abs(self.v) < 0.2:
            return self.obs(), Signal(dopamine=10.0, done=True), True
        if self.t >= self.cap:
            return self.obs(), Signal(done=True), True
        reward = max(0.0, 1.0 - abs(self.p) - 0.2 * abs(self.v))
        return self.obs(), Signal(dopamine=reward), False
