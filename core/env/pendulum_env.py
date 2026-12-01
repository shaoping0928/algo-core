"""Self-contained delayed torque-limited pendulum for cross-task testing.

Structurally different from the other adapters:

  - one rotational degree of freedom driven by three discrete torque levels
    (no cart, no translation), against a single unstable equilibrium;
  - 4D observation ``[theta, theta_dot, sin(theta), alive_clock]`` with the
    angle measured from upright, so the task is angle stabilisation rather
    than track balancing;
  - the same configurable action-execution delay and ``env_factory`` protocol
    as ``DelayedCartPole``.

The learner never sees the physics: the adapter only maps observations,
actions and feedback into the shared frame protocol.
"""
from __future__ import annotations

from collections import deque
import math
import numpy as np


class DelayedPendulum:
    """Torque-limited inverted pendulum with configurable action delay."""

    def __init__(
        self,
        seed: int = 0,
        lag: int = 2,
        gravity: float = 9.8,
        length: float = 1.0,
        mass: float = 1.0,
        damping: float = 0.10,
        torque_mag: float = 3.0,
        torque_levels: int = 3,
        dt: float = 0.02,
        theta_threshold: float = 0.60,
        rate_threshold: float = 8.0,
        cap: int = 400,
    ):
        self.seed = int(seed)
        self.lag = max(int(lag), 0)
        self.gravity = float(gravity)
        self.length = float(length)
        self.mass = float(mass)
        self.damping = float(damping)
        self.torque_mag = float(torque_mag)
        self.torque_levels = max(int(torque_levels), 3)
        self.dt = float(dt)
        self.theta_threshold = float(theta_threshold)
        self.rate_threshold = float(rate_threshold)
        self.max_t = int(cap)
        self.action_space = tuple(range(self.torque_levels))
        self.reset()

    def reset(self):
        rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        # Start close to the upright equilibrium so the task is stabilisation,
        # not a long-horizon swing-up.
        self.theta = float(rng.uniform(-0.08, 0.08))
        self.theta_dot = float(rng.uniform(-0.2, 0.2))
        self._q = deque([0] * (self.lag + 1), maxlen=self.lag + 1)
        self.t = 0
        self.dead = False
        self.passed = 0
        self._alive = 0.0
        return self.obs()

    def pending(self):
        return list(self._q)[1:]

    def feedback(self) -> dict:
        return dict(
            dopamine=0.0 if self.dead else 1.0,
            pain=1.0 if self.dead else 0.0,
        )

    def obs(self) -> np.ndarray:
        # `theta` already carries the angle information; a redundant
        # `sin(theta)` channel only duplicates a dimension for the cell and
        # nearest-node machinery, so keep the observation minimal.
        return np.asarray(
            [self.theta, self.theta_dot, self._alive],
            dtype=np.float32,
        )

    def step(self, action):
        self._q.append(int(action))
        eff_action = int(self._q[0])
        level = (float(eff_action) / float(self.torque_levels - 1)) * 2.0 - 1.0
        torque = level * self.torque_mag

        theta_acc = (
            self.gravity / self.length * math.sin(self.theta)
            - self.damping * self.theta_dot
            + torque / (self.mass * self.length ** 2)
        )
        self.theta_dot = self.theta_dot + self.dt * theta_acc
        self.theta = self.theta + self.dt * self.theta_dot
        self.t += 1

        terminated = bool(
            abs(self.theta) > self.theta_threshold
            or abs(self.theta_dot) > self.rate_threshold
        )
        self.dead = terminated
        dopamine = 0.0 if terminated else 1.0
        self._alive += dopamine
        return self.obs(), dopamine, terminated


def make_pendulum_factory(lag: int = 2, cap: int = 400, **physics_kw):
    """Return an ``env_factory(seed, **kwargs)`` compatible with the runner."""
    def _factory(seed, **_ignored):
        return DelayedPendulum(
            seed=int(seed), lag=int(lag), cap=int(cap), **physics_kw
        )
    return _factory
