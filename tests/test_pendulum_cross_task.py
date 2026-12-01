"""Cross-task smoke tests for the delayed torque-limited pendulum."""
from __future__ import annotations

import unittest

import numpy as np


class DelayedPendulumTests(unittest.TestCase):
    def test_obs_shape_delay_and_feedback(self):
        from pendulum_env import DelayedPendulum

        env = DelayedPendulum(seed=42, lag=2, cap=200)
        self.assertEqual(env.obs().shape, (3,))
        self.assertEqual(len(env.pending()), 2)
        self.assertEqual(env.feedback(), dict(dopamine=1.0, pain=0.0))
        env.step(4)
        # Action is queued, not applied, until the delay has drained.
        self.assertEqual(len(env.pending()), 2)
        self.assertEqual(env.t, 1)

    def test_torque_pushes_the_angle_in_its_direction(self):
        from pendulum_env import DelayedPendulum

        right = DelayedPendulum(seed=0, lag=0, cap=50)
        right.theta = 0.0
        right.theta_dot = 0.0
        right.step(4)
        self.assertGreater(right.theta, 0.0)

        left = DelayedPendulum(seed=0, lag=0, cap=50)
        left.theta = 0.0
        left.theta_dot = 0.0
        left.step(0)
        self.assertLess(left.theta, 0.0)

    def test_leaving_the_upright_band_ends_the_episode(self):
        from pendulum_env import DelayedPendulum

        env = DelayedPendulum(seed=0, lag=0, cap=50)
        env.theta = 0.7
        env.theta_dot = 0.0
        _obs, dopamine, dead = env.step(2)
        self.assertTrue(dead)
        self.assertEqual(dopamine, 0.0)
        self.assertEqual(env.feedback()["pain"], 1.0)

    def test_zero_torque_falls_and_a_bang_bang_policy_holds(self):
        from pendulum_env import DelayedPendulum

        passive = DelayedPendulum(seed=3, lag=2, cap=400)
        while not passive.dead and passive.t < 400:
            passive.step(2)
        self.assertTrue(passive.dead)
        self.assertLess(passive.t, 100)

        active = DelayedPendulum(seed=3, lag=2, cap=400)
        while not active.dead and active.t < 400:
            state = active.theta + 0.4 * active.theta_dot
            active.step(0 if state > 0 else 4)
        self.assertGreater(active.t, 100)

    def test_run_seed_smoke(self):
        from evaluator import run_seed

        row = run_seed(dict(
            env="pendulum",
            seed=100,
            steps=300,
            coverage=0.1,
            cap=60,
            max_nodes=300,
            epochs=1,
            lag=2,
            horizon=4,
            eval_seeds=[200],
            eval_episodes=2,
        ))
        self.assertEqual(len(row["evals"]), 2)
        self.assertTrue(all("frames" in item for item in row["evals"]))


if __name__ == "__main__":
    unittest.main()
