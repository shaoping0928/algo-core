"""Cross-task tests for partially observed CartPole (hidden velocities)."""
from __future__ import annotations

import unittest

import numpy as np


class PomdpCartPoleTests(unittest.TestCase):
    def test_observation_hides_the_velocities(self):
        from cartpole_env import DelayedCartPole

        env = DelayedCartPole(seed=0, lag=2, cap=40, partial=True)
        self.assertEqual(env.obs().shape, (3,))
        x, theta, alive = env.obs()
        self.assertAlmostEqual(float(x), float(env.state[0]), places=5)
        self.assertAlmostEqual(float(theta), float(env.state[2]), places=5)

    def test_dynamics_still_use_the_full_state(self):
        from cartpole_env import DelayedCartPole

        env = DelayedCartPole(seed=0, lag=0, cap=40, partial=True)
        before = env.state.copy()
        env.step(1)
        self.assertEqual(env.state.shape, (4,))
        self.assertFalse(np.allclose(env.state, before))

    def test_run_seed_smoke_with_live_memory(self):
        from evaluator import run_seed

        row = run_seed(dict(
            env="cartpole_pomdp",
            seed=100,
            steps=300,
            coverage=0.1,
            cap=60,
            max_nodes=300,
            epochs=1,
            lag=2,
            live_memory_nodes=2,
            live_memory_threshold=2.0,
            eval_seeds=[200],
            eval_episodes=2,
        ))
        self.assertEqual(len(row["evals"]), 2)
        self.assertTrue(all("frames" in item for item in row["evals"]))


if __name__ == "__main__":
    unittest.main()
