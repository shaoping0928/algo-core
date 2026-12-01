"""Cross-task tests for the delayed cue-match memory task."""
from __future__ import annotations

import unittest

import numpy as np


class DelayedCueMatchTests(unittest.TestCase):
    def test_cue_is_hidden_during_the_delay_and_shown_at_result(self):
        from memory_env import DelayedCueMatchEnv

        env = DelayedCueMatchEnv(seed=0, cues=4, delay=3, lag=0, cap=60)
        cue = env.cue
        self.assertEqual(float(env.obs()[cue]), 1.0)
        for _ in range(env.delay):
            env.step(0)
            self.assertTrue(np.all(env.obs()[:4] == 0.0))
        # The next step is the response, then the result frame shows the cue.
        env.step(0)
        self.assertAlmostEqual(float(env.obs()[8]), 4.0 / 5.0, places=5)
        self.assertEqual(float(env.obs()[9]), 0.0)
        env.step(0)
        self.assertEqual(float(env.obs()[9]), 1.0)
        self.assertEqual(float(env.obs()[cue]), 1.0)

    def test_correct_reproduction_increments_passed(self):
        from memory_env import DelayedCueMatchEnv

        env = DelayedCueMatchEnv(seed=1, cues=4, delay=2, lag=0, cap=60)
        for _ in range(3):
            cue = env.cue
            for _frame in range(env.delay + 3):
                action = cue if env.phase == env.delay + 1 else 0
                env.step(action)
        self.assertEqual(env.passed, 3)

    def test_visible_variant_keeps_the_cue(self):
        from memory_env import DelayedCueMatchEnv

        env = DelayedCueMatchEnv(
            seed=2, cues=4, delay=3, lag=0, cap=60, visible=True,
        )
        cue = env.cue
        for _ in range(env.delay + 2):
            env.step(0)
            self.assertEqual(float(env.obs()[cue]), 1.0)

    def test_run_seed_smoke(self):
        from evaluator import run_seed

        chain = dict(
            decision="chained",
            chain_chunk_size=2,
            chain_hops=3,
            chain_beam_width=4,
            chain_max_hops=5,
            chain_wide_beam_width=6,
        )
        for env_name in ("memory", "memory_visible"):
            row = run_seed(dict(
                env=env_name,
                seed=100,
                steps=300,
                coverage=0.1,
                cap=40,
                max_nodes=300,
                epochs=1,
                lag=0,
                eval_seeds=[200],
                eval_episodes=2,
                **chain,
            ))
            self.assertEqual(len(row["evals"]), 2)
            self.assertTrue(all("passes" in item for item in row["evals"]))


if __name__ == "__main__":
    unittest.main()
