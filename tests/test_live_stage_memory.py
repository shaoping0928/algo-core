"""Tests for the online stage memory."""
from __future__ import annotations

import unittest

import numpy as np


class LiveStageMemoryTests(unittest.TestCase):
    def test_one_frame_pulse_survives_following_frames(self):
        from live_stage_memory import LiveStageMemory

        memory = LiveStageMemory(obs_dim=4, recent_nodes=2)
        for obs in (
            np.zeros(4), np.zeros(4),
            np.asarray([1.0, 0.0, 0.0, 0.0]),   # the cue frame
            np.zeros(4), np.zeros(4), np.zeros(4),
        ):
            memory.observe(obs)
        vector = memory.vector()[:memory.dim - 1].reshape(-1, 4)
        # The cue must still be recoverable from the summary while the current
        # observation is all zeros.
        self.assertGreater(float(np.max(vector[:, 0])), 0.5)

    def test_boundaries_track_surprise_not_time(self):
        from live_stage_memory import LiveStageMemory

        quiet = LiveStageMemory(obs_dim=3)
        for _ in range(20):
            quiet.observe(np.zeros(3))
        self.assertEqual(quiet.boundaries, 0)

        pulsed = LiveStageMemory(obs_dim=3)
        for step in range(20):
            obs = np.zeros(3)
            if step % 5 == 0:
                obs[1] = 1.0
            pulsed.observe(obs)
        self.assertGreaterEqual(pulsed.boundaries, 2)

    def test_wrapper_appends_a_fixed_width_summary(self):
        from live_stage_memory import wrap_env_factory_with_live_memory
        from memory_env import make_memory_factory

        base_factory = make_memory_factory(cues=4, delay=3, lag=0, cap=30)
        base_dim = base_factory(0).obs().size
        factory = wrap_env_factory_with_live_memory(
            base_factory, recent_nodes=2,
        )
        env = factory(0)
        self.assertEqual(env.obs().size, base_dim + base_dim * (2 + 2 * 2) + 1)
        for _ in range(10):
            env.step(0)
        self.assertEqual(env.obs().size, base_dim + base_dim * (2 + 2 * 2) + 1)

    def test_run_seed_smoke_with_live_memory(self):
        from evaluator import run_seed

        row = run_seed(dict(
            env="memory",
            seed=100,
            steps=300,
            coverage=0.1,
            cap=40,
            max_nodes=300,
            epochs=1,
            lag=0,
            live_memory_nodes=2,
            decision="chained",
            chain_chunk_size=2,
            chain_hops=3,
            chain_beam_width=4,
            chain_max_hops=5,
            chain_wide_beam_width=6,
            eval_seeds=[200],
            eval_episodes=2,
        ))
        self.assertEqual(len(row["evals"]), 2)


if __name__ == "__main__":
    unittest.main()
