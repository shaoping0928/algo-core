"""Tests for the temporal memory adapter and its training smoothing."""
from __future__ import annotations

import unittest

import numpy as np


class TemporalMemoryTests(unittest.TestCase):
    def _env(self, seed=0, lag=0):
        from cartpole_env import make_cartpole_factory
        return make_cartpole_factory(lag=lag, cap=50, partial=True)(seed)

    def test_observation_gains_a_change_block(self):
        from temporal_memory import TemporalMemoryEnv

        env = TemporalMemoryEnv(self._env())
        obs = env.obs()
        self.assertEqual(obs.size, 6)
        # The first frame has no predecessor: the block is zero.
        self.assertTrue(np.allclose(obs[3:], 0.0))

    def test_step_block_is_the_causal_change(self):
        from temporal_memory import TemporalMemoryEnv

        env = TemporalMemoryEnv(self._env())
        env.obs()  # seed the first frame
        before = np.asarray(env.env.obs(), dtype=float).reshape(-1)
        obs, _reward, _dead = env.step(1)
        after = np.asarray(env.env.obs(), dtype=float).reshape(-1)
        self.assertTrue(np.allclose(obs[:3], after))
        self.assertTrue(np.allclose(obs[3:], after - before))

    def test_smoothing_uses_the_change_leaving_the_frame(self):
        from temporal_memory import TemporalMemoryEnv

        env = TemporalMemoryEnv(self._env())
        rows = []
        frames = [
            np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            np.asarray([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
            np.asarray([0.3, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ]
        for index, obs in enumerate(frames):
            rows.append(dict(
                obs=obs.copy(),
                next_obs=frames[index + 1].copy()
                if index + 1 < len(frames) else frames[index].copy(),
                done=index == len(frames) - 1,
            ))
        env.base_dim = 3
        env.smooth_observations(rows)
        self.assertTrue(np.allclose(rows[0]["obs"][3:], [0.1, 0.0, 0.0]))
        self.assertTrue(np.allclose(rows[1]["obs"][3:], [0.2, 0.0, 0.0]))
        # The terminal row keeps its causal target and closes the episode.
        self.assertTrue(rows[2]["done"])

    def test_factory_exposes_drop_terminal_flag(self):
        from cartpole_env import make_cartpole_factory
        from temporal_memory import wrap_env_factory_with_temporal_memory

        base = make_cartpole_factory(lag=0, cap=50, partial=True)
        factory = wrap_env_factory_with_temporal_memory(base)
        env = factory(0)
        self.assertTrue(env.world_drop_terminal)
        self.assertTrue(hasattr(env, "smooth_observations"))

    def test_repeated_observation_after_step_zeros_the_change_block(self):
        from temporal_memory import TemporalMemoryEnv

        class _StubEnv:
            def __init__(self):
                self._frames = [
                    np.asarray([1.0, 2.0]),
                    np.asarray([4.0, 6.0]),
                    np.asarray([4.0, 6.0]),
                ]
                self._idx = 0

            def reset(self):
                self._idx = 0
                return self._frames[0]

            def obs(self):
                return self._frames[self._idx]

            def step(self, _action):
                self._idx = min(self._idx + 1, len(self._frames) - 1)
                return self._frames[self._idx], 0.0, False

        env = TemporalMemoryEnv(_StubEnv())
        o0 = env.obs()
        self.assertTrue(np.allclose(o0, [1.0, 2.0, 0.0, 0.0]))
        o1, _, _ = env.step(0)
        self.assertTrue(np.allclose(o1, [4.0, 6.0, 3.0, 4.0]))
        # Repeated obs() within the same frame stays idempotent.
        self.assertTrue(np.allclose(env.obs(), [4.0, 6.0, 3.0, 4.0]))
        # Stepping into an identical observation must zero the change block.
        o2, _, _ = env.step(0)
        self.assertTrue(np.allclose(o2, [4.0, 6.0, 0.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
