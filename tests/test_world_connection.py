import unittest

from core.arch import SystemConfig, build_reference_system, connect_world, make_flappy_env
from core.legacy.env.flappy import Flappy


class WorldConnectionTests(unittest.TestCase):
    def test_flappy_feedback_is_the_signal_the_loop_reads(self):
        env = connect_world(Flappy(seed=0, max_t=2))
        obs = env.reset()
        self.assertEqual(obs.shape, (env.obs_dim,))
        self.assertEqual(env.action_space, (0, 1))
        alive, signal, done = env.step(0)
        self.assertEqual(alive.shape, (6,))
        self.assertFalse(done)
        self.assertEqual(signal.dopamine, 1.0)
        self.assertEqual(signal.pain, 0.0)
        _dead, signal, done = env.step(0)
        self.assertTrue(done)
        self.assertTrue(signal.done)
        self.assertEqual(signal.dopamine, 0.0)
        self.assertEqual(signal.pain, 1.0)

    def test_action_delay_is_part_of_the_world_connection(self):
        immediate = connect_world(Flappy(seed=1, max_t=20), lag=0)
        delayed = connect_world(Flappy(seed=1, max_t=20), lag=1)
        immediate.reset()
        delayed.reset()
        now, _signal, _done = immediate.step(1)
        waiting, _signal, _done = delayed.step(1)
        self.assertGreater(now[1], waiting[1])
        arrived, _signal, _done = delayed.step(0)
        self.assertGreater(arrived[1], waiting[1])

    def test_system_collects_flappy_without_a_special_loop(self):
        system = build_reference_system(
            make_flappy_env(max_t=30),
            SystemConfig(
                steps_per_round=5, max_episode_steps=5,
                horizon=1, epsilon=0.0, seed=0,
            ),
        )
        rows = system.collect_round()
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0].obs.shape, (6,))
        self.assertIn(rows[0].action, (0, 1))
        self.assertGreaterEqual(rows[0].signal.dopamine, 0.0)
        self.assertGreaterEqual(rows[0].signal.pain, 0.0)


if __name__ == "__main__":
    unittest.main()
