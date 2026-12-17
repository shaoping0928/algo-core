"""Evaluation must follow episode boundaries independently of reward signals."""
import unittest

import numpy as np

from core.arch import BeliefFilter, SystemConfig, build_reference_system
from core.arch.types import Signal


def evaluate(*episodes, limit=10, details=True):
    class ScriptedEnvironment:
        action_space = (0,)
        obs_dim = 1

        def __init__(self, seed):
            self.episode = episodes[seed]

        def reset(self):
            self.time = 0
            return np.zeros(1)

        def step(self, action):
            signal, done = self.episode[self.time]
            self.time += 1
            return np.array([self.time ** 2]), signal, done

    # The unfitted reference predictor repeats the current observation, so
    # prediction errors on these observations are 1, 3, 5, ... in each world.
    system = build_reference_system(
        ScriptedEnvironment, SystemConfig(max_episode_steps=limit, horizon=1),
        memory=BeliefFilter(1, 1),
    )
    return system.evaluate(worlds=len(episodes), seed_base=0, details=details)


class EvaluationFeedbackTests(unittest.TestCase):
    def test_repeated_pain_allows_recovery_and_counts_once_per_world(self):
        result = evaluate(
            [(Signal(pain=1.0), False),
             (Signal(dopamine=0.25, pain=0.75), False),
             (Signal(dopamine=2.0, pain=0.25, done=True), False)],
            [(Signal(dopamine=0.5, pain=0.5), True)],
        )
        self.assertEqual(result["mean_steps"], 2.0)
        self.assertEqual(result["world_pains"], [1.0, 0.0])
        self.assertEqual(result["pain_rate"], 0.5)
        self.assertEqual(result["success_rate"], 0.5)
        self.assertEqual(result["timeout_rate"], 0.5)
        self.assertEqual(result["world_returns"], [2.25, 0.5])
        self.assertEqual(result["mean_return"], 1.375)
        self.assertEqual(result["world_net_returns"], [0.25, 0.0])
        self.assertEqual(result["mean_net_return"], 0.125)
        self.assertEqual(result["mean_prediction_error"], (1 + 3 + 5 + 1) / 4)

    def test_pain_before_neutral_terminal_or_step_limit_still_times_out(self):
        for done in (True, False):
            with self.subTest(done=done):
                result = evaluate(
                    [(Signal(dopamine=1.0, pain=1.0), False),
                     (Signal(), done)],
                    limit=3 if done else 2, details=False,
                )
                self.assertEqual(result["mean_steps"], 2.0)
                self.assertEqual(result["pain_rate"], 1.0)
                self.assertEqual(result["success_rate"], 0.0)
                self.assertEqual(result["timeout_rate"], 1.0)
                self.assertEqual(result["mean_net_return"], 0.0)
                self.assertNotIn("world_net_returns", result)

    def test_terminal_pain_is_a_failure_even_with_positive_reward(self):
        result = evaluate([(Signal(dopamine=1.0, pain=1.0), True)])
        self.assertEqual(result["pain_rate"], 1.0)
        self.assertEqual(result["success_rate"], 0.0)
        self.assertEqual(result["timeout_rate"], 0.0)
        self.assertEqual(result["mean_return"], 1.0)
        self.assertEqual(result["mean_net_return"], 0.0)
        self.assertEqual(result["mean_prediction_error"], 1.0)
