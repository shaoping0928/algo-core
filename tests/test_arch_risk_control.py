"""A useful pain forecast alone does not grant control of the action."""
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import Signal, SystemConfig, WindowMemory, build_search_system
from tests.test_search_monitor_integration import ActionWorld


class RiskWorld(ActionWorld):
    def step(self, action):
        self.step_count += 1
        return np.array([float(action)]), Signal(pain=float(1 - action)), self.step_count == 4


class CostlySwitch(RiskWorld):
    def step(self, action):
        obs, _, done = super().step(action)
        # The candidate forecasts the baseline trajectory well. Once switched,
        # the system receives the same pain and forgoes a reward.
        return obs, Signal(pain=1., dopamine=float(1 - action)), done


def make_system(weight=-.9, bias=.9):
    system = build_search_system(
        RiskWorld, SystemConfig(seed=19, horizon=1, max_episode_steps=4, experience_tree=True),
        memory=WindowMemory(1, 2), step_stride=1, node_circuit_gpu=False, n_trees=2,
        ensemble_rounds=1, fast_risk=True, fast_risk_gate_warmup=1, fast_risk_gate_min_positive=1)
    head = system.value.fast_risk_head
    head.bias = bias
    head.weights[0] = weight
    return system


def predict(states, actions, histories):
    result = states.copy()
    result[:, 0] = actions
    return result


def review(system, seed=2810):
    return system.review_fast_risk_control(seed_base=seed, calibration_worlds=2, pairs_per_window=2)


class RiskReviewTests(unittest.TestCase):
    def test_two_windows_authorize_only_the_frozen_version(self):
        s = make_system()
        bank = s.value
        head = bank.fast_risk_head
        weights = head.weights.copy()
        with patch.object(s.world, "predict_batch", predict):
            self.assertEqual(s.evaluate(1, 2800)["mean_net_return"], -4.)
            report = review(s)
            self.assertEqual(report["calibration"]["samples"], 8)
            self.assertTrue(report["approved"])
            self.assertEqual([w["controlled_steps"] for w in report["windows"]], [8, 8])
            self.assertEqual([w["mean_gain"] for w in report["windows"]], [4., 4.])
            self.assertEqual({row["seed"] for row in report["ledger"]}, set(range(2812, 2820)))
            self.assertEqual(s.evaluate(1, 2820)["mean_net_return"], 0.)
            np.testing.assert_array_equal(head.weights, weights)
            self.assertEqual((head.bias, head.updates, bank.fast_risk_steps), (.9, 0, 0))
            with self.assertRaises(RuntimeError):
                review(s, 2850)
            bank.fit([])
            self.assertFalse(bank.fast_risk_control_allowed())
            self.assertEqual(s.evaluate(1, 2821)["mean_net_return"], -4.)
            with self.assertRaises(ValueError):
                review(s, 2811)

    def test_better_prediction_with_no_action_change_does_not_pass(self):
        s = make_system(weight=0.)
        with patch.object(s.world, "predict_batch", predict):
            report = review(s)
            self.assertGreater(report["calibration"]["gate"], 0.)
            self.assertFalse(report["approved"])
            for w in report["windows"]:
                self.assertGreater(w["intervention_steps"], 0)
                self.assertEqual(w["controlled_steps"], 0)
            self.assertFalse(s.value.fast_risk_control_allowed())
            self.assertEqual(s.evaluate(1, 2820)["mean_net_return"], -4.)

    def test_closed_gate_skips_trials_and_reserves_calibration(self):
        s = make_system(weight=0., bias=0.)
        with self.assertRaises(ValueError):
            s.review_fast_risk_control(seed_base=2810, calibration_worlds=0)
        with patch.object(s.world, "predict_batch", predict):
            report = review(s)
        self.assertFalse(report["approved"])
        self.assertEqual(report["reason"], "prediction_gate_closed")
        self.assertFalse(report["ledger"])
        with self.assertRaises(ValueError):
            s.evaluate(1, 2810)
        # Control-window worlds were not run and remain unreserved.
        self.assertEqual(s.evaluate(1, 2812)["mean_net_return"], -4.)

    def test_better_forecast_that_hurts_actual_returns_is_denied(self):
        s = make_system()
        s.env_factory = CostlySwitch
        with patch.object(s.world, "predict_batch", predict):
            report = review(s)
            self.assertGreater(report["calibration"]["gate"], 0.)
            self.assertEqual([w["controlled_steps"] for w in report["windows"]], [8, 8])
            self.assertEqual([w["mean_gain"] for w in report["windows"]], [-4., -4.])
            self.assertFalse(report["approved"])
            self.assertFalse(s.value.fast_risk_control_allowed())
            self.assertEqual(s.evaluate(1, 2820)["mean_net_return"], 0.)
