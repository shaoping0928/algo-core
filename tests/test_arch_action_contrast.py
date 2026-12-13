import unittest

import numpy as np

from core.arch import SequenceSearchPlanner, Signal, StageBridge, State
from core.arch.sequence_planner import ActionContrast, _contrast_first_action
from core.arch.stage_bridge import StageMacroEdge


def make_bridge():
    b = StageBridge(action_contrast=True, reward_mode="first")
    b._obs_dim = b._ext_dim = 1
    b.admitted = {"jump_0": 1.}
    b._jump_thresholds = np.array([.75])
    b._stage_edges["start"] = [
        StageMacroEdge("start", "jump_0", 0, .5, True, 4., .5, 5)]
    b.begin_episode()
    return b


class Delayed:
    history_dim = 2

    def predict_batch(self, states, actions, histories):
        return histories[:, 1:2].copy()


class Value:
    def predict_batch(self, states):
        return np.zeros(len(states)), states[:, 0]


class ActionContrastTests(unittest.TestCase):
    def test_same_history_and_suffix_include_delayed_first_action(self):
        b = make_bridge()
        planner = SequenceSearchPlanner(horizon=4, max_history=2, fine_steps=1,
                                        step_stride=2, beam_width=4, stage_bridge=b)
        history = np.zeros(2)
        plan = planner.plan(State([0.]), Delayed(), Value(), None, (0, 1), history)
        self.assertEqual(plan.first_action, 1)
        forecast = b._planned_contrast
        self.assertEqual(forecast.first_difference, 3)
        self.assertEqual(forecast.distinguished, (0,))
        self.assertEqual(len(forecast.controls), 3)
        self.assertEqual(forecast.controls[1], forecast.controls[2])
        self.assertFalse(history.any())

    def test_existing_queue_does_not_credit_new_action(self):
        b = make_bridge()
        forecast = _contrast_first_action(Delayed(), b, State([0.]), np.array([[0., 1.]]),
                                          (0, 1), (0,))
        self.assertEqual(forecast, ActionContrast((0,), None, ()))
        b.record_decision(np.zeros(1), 0, {0: np.ones(1)}, {0: 1}, forecast)
        b.observe_step(np.zeros(1), np.ones(1), Signal(dopamine=1), False, action=0)
        self.assertEqual(b.last_settlement["contrast"]["status"], "shared")
        self.assertTrue(b.last_settlement["applied"])
        self.assertFalse(b.action_evidence)

    def test_older_commit_survives_replanning_and_frozen_evaluation(self):
        b = make_bridge()
        key = b.return_key()
        b.record_decision(np.zeros(1), 1, {1: np.ones(1)}, {1: 2},
                          ActionContrast((1, 0), 2, (0,)))
        b.observe_step(np.zeros(1), np.zeros(1), Signal(), False, action=1)
        with b.evaluation():
            b.begin_episode()
            b.observe_step(np.zeros(1), np.ones(1), Signal(), False, action=1)
        b.record_decision(np.zeros(1), 0, {0: np.ones(1)}, {0: 1},
                          ActionContrast((0,), None, ()))
        b.observe_step(np.zeros(1), np.ones(1), Signal(dopamine=1), False, action=0)
        self.assertEqual(b.last_settlement["witness_step"], 1)
        self.assertEqual(b.last_settlement["contrast"]["step"], 0)
        self.assertEqual(b.action_evidence[key, 1, 0].arrivals, 1)
        self.assertEqual(len(b.action_evidence), 1)

    def test_unexecuted_changed_or_early_path_has_no_positive_credit(self):
        for actual, reason in [([0], None), ([1], "early"), ([1, 1], "changed_suffix")]:
            with self.subTest(actual=actual):
                b = make_bridge()
                b.record_decision(np.zeros(1), 1, {1: np.ones(1)}, {1: 2},
                                  ActionContrast((1, 0), 2, (0,)))
                for i, action in enumerate(actual):
                    nxt = np.array([float(i == len(actual) - 1)])
                    b.observe_step(np.zeros(1), nxt, Signal(), False, action=action)
                self.assertFalse(any(v.realized for v in b.action_evidence.values()))
                self.assertEqual(len(b.action_evidence), int(reason == "early"))
                if reason:
                    self.assertEqual(b.last_settlement["contrast"]["status"], reason)
                else:
                    self.assertIsNone(b.last_settlement)
