import unittest
from unittest.mock import patch

import numpy as np

from core.arch.experience_tree import ExperienceTree
from core.arch.stage_bridge import StageBridge
from core.arch.stage_dynamics import exit_conditions
from core.arch.stage_memory import StageStep, Trajectory, build_passage_memory
from core.arch.stage_values import ArrivalValue
from core.arch.types import Signal, Transition


def cases(reverse=False, pain=False):
    trajectories = []
    for ep in range(20):
        value = (-3., 3., -1., 1.)[ep % 4]
        target = (abs(value) < 2) ^ (reverse and ep >= 14)
        label = "near" if target else "far"
        # Identical passage medians. The final pre-action coordinate differs.
        trajectories.append(Trajectory((
            StageStep(((0, 0.),), ()), StageStep(((0, 0.),), ()),
            StageStep(((0, value),), (label,), pain=float(pain and target),
                      dopamine=float(not pain and target),
                      next_readings=((0, 999. if target else -999.),)),
        )))
    memory = build_passage_memory(trajectories, {"near": 1., "far": 1.}, (0,))
    return exit_conditions(memory.segments, trajectories, 1, set(), 3)


class ExitConditionTests(unittest.TestCase):
    def test_continuous_prediction_uses_only_pre_exit_observations(self):
        rules = cases()
        self.assertEqual(rules, cases(pain=True))
        rule = rules["start", "near"]
        self.assertTrue(rule.magnitude)
        self.assertFalse(rule.above)
        self.assertEqual((rule.threshold, rule.present_rate, rule.absent_rate), (2., 1., 0.))
        self.assertFalse(cases(reverse=True))

    def test_downstream_value_can_use_a_link_without_borrowing_a_factor(self):
        b = StageBridge(min_support=2, stage_gamma=1., stage_horizon=1)
        b._obs_dim = b._ext_dim = 1
        rows = [("start", "near", (0,), True, 0.),
                ("start", "far", (1,), True, 0.),
                ("near", "goal", (), True, 0.),
                ("near", "other", (), False, 0.)] * 3
        values = {("start", "near"): ArrivalValue(3, 0., 0.),
                  ("start", "far"): ArrivalValue(3, 1., 1.),
                  ("near", "goal"): ArrivalValue(3, 5., 5.)}
        b._build_stage_edges(rows, np.zeros(1), set(), arrivals=values, conditions=cases())
        self.assertEqual(b.plan_stage("start").stage_signal, "far")
        b.stage_horizon = 2
        b.begin_episode()
        self.assertEqual(b.demand.stage_signal, "near")
        self.assertEqual(b.factor_satisfied(np.array([[-3.], [-1.], [1.], [3.]])).tolist(),
                         [False, True, True, False])
        self.assertIsNone(b.plan_stage("near"))
        self.assertIn(("near", "goal"), b.diagnostics()["continuations"])
        self.assertTrue(b.return_key().magnitude)
        # No action credit has been settled yet.
        self.assertFalse(b.stage_bonus(np.array([[1.]])).any())

    def test_default_tree_skips_duration_learning(self):
        tree = ExperienceTree()
        with patch("core.arch.experience_tree.forecast_duration", side_effect=AssertionError):
            tree.append(Transition(np.zeros(1), 0, np.ones(1), Signal()), cut="event")
        self.assertIsNone(tree.passages[-1].duration_forecast)

    def test_global_safety_correlation_cannot_supply_an_unrelated_edge(self):
        bridge = StageBridge(min_support=2)
        bridge._obs_dim = bridge._ext_dim = 1
        rows = [("start", "a", (0,), True, 0.),
                ("other", "b", (1,), False, 0.)] * 4
        bridge._build_stage_edges(rows, np.zeros(1), set())
        self.assertIsNone(bridge.plan_stage("start"))
        self.assertIn(("start", "a"), bridge.diagnostics()["continuations"])

    def test_only_the_surviving_pre_exit_witness_receives_credit(self):
        bridge = StageBridge(min_support=2)
        bridge._obs_dim = bridge._ext_dim = 2
        bridge._jump_thresholds = np.array([10., .5])
        bridge.admitted = {"jump_1": 1.}
        bridge._build_stage_edges(
            [("start", "jump_1", (), True, 0.)] * 3, np.zeros(2), set(),
            conditions={("start", "jump_1"): cases()["start", "near"]},
            arrivals={("start", "jump_1"): ArrivalValue(3, 1., 1.)})
        outer, inner = np.array([3., 0.]), np.array([1., 0.])

        def hit(action):
            bridge.record_decision(outer, action, {action: inner})
            bridge.observe_step(outer, inner, Signal(), False, action=action)

        bridge.begin_episode()
        hit(0)
        bridge.observe_step(inner, outer, Signal(), False)
        hit(1)
        bridge.observe_step(inner, np.array([3., 1.]), Signal(), False)
        event = bridge.last_settlement
        self.assertEqual((event["witness_step"], event["observed_step"], event["action"]), (2, 2, 1))
        self.assertEqual(event["reason"], "commit")

        bridge.begin_episode()
        hit(0)
        bridge.observe_step(inner, outer, Signal(), False)
        # Only the post-crossing state matches. It cannot validate this prediction.
        bridge.observe_step(outer, np.array([1., 1.]), Signal(), False)
        self.assertEqual(bridge.last_settlement["reason"], "factor_missing")
        self.assertIsNone(bridge.last_settlement["observed_step"])

        bridge.begin_episode()
        bridge.record_decision(outer, 0, {0: inner})
        bridge.observe_step(outer, np.array([1., 1.]), Signal(), False, action=0)
        self.assertIsNone(bridge.last_settlement)
