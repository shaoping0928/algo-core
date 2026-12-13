"""Separate confidence in predictions, branch visits and actual control."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from core.arch import Signal
from core.arch.entry_advisor import exploration_bonus
from core.arch.entry_credit import EntryCreditBook
from probes.entry_exploration import MatchedRandom
from tests.test_arch_entry_advisor import setup, plan


class ExplorationTests(unittest.TestCase):
    def test_uncertainty_is_unsigned_and_local_to_the_observed_branch(self):
        p = np.eye(2)
        h = np.full((2, 2), .5)
        idx = np.array([0, 1])
        baseline = exploration_bonus(p, h, (0, 3), idx, [2., -2.])
        np.testing.assert_allclose(baseline, [2., 1.])
        np.testing.assert_allclose(exploration_bonus(p, h, (0, 3), idx, [-2., 2.]), baseline)
        np.testing.assert_allclose(exploration_bonus(h, h, (0, 0), idx, [2., -2.]), 0.)
        np.testing.assert_allclose(exploration_bonus(p, h, (0, 0), idx, [2., 2.]), 0.)

    def test_zero_credit_can_still_explore_but_cannot_bias_evaluation(self):
        planner, a = setup(False)
        planner.entry_advisor = a
        a.system.stage_bridge = planner.stage_bridge
        a.system.stage_bridge.read_only = False
        a.book = EntryCreditBook()
        a.mode = "explore"
        a.book.bind(a.trial, a.rules)
        rule = a.book.rules["jump_0"]
        rule.weight = 0.
        rule.visits = (8, 0)
        planner.exploring = True
        self.assertEqual(plan(planner).first_action, 1)
        self.assertEqual(a.stats["exploration_changes"], 1)
        self.assertEqual(rule.visits, (8, 0))
        self.assertIsNone(a.book.pending)
        with planner.stage_bridge.evaluation(), a.evaluation():
            self.assertEqual(plan(planner).first_action, 0)
        planner.exploring = False
        self.assertEqual(plan(planner).first_action, 0)
        a.observe(np.array([0., 1.]), np.array([4., 0.]), Signal(), False)
        self.assertEqual(rule.visits, (8, 0))
        a.observe(np.zeros(2), np.zeros(2), Signal(done=True), True)
        self.assertEqual(rule.visits, (8, 1))
        a.begin()
        self.assertEqual(rule.visits, (8, 1))

    def test_control_budget_preserves_epsilon_and_samples_distinct_steps(self):
        policy = SimpleNamespace(rng=np.random.RandomState(12), epsilon=.3, action_space=(0, 1))
        tree = SimpleNamespace(frames=[])
        sys = SimpleNamespace(config=SimpleNamespace(seed=4, steps_per_round=100),
                              behavior=policy, experience_tree=tree)
        block = dict(actions=[0]*100, changes=[dict(index=i, after=0) for i in range(12)])
        selector = MatchedRandom(sys, dict(rounds=[block]))
        expected = deepcopy(policy.rng)
        selector.schedule(0)
        self.assertEqual(len(selector.positions), 12)
        for i in range(100):
            if expected.rand() < policy.epsilon:
                expected.randint(2)
                self.assertNotIn(i, selector.positions)
            else:
                selector(np.array([0., 3., 1.]), np.array([0, 1, 1]), 0)
            tree.frames.append(None)
        self.assertEqual(policy.rng.rand(), np.random.RandomState(12).rand())
        changes = selector.finish()["changes"]
        self.assertEqual(len(changes), 12)
        self.assertTrue(all(c["cost_gap"] == 1. and c["after"] == 1 for c in changes))
