import unittest

import numpy as np

from core.arch import AlwaysCondition, Rule, RuleBank, RuleEffect, State, TransitionRequest
from core.arch.stage_guidance import StageAttempt, StageGuidance


class StageGuidanceTest(unittest.TestCase):
    def setUp(self):
        self.bank = RuleBank()
        self.stay = self.bank.add(Rule(0, AlwaysCondition(), RuleEffect(delta=[0]), action=0))
        self.move = self.bank.add(Rule(0, AlwaysCondition(), RuleEffect(delta=[1]), action=1))
        self.guidance = StageGuidance(self.bank)

    def test_same_candidates_and_only_committed_rules_get_credit(self):
        request = TransitionRequest(0, desired=[2])
        before = self.guidance.score(State(np.array([0])), request, 0.2)
        self.assertEqual(max(before, key=lambda item: item.local).rule.id, self.stay.id)
        self.assertEqual(max(before, key=lambda item: item.guided).rule.id, self.move.id)
        self.assertEqual(self.guidance.frame_values, {})

        attempt = StageAttempt(100, 0.2, 2)
        attempt.commit(self.move.id)
        result = self.guidance.settle(attempt, True)
        self.assertAlmostEqual(result["surprise"], 0.8)
        self.assertGreater(self.guidance.forecast(100, 0.2), 0.2)
        self.assertEqual(set(self.guidance.frame_values), {self.move.id})
        self.assertEqual([rule.support for rule in self.bank.rules(0)], [0, 0])
        with self.assertRaises(ValueError):
            self.guidance.settle(attempt, True)

    def test_unexpected_failure_corrects_earlier_committed_rules_with_decay(self):
        attempt = StageAttempt(100, 0.8, 2)
        attempt.commit(self.move.id)
        attempt.commit(self.stay.id)
        result = self.guidance.settle(attempt, False)
        self.assertAlmostEqual(result["surprise"], -0.8)
        self.assertLess(self.guidance.forecast(100, 0.8), 0.8)
        last = self.guidance.frame_values[self.stay.id]
        earlier = self.guidance.frame_values[self.move.id]
        self.assertLess(last, 0)
        self.assertAlmostEqual(earlier, 0.9 * last)

    def test_censored_attempt_does_not_learn(self):
        attempt = StageAttempt(100, 0.8, 3)
        attempt.commit(self.move.id)
        result = self.guidance.settle(attempt, None)
        self.assertIsNone(result["surprise"])
        self.assertEqual(self.guidance.stage_adjustments, {})
        self.assertEqual(self.guidance.frame_values, {})
