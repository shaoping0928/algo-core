"""Exercise the full discovery clock, including the period without a winner."""
from itertools import product
import operator
import pickle
from random import Random
import unittest

import numpy as np

from core.arch.residual_search import ResidualRuleSearch
from core.arch.world_rules import WorldRuleBank


class RuleGrowthTests(unittest.TestCase):
    def test_cold_affine_fit_validates_future_samples(self):
        learner = ResidualRuleSearch(window=16, interval=16, fit_baseline=True)
        rng = Random(107)
        for i in range(48):
            x, b = rng.uniform(-2., 2.), rng.uniform(7., 13.)
            self.assertEqual(learner.predict((x,), b, learn=True), b)
            learner.settle(b + .25 - .126*x)
            if i < 47:
                self.assertFalse(learner.active())
        self.assertAlmostEqual(learner.predict((.4,), -4.), -4. + .25 - .126*.4)

    def test_correct_issued_forecast_without_copying_it_into_inputs(self):
        for op, compute in (("add", operator.add), ("sub", operator.sub), ("mul", operator.mul)):
            with self.subTest(op=op):
                bank = WorldRuleBank(1)
                rng = Random(13)
                learner = bank.learners[0]
                for t in range(96):
                    x, b = rng.uniform(-1, 1), rng.uniform(9, 11)
                    pred = np.array([[b]])
                    bank.apply(np.array([[x]]), [t % 2], pred, learn=True)
                    self.assertEqual(pred[0, 0], b)
                    bank.settle([compute(b, x)])
                self.assertEqual(learner.active(), [f"{op}(baseline,x0)"])
                frozen = pickle.dumps(bank)
                xs, base = np.array([.5, -.75]), np.array([20., -1.])
                pred = base[:, None].copy()
                bank.apply(xs[:, None], [1, 0], pred)
                np.testing.assert_allclose(pred[:, 0], compute(base, xs))
                self.assertEqual(pickle.dumps(bank), frozen)
                for x, b, expected in zip(xs, base, pred[:, 0]):
                    self.assertEqual(learner.predict((x, 0.), b), expected)

    def test_pair_of_weak_operands_reaches_trial_without_growing_budget(self):
        learner = ResidualRuleSearch(window=8, interval=8, width=6, trials=2, confirmations=2)
        for _ in range(4):
            for a, b, c in product((-1., 1.), repeat=3):
                learner.predict((c * .125,) * 6 + (a, b), 0., learn=True)
                learner.settle(a*b)
        self.assertIn("mul(x6,x7)", learner.active())
        self.assertLessEqual(learner.serial, 4 * learner.trials)
        self.assertEqual(learner.predict((0.,) * 6 + (-1., 1.), 0.), -1.)

    @staticmethod
    def _old_copy(capacity=4):
        learner = ResidualRuleSearch(window=4, interval=4, width=2, trials=1,
                                     capacity=capacity, confirmations=2)
        for _ in range(12):
            learner.predict((1.,), 0., learn=True)
            learner.settle(1.)
        old, = learner.library.macro_rules()
        assert old.status == "active"
        for _ in range(4):
            learner.predict((1.,), 0., learn=True)
            learner.settle(0.)
        return learner, old

    def test_reentry_requires_two_fresh_windows_and_no_self_wrapping(self):
        learner, old = self._old_copy()
        self.assertEqual(old.status, "retired")
        self.assertIn((old.rule_id, old.version), learner._dormant)
        self.assertFalse(list(learner.ranked_expressions()))
        for t in range(12):
            self.assertEqual(learner.predict((1.,), 0., learn=True), 0.)
            learner.settle(1.)
            if t == 3:
                fresh, = [r for r in learner.library.macro_rules() if r.status == "candidate"]
                self.assertNotEqual(old.rule_id, fresh.rule_id)
                self.assertEqual(learner.library.evidence_for(fresh.rule_id).tries, 0)
                self.assertEqual([step.rule_id for step in fresh.steps], ["copy"])
        self.assertEqual(fresh.status, "active")
        self.assertEqual(learner.predict((.5,), 0.), .5)
        self.assertNotIn(old.rule_id, learner.expressions)

    def test_expiry_does_not_reclaim_a_pinned_child_or_pay_it_again(self):
        learner = WorldRuleBank(1).learners[0]
        rng = Random(105)
        for _ in range(192):
            x = tuple(rng.uniform(.5, 1.5) for _ in range(4))
            learner.predict(x, 0., learn=True)
            learner.settle(x[0]+x[1])
        old, = [r for r in learner.library.macro_rules() if r.status == "active"]
        key = (old.rule_id, old.version)
        for i in range(128):
            x = tuple(rng.uniform(.5, 1.5) for _ in range(4))
            learner.predict(x, 0., learn=True)
            learner.settle(x[2]+x[3]-(x[0]+x[1]))
            if i == 31:
                self.assertIn(key, learner._dormant)
                tries = learner.library.evidence_for(*key).tries
        self.assertNotIn(key, learner._dormant)
        self.assertEqual(learner.library.get_rule(*key).status, "retired")
        self.assertEqual(learner.library.evidence_for(*key).tries, tries)
        self.assertTrue(any((s.rule_id, s.version) == key
                            for r in learner.library.macro_rules() if r.status == "active"
                            for s in r.steps))
        self.assertAlmostEqual(learner.predict((1., 1., 2., 3.), 0.), 3.)

    def test_unreferenced_cache_expires_and_cannot_fill_the_library(self):
        single, old = self._old_copy(capacity=1)
        self.assertFalse(single._dormant)
        self.assertNotIn(old.rule_id, single.expressions)
        learner, old = self._old_copy(capacity=2)
        saved = pickle.dumps(learner)
        self.assertEqual(learner.predict((1.,), 0.), 0.)
        self.assertEqual(saved, pickle.dumps(learner))
        for _ in range(9):
            learner.predict((1.,), 0., learn=True)
            learner.settle(0.)
        self.assertFalse(learner._dormant)
        self.assertNotIn(old.rule_id, learner.expressions)
