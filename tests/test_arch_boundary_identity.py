"""Boundary knowledge is keyed by feature identity, not shortlist position."""
import pickle
import unittest

import numpy as np

from core.arch import (BoundaryLiteral, BoundaryRule, BoundaryRuleSet,
                       LocalForestValue, Signal, State, StateTransition)


def rows(values):
    return [
        StateTransition(State([0., 0., 0.]), 0, State([0., x, 0.]),
                        Signal(pain=float(x > 1.)), episode=i, step=0)
        for i, x in enumerate(values)
    ]


def field(enabled=True):
    return LocalForestValue(n_trees=3, max_depth=2, min_leaf=1, seed=7,
                            use_boundary_rules=enabled, drop_drift=False)


class BoundaryIdentityTests(unittest.TestCase):
    def test_disabled_stays_disabled_after_refit_and_reload(self):
        model = field(False)
        for _ in range(2):
            model.fit(rows([0., 0., 2., 2.]))
            model = pickle.loads(pickle.dumps(model))
            self.assertIsNone(model._boundary_rules)
            self.assertIsNone(model._doom_rules)

    def test_old_disabled_checkpoint_cannot_score_stale_rules(self):
        model = field()
        model.fit(rows([0., 0., 2., 2.]))
        self.assertTrue(model._boundary_rules.rules_)
        model.use_boundary_rules = False
        restored = pickle.loads(pickle.dumps(model))
        self.assertIsNone(restored._rule_pain_prediction(np.array([[0., 2., 0.]]), 1))

    def test_expansion_reorder_and_no_positive_window(self):
        model = field()
        model.keep_cols = [0, 1]
        model.fit(rows([0., 0., 2., 2.]), fit_features=False)
        rules = model._boundary_rules
        rules.predict(np.array([[0., 2.]]))
        initial = rules.rules_[0]
        model._doom_rules.rules_ = [initial]
        for layout in ([0, 1, 2], [1, 2, 0], [2, 1]):
            model.keep_cols = layout
            model.fit(rows([0., 0., 0.]), fit_features=False)
            for bank in (rules, model._doom_rules):
                self.assertEqual(bank.rules_[0].literals[0].dim, layout.index(1))
                self.assertEqual(bank.rules_[0].support, initial.support)
            self.assertEqual(rules.rules_[0].uses, 1)
            test = np.array([[0., 2., 0.], [2., 0., 2.]])
            np.testing.assert_array_equal(model._rule_pain_prediction(test, 2), [1., 0.])

    def test_missing_operand_suspends_whole_rule_and_rechecks_on_return(self):
        bank = BoundaryRuleSet(margin_fraction=0.)
        bank.rules_ = [BoundaryRule((BoundaryLiteral(0, False, ">", 1.),
                                     BoundaryLiteral(1, False, "<", 0.)), 5, 5, 0)]
        bank.remap([7, 13], [7, 22])
        bank.fit(np.array([[2., -2.]]), [0])
        self.assertEqual(bank.predict(np.array([[2., -2.]]))[0], 0.)
        bank = pickle.loads(pickle.dumps(bank))
        bank.remap([7, 22], [13, 7])
        bank.fit(np.array([[-2., 2.]]), [0])
        self.assertFalse(bank.rules_)
        self.assertEqual(bank._decayed_rules[0].credit, .5)
        model = field()
        model._boundary_rules = bank
        # The last counterexample must not turn into a new unsupported rule.
        score = model._rule_pain_prediction(np.array([[-2., 2.]]), 1)
        np.testing.assert_allclose(score, [.5])
        bank.remap([13, 7], [7, 13])
        self.assertEqual(bank.predict(np.array([[2., -2.]]))[0], .5)
        self.assertEqual(bank.predict(np.array([[-2., 2.]]))[0], 0.)

    def test_one_class_does_not_invent_a_rule_or_wipe_prior_evidence(self):
        bank = BoundaryRuleSet()
        bank.fit(np.array([[2.], [3.]]), [1, 1])
        self.assertFalse(bank.rules_)
        bank.fit(np.array([[0.], [0.], [2.], [3.]]), [0, 0, 1, 1])
        prior = list(bank.rules_)
        self.assertTrue(prior)
        bank.fit(np.empty((0, 1)), [])
        bank.fit(np.array([[2.], [3.]]), [1, 1])
        self.assertEqual(bank.rules_, prior)

    def test_missing_feature_reappears_after_snapshot(self):
        model = field()
        model.keep_cols = [0, 1]
        model.fit(rows([0., 0., 2., 2.]), fit_features=False)
        model.keep_cols = [0, 2]
        model.fit(rows([0., 0.]), fit_features=False)
        self.assertFalse(model._boundary_rules.has_evidence)
        self.assertEqual(len(model._boundary_rules._dormant), 1)
        model = pickle.loads(pickle.dumps(model))
        model.keep_cols = [1, 2]
        model.fit(rows([0., 0.]), fit_features=False)
        self.assertFalse(model._boundary_rules._dormant)
        np.testing.assert_array_equal(
            model._rule_pain_prediction(np.array([[0., 2., 0.], [0., 0., 2.]]), 2),
            [1., 0.],
        )
