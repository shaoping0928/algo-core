"""Predicate discovery from facts, including complementary branch outcomes."""
from itertools import product
import pickle
import unittest

from core.arch.macro_rules import RuleLibrary
from core.arch.residual_search import ResidualRuleSearch, _apply
from core.arch.world_rules import WorldRuleBank


class RulePredicateTests(unittest.TestCase):
    def learn(self, samples, baseline, *, route=False):
        model = ResidualRuleSearch(window=32, interval=32, width=6, trials=3,
                                   capacity=12, context_selection=route)
        for i in range(96):
            x, actual = samples[i % len(samples)]
            self.assertEqual(model.predict(x, baseline, learn=True), baseline)
            model.settle(actual)
            if i < 95:
                self.assertFalse(model.active())
            if (i+1) % model.interval == 0:
                self.assertLessEqual(sum(e["step"] == i+1 and e["action"] == "propose"
                                         for e in model.events), model.trials)
        return model

    def test_all_binary_truth_tables_without_supplying_constants(self):
        inputs = tuple(product((False, True), repeat=2))
        for values in product((False, True), repeat=4):
            with self.subTest(values=values):
                model = self.learn(list(zip(inputs, values)), False)
                for x, expected in zip(inputs, values):
                    self.assertIs(model.predict(x, False), expected)

    def test_relation_as_target_without_conditional_selection(self):
        for relation in (lambda x, y: x <= y, lambda x, y: x > y, lambda x, y: x == y):
            train = [(x, relation(*x)) for x in product((-2., -1., 1., 2.), repeat=2)]
            model = self.learn(train, False)
            for x in product((.15, 3., 20.), repeat=2):
                self.assertIs(model.predict(x, False), relation(*x))

    def test_boolean_operations_do_not_coerce_numbers(self):
        self.assertIs(_apply("not", (True,), {}), False)
        self.assertIs(_apply("not", (False,), {}), True)
        for value in (None, 0., 1, ""):
            self.assertIsNone(_apply("not", (value,), {}))
        self.assertIsNone(_apply("le", (False, 1.), {}))
        self.assertIs(_apply("eq", (False, 0), {}), False)
        self.assertIsNone(_apply("eq", (None, None), {}))

    def test_snapshot_upgrade_retains_proposal_capacity(self):
        model = ResidualRuleSearch(capacity=1, interval=32)
        old_atoms = [r for r in model.library.atomic_rules() if r.rule_id not in ("not", "le", "eq")]
        legacy = RuleLibrary(min_confirmations=6, max_rules=len(old_atoms)+model.capacity)
        for atom in old_atoms:
            legacy.register_atomic(atom)
        model.proposer.library = model.library = legacy
        restored = pickle.loads(pickle.dumps(model))
        for i in range(96):
            x = bool(i % 2)
            restored.predict((x,), False, learn=True)
            restored.settle(not x)
        self.assertEqual(restored.active(), ["not(x0)"])
        self.assertEqual(restored.library.max_rules, len(restored.library.atomic_rules())+1)

    def test_absent_branch_in_second_window_cannot_promote(self):
        model = ResidualRuleSearch(window=32, interval=32, context_selection=True)
        for x, y in list(product((-2., -1., 1., 2.), repeat=2))*4:
            model.predict((x, y), 0., learn=True)
            model.settle(max(x, y))
        for _ in range(32):
            model.predict((2., 1.), 0., learn=True)
            model.settle(2.)
        self.assertFalse(any(expr.startswith("select(le(") for expr in model.active()))

    def test_complementary_arms_not_lost_to_unconditional_ranking(self):
        for target in (max, lambda x, y: abs(x-y)):
            train = [(x, target(*x)) for x in product((-2., -1., 1., 2.), repeat=2)]
            model = self.learn(train, 0., route=True)
            self.assertTrue(model.active()[0].startswith("select(le("))
            before = pickle.dumps(model)
            for x in product((-31., .25, 7.), repeat=2):
                self.assertEqual(model.predict(x, 0.), target(*x))
            self.assertEqual(before, pickle.dumps(model))

    def test_equality_routes_on_unseen_identifiers(self):
        samples = [(x, x[2] if x[0] == x[1] else x[3])
                   for x in product(("a", "b"), ("a", "b"), (2., 5.), (-3., -7.))]
        model = self.learn(samples, 0., route=True)
        self.assertEqual(model.predict(("q", "q", 8., -2.), 0.), 8.)
        self.assertEqual(model.predict(("q", "w", 8., -2.), 0.), -2.)

    def test_numeric_routing_matches_frozen_scalar_and_batch_forecasts(self):
        import numpy as np

        bank = WorldRuleBank(1)
        for _ in range(6):
            for a, b in product((-2., -1., 1., 2.), repeat=2):
                bank.apply(np.array([[a]]), [b], np.zeros((1, 1)), learn=True)
                bank.settle([abs(a-b)])
        xs = np.array([[3.5], [-1.], [4.]])
        actions = [2., 7., 4.]
        expected = [bank.learners[0].predict((x[0], b), 0.) for x, b in zip(xs, actions)]
        self.assertEqual(expected, [1.5, 8., 0.])
        result = np.zeros((3, 1))
        bank.apply(xs, actions, result)
        np.testing.assert_array_equal(result[:, 0], expected)
