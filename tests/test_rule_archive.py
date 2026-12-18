"""Historical knowledge earns a trial, never direct prediction credit."""
from copy import deepcopy
import json
import pickle
from random import Random
import unittest
from unittest.mock import Mock

import numpy as np

from core.arch.residual_search import ResidualRuleSearch
from core.arch.rule_archive import _values
from core.arch.world_rules import WorldRuleBank


def stream(seed, n, dimensions=4):
    rng = Random(seed)
    for _ in range(n):
        yield tuple(rng.uniform(.5, 1.5) for _ in range(dimensions))


def fact(learner, x, y):
    guess = learner.predict(x, 0., learn=True)
    learner.settle(y)
    return guess


def expired():
    bank = WorldRuleBank(1, review=True)
    model, = bank.learners
    for x in stream(201, 160):
        fact(model, x, (x[0]+x[1])*x[2])
    for x in stream(401, 128):
        fact(model, x, 0.)
    return bank


class RuleArchiveTests(unittest.TestCase):
    def test_numeric_archive_screen_matches_scalar_and_preserves_input_types(self):
        model = ResidualRuleSearch(window=8, interval=16)
        for x in stream(1901, 8):
            model.predict(x, x[2], learn=True)
            model.settle(x[0])
        rows = list(model.history)
        terms = [("copy", "x1"), ("mul", ("add", "x0", "x1"), "x2"),
                 ("sub", "baseline", ("mul", .1234567891011, "x3"))]
        expected = [[model._evaluate(t, r) for r in rows] for t in terms]
        scalar = Mock(wraps=model._evaluate)
        np.testing.assert_array_equal(_values(terms, rows, scalar), expected)
        scalar.assert_not_called()
        mixed = deepcopy(rows)
        mixed[0].inputs["x1"] = 3
        self.assertEqual(_values(terms, mixed, scalar)[0, 0], 3.)
        scalar.assert_called()

    def test_rebind_expired_expression_requires_two_new_windows(self):
        bank = expired()
        model, = bank.learners
        self.assertFalse(model.expressions)
        old, = model.archive.entries.values()
        self.assertEqual(old.term, ("mul", ("add", "x0", "x1"), "x2"))
        with self.assertRaises(KeyError):
            model.library.get_rule(*old.source)
        without = deepcopy(model)
        without.archive.entries.clear()
        rows = iter(stream(601, 97))
        for t in range(96):
            x = next(rows)
            actual = x[2]-(x[0]+x[1])*x[3]
            self.assertEqual(fact(model, x, actual), 0.)
            fact(without, x, actual)
            if t == 31:
                new, = [r for r in model.library.macro_rules() if "recall" in r.metadata]
                origin = new.metadata["recall"]
                self.assertEqual(origin["source"], old.source)
                self.assertEqual(origin["binding"], ("x2", "x3"))
                self.assertNotEqual(new.rule_id, old.source[0])
                self.assertEqual(model.library.evidence_for(new.rule_id).tries, 0)
            if t < 95:
                self.assertFalse(model.active())
        self.assertEqual(new.status, "active")
        self.assertEqual(model.library.evidence_for(new.rule_id).tries, 64)
        self.assertNotIn(new.metadata["expression"], without.active())
        x = next(rows)
        expected = x[2]-(x[0]+x[1])*x[3]
        frozen = pickle.dumps(bank)
        self.assertAlmostEqual(model.predict(x, 0.), expected)
        self.assertEqual(frozen, pickle.dumps(bank))
        issued = np.zeros((1, 1))
        bank.apply(np.array([x[:3]]), [x[3]], issued, learn=True)
        self.assertEqual(issued[0, 0], 0.)  # control review still pending
        record = bank.settle([expected])["selected"][0]
        self.assertEqual(record, json.loads(json.dumps(record)))
        self.assertFalse(record["applied"])
        self.assertAlmostEqual(record["prediction"], expected)
        record["recall"]["binding"].clear()
        self.assertEqual(origin["binding"], ("x2", "x3"))

    def test_recalled_prediction_cannot_promote_across_a_reviewed_refit(self):
        bank = expired()
        model, = bank.learners
        for t, x in enumerate(stream(602, 96)):
            fact(model, x, x[3]-(x[0]+x[1])*x[2])
            if t == 55:
                new, = [r for r in model.library.macro_rules() if "recall" in r.metadata]
                bank.refit()
        self.assertEqual(new.status, "retired")
        self.assertNotIn(new.metadata["expression"], model.active())

    def test_expired_winner_does_not_enter_rejection_cooldown(self):
        model, = WorldRuleBank(1).learners
        rows = iter(stream(201, 385, dimensions=2))
        for _ in range(192):
            x = next(rows)
            fact(model, x, x[0]-x[1])
        for _ in range(96):
            fact(model, next(rows), 0.)
        self.assertNotIn(("sub", "x0", "x1"), {k for _, k in model.seen})
        self.assertFalse(model._operands())
        for t, x in enumerate(rows):
            prediction = fact(model, x, x[0]-x[1])
            if t < 96:
                self.assertEqual(prediction, 0.)
        self.assertAlmostEqual(prediction, x[0]-x[1])

    def test_retired_failures_still_cool_and_cannot_seed_the_archive(self):
        m = ResidualRuleSearch(window=4, interval=4, trials=1, capacity=1, confirmations=2)
        for _ in range(4):
            fact(m, (1.,), 1.)
        for _ in range(8):
            fact(m, (1.,), 0.)
        self.assertTrue(m.seen)
        self.assertFalse(m.archive.entries)

    def test_bounded_snapshots_and_legacy_restore(self):
        m = ResidualRuleSearch(window=4, interval=4, width=3, trials=1, capacity=1,
                               confirmations=2)
        for i in range(3):
            for x in stream(i, 16, dimensions=3):
                fact(m, x, x[i])
            self.assertTrue(m.active())
            if i < 2:
                for x in stream(i+3, 16, dimensions=3):
                    fact(m, x, 0.)
        self.assertEqual(len(m.archive.entries), 2)
        self.assertNotIn(("copy", "x0"), m.archive.entries)
        del m.archive
        restored = pickle.loads(pickle.dumps(m))
        self.assertEqual(restored.active(), m.active())
        self.assertIn(("copy", "x2"), restored.archive.entries)
        self.assertEqual(restored.predict((2., 3., 5.), 0.), 5.)
