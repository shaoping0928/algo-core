"""Budgeted backup subexpressions stay off the real forecast path."""
import pickle
from random import Random
from types import SimpleNamespace
import unittest

from core.arch import ResidualRuleSearch, TransitionOperatorConfig
from core.arch.rule_budget import rule_steps
from probes.operator_operand_shadow import _cohort, _fork, _pool, _reservoir


def learner():
    m = ResidualRuleSearch(window=16, interval=128, width=6, trials=3,
                           operator_config=TransitionOperatorConfig())
    rng = Random(22103)
    for _ in range(16):
        a, b, c = (rng.uniform(.5, 1.5) for _ in range(3))
        m.predict((a, b, c), 0., learn=True)
        m.settle((a + b) * c + 1.25 * b - .4)
    return m


class OperandShadowTests(unittest.TestCase):
    def test_retention_has_no_same_fact_cross_target_or_refit_leak(self):
        m = learner()
        parent = ("mul", ("add", "x0", "x1"), "x2")
        miss = SimpleNamespace(target=m.target, term=parent, revision=0, born=m.clock)
        self.assertFalse(_reservoir(m, [miss]))
        m.clock += 1
        self.assertEqual(_reservoir(m, [miss, miss]), (parent,))
        miss.target = "other"
        self.assertFalse(_reservoir(m, [miss]))
        miss.target = m.target
        m.archive.revision += 1
        self.assertFalse(_reservoir(m, [miss]))
        miss.revision = m.archive.revision
        m.clock = miss.born + 2 * m.window
        self.assertEqual(_reservoir(m, [miss]), (parent,))
        m.clock += 1
        self.assertFalse(_reservoir(m, [miss]))

    def test_only_proper_extensions_fit_bounded_budget(self):
        m = learner()
        parent = "x0"
        for _ in range(6):
            parent = ("add", parent, "x1")
        stats = dict(attempts=0, over_budget=0)
        pool = _pool(m, [parent, ("mul", "x0", "x1")], stats)
        self.assertEqual(stats["attempts"], 16)
        self.assertGreater(stats["over_budget"], 0)
        self.assertIn(parent, pool.values())
        self.assertNotIn(parent, pool)
        for expr, old in pool.items():
            self.assertLessEqual(rule_steps(expr), 8)
            self.assertIn(old, expr[1:])

    def test_activation_stays_on_copy_and_ordinary_search_is_unchanged(self):
        m = learner()
        before = pickle.dumps(m)
        parent = ("mul", ("add", "x0", "x1"), "x2")
        (terms, gains), pool, stats = _fork(m, [parent], ResidualRuleSearch._search)
        self.assertEqual(before, pickle.dumps(m))
        self.assertLessEqual(len(terms), m.trials)
        self.assertGreater(stats["additions"], 0)
        self.assertNotIn(parent, terms)
        self.assertEqual(pool[terms[0]], parent)
        m._search()
        actual, scores = _cohort(m)
        self.assertNotIn(terms[0], actual)
        self.assertGreater(gains[0], scores[0])
        self.assertFalse(m.active())
