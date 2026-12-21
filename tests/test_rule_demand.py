from dataclasses import FrozenInstanceError
import unittest

from core.arch.residual_search import ResidualRuleSearch
from core.arch.rule_demand import DiscoveryDemand


class RuleDemandTests(unittest.TestCase):
    def test_error_supplies_the_signal_independently_of_observation_type(self):
        demand = DiscoveryDemand(("node", 0), None, "new", 1)
        self.assertTrue(demand.needed)
        self.assertFalse(DiscoveryDemand(3, "a", "b", 0).needed)
        self.assertTrue(DiscoveryDemand(None, False, True, 0.125).needed)
        with self.assertRaises(FrozenInstanceError):
            demand.prediction = "new"
        for value in (-1, float("nan"), float("inf"), "1", None):
            with self.subTest(error=value), self.assertRaises(ValueError):
                DiscoveryDemand("next", None, 0, value)

    def test_early_miss_triggers_search_on_the_complete_settled_window(self):
        search = ResidualRuleSearch(target=("slot", 2), window=4, interval=4, trials=1)
        for i, actual in enumerate("abcd"):
            baseline = "z" if i == 0 else actual
            search.predict((actual,), baseline, learn=True)
            self.assertEqual(len(search.history), i)
            self.assertFalse(search.discovery_due())
            self.assertFalse(search.expressions)
            search.settle(actual)
            self.assertEqual(search.history[-1].demand,
                             DiscoveryDemand(search.target, baseline, actual, int(i == 0)))
        self.assertEqual(list(search.expressions.values()), [("copy", "x0")])
        self.assertFalse(search.active())
        self.assertEqual(search.feedback_count, 0)

    def test_demand_reflects_issued_rule_and_preserves_the_baseline(self):
        search = ResidualRuleSearch(target=1, window=4, interval=4, trials=1, confirmations=2)
        for _ in range(16):
            search.predict((1.,), 0., learn=True)
            search.settle(1.)
        self.assertEqual(search.active(), ["copy(x0)"])
        self.assertFalse(search.discovery_due())
        self.assertTrue(all(not row.demand.needed for row in search.history))
        self.assertEqual(search.predict((2.,), 0., learn=True), 2.)
        self.assertEqual(search.settle(3.), 1.)
        row = search.history[-1]
        self.assertEqual(row.baseline, 0.)
        self.assertEqual(row.demand, DiscoveryDemand(1, 2., 3., 1.))

    def test_preflight_rejects_invalid_error_and_keeps_numeric_tolerance(self):
        search = ResidualRuleSearch(window=1, interval=1, loss=lambda x, y: -1.)
        search.predict((1.,), 0., learn=True)
        with self.assertRaises(ValueError):
            search.settle(1.)
        self.assertEqual(search.clock, 0)
        self.assertFalse(search.history)
        search.loss = lambda x, y: 1e-15
        search.settle(1.)
        self.assertTrue(search.history[-1].demand.needed)
        self.assertFalse(search.discovery_due())
        self.assertFalse(search.expressions)
