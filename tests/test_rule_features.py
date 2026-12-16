import pickle
import unittest

import numpy as np

from core.arch import RuleFeatureConfig, StageForecastConfig
from core.arch.rule_features import RuleFeatures
from core.arch.stage_forecast import StageForecasts
from core.arch.stage_bridge import StageBridge
from core.arch.experience_tree import ExperienceTree
from probes.rule_feature_transfer import run
from tests.test_stage_forecasts import path
from tests.test_stage_recall import commit, demand


class RuleFeatureTests(unittest.TestCase):
    def setUp(self):
        self.selector = RuleFeatures(RuleFeatureConfig(), 1, 1., 2)
        self.key = ("policy", 4, "route")

    def issue(self, rows, key=None):
        return self.selector.issue(
            key or self.key, (1, 3), ["x0", "x1"], np.array(rows, dtype=float),
            [0, 1, 2], [False, True, False], [20, 21, 22],
            {False: 1., True: 0.}, None)

    def test_history_cannot_select_its_own_winner_or_inflate_votes(self):
        # x1 points to the true record, x0 points to a distractor.
        rows = [[1, 0], [0, 1], [2, 2], [1, 1]]
        for ep in range(3):
            for _ in range(5):
                trial = self.issue(rows)
                self.selector.settle(trial, True)
            bank = self.selector.banks[self.key]
            self.assertFalse(bank.confirmed)
            if ep == 0:
                self.assertIsNone(bank.chosen)
            self.selector.close()
            self.assertEqual(bank.chosen, 1)
            self.assertEqual(bank.confirmed, ep == 2)
        trial = self.issue(rows)
        self.assertEqual(trial.sources[1], (21,))
        self.selector.settle(trial, False)
        self.selector.close()
        self.assertFalse(bank.confirmed)
        self.assertEqual(self.selector.scores["policy", 4]["confirmed_reads"], 1)

    def test_ties_and_constant_mismatch_abstain(self):
        trial = self.issue([[1, 0], [1, 0], [1, 2], [9, 0]])
        self.assertFalse(trial.covered[0])
        self.assertFalse(trial.covered[1])
        np.testing.assert_equal(trial.probabilities[:2], [[1., 0.], [1., 0.]])

    def test_prefix_bound_and_schema_change(self):
        with self.assertRaises(ValueError):
            self.issue([[1, 0], [0, 1], [2, 2]])
        with self.assertRaises(ValueError):
            self.selector.issue(self.key, (0, 0), ["x1", "x0"], np.zeros((2, 2)),
                                [0], [False], [4], {False: 1.}, None)

    def test_distance_cache_keeps_different_promoted_graphs_separate(self):
        cache = {}
        def issue(key, store):
            return self.selector.issue(
                key, (1, 3), ["x0", "x1"], np.array([[1, 0], [0, 1], [2, 2], [1, 1]]),
                [0, 1, 2], [False, True, False], [20, 21, 22],
                {False: 1., True: 0.}, None, distance_cache=store)
        for h in (4, 8):
            key = ("fixed", h, "route")
            issue(key, cache)
            self.selector.banks[key].keys.promote(2 if h == 4 else 3)
            np.testing.assert_equal(issue(key, cache).probabilities, issue(key, None).probabilities)
        self.assertEqual(len(cache), 3)

    def test_reset_and_route_isolation(self):
        rows = [[1, 0], [0, 1], [2, 2], [1, 1]]
        self.selector.settle(self.issue(rows), True)
        self.selector.close(commit=False)
        self.assertIsNone(self.selector.banks[self.key].chosen)
        self.selector.settle(self.issue(rows), True)
        self.selector.close()
        other = ("policy", 4, "changed")
        self.issue(rows, other)
        self.assertIsNone(self.selector.banks[other].chosen)
        pickle.loads(pickle.dumps(self.selector))

    def test_real_commits_divergence_and_censor(self):
        config = StageForecastConfig(horizons=(1, 2, 4),
                                     feature_search=RuleFeatureConfig(horizons=(1, 2, 4)))
        tracker = StageForecasts(config)
        bridge = StageBridge()
        bridge.demand = demand()
        tree = ExperienceTree()
        tracker.path = path((1, 1.), (1, 1.), (1, 1.), (1, 1.))
        tracker.issue(tree, bridge, 0, 0, np.zeros(1), 1)
        self.assertFalse(tracker.selector.scores)
        commit(tree, 0, 0, 0., 1, 1.)
        tracker.observe(tree, bridge)
        commit(tree, 0, 1, 1., 0, 0., terminal=True)
        tracker.observe(tree, bridge)
        tracker.close()
        self.assertEqual(set(tracker.selector.scores), {("fixed", 1), ("policy", 1), ("policy", 2)})
        self.assertEqual(tracker.selector.scores["policy", 2]["base_loss"], 1.)

    def test_recursive_promotion_and_unrelated_outcomes(self):
        clean = run(0)
        self.assertEqual(clean["promoted"][:2], ["sub(x0,x1)", "mul(sub(x0,x1),x2)"])
        self.assertGreater(clean["frozen"]["confirmed"], 0.)
        self.assertEqual(run(0, noise=True)["frozen"]["confirmed_reads"], 0)

    def test_bounded_growth(self):
        self.selector = RuleFeatures(RuleFeatureConfig(candidates=3, children=2, scopes=1), 1, 1., 2)
        rows = [[1, 0], [0, 1], [2, 2], [1, 1]]
        self.issue(rows)
        keys = self.selector.banks[self.key].keys
        self.assertEqual(len(keys.keys), 3)
        keys.promote(2)
        self.assertEqual(len(keys.keys), 5)
        self.issue(rows, ("policy", 8, "route"))
        self.selector.close()
        self.assertNotIn(self.key, self.selector.banks)

    def test_recursive_budget_covers_late_operands(self):
        names = [f"x{i}" for i in range(5)]
        self.selector.issue(self.key, (0, 0), names, np.zeros((1, 5)), [], [], [], {True: 1.}, None)
        keys = self.selector.banks[self.key].keys
        original = len(keys.keys)
        keys.promote(5)
        self.assertEqual(len(keys.keys) - original, 16)
        self.assertIn("mul(sub(x0,x1),x4)", keys.names)
