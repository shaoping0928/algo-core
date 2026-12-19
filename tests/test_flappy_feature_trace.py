"""The diagnostic must neither create evidence nor change the original planner."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes.flappy_feature_trace import (capture, first_difference, make_system,
                                         split_trace, training_support)
from probes.flappy_rule_lifecycle import guard_support
from probes.flappy_split_validation import check_splits, first_fit, neighbors
from core.arch.residual_search import ResidualRuleSearch


class FeatureTraceTests(unittest.TestCase):
    def test_discovery_guard_counts_hits_without_awarding_credit(self):
        learner = ResidualRuleSearch()
        for i in range(8):
            learner.predict([float(i)], 0., learn=True)
            learner.settle(float(i == 0))
        guard = guard_support(learner, ("select", ("le", "x0", 2.5), 1., "baseline"))
        self.assertEqual([c["eligible"] for c in guard["cuts"][:3]], [False, False, True])
        self.assertEqual(guard["cuts"][0]["gain"], 1.)
        self.assertEqual(guard["cuts"][2]["worsening"], 2)
        self.assertEqual(learner.clock, 8)

    def test_first_difference_does_not_compare_unmatched_suffixes(self):
        self.assertIsNone(first_difference([0, 1], [0, 1]))
        self.assertEqual(first_difference([1, 0, 0], [1, 1]), 1)
        with self.assertRaises(AssertionError):
            first_difference([1], [1, 0])

    def test_predicate_support_and_future_errors(self):
        packed = (np.array([0]), np.array([1, 0, 0]), np.array([.5, 0., 0.]),
                  np.array([1, 1, 2]), np.array([2, 1, 2]), np.array([1., 2., 0.]), 1)
        x = np.array([[-.5, .5], [-.6, .6], [.1, .1], [.9, .9], [.7, .7], [.2, .2]])
        field = SimpleNamespace(keep_cols=[1])
        votes, tests = split_trace(field, ["a", "b"], packed, x[:2], np.zeros((3, 2)), "value", 1)
        np.testing.assert_array_equal(votes, [2., 0.])
        self.assertEqual(tests[0]["feature"], "b")
        self.assertTrue(tests[0]["absolute"])
        result = check_splits(packed, x, np.array([1, 1, 2, 3, 3, 4]), np.arange(6)<2,
                              np.array([0, 0, 1, 1, 1, 0], bool), np.array([0, 0, 2, 1, 1, 100]),
                              np.array([True, False]), {0})[0]
        self.assertEqual([s["later"] for s in result["sides"]], [1, 2])
        self.assertEqual([s["changed"] for s in result["sides"]], [1, 0])
        self.assertAlmostEqual(result["mae_gain"], -1/3)
        self.assertAlmostEqual(result["episode_mae_gain"], 0.)

    def test_trace_preserves_executed_actions_and_tree(self):
        def replay(instrument):
            system = make_system(18701, "both")
            system.begin_training_round()
            data = system.collect_round()
            if instrument:
                encoded, x, _, _ = first_fit(system, data)
                provider = system.value.feature_provider
                raw = np.stack([provider.transform(r.next_state) for r in encoded])
                np.testing.assert_array_equal(x, system.value.field.features.transform(raw))
            else:
                encoded = system.fit(data)
            support = training_support(system, encoded)
            system.begin_training_round()
            system.behavior.epsilon = system.config.epsilon*system.config.epsilon_decay
            thresholds = system.value.field._val_packed[2].copy()
            act, traces = system.behavior.act, {}

            def record(state, history):
                if instrument and len(system.experience_tree.frames) == len(encoded)+6:
                    return capture(system, state, history, act, traces, "root", support)
                return act(state, history=history)

            with patch.object(system.behavior, "act", record):
                rows = system.collect_round(11)
            np.testing.assert_array_equal(thresholds, system.value.field._val_packed[2])
            if instrument:
                trace = traces["root"]
                self.assertEqual(trace["action"], rows[6].action)
                for item in trace["tests"]:
                    if item["feature"].startswith("edge.related."):
                        neighbors(system.value.feature_provider, trace, item)
            return [(r.action, tuple(r.next_obs), r.signal) for r in rows]

        self.assertEqual(replay(True), replay(False))
