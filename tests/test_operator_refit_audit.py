"""Frozen reapplication of an old correction to a new background."""
from copy import deepcopy
import json
import pickle
import unittest

import numpy as np

from core.arch.reference import RidgeWorldModel
from core.arch.world_rules import WorldRuleBank
from probes.operator_refit_audit import compare_refit, selected_terms
from tests.test_rule_trajectory import active, row


class RefitAuditTests(unittest.TestCase):
    def setUp(self):
        self.before = RidgeWorldModel(2, (0, 1))
        self.before.weights = np.zeros((5, 2))
        self.before.weights[:2] = np.eye(2)
        self.before.rule_bank = WorldRuleBank(2, review=True)
        active(self.before, 0, ("add", "x0", 100.))
        self.after = deepcopy(self.before)
        self.after.weights[-1, 0] = 1.
        self.terms = {0: ("add", "baseline", 1.), 1: ("add", "baseline", "x2")}
        self.rows = [row(0, [1., 0.], [2., 1.], action=1),
                     row(1, [2., 1.], [3., 1.], action=0)]

    def test_old_coefficients_use_each_models_own_background_and_recursive_state(self):
        snapshot = pickle.dumps((self.before, self.after))
        report = compare_refit(self.before, self.after, self.rows, self.terms, horizons=(1, 2),
                               later=(deepcopy(self.before), deepcopy(self.after)))
        self.assertEqual(report["v3"], report["before"])
        self.assertEqual(report["v4"], report["after"])
        self.assertEqual(snapshot, pickle.dumps((self.before, self.after)))
        self.assertEqual(report["windows"], 1)
        self.assertEqual(report["before"]["1"]["both"]["mse"], [0., 0.])
        prior, refit = report["before"]["2"], report["after"]["2"]
        self.assertEqual(prior["background"]["mse"], [4., 1.])
        self.assertEqual(prior["position_only"]["mse"], [0., 1.])
        self.assertEqual(prior["velocity_only"]["mse"], [4., 0.])
        self.assertEqual(prior["both"]["mse"], [0., 0.])
        self.assertEqual(refit["background"]["mse"], [0., 1.])
        self.assertEqual(refit["both"]["mse"], [4., 0.])
        self.assertEqual(refit["both"]["episodes_harmed"], [1, 0])
        self.assertEqual(refit["both"]["reduction"], [None, 1.])
        json.dumps(report, allow_nan=False)

    def test_no_cross_episode_or_truncated_trajectories(self):
        self.rows[0].state.info["rule_warmup"] = 1
        self.rows.extend([row(2, [3., 1.], [4., 1.], done=True),
                          row(0, [1., 0.], [2., 0.], episode=1),
                          row(2, [3., 0.], [4., 0.], episode=1)])
        single = compare_refit(self.before, self.after, self.rows, self.terms, horizons=(1,))
        self.assertEqual(single["episode_windows"], [1, 2])
        with self.assertRaisesRegex(ValueError, "no complete"):
            compare_refit(self.before, self.after, self.rows, self.terms, horizons=(1, 2))

    def test_state_partition_is_from_origin_and_does_not_change_prediction(self):
        report = compare_refit(self.before, self.after, self.rows, self.terms, horizons=(1,),
                               ranges={"x0": (1., 1.), "x2": (1., 1.)})
        data = report["after"]["1"]["both"]
        self.assertEqual(data["regions"]["inside"]["n"], 1)
        self.assertEqual(data["regions"]["outside"]["n"], 1)
        self.assertEqual(data["regions"]["inside"]["baseline_mse"], [0., 1.])
        self.assertEqual(data["regions"]["outside"]["baseline_mse"], [0., 0.])
        self.assertEqual(data["mse"], [1., 0.])

    def test_archive_requires_same_verified_sibling_for_duplicate_misses(self):
        def trial(t):
            return dict(round=2, step=192, revision=1, target=t,
                        selected_status=["retired", "active"],
                        selected=[["copy", "x0"], ["add", "baseline", 0.1234567891234567]])

        trials = [trial(0), trial(1), trial(1)]
        self.assertEqual(selected_terms(trials, 3)[1][-1], 0.1234567891234567)
        trials[-1]["selected"][1][-1] = 0.1234567891234568
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            selected_terms(trials, 3)
