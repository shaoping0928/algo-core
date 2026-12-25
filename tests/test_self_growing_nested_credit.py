"""Nested credit and counterfactual predictions use the same live forecast."""
import unittest

from probes.self_growing.nested_credit import run


class NestedCreditTests(unittest.TestCase):
    def test_same_child_transformation_has_context_dependent_effects(self):
        report = run(steps=60)
        for arm in report.values():
            self.assertGreater(arm["triggered_inputs"], 0)
            self.assertEqual(arm["matched_uses"], arm["parent_live_uses"])
            self.assertEqual(arm["matched_uses"], arm["child_live_uses"])
            self.assertGreater(arm["child_credit_events"], 0)
            self.assertGreater(arm["child_royalty"], 0)
            self.assertAlmostEqual(arm["mae"]["original"], 0.)
            self.assertGreater(arm["mae"]["baseline"], 0.)
            self.assertLess(arm["negative_example"]["obs"][0], 0.)
        squared, direct = report["squared"], report["direct"]
        self.assertEqual(squared["changed_outputs"], 0)
        self.assertAlmostEqual(squared["mae"]["bypass"], 0.)
        self.assertGreater(squared["mae"]["zero"], 0.)
        self.assertEqual(direct["changed_outputs"], direct["triggered_inputs"])
        self.assertGreater(direct["mae"]["bypass"], 0.)

    def test_no_live_predictions_do_not_count_as_zero_error(self):
        for arm in run(steps=8).values():
            self.assertEqual(arm["matched_uses"], 0)
            self.assertIsNone(arm["negative_example"])
            self.assertTrue(all(value is None for value in arm["mae"].values()))
