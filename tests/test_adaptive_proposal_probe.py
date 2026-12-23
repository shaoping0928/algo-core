"""Synthetic paired proposal-frequency diagnostics."""
import unittest

from probes.adaptive_proposal_probe import SEARCH, run_arm, stream, summarize


class AdaptiveProposalProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        phases = stream(2201)
        cls.fixed = run_arm(phases, False)
        cls.adaptive = run_arm(phases, True)

    def test_stable_savings_and_response_to_drift(self):
        for phase in ("stable", "recovered"):
            old, new = self.fixed["phases"][phase], self.adaptive["phases"][phase]
            self.assertEqual(old["mse"], new["mse"])
            self.assertLess(new["searched"], old["searched"])
            self.assertLess(new["births"], old["births"])
            self.assertEqual(new["searched"] + new["deferred"], old["searched"])
        self.assertEqual(self.adaptive["phases"]["shift"]["searches_at"][0], SEARCH["interval"])
        self.assertEqual(self.fixed["recovery"], self.adaptive["recovery"])
        self.assertIsNotNone(self.adaptive["recovery"])

    def test_negative_controls_keep_searching(self):
        for name in ("acquire", "inaccurate", "low_credit"):
            old, new = self.fixed["phases"][name], self.adaptive["phases"][name]
            self.assertEqual(old, new)
            self.assertEqual(new["deferred"], 0)
            self.assertEqual(new["searched"], new["samples"] // SEARCH["interval"])
        weak = self.adaptive["phases"]["low_credit"]
        self.assertLess(weak["mse"], .1 * weak["baseline_mse"])
        self.assertLess(weak["improvements"], .9 * weak["samples"])
        poor = self.adaptive["phases"]["inaccurate"]
        self.assertGreater(poor["mse"], .1 * poor["baseline_mse"])

    def test_summary_separates_missing_recovery_from_zero_delay(self):
        result = summarize([self.adaptive, dict(self.adaptive, recovery=None)])
        self.assertEqual(result["recovered"], 1)
        self.assertEqual(result["mean_recovery"], self.adaptive["recovery"])
        self.assertEqual(result["first_shift_search"], 2)
