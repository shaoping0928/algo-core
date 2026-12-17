import unittest

from probes.fuzzy_stage_recall_probe import run


class FuzzyStageRecallProbeTests(unittest.TestCase):
    def test_fuzzy_fallback_resolves_continuous_query_missed_by_exact(self):
        result = run(angles=8, tests=12)
        self.assertEqual(result["exact_rule_evidence"], 0)
        self.assertEqual(result["exact_only"]["resolved"], 0)
        self.assertAlmostEqual(result["exact_only"]["mse"], 0.5)
        self.assertEqual(result["fuzzy_fallback"]["resolved"], 12)
        self.assertLess(result["fuzzy_fallback"]["mse"], 0.05)


if __name__ == "__main__":
    unittest.main()
