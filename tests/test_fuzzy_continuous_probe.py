import unittest

from probes.fuzzy_continuous_probe import run


class FuzzyContinuousProbeTests(unittest.TestCase):
    def test_continuous_query_beats_exact_lookup_and_zero_baseline(self):
        result = run(angles=16, train=16, tests=24)
        frozen = result["frozen"]
        self.assertEqual(frozen["exact_selected"], 0)
        self.assertAlmostEqual(frozen["exact_mse"], 0.5)
        self.assertAlmostEqual(frozen["baseline_mse"], 0.5)
        self.assertGreater(frozen["fuzzy_selected"], 15)
        self.assertLess(frozen["fuzzy_mse"], 0.25)
        self.assertGreater(result["experience"]["entries"], 0)
        self.assertGreater(result["experience"]["step"], 0)


if __name__ == "__main__":
    unittest.main()
