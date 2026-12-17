import unittest

from probes.fuzzy_benchmark import (
    ambiguous_run,
    continuous_run,
    exact_offset_sweep,
    stage_recall_run,
)


class FuzzyBenchmarkTests(unittest.TestCase):
    def test_expanded_benchmark_sections_run(self):
        exact = exact_offset_sweep()
        self.assertEqual(exact["by_filler_count"][0]["accuracy"], 1.0)
        self.assertEqual(exact["by_filler_count"][1]["accuracy"], 0.0)

        ambiguous = ambiguous_run(0, 4, 2, train_episodes=2, test_episodes=4)
        self.assertEqual(ambiguous["test_accuracy"], 1.0)
        self.assertEqual(ambiguous["structured_accuracy"], 0.0)

        continuous = continuous_run(0, 4, noise=0.05, tests=4)
        self.assertEqual(continuous["exact_resolved"], 0)
        self.assertEqual(continuous["fuzzy_resolved"], 4)
        self.assertLess(continuous["fuzzy_mse"], continuous["exact_mse"])

        stage = stage_recall_run(8, 0.25, tests=4)
        self.assertEqual(stage["exact_resolved"], 0)
        self.assertEqual(stage["fuzzy_resolved"], 4)
        self.assertLess(stage["fuzzy_mse"], stage["exact_mse"])


if __name__ == "__main__":
    unittest.main()
