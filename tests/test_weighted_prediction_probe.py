"""A controlled test of prediction pooling before real feedback."""
import json
import unittest

from probes.weighted_prediction_probe import STEPS, WINDOW, run_seed, summarize


class WeightedPredictionProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = run_seed(2201)

    def test_complementary_errors_and_duplicate_alias(self):
        paired = self.runs["complementary"]["phases"]["all"]
        alias = self.runs["duplicate"]
        self.assertLess(paired["weighted"], min(paired["individual"]))
        self.assertEqual(paired["multi_votes"], STEPS - WINDOW)
        self.assertEqual(alias["phases"]["all"]["max_votes"], 2)
        self.assertEqual(alias["alias_warmup_changes"], 0)
        self.assertAlmostEqual(alias["max_alias_delta"], 0.)

    def test_bias_can_hurt_and_history_tracks_the_switch(self):
        phases = self.runs["bias_swap"]["phases"]
        for phase, reliable in (("before", 0), ("after", 1)):
            row = phases[phase]
            self.assertLess(row["single"], row["weighted"])
            self.assertGreater(row["weights"][reliable], .95)
        self.assertLess(phases["transition"]["weighted"], phases["transition"]["single"])

    def test_feedback_is_counted_per_rule_and_symbols_remain_discrete(self):
        for record in self.runs.values():
            self.assertEqual(record["identical_evidence_steps"], STEPS)
        symbols = self.runs["categorical"]
        for example in symbols["examples"]:
            self.assertIn(example["weighted"], ("red", "blue"))
        result = summarize("categorical", [symbols])
        self.assertEqual(result["loss"], "error_rate")
        self.assertEqual(result["all"]["samples"], STEPS - WINDOW)
        json.dumps((result, self.runs), allow_nan=False)
