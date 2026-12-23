"""Paired measurement of calls, unresolved answers and predictive mistakes."""
import json
import pickle
import unittest
from unittest.mock import patch

from probes import demand_prediction_probe as probe


class DemandPredictionProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {name: probe.run_case(2201, name) for name in probe.CASES}

    def test_resolve_shared_position_once_and_leave_independent_light_alone(self):
        motion, limited, same, unclear = probe.examples()
        self.assertEqual(list(motion["calls"]["fine"]), ["position"])
        self.assertEqual(motion["answers"], dict(side="left", outward=True, bright=True))
        self.assertEqual(motion["influences"]["outward"], ("position",))
        self.assertEqual(limited["answers"], dict(side=None, outward=None, bright=True))
        self.assertFalse(limited["calls"]["fine"])
        self.assertEqual(same["answers"], {"sector": "NE"})
        self.assertFalse(same["calls"]["fine"])
        self.assertIn("heading", unclear["calls"]["fine"])
        self.assertEqual(unclear["answers"], {"sector": None})
        self.assertEqual(set(unclear["possible"]["sector"]), {"NE", "SW"})

    def test_normal_range_and_common_bias_use_the_same_training_stream(self):
        clean, stress = self.runs["motion"], self.runs["strong_force"]
        self.assertEqual(clean["training"], stress["training"])
        test = clean["test"]
        full, first, demand, learned = (test[k] for k in probe.ARMS)
        self.assertEqual(full["fine_calls"], 3*probe.TEST)
        self.assertEqual(first["coarse_outputs"], 3*probe.TEST)
        self.assertEqual(first["fine_calls"], 0)
        self.assertEqual(demand["coarse_calls"], 3*probe.TEST)
        self.assertEqual(demand["coarse_outputs"], 6*probe.TEST)
        self.assertEqual(demand["fine_light"], 0)
        self.assertLess(demand["fine_calls"], full["fine_calls"])
        self.assertEqual(demand["correct"], full["correct"])
        self.assertLess(first["correct"], demand["correct"])
        self.assertGreater(learned["bright_direct"], 0)
        self.assertEqual(learned["bright_direct"] + learned["coarse_light"], probe.TEST)
        self.assertGreater(stress["test"]["demand"]["wrong"], stress["test"]["always_fine"]["wrong"])

    def test_ambiguity_is_not_scored_as_a_wrong_or_correct_answer(self):
        stats = probe.summarize([self.runs["symbols"]])
        item = stats["demand"]
        c = item["counts"]
        self.assertGreater(c["abstained"], 0)
        self.assertEqual(c["abstained"] + c["wrong"] + c["correct"], probe.TEST)
        self.assertAlmostEqual(item["accuracy"], c["correct"]/(probe.TEST - c["abstained"]))
        self.assertAlmostEqual(item["correct_rate"], c["correct"]/probe.TEST)
        self.assertLess(item["coverage"], 1.)
        self.assertEqual(stats["first_coarse"]["coverage"], 1.)
        self.assertEqual(c["correct"], stats["always_fine"]["counts"]["correct"])
        self.assertLess(c["fine_calls"], probe.TEST)
        json.dumps((stats, self.runs), allow_nan=False)

    def test_held_out_targets_are_generated_after_all_predictions_and_never_settled(self):
        issue, successor = probe._issue, probe._successor
        issued, checkpoints = [], {}

        def observe(queries, obs, arm, model=None, **kwargs):
            if not kwargs.get("learn") and arm in ("learned", "demand"):
                checkpoints.setdefault(arm, (model, pickle.dumps(model)))
            issued.append((arm, obs))
            return issue(queries, obs, arm, model, **kwargs)

        def reveal(obs, noise):
            expected = ("learned",) if len(issued) == 1 else probe.ARMS
            self.assertEqual(issued, [(arm, obs) for arm in expected])
            issued.clear()
            return successor(obs, noise)

        with patch.object(probe, "_issue", observe), patch.object(probe, "_successor", reveal):
            replay = probe.run_case(2201, "symbols")
        self.assertEqual(self.runs["symbols"], replay)
        self.assertFalse(issued)
        self.assertEqual(set(checkpoints), {"learned", "demand"})
        for model, before in checkpoints.values():
            self.assertEqual(before, pickle.dumps(model))
