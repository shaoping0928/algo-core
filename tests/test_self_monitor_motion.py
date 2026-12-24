"""Check the paid operations and feedback boundary on the motion host."""
import json
import pickle
from random import Random
import unittest
from unittest.mock import Mock, patch

from probes import self_monitor_motion as motion


class SelfMonitorMotionTests(unittest.TestCase):
    def test_ambiguity_opens_fine_only_if_needed_and_accepts_false(self):
        predictor = motion.DemandPredictor((motion.QUERY,))
        with patch.object(motion, "_issue", wraps=motion._issue) as issue:
            for obs, expected in [((.8, .3, 0., "A"), True), ((.2, -.18, .08, "B"), False)]:
                answer, _, _ = motion._forecast("ambiguity", obs, True, predictor, None, False)
                self.assertIs(answer, expected)
        self.assertEqual([call.args[2] for call in issue.call_args_list],
                         ["demand", "demand", "always_fine"])

    def test_same_coarse_consensus_can_miss_a_reversal_under_stronger_force(self):
        predictor = motion.DemandPredictor((motion.QUERY,))
        for a, expected in ((-.1, True), (-.3, False)):
            obs = (.5, .2, a, "A")
            first, _ = motion._issue((motion.QUERY,), obs, "first_coarse")
            initial = first.answers[motion.QUERY.name]
            answer, calls, _ = motion._forecast("ambiguity", obs, initial, predictor, None, False)
            reviewed, _, _ = motion._forecast("always_review", obs, initial, predictor, None, False)
            actual = motion._successor(obs, Random(1))
            self.assertIs(answer, True)
            self.assertEqual(calls["reviews"], 0)
            self.assertIs(reviewed, expected)
            self.assertIs(motion.QUERY.answer(actual["position"], actual["velocity"]), expected)

    def test_all_arms_forecast_before_the_single_truth_and_frozen_is_read_only(self):
        models = motion._models(7)
        rng, noise = Random(1), Random(2)
        events = Mock()
        with patch.object(motion, "_forecast", wraps=motion._forecast) as forecast, \
                patch.object(motion, "_successor", wraps=motion._successor) as successor:
            events.attach_mock(forecast, "forecast")
            events.attach_mock(successor, "truth")
            motion._block("motion", models, rng, noise, 8, learn=True)
        self.assertEqual([event[0] for event in events.mock_calls],
                         (["forecast"] * len(motion.ARMS) + ["truth"]) * 8)
        before = pickle.dumps(models)
        motion._block("strong_force", models, rng, noise, 16, learn=False)
        self.assertEqual(before, pickle.dumps(models))

    def test_costs_use_actual_calls_and_test_length_does_not_change_training(self):
        result = motion.run(train=32, test=16)
        json.dumps(result, allow_nan=False)
        short = motion.run(train=32, test=1)
        self.assertEqual(tuple(result["stages"]), ("motion", "strong_force", "recovery"))
        for phase, blocks in result["stages"].items():
            self.assertEqual(blocks["online"], short["stages"][phase]["online"])
            for split, n in (("online", 32), ("frozen", 16)):
                scores = blocks[split]
                self.assertEqual(scores["initial"]["cost"], 0.)
                self.assertEqual(scores["ambiguity"]["checks"], n)
                self.assertEqual(scores["always_review"]["reviews"], n)
                self.assertEqual(scores["always_review"]["checks"], 0)
                self.assertEqual(scores["always_review"]["missed_fixes"], 0)
                for s in scores.values():
                    self.assertEqual(s["samples"], n)
                    self.assertEqual(s["coarse_fields"], s["checks"] * 2)
                    self.assertEqual(s["fine_fields"], s["reviews"] * 2)
                    self.assertAlmostEqual(s["cost"], .05 * s["checks"] + .2 * s["reviews"])
                    self.assertAlmostEqual(s["net"], 1. - (s["errors"] + s["cost"]) / n)
