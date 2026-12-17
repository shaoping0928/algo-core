import json
import random
import unittest

from core.arch.control_review import review_control


class ControlReviewTests(unittest.TestCase):
    def test_fresh_balanced_pairs_and_independent_randomization(self):
        calls = []

        def run(seed, enabled):
            calls.append((seed, enabled))
            random.random()
            return seed // 2 + int(enabled), True, int(enabled)

        state = random.getstate()
        self.addCleanup(random.setstate, state)
        report = review_control(run, seed_base=1000)
        self.assertTrue(report["approved"])
        self.assertEqual([seed for seed, _ in calls], list(range(1000, 1032)))
        self.assertEqual(calls, [(r["seed"], r["role"] == "treatment") for r in report["ledger"]])
        for first, second in zip(calls[::2], calls[1::2]):
            self.assertNotEqual(first[1], second[1])
        self.assertEqual({enabled for _, enabled in calls[::2]}, {False, True})
        calls.clear()
        self.assertEqual(report, review_control(run, seed_base=1000))
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_signed_gain_uses_sample_standard_error_in_each_window(self):
        def run(seed, enabled):
            return (1., 3., 5., 5.)[seed // 2] if enabled else 0., True, int(enabled)

        report = review_control(run, seed_base=0, pairs_per_window=2)
        first, second = report["windows"]
        self.assertAlmostEqual(first["mean_gain"], 2.)
        self.assertAlmostEqual(first["se"], 1.)
        self.assertAlmostEqual(first["lower_bound"], 0.)
        self.assertFalse(first["approved"])
        self.assertTrue(second["approved"])
        self.assertFalse(report["approved"])
        self.assertTrue(review_control(run, seed_base=0, pairs_per_window=2, confidence=1.)["approved"])

    def test_no_selection_by_participation_or_completion(self):
        def run(seed, enabled):
            # One unexposed treatment episode in window 1. No exposure in window 2.
            steps = int(enabled and seed < 2)
            return (4. if steps else 0.), True, steps

        report = review_control(run, seed_base=0, pairs_per_window=2, confidence=0.)
        first, second = report["windows"]
        self.assertEqual(first["mean_gain"], 2.)
        self.assertTrue(first["approved"])
        self.assertFalse(second["approved"])
        self.assertFalse(report["approved"])
        idle = review_control(lambda s, on: (int(on), True, 0), seed_base=0)
        self.assertFalse(idle["approved"])

    def test_missing_outcome_blocks_whole_window_but_never_replaces_a_world(self):
        for value, done in ((2., False), (float("inf"), True), (float("nan"), True)):
            with self.subTest(value=value, done=done):
                def run(seed, enabled):
                    if seed == 5:
                        return value, done, int(enabled)
                    return 8. * int(enabled), True, int(enabled)

                report = review_control(run, seed_base=0, pairs_per_window=2, confidence=0.)
                self.assertEqual([r["seed"] for r in report["ledger"]], list(range(8)))
                self.assertTrue(report["windows"][0]["approved"])
                self.assertFalse(report["windows"][1]["approved"])
                self.assertFalse(report["approved"])
                if done:
                    self.assertIsNone(report["ledger"][5]["net_return"])
                    self.assertIsNone(report["windows"][1]["mean_gain"])
                else:
                    self.assertFalse(report["windows"][1]["complete"])
                json.dumps(report, allow_nan=False)

    def test_invalid_options_and_episode_contract(self):
        with self.assertRaisesRegex(RuntimeError, "baseline episode"):
            review_control(lambda *_: (1., True, 1), seed_base=0)
        for options in (dict(seed_base=-1), dict(seed_base=True), dict(pairs_per_window=1),
                        dict(pairs_per_window=2.), dict(confidence=float("nan")),
                        dict(confidence=-1.), dict(confidence=True)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                review_control(lambda *_: self.fail("unexpected call"), **{"seed_base": 1, **options})
        for invalid in ((True, True, 1), (1., 1, 0), (1., True, -1), (1., True, .5)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                review_control(lambda *_: invalid, seed_base=0)
