"""Independent checks of conditional contributions and online activation."""
from math import fsum
import unittest

from probes.self_growing.use_and_disuse import (
    acquired, episode, exact, facts, prefix_gains, rollout, run, selector, simulate,
)


class UseAndDisuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.program, _ = acquired()

    def test_same_use_opposite_value_and_horizon_dependence(self):
        for horizon, price in ((3, .05), (5, 0.), (8, .05)):
            result = exact(self.program, horizon, price)
            n = horizon - 1
            extra = 3.5 * n * price
            for name in ("linked", "stable"):
                with self.subTest(horizon=horizon, name=name):
                    case = result[name]
                    paths = case["paths"]
                    self.assertEqual(case["episodes"], 2**n)
                    self.assertEqual(paths["both"]["writes"], n / 2)
                    self.assertAlmostEqual(paths["first"]["gain"], -2 * price * n)
                    self.assertAlmostEqual(paths["second"]["gain"], -price * n)
                    gain = (n if name == "linked" else -n) - extra
                    self.assertAlmostEqual(paths["both"]["gain"], gain)
                    self.assertAlmostEqual(fsum(case["prefix_gains"]), gain)
                    self.assertAlmostEqual(case["single_gain"], (1 if name == "linked" else -n) - extra)
            if horizon == 8:
                self.assertLess(result["linked"]["single_gain"], 0.)
                self.assertGreater(result["linked"]["paths"]["both"]["gain"], 0.)

    def test_prefix_contributions_include_deferred_damage(self):
        rows = tuple(facts((1, 1, 1), True))
        increments, work = prefix_gains(self.program, rows, .05)
        self.assertEqual([round(x, 3) for x in increments], [1.8, -.2, 1.8])
        self.assertEqual(work, 56)
        self.assertEqual(rollout(self.program, rows).error, 0.)

    def test_choice_is_frozen_and_missing_comparisons_leave_evidence_untouched(self):
        rows = tuple(facts((1, 1, 1), True))
        first = selector(.75)
        state, e = episode(first, self.program, rows, compare=True, price=.05)
        self.assertFalse(e["chosen"])
        self.assertEqual(e["error"], 4.)
        self.assertAlmostEqual(e["gain"], 3.4)
        self.assertEqual(e["work"], 8 + 20 + 6)
        rows = tuple(facts((1, 1, 1), False))
        state, missed = episode(state, self.program, rows, compare=False, price=.05)
        self.assertTrue(missed["chosen"])
        self.assertIsNone(missed["gain"])
        self.assertEqual(missed["score"], e["score"])
        self.assertEqual(missed["work"], 20 + 2)
        _, observed = episode(state, self.program, rows, compare=True, price=.05)
        self.assertTrue(observed["chosen"])
        self.assertLess(observed["score"], 0.)

    def test_phase_boundaries_do_not_reset_or_disclose_state(self):
        for schedule in ("all", "early", "square"):
            phases = simulate(self.program, 101, 12, 64, .05, factor=.75, schedule=schedule, raw=True)
            events = [e for part in phases.values() for e in part["events"]]
            for last, current in zip(events, events[1:]):
                self.assertEqual(last["score"], current["prior"])
                self.assertEqual(current["chosen"], last["score"] > 0)
            count = sum(part["compared"] for part in phases.values())
            self.assertEqual(count, 192 if schedule == "all" else 13)
            if schedule == "all":
                self.assertEqual([p["active"] for p in phases.values()], [63, 3, 60])
            if schedule == "early":
                self.assertEqual(phases["stable"]["active"], 64)

    def test_invalid_experiments(self):
        for kwargs in (dict(span=0), dict(horizon=1), dict(horizon=50), dict(price=-.1),
                       dict(count=False), dict(price=float("nan"))):
            with self.assertRaises(ValueError):
                run(**kwargs)
