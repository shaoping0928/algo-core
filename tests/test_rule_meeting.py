"""Check arithmetic joins on the factual clock and their numerical boundaries."""
from itertools import product
from math import prod
from random import Random
import unittest

import numpy as np

from core.arch.residual_search import ResidualRuleSearch
from core.arch.rule_meeting import MAX_RATIO, arithmetic_meetings, ratio_meetings


class RuleMeetingTests(unittest.TestCase):
    def learn(self, rows):
        model = ResidualRuleSearch(width=6, window=32, interval=32, trials=1)
        for t in range(96):
            inputs, y = rows[t % len(rows)]
            self.assertEqual(model.predict(inputs, 0., learn=True), 0.)
            model.settle(y)
            if t == 31:
                entry, = model.library.macro_rules()
                self.assertEqual(model.library.evidence_for(entry.rule_id).tries, 0)
            if t < 95:
                self.assertFalse(model.active())
        self.assertEqual(len(model.active()), 1)
        self.assertLessEqual(model.serial, 3)
        return model

    def test_subtract_new_term_on_either_side(self):
        pairs = list(product((-2., -1., 1., 2.), repeat=2))
        for direction in (-1., 1.):
            with self.subTest(direction=direction):
                model = self.learn([((x, y), direction*(y-x*x)) for x, y in pairs])
                self.assertAlmostEqual(model.predict((.25, 1.5), 0.), direction*(1.5-.25**2))

    def test_zero_marginal_intermediates_meet_before_promotion(self):
        inputs = list(product((-1., 1.), repeat=4))
        model = self.learn([(x, prod(x)) for x in inputs])
        self.assertEqual(model.active()[0].count("mul("), 3)
        self.assertEqual(model.predict((.25, -3., 2., 4.), 0.), -6.)

    def test_continuous_trace_and_column_permutation(self):
        rng = Random(99)
        for sign in (-1., 1.):
            keys = rng.sample(range(4), 4)
            rows = []
            for _ in range(128):
                x = tuple(rng.uniform(-2., 2.) for _ in keys)
                a, b, c, d = (x[i] for i in keys)
                rows.append((x, a*b + sign*c*d))
            model = self.learn(rows)
            for x, target in rows[96:]:
                self.assertAlmostEqual(model.predict(x, 0.), target)

    def test_baseline_as_known_right_operand(self):
        raw = {"x0": [1., -3.]}
        self.assertIn(("sub", "x0", "baseline"),
                      arithmetic_meetings(raw, raw, [-3., -2.], baseline=[4., -1.], limit=1))

    def test_zero_product_wildcards_do_not_hide_false_matches(self):
        a, b = ("mul", "x0", "x1"), ("sub", "x2", "x3")
        with np.errstate(all="raise"):
            matches = arithmetic_meetings({}, {a: [2., 1., 0.], b: [3., 0., 5.]},
                                            [6., 0., 0.], limit=2)
            self.assertIn(("mul", a, b), matches)
            self.assertFalse(arithmetic_meetings({}, {a: [2., 1., 1.], b: [3., 0., 5.]},
                                                 [6., 0., 0.], limit=2))

    def test_unresolved_operands_and_nonfinite_inverses(self):
        raw = {"x0": [True, False], "x1": [1e308, 1.]}
        a, b, c = ("sub", "x1", "x0"), ("mul", "x0", "x1"), ("add", "x0", "x1")
        frontier = {**raw, a: [None, 1.], b: [1e-300, 0.], c: [1e308, 0.]}
        with np.errstate(all="raise"):
            self.assertFalse(arithmetic_meetings(raw, frontier, [1e308, -3.], limit=1))

    def test_duplicate_columns_do_not_bypass_limit(self):
        raw = {f"x{i}": [3., 5.] for i in range(32)}
        terms = {("mul", x, y): [2., 1.] for x in raw for y in raw}
        self.assertEqual(len(arithmetic_meetings(raw, {**raw, **terms}, [1., 4.], limit=3)), 3)

    def test_ratio_matching_preserves_orientation_and_zero_targets(self):
        xs = [0., 1., -5., 11.]
        ys = [-1., 3., -1.5, 91.]
        target = [x/y for x, y in zip(xs, ys)]
        raw = {"first": ys, "second": xs, "alias": xs}
        self.assertEqual(list(ratio_meetings(raw, target, 1)), [("div", "second", "first")])
        self.assertEqual(list(ratio_meetings(raw, target, 3)),
                         [("div", "second", "first"), ("div", "alias", "first")])
        self.assertFalse(list(ratio_meetings(raw, target, 0)))
        self.assertFalse(list(ratio_meetings(raw, [*target[:-1], target[-1]+1e-13], 3)))
        self.assertFalse(list(ratio_meetings({"a": ys}, [1.]*4, 1)))
        self.assertFalse(list(ratio_meetings({"a": [4.], "b": [2.]}, [2., 2.], 1)))

    def test_ratio_requires_complete_valid_denominator(self):
        with np.errstate(all="raise"):
            for bad in (0., -0., None, False, "1", float("inf"), float("nan")):
                raw = {"x": [0., 5.], "y": [bad, 2.]}
                self.assertFalse(list(ratio_meetings(raw, [0., 2.5], 2)))
            raw = {"x": [1., -1.], "y": [1./MAX_RATIO, 1./MAX_RATIO]}
            self.assertEqual(list(ratio_meetings(raw, [MAX_RATIO, -MAX_RATIO], 1)),
                             [("div", "x", "y")])
            raw["y"][1] *= .5
            self.assertFalse(list(ratio_meetings(raw, [MAX_RATIO, -2.*MAX_RATIO], 1)))
            self.assertFalse(list(ratio_meetings(raw, [MAX_RATIO, float("nan")], 1)))
            self.assertFalse(list(ratio_meetings({"x": [1e308], "y": [1e-308]}, [2.], 2)))
