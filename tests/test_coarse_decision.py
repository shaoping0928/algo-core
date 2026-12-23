"""Disjoint fitting, local counterexamples and frozen direct decisions."""
import pickle
import unittest

import numpy as np

from core.arch.coarse_decision import CoarseDecision


class CoarseDecisionTests(unittest.TestCase):
    def test_strict_leaf_needs_local_support_in_both_later_blocks(self):
        model = CoarseDecision(window=8, min_support=2, validation_blocks=2)
        for x in (False, True, False, True):  # fit only
            model.observe((x,), x)
        for x in (False, False, False, True):  # True misses the support floor
            model.observe((x,), x)
        self.assertIsNone(model.predict((False,)))
        for x in (True, True, False, False):
            model.observe((x,), x)
        self.assertIs(model.predict((False,)), False)
        self.assertIsNone(model.predict((True,)))
        model.observe((False,), True)
        self.assertIsNone(model.predict((False,)))
        self.assertLessEqual(len(model._trees), 3)

    def test_constant_needs_later_facts_and_predictions_cannot_supply_them(self):
        model = CoarseDecision()
        for i in range(39):
            self.assertIsNone(model.predict((i,)))
            model.observe((i,), False)
        before = pickle.dumps(model)
        for _ in range(100):
            self.assertIsNone(model.predict((7.5,)))
            model.validate((7.5,), False)
        self.assertEqual(before, pickle.dumps(model))
        model.observe((39,), False)
        self.assertIs(model.predict((7.5,)), False)
        self.assertIsNone(model.predict((True,)))  # bool is not a numerical axis
        self.assertIsNone(model.predict(()))
        model.observe((9,), True)
        self.assertIsNone(model.predict((7.5,)))
        for i in range(8):  # a rejected leaf never re-earns its old evidence
            model.observe((i,), False)
        self.assertIsNone(model.predict((7.5,)))

    def test_learned_numeric_cut_and_independent_authorization_per_side(self):
        model = CoarseDecision(window=16, min_support=3)
        for i in range(8):
            model.observe((100 + i,), "slow" if i < 4 else "fast")
        for x in (101., 102., 103.):
            model.observe((x,), "slow")
        self.assertEqual(model.predict((102.25,)), "slow")
        self.assertIsNone(model.predict((104.75,)))
        for x in (104., 105., 106.):
            model.observe((x,), "fast")
        self.assertEqual(model.predict((104.75,)), "fast")
        model.observe((106.,), "slow")
        self.assertIsNone(model.predict((105.,)))
        self.assertEqual(model.predict((102.25,)), "slow")

    def test_categorical_context_and_nested_conditions_without_task_identifiers(self):
        model = CoarseDecision(window=32, min_support=2)
        for _ in range(8):
            for flag in (False, True):
                for symbol in ("west", "east"):
                    model.observe((flag, symbol), int(flag ^ (symbol == "west")))
        for flag in (False, True):
            for symbol in ("west", "east"):
                result = model.predict((flag, symbol))
                self.assertIs(type(result), int)
                self.assertEqual(result, int(flag ^ (symbol == "west")))
        self.assertIsNone(model.predict((True, "new")))

    def test_a_mixed_region_cannot_borrow_the_pure_regions_support(self):
        model = CoarseDecision(window=32, min_support=4)
        for i in range(80):
            model.observe((False,), "stable")
            model.observe((True,), i % 2)
        self.assertEqual(model.predict((False,)), "stable")
        self.assertIsNone(model.predict((True,)))
        # A permanent shift must fit and validate again.
        for _ in range(12):
            model.observe((True,), "shift")
        self.assertIsNone(model.predict((True,)))
        for _ in range(8):
            model.observe((True,), "shift")
        self.assertEqual(model.predict((True,)), "shift")
        self.assertLessEqual(len(model._trees), 2)
        self.assertLess(len(model._block), 16)

    def test_conflicting_types_and_fitting_only_do_not_grant_authority(self):
        model = CoarseDecision(window=8, min_support=2)
        for _ in range(10):
            model.observe((), True)
            model.observe((), 1)
        self.assertIsNone(model.predict(()))
        for _ in range(4):
            model.observe((), True)
        self.assertIsNone(model.predict(()))
        model.observe((), 1)
        model.observe((), True)
        self.assertIsNone(model.predict(()))

    def test_preflight_raises_before_state_change_and_pickle_roundtrip(self):
        model = CoarseDecision(window=16, min_support=2)
        for _ in range(11):
            model.observe((np.int64(3), np.bool_(True), "a"), np.int32(0))
        ref = pickle.dumps(model)
        bad = [
            (None, True), ([3., True, "a"], True), ((3., True), True),
            ((3., 1, "a"), True), ((float("nan"), True, "a"), "yes"),
            ((3., True, "a"), None), ((3., True, "a"), 0.25),
            ((3., True, "a"), np.inf), ((3., (), "a"), 0),
        ]
        for row in bad:
            for method in (model.validate, model.observe):
                with self.subTest(row=row), self.assertRaises(ValueError):
                    method(*row)
                self.assertEqual(ref, pickle.dumps(model))
        restored = pickle.loads(ref)
        context = (3., True, "a")
        self.assertEqual(restored.predict(context), 0)
        self.assertIs(type(restored.predict(context)), int)
        self.assertEqual(ref, pickle.dumps(model))
        restored.observe(context, False)
        self.assertIsNone(restored.predict(context))
        self.assertEqual(model.predict(context), 0)

    def test_large_integer_cut_preserves_distinct_observations(self):
        model = CoarseDecision(window=16, min_support=2)
        lower = 2**64
        for _ in range(8):
            model.observe((lower,), "a")
            model.observe((lower + 1,), "b")
        self.assertEqual(model.predict((lower,)), "a")
        self.assertEqual(model.predict((lower + 1,)), "b")

    def test_invalid_capacity(self):
        for blocks in (True, 0, 3):
            with self.assertRaises(ValueError):
                CoarseDecision(validation_blocks=blocks)
        for bounds in ((8, 5), (0, 1), (2, 0), (4., 1), (4, True)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                CoarseDecision(*bounds)
