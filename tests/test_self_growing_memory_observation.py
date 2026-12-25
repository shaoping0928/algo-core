"""Learning what to read from the same causal memory used for data prediction."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from core.self_growing.memory_observation import (
    Choice, Cut, History, Observation, discover, observations,
)
from core.self_growing.operators import ExprNode
from probes.self_growing import observation_discovery as probe
from probes.self_growing.study_value import experiments


def stream(repeat, field="delta"):
    # Same mean and same magnitudes on both sides. Only the pairing changes.
    keys = [[4., 0.], [4., 1.], [4., 0.], [4., 1.]]
    return History(keys, {field: [1., -1.] + ([1., -1.] if repeat else [-1., 1.])})


class MemoryObservationTests(unittest.TestCase):
    def test_addressing_is_earlier_even_for_odd_history_and_zero_variance(self):
        h = History([[1, 2], [1, 4], [1, 4], [1, 3], [1, 2]], {"a": range(5)})
        now, earlier = h.addresses("current")
        np.testing.assert_array_equal(now, [2, 3, 4])
        self.assertIsNone(earlier)
        np.testing.assert_array_equal(h.addresses("previous")[1], [1, 2, 3])
        np.testing.assert_array_equal(h.addresses("nearest")[1], [1, 0, 0])
        with self.assertRaises(ValueError):
            h.addresses("future")
        with self.assertRaises(ValueError):
            History([[1e308], [-1e308], [0.], [1.]], {"a": range(4)}).addresses("nearest")

    def test_learns_pairing_with_anonymous_fields_and_reverses_with_feedback(self):
        a, b = stream(True), stream(False)
        for sign in (1, -1):
            model = discover([a, b] * 8, [sign, -sign] * 8, modes=("nearest",),
                             boundaries=(8, 12))
            self.assertEqual(model.choice.improvements, (2., 2.))
            self.assertEqual(model.choice.decide(a)[0], sign > 0)
            self.assertEqual(model.choice.decide(b)[0], sign < 0)
            self.assertGreaterEqual(model.passed, model.tied_best)
            self.assertGreater(model.tied_best, 0)
            self.assertFalse(model.truncated)
        current = discover([a, b] * 8, [1, -1] * 8, modes=("current",), boundaries=(8, 12))
        self.assertIsNone(current.choice.observation)

    def test_either_failed_validation_block_rejects_a_fitted_condition(self):
        histories = [stream(True), stream(False)] * 8
        for offset in (8, 12):
            gains = [1, -1] * 8
            gains[offset:offset+4] = [-1, 1] * 2
            model = discover(histories, gains, boundaries=(8, 12))
            self.assertEqual(model.passed, 0)
            self.assertEqual(model.choice.decide(histories[0]), (False, None))
        always = discover(histories, [1] * 16, boundaries=(8, 12))
        self.assertEqual(always.choice.decide(histories[0]), (True, None))

    def test_frozen_cut_never_uses_later_values_for_its_threshold(self):
        def point(value):
            return History([[0], [1]], {"x": [0, value]})
        histories = [point(v) for v in (1, 3, 1, 3, -10, 5, -50, 100)]
        model = discover(histories, [-1, 1] * 4, boundaries=(4, 6),
                         modes=("current",), raw_only=True)
        self.assertEqual(model.choice.cut, Cut(2., False))
        self.assertEqual((model.tried, model.scored, model.truncated), (1, 1, False))
        self.assertFalse(model.choice.decide(point(2))[0])
        self.assertTrue(model.choice.decide(point(2.1))[0])

    def test_missing_operands_or_singular_arithmetic_use_fallback(self):
        expr = ExprNode("call", "div", (ExprNode("var", "now.a"), ExprNode("var", "past.a")))
        choice = Choice(Observation("previous", expr), Cut(.5, True), True, ())
        self.assertEqual(choice.decide(stream(False)), (True, None))
        self.assertEqual(choice.decide(History([[0], [1]], {"a": [0, 1]})), (True, None))
        self.assertEqual(choice.decide(History([[0], [1]], {"a": [1, 1]})), (False, 1.))

    def test_budget_and_invalid_inputs(self):
        histories = [stream(True), stream(False)] * 4
        gains = [1, -1] * 4
        result = discover(histories, gains, boundaries=(4, 6), limit=1)
        self.assertEqual((result.tried, result.truncated), (1, True))
        self.assertIsNone(result.choice.observation)
        for overrides in (dict(limit=0), dict(boundaries=(4, 4)), dict(modes=()),
                          dict(modes=("future",)), dict(gains=[np.nan] * 8),
                          dict(histories=histories[:-1] + [stream(True, "other")])):
            args = dict(histories=histories, gains=gains, boundaries=(4, 6))
            with self.assertRaises(ValueError):
                discover(**{**args, **overrides})
        for col in ([1, np.nan], [1, np.inf], [1]):
            with self.assertRaises(ValueError):
                History([[0], [1]], {"a": col})
        with self.assertRaises(ValueError):
            probe.run(train_start=10100, test_start=10101)

    def test_prefix_only_and_control_views_share_settled_frames(self):
        rows = dict(experiments(6101, ("product", "transient")))
        a, b = rows["product"], rows["transient"]
        self.assertEqual(a.at, b.at)
        self.assertNotEqual(a.study.future, b.study.future)
        self.assertEqual((a.at.frames[0].fact_index, a.at.index), (273, 320))
        with patch.object(probe, "residual_evidence", side_effect=AssertionError):
            full = probe.window(a.at, "learned", 11)
            self.assertEqual(set(full.columns), {"error", "issued", "actual"})
            self.assertEqual(set(probe.window(a.at, "unsigned", 11).columns), {"error"})
            legacy = probe.window(a.at, "legacy", 11)
            self.assertEqual(set(legacy.columns), {"error", "baseline", "actual"})
            alternative = replace(a.at, frames=tuple(replace(f, baseline_pred=7.) for f in a.at.frames))
            swapped = probe.window(alternative, "frozen_baseline", 11)
            np.testing.assert_array_equal(swapped.columns["issued"], np.full(48, 7.))
            for name in ("actual", "error"):
                np.testing.assert_array_equal(swapped.columns[name], full.columns[name])
            shuffled = probe.window(a.at, "shuffled", 11)
            self.assertFalse(np.array_equal(full.keys, shuffled.keys))
            for name in full.columns:
                np.testing.assert_array_equal(full.columns[name], shuffled.columns[name])
            np.testing.assert_allclose(np.abs(full.columns["actual"] - full.columns["issued"]),
                                       full.columns["error"])
            alt = probe.window(b.at, "learned", 11)
            sample = next(observations(full.columns, ("nearest",)))
            self.assertEqual(sample.read(full), sample.read(alt))
        with self.assertRaises(ValueError):
            probe.window(replace(a.at, index=a.at.index-1), "learned", 11)
        with self.assertRaises(ValueError):
            probe.window(replace(a.at, frames=a.at.frames[::2] + a.at.frames[-1:]), "learned", 11)

    def test_decision_and_outcome_accounting_are_separate(self):
        pair = dict(experiments(5101, ("product",)))["product"]
        model = discover([stream(True), stream(False)] * 4, [1] * 8,
                         boundaries=(4, 6), limit=1)
        models = {"learned": model}
        first = probe.evaluate(pair, 5101, models, 2.)
        second = probe.evaluate(replace(pair, study=pair.skip), 5101, models, 2.)
        self.assertEqual(first["readings"], second["readings"])
        for name, row in first["scores"].items():
            self.assertEqual(row["study"], second["scores"][name]["study"])
        self.assertAlmostEqual(first["scores"]["skip"]["loss"] - first["scores"]["learned"]["loss"],
                               probe.benefit(pair, 2.))
        self.assertEqual(probe.summarize([first, second])["policy"]["learned"]["studies"], 2)
