"""Native nominations use only confirmed history and visible inputs."""
import json
import pickle
import unittest

from core.arch.attention_signals import AttentionSignals


class AttentionSignalTests(unittest.TestCase):
    def test_motion_and_surprise_are_distinct_and_preview_is_read_only(self):
        signals = AttentionSignals()
        signals.observe({"steady": 2, "moving": 0})
        signals.observe({"steady": 2, "moving": 0}, predictions={"steady": 2})
        before = pickle.dumps(signals)
        values = {"steady": 2, "moving": 7, "new": -1}
        predictions = {"steady": 5, "moving": 7, "unknown": 1}
        rows = signals.preview(values, predictions=predictions)
        self.assertEqual(rows, signals.preview(values, predictions=predictions))
        self.assertEqual(before, pickle.dumps(signals))
        moving, steady = rows
        self.assertEqual((steady["name"], steady["delta"], steady["residual"]),
                         ("steady", 0., -3.))
        self.assertEqual(steady["reasons"], ("surprise",))
        self.assertEqual((steady["prediction_support"], steady["surprise"]), (1, 1.))
        self.assertEqual((moving["name"], moving["change"], moving["residual"]),
                         ("moving", 1., 0.))
        self.assertEqual(moving["prediction_support"], 0)
        self.assertNotIn("surprise", moving["reasons"])

    def test_missing_observations_and_episode_resets_break_motion_only(self):
        signals = AttentionSignals()
        signals.observe({"x": 1}, predictions={"x": 0})
        signals.observe({"x": 2})
        signals.observe({}, predictions={"x": 4})
        self.assertEqual(signals.preview({"x": 50}), ())
        row, = signals.preview({"x": 50}, predictions={"x": 49})
        self.assertEqual((row["support"], row["prediction_support"]), (1, 1))
        self.assertIsNone(row["delta"])
        self.assertIsNone(row["frequency"])
        self.assertEqual(row["surprise"], .5)
        signals.observe({"x": 50})
        self.assertEqual(signals.preview({"x": -5}, start=True), ())
        signals.observe({"x": -5}, start=True)
        row, = signals.preview({"x": -6})
        self.assertEqual((row["support"], row["delta"], row["change"]), (1, -1., .5))
        self.assertIsNone(row["residual"])
        self.assertIsNone(row["surprise"])

    def test_frequency_shift_can_nominate_a_currently_unchanged_value(self):
        signals = AttentionSignals(capacity=16)
        for x in range(17):
            signals.observe({"x": x, "y": x})
        row, = signals.preview({"x": 16})
        self.assertEqual(row["reasons"], ("frequency",))
        self.assertEqual((row["support"], row["recent_rate"], row["usual_rate"]),
                         (16, .75, 1.))
        self.assertEqual(row["frequency"], .25)
        for x in range(17, 81):
            signals.observe({"x": 16, "y": x})
        rows = signals.preview({"x": 17, "y": 81})
        self.assertGreater(rows[0]["frequency"], rows[1]["frequency"])
        self.assertGreater(rows[0]["recent_rate"], rows[0]["usual_rate"])

    def test_relative_scale_top_budget_and_unselected_support(self):
        signals = AttentionSignals(width=1)
        for i in range(5):
            signals.observe({"large": i * 1000, "small": i})
        row, = signals.preview({"large": 5000, "small": 10})
        self.assertEqual(row["name"], "small")
        self.assertAlmostEqual(row["change"], 6 / 7)
        signals.observe({"large": 5000, "small": 10})
        row, = signals.preview({"large": 10000, "small": 10})
        self.assertEqual((row["name"], row["support"]), ("large", 5))
        self.assertEqual(signals.preview({"a": 1, "b": 2}, predictions={"b": 0, "a": 0}),
                         signals.preview({"b": 2, "a": 1}, predictions={"a": 0, "b": 0}))

    def test_bounded_history_and_finite_serializable_output(self):
        signals = AttentionSignals(capacity=2)
        for i in range(18):
            signals.observe({str(i): 1})
        signals.observe({"18": 1, "19": 1})
        self.assertEqual(signals.preview({"17": 2}), ())
        signals.observe({"17": 1, "18": 0, "19": 0})
        rows = signals.preview({"17": 2, "18": 1, "19": 1})
        self.assertEqual([r["name"] for r in rows], ["18", "19"])
        self.assertEqual([r["support"] for r in rows], [1, 1])
        signals.observe({"x": 0.})
        signals.observe({"x": 1e308})
        row, = signals.preview({"x": 0.})
        self.assertEqual(row["change"], .5)
        row, = signals.preview({"x": -1e308}, predictions={"x": 0.})
        self.assertIsNone(row["delta"])
        self.assertEqual(row["residual"], -1e308)
        json.dumps(row, allow_nan=False)

    def test_rejected_observations_leave_history_unchanged(self):
        for config in (dict(capacity=0), dict(width=True), dict(width=1.5)):
            with self.assertRaises(ValueError):
                AttentionSignals(**config)
        signals = AttentionSignals()
        signals.observe({"x": 1})
        before = pickle.dumps(signals)
        for values, predicted in (({"x": 2, "y": float("nan")}, None),
                                  ({"x": 1}, {"x": float("inf")}),
                                  ({"x": 1, 2: 3}, None), ({"x": "3"}, None)):
            with self.assertRaises(ValueError):
                signals.observe(values, predictions=predicted)
            self.assertEqual(pickle.dumps(signals), before)
