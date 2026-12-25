"""Settled experience preserves the prediction that preceded each answer."""
import unittest

import numpy as np

from core.arch.provenance import FactRef
from core.self_growing import (
    BoundExpression, ConditionalBoundExpression, ExprNode, ImmutableKernel,
    MetaStrategyRuntime, SelfGrowingRuntime, ShortTermFrame, UnifiedHybridRuntime,
    UnifiedNodeStore,
)


class PredictionMemoryTests(unittest.TestCase):
    def test_only_settled_forecasts_are_visible_and_reads_are_detached(self):
        rt = SelfGrowingRuntime(["x"], stream="facts")
        receipt = rt.predict([2.])
        self.assertEqual(rt.store.settled_history(1, stop=1), ())
        with self.assertRaises(ValueError):
            rt.settle(receipt, np.nan)
        self.assertEqual(rt.store.settled_history(1, stop=1), ())
        rt.settle(receipt, -1.)
        self.assertEqual(rt.store.settled_history(1, stop=0), ())
        frame, = rt.store.settled_history(1, stop=rt.kernel.fact_clock)
        self.assertEqual(frame.fact_ref, FactRef("facts", 0))
        self.assertEqual(frame.chosen_source, "v2_ridge")
        self.assertIsNone(frame.origin_ref)
        self.assertEqual((frame.formal_pred, frame.actual_y, frame.formal_err), (0., -1., 1.))
        frame.node_map.clear()
        again, = rt.store.settled_history(1, stop=1)
        self.assertEqual(again.node_map, receipt.node_map)
        self.assertEqual(rt.store.short_term[0].node_map["x"], 2.)

    def test_calibrated_prediction_and_origin_are_captured_at_issue(self):
        for runtime in (SelfGrowingRuntime, MetaStrategyRuntime):
            with self.subTest(runtime=runtime.__name__):
                rt = runtime(["x"], stream="numeric")
                rt.settle(rt.predict([1.]), 1.)
                origin = rt.kernel.ledger.record(0, "study", "study", is_growth_origin=True).ref
                rule = BoundExpression("r1", ExprNode("var", "x"), origin,
                                       scale=2., bias=1., status="active")
                rt.store.register_bound_expr(rule)
                receipt = rt.predict([2.])
                self.assertEqual(receipt.origin_ref, origin)
                # Subsequent changes to the current rule cannot rewrite the issued forecast.
                rule.bias = -10.
                rt.settle(receipt, 4.)
                rule.status = "archived"
                frame, = rt.store.settled_history(1, stop=2)
                self.assertEqual(frame.fact_ref, FactRef("numeric", 1))
                self.assertEqual(frame.origin_ref, origin)
                self.assertEqual(frame.chosen_source, "r1")
                self.assertEqual((frame.baseline_pred, frame.formal_pred, frame.actual_y), (1., 5., 4.))

    def test_conditional_and_fallback_sources_in_one_stream(self):
        rt = UnifiedHybridRuntime(["x"], stream="hybrid")
        rt.settle(rt.predict([1.], {"mode": "off"}), 0.)
        origin = rt.kernel.ledger.record(0, "study", "study", is_growth_origin=True).ref
        rt.hybrid_rules["H1"] = ConditionalBoundExpression(
            "H1", "mode", "on", ExprNode("var", "x"), None, origin, status="active",
        )
        receipt = rt.predict([2.], {"mode": "on"})
        self.assertIsNone(receipt.kernel_receipt.chosen_expr_id)
        self.assertEqual(receipt.kernel_receipt.origin_ref, origin)
        rt.settle(receipt, 3.)
        rt.settle(rt.predict([4.], {"mode": "off"}), 5.)
        matched, fallback = rt.store.settled_history(2, stop=rt.kernel.fact_clock)
        self.assertEqual(matched.fact_ref, FactRef("hybrid", 1))
        self.assertEqual((matched.chosen_source, matched.origin_ref, matched.formal_pred), ("H1", origin, 2.))
        self.assertEqual((fallback.chosen_source, fallback.origin_ref), ("v2_ridge", None))
        self.assertEqual(fallback.formal_pred, fallback.baseline_pred)

    def test_equal_absolute_errors_can_preserve_different_signed_histories(self):
        def replay(residuals):
            kernel = ImmutableKernel(UnifiedNodeStore(["x"]))
            for x, residual in zip((0., 1., 0., 1.), residuals):
                receipt = kernel.freeze_forecast(np.array([x]), {"x": x}, -residual, "fixture", None, {}, 0.)
                kernel.commit_fact(receipt, 0.)
            return kernel.store.settled_history(4, stop=kernel.fact_clock)

        patterns = ((1., -1., 1., -1.), (1., -1., -1., 1.))
        a, b = map(replay, patterns)
        for left, right in zip(a, b):
            self.assertEqual(left.node_map, right.node_map)
            self.assertEqual(left.actual_y, right.actual_y)
            self.assertEqual(left.baseline_pred, right.baseline_pred)
            self.assertEqual(left.formal_err, right.formal_err)
        for frames, expected in zip((a, b), patterns):
            self.assertEqual(tuple(f.actual_y - f.formal_pred for f in frames), expected)

    def test_history_uses_absolute_clocks_across_evictions_and_regime_boundaries(self):
        store = UnifiedNodeStore(["x"], max_short_term=8)
        for i in range(10):
            store.commit_short_term(i, {"x": float(i)}, i, 0., i, formal_pred=0., fact_ref=FactRef("s", i))
        store.mark_regime_boundary(8)
        past = store.settled_history(6, stop=6)
        self.assertEqual([f.fact_index for f in past], [2, 3, 4, 5])
        self.assertEqual(store.settled_history(2, stop=2), ())
        self.assertEqual(store.settled_history(0, stop=10), ())
        mat, y, _ = store.recent_batch(8)
        self.assertEqual(list(mat), ["x"])
        np.testing.assert_array_equal(y, [8., 9.])
        for window, stop in ((-1, 2), (4, -1), (True, 2), (2, 2.5)):
            with self.assertRaises(ValueError):
                store.settled_history(window, stop=stop)

    def test_legacy_frames_do_not_invent_predictions_or_provenance(self):
        store = UnifiedNodeStore(["x"])
        store.commit_short_term(0, {"x": 2.}, 3., 0., 1.)
        frame, = store.settled_history(1, stop=1)
        self.assertEqual(frame, ShortTermFrame(0, {"x": 2.}, 3., 0., 1.))
        self.assertIsNone(frame.formal_pred)
        self.assertIsNone(frame.fact_ref)
        with self.assertRaises(ValueError):
            store.commit_short_term(1, {"x": 3.}, 1., 0., 1., fact_ref=FactRef("s", 0))
        self.assertEqual(len(store.short_term), 1)
