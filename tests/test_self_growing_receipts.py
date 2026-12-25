"""Only a runtime's own original training forecast can consume its next fact."""
from dataclasses import replace
import unittest

import numpy as np

from core.self_growing import (
    MetaStrategyRuntime, SelfGrowingRuntime, SymbolicSelfGrowingRuntime, UnifiedHybridRuntime,
)


class ForecastIsolationTests(unittest.TestCase):
    def test_nonfinite_feedback_is_rejected_before_learning_and_can_be_corrected(self):
        for runtime in (SelfGrowingRuntime, MetaStrategyRuntime, UnifiedHybridRuntime):
            with self.subTest(runtime=runtime.__name__):
                model = runtime(["x"])
                receipt = model.predict([2.])
                for bad in (np.nan, np.inf, -np.inf):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        model.settle(receipt, bad)
                    self.assertEqual(model.kernel.fact_clock, 0)
                    self.assertFalse(model.store.short_term)
                    self.assertFalse(model.kernel._v2_transitions)
                    self.assertFalse(model.kernel.ledger.records)
                model.settle(receipt, 3.)
                second = model.predict([4.])
                self.assertEqual(second.formal_pred, 3.)
                model.settle(second, 5.)
                self.assertEqual([row.actual_y for row in model.store.short_term], [3., 5.])

    def test_foreign_replaced_and_stale_receipts_cannot_consume_a_pending_fact(self):
        for runtime in (SelfGrowingRuntime, MetaStrategyRuntime):
            for stream in ("other", "same"):
                with self.subTest(runtime=runtime.__name__, foreign_stream=stream):
                    a = runtime(["x"], stream="same")
                    b = runtime(["x"], stream=stream)
                    issued = a.predict([1.])
                    foreign = b.predict([2.])
                    for wrong in (foreign, replace(issued), replace(issued, formal_pred=7.)):
                        with self.assertRaises(RuntimeError):
                            a.settle(wrong, 7.)
                        self.assertEqual(a.kernel.fact_clock, 0)
                        self.assertFalse(a.store.short_term)
                        self.assertFalse(a.kernel._v2_transitions)
                        self.assertFalse(a.kernel.ledger.records)
                    self.assertEqual(a.settle(issued, 7.)["formal_err"], 7.)
                    b.settle(foreign, 5.)
                    self.assertEqual(a.kernel._v2_transitions[0].state.vector[0], 1.)
                    current = a.predict([3.])
                    with self.assertRaises(RuntimeError):
                        a.settle(issued, 1.)
                    a.settle(current, 1.)
                    self.assertEqual(a.kernel.fact_clock, 2)

    def test_second_predict_does_not_change_motion_or_charge_for_work(self):
        for runtime in (SelfGrowingRuntime, MetaStrategyRuntime, UnifiedHybridRuntime):
            with self.subTest(runtime=runtime.__name__):
                model = runtime(["x"])
                first = model.predict([1.])
                cost = model.kernel.total_cost_spent
                with self.assertRaises(RuntimeError):
                    model.predict([100.])
                self.assertEqual(model.kernel.total_cost_spent, cost)
                np.testing.assert_array_equal(model.store._prev_obs, [1.])
                model.settle(first, 3.)
                second = model.predict([1.])
                numeric = getattr(second, "kernel_receipt", second)
                self.assertEqual(numeric.node_map["sm.change_max"], 0.)
                model.settle(second, 4.)

    def test_forecast_cannot_be_rewritten_after_issue(self):
        model = SelfGrowingRuntime(["x"])
        inputs = np.array([1.])
        receipt = model.predict(inputs)
        inputs[0] = -1.
        with self.assertRaises(ValueError):
            receipt.obs_vec[0] = 10.
        with self.assertRaises(ValueError):
            receipt.obs_vec.setflags(write=True)
        with self.assertRaises(TypeError):
            receipt.node_map["x"] = 10.
        with self.assertRaises(TypeError):
            receipt.shadow_preds["fake"] = 2.
        model.settle(receipt, 2.)
        self.assertEqual(model.store.short_term[0].node_map["x"], 1.)
        self.assertEqual(model.kernel._v2_transitions[0].state.vector[0], 1.)

    def test_symbolic_preview_cannot_replace_same_index_training_forecast(self):
        model = SymbolicSelfGrowingRuntime()
        other = SymbolicSelfGrowingRuntime()
        foreign = other.predict(("foreign",), (), baseline=4)
        issued = model.predict(("training",), (), baseline=1)
        preview = model.predict(("preview",), (), baseline=2, freeze=False)
        for wrong in (preview, foreign, replace(issued, formal_pred=2)):
            with self.assertRaises(RuntimeError):
                model.settle(wrong, 2)
            self.assertFalse(model._short_term)
            self.assertEqual(model.fact_clock, 0)
        with self.assertRaises(TypeError):
            issued.shadow_preds["fake"] = 2
        model.settle(issued, 2)
        self.assertEqual(model._short_term, [(("training",), (), 2, 1)])
        with self.assertRaises(RuntimeError):
            model.settle(issued, 2)

    def test_hybrid_checks_the_outer_receipt_before_committing_numeric_history(self):
        model = UnifiedHybridRuntime(["x"])
        symbols = {"mode": "a"}
        issued = model.predict([2.], symbols)
        symbols["mode"] = "b"
        wrong = replace(issued, obs_sym={"mode": "wrong"})
        with self.assertRaises(RuntimeError):
            model.settle(wrong, 5.)
        self.assertFalse(model._sym_history)
        self.assertFalse(model.store.short_term)
        self.assertEqual(model.kernel.fact_clock, 0)
        with self.assertRaises(TypeError):
            issued.obs_sym["mode"] = "c"
        with self.assertRaises(TypeError):
            issued.hybrid_shadow_preds["fake"] = 5.
        model.settle(issued, 5.)
        self.assertEqual(model._sym_history, [(0, {"mode": "a"})])
        self.assertEqual(len(model.store.short_term), 1)
        with self.assertRaises(RuntimeError):
            model.settle(issued, 5.)
