"""Tests for the metacognitive recall trigger."""
from __future__ import annotations

import unittest

from core.arch.recall import (
    RecallController,
    RecallSignal,
    RunningScale,
)


class RecallControllerTests(unittest.TestCase):
    def test_confident_signal_does_not_trigger(self) -> None:
        controller = RecallController()
        decision = controller.evaluate(RecallSignal(margin=1.0))
        self.assertFalse(decision.triggered)
        self.assertEqual(decision.reasons, ())
        self.assertEqual(decision.score, 0.0)

    def test_high_uncertainty_triggers(self) -> None:
        controller = RecallController(uncertainty_threshold=0.5)
        decision = controller.evaluate(RecallSignal(uncertainty=0.8))
        self.assertTrue(decision.triggered)
        self.assertIn("uncertainty", decision.reasons)
        self.assertGreater(decision.score, 0.0)

    def test_low_margin_triggers(self) -> None:
        controller = RecallController(margin_threshold=0.1)
        decision = controller.evaluate(
            RecallSignal(margin=0.0, uncertainty=0.0),
        )
        self.assertTrue(decision.triggered)
        self.assertIn("margin", decision.reasons)

    def test_any_mode_needs_one_reason(self) -> None:
        controller = RecallController(
            uncertainty_threshold=0.9,
            prediction_error_threshold=0.9,
            conflict_threshold=0.9,
            novelty_threshold=0.9,
            risk_threshold=0.9,
            margin_threshold=0.9,
        )
        decision = controller.evaluate(
            RecallSignal(prediction_error=0.95),
        )
        self.assertTrue(decision.triggered)
        self.assertEqual(decision.reasons, ("prediction_error",))

    def test_score_mode_accumulates(self) -> None:
        controller = RecallController(
            mode="score", score_threshold=1.0,
            uncertainty_threshold=0.5,
            prediction_error_threshold=0.5,
        )
        decision = controller.evaluate(
            RecallSignal(uncertainty=0.75, prediction_error=0.75),
        )
        self.assertAlmostEqual(decision.score, 1.0)
        self.assertTrue(decision.triggered)
        self.assertEqual(
            decision.reasons, ("uncertainty", "prediction_error"),
        )

    def test_prediction_nll_triggers(self) -> None:
        controller = RecallController(prediction_nll_threshold=4.5)
        decision = controller.evaluate(
            RecallSignal(prediction_nll=5.0),
        )
        self.assertTrue(decision.triggered)
        self.assertIn("prediction_nll", decision.reasons)

    def test_horizon_overflow_triggers(self) -> None:
        controller = RecallController(horizon_threshold=1.0)
        decision = controller.evaluate(RecallSignal(horizon=1.5))
        self.assertTrue(decision.triggered)
        self.assertIn("horizon", decision.reasons)

    def test_risk_is_not_clipped_to_one(self) -> None:
        controller = RecallController(risk_threshold=1.0)
        decision = controller.evaluate(RecallSignal(risk=1.5))
        self.assertTrue(decision.triggered)
        self.assertIn("risk", decision.reasons)

    def test_running_scale_normalises_signal(self) -> None:
        scale = RunningScale(decay=0.5, min_count=3)
        self.assertEqual(scale.z(5.0), 0.0)
        for value in (1.0, 1.0, 1.0):
            scale.update(value)
        self.assertAlmostEqual(scale.z(1.0), 0.0)
        self.assertGreater(scale.z(2.0), 100.0)
        scale.reset()
        self.assertEqual(scale.z(5.0), 0.0)

    def test_prediction_nll_z_triggers(self) -> None:
        controller = RecallController(prediction_nll_z_threshold=2.0)
        decision = controller.evaluate(
            RecallSignal(prediction_nll_z=2.5),
        )
        self.assertTrue(decision.triggered)
        self.assertIn("prediction_nll_z", decision.reasons)

    def test_invalid_mode(self) -> None:
        with self.assertRaises(ValueError):
            RecallController(mode="sometimes")


if __name__ == "__main__":
    unittest.main()
