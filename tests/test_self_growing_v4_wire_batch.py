"""The fast trial scorer must agree with the programs used for live feedback."""
import unittest

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.v4.edits import _build_wire_prev_program, _roll_program_causally
from core.self_growing.v4.graph import HistoryFrame
from core.self_growing.v4.wire_batch import wire_losses, wire_predictions


class WireBatchTests(unittest.TestCase):
    def test_scores_match_tape_for_mixed_drives_and_both_port_types(self):
        rng = np.random.default_rng(43)
        x, z, y = rng.normal(size=(3, 72))
        x[:5] = (0., 1e-3, -1e-3, 0., 2e-3)
        x[25:31] = 0.
        frames = [HistoryFrame(i, {"x": float(a), "z": float(b)}, {"y": float(c)}, {})
                  for i, (a, b, c) in enumerate(zip(x, z, y))]
        a, b = ExprNode("var", "x"), ExprNode("var", "z")
        trials, programs = [], []
        for expr, u in ((None, np.zeros_like(y)), (a, x), (ExprNode("call", "sq", (a,)), x*x),
                        (ExprNode("call", "mul", (a, b)), x*z)):
            for law in ("add_accum", "add_track", "mul_track", "add_delta"):
                if expr is None and law == "mul_track":
                    continue
                trials.append((law, 0.25, u))
                programs.append(_build_wire_prev_program(law, expr, 0.25)[0])
        for probabilistic in (False, True):
            actual = wire_losses(trials, y, probabilistic)
            for i, prog in enumerate(programs):
                image, errors, _ = _roll_program_causally(prog, frames, "y", probabilistic=probabilistic)
                self.assertIsNotNone(image)
                self.assertEqual(actual[i], np.mean(errors[2:]), trials[i][0])

    def test_future_feedback_cannot_change_earlier_predictions(self):
        y = np.arange(12, dtype=float)
        u = np.array([0., 0.001, -0.001, 0.5, 0., 0., 0., 0.5, 0., 0., 0., 1.])
        trials = [(law, 1., u) for law in ("add_accum", "add_delta", "add_track", "mul_track")]
        pred, valid = wire_predictions(trials, y)
        self.assertTrue(valid.all())
        # Equality at the guard does not write. The first real write at
        # index 3 sets S=6, which persists until after prediction 7.
        self.assertEqual(pred[3, 3], 0.5)
        self.assertEqual(pred[3, 7], 3.)
        for t in range(len(y)):
            other = y.copy()
            other[t:] += 10.
            changed, _ = wire_predictions(trials, other)
            np.testing.assert_array_equal(changed[:, :t+1], pred[:, :t+1])

    def test_faults_on_warmup_and_last_feedback_are_rejected(self):
        y = np.zeros(8)
        u = np.zeros_like(y)
        y[-1] = 3e9
        u[-1] = 0.002  # S <- 1.5e12 is invalid even after the last prediction.
        trials = [("add_accum", 1e7 + 1., u), ("mul_track", 0., u), ("add_track", 0., u)]
        before, _ = wire_predictions(trials, np.zeros_like(y))
        after, valid = wire_predictions(trials, y)
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(valid, [False, False, True])
        loss = wire_losses(trials, y, False)
        self.assertTrue(np.isinf(loss[:2]).all())
        self.assertTrue(np.isfinite(loss[2]))

    def test_probability_rounding_matches_scalar_tape(self):
        y = np.zeros(6)
        probs = np.random.default_rng(43).random((2048, 1))
        drives = np.broadcast_to(probs, (len(probs), len(y)))
        trials = [("add_accum", 0., row) for row in drives]
        np.testing.assert_array_equal(wire_losses(trials, y, True), [p ** 2 for p in probs[:, 0].tolist()])
