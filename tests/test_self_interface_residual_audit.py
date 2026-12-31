"""Causal invariants for the offline residual diagnostics."""
import unittest

import numpy as np

from probes.self_interface_residual_lifecycle import _TraceRuntime, _trace, TARGET
from probes.self_interface_residual_recall import _losses, WINDOW


def _stream(columns=(), full=(2., 0.)):
    runtime = _TraceRuntime(0, columns)
    heads = []

    def forecast(snapshot, action, *, targets, horizon, head):
        return {TARGET: np.array(full if head == "full" else (0., 0.))}

    for i in range(4):
        obs = np.zeros(2)
        action = int(runtime.linear_dynamics)
        heads.append("linear" if action else "full")
        before = runtime.begin(obs, planned_action=action, predictor=forecast)
        after = runtime.finish(obs, executed_action=action)
        runtime.record_step(episode=0, step=i, action=action, before=before, after=after,
                            obs=obs, next_obs=obs, pain=0., dopamine=0., done=False, seed=0)
    return _trace(runtime, heads)


class ResidualAuditTests(unittest.TestCase):
    def test_source_assignment_changes_the_later_operation_before_the_action(self):
        original, swap = _stream(), _stream([0])
        for rows in (original, swap):
            self.assertEqual(rows[0]["ema_after_snapshot"], {})
            self.assertEqual(rows[0]["ema_next"], {TARGET: .5})
            self.assertEqual(rows[0]["gain_after_snapshot"], 0.)
            self.assertEqual(rows[0]["gain_next"], rows[1]["gain_before"])
            self.assertEqual(rows[0]["executed"], ["policy.use_full"])
        self.assertEqual(original[1]["executed"], ["policy.use_linear"])
        self.assertEqual(swap[1]["executed"], ["policy.use_full"])
        self.assertEqual([r["action"] for r in original], [0, 0, 1])
        self.assertEqual([r["action"] for r in swap], [0, 0, 0])

    def test_different_signed_errors_same_head_mae_give_the_same_choice(self):
        a, b = _stream(), _stream(full=(0., -2.))
        self.assertNotEqual(a[0]["reports"]["forecast_full"]["signed"],
                            b[0]["reports"]["forecast_full"]["signed"])
        for x, y in zip(a, b, strict=True):
            for key in ("ema_next", "gain_next", "scores", "executed", "action"):
                self.assertEqual(x[key], y[key])

    def test_an_attribute_is_not_evidence_for_a_mismatched_action(self):
        runtime = _TraceRuntime(0, [])
        runtime.begin(np.zeros(1), planned_action=1, predictor=lambda *a, **k: {TARGET: [1.]})
        runtime.finish(np.ones(1), executed_action=0)
        runtime.end_episode()
        self.assertEqual([r.status for r in runtime.interface.residuals.reports],
                         ["cancelled", "cancelled"])
        self.assertEqual(runtime.paired_forecasts, 0)
        self.assertEqual(runtime.snapshot(np.array([42.])).residuals, {})
        self.assertTrue(any(k.startswith("passive:prediction:")
                            for k in runtime.snapshot(np.array([42.])).attributes))

    def test_recall_only_uses_the_first_half_within_each_episode(self):
        # Equal MAE, but one history keeps its sign and the other reverses it.
        x = np.arange(WINDOW * 2)[:, None] % 2
        errors = (2. * x - 1.)[:, None, :]
        errors[-WINDOW // 2:] *= -1
        losses = _losses(x, errors, np.arange(len(x)) // WINDOW)
        np.testing.assert_array_equal(losses[:, :, 0, 0], [[1., 0., 1., 1.], [1., 2., 1., 1.]])
        with self.assertRaisesRegex(ValueError, "no complete"):
            _losses(x, errors, np.arange(len(x)) // (WINDOW // 2))


if __name__ == "__main__":
    unittest.main()
