"""A forecast judge learns only from jointly issued, matched, factual pairs."""
from dataclasses import replace
from unittest import TestCase

from core.self_interface.standalone import SelfInterfaceRuntime


def predict(snapshot, action, *, targets, horizon, head):
    return {"core:observation": [float(head == "linear")]}


def step(runtime, action, actual):
    before = runtime.begin([2.], planned_action=action, predictor=predict)
    runtime.finish([actual], executed_action=action)
    return before.channels


class ForecastExperienceTests(TestCase):
    def test_learn_validate_revoke_without_changing_either_forecast_or_raw_gain(self):
        learned = SelfInterfaceRuntime(forecast_choice=True)
        old = SelfInterfaceRuntime(forecast_choice=True, forecast_experience=False)
        self.assertIsNone(old.forecast_gate)
        self.assertIsNone(SelfInterfaceRuntime().forecast_gate)
        for t in range(72):
            action = 1 - t % 2
            actual = action if t < 40 else 1 - action
            before = step(learned, action, actual)
            reference = step(old, action, actual)
            self.assertEqual(before["policy.forecast_revision"], t)
            self.assertEqual(before["policy.linear_gain"], reference["policy.linear_gain"])
            self.assertEqual(learned.policy_component.linear_gain, old.policy_component.linear_gain)
            self.assertEqual(learned.paired_gain_sum, old.paired_gain_sum)
            self.assertEqual(learned.operations[1].score, before["policy.linear_score"])
            self.assertEqual([r.predicted for r in learned.interface.residuals.reports[-2:]], [0., 1.])
            if t < 24:
                self.assertEqual(learned.operations, old.operations)
            if t == 39:
                summary = learned.summary()["forecast_experience"]
                self.assertEqual(summary["changed_suggestions"], 16)
                self.assertAlmostEqual(summary["mean_suggested_gain"], 16 / 40)
            if 24 <= t < 40 or t >= 64:
                self.assertEqual(learned.linear_dynamics, bool(actual))
                self.assertNotEqual(learned.linear_dynamics, old.linear_dynamics)
        self.assertEqual(learned.paired_forecasts, learned.forecast_gate.count)
        events = learned.summary()["forecast_experience"]["events"]
        self.assertEqual([e["action"] for e in events if e["action"] != "proposed"],
                         ["promoted", "retired", "promoted"])
        self.assertEqual(events[1]["step"], 24)

    def test_no_control_escalation_and_preview_does_not_issue_or_consume_votes(self):
        runtime = SelfInterfaceRuntime(forecast_choice=True, control_mode="shadow")
        for t in range(24):
            action = 1 - t % 2
            step(runtime, action, action)
        gate = runtime.forecast_gate
        self.assertIsNotNone(gate.active)
        before = runtime.begin([2.], planned_action=1, predictor=predict)
        self.assertLess(before.channels["policy.linear_gain"], 0.)
        self.assertGreater(before.channels["policy.linear_score"], 0.)
        self.assertEqual(runtime.operations[1].status, "shadow")
        self.assertFalse(runtime.linear_dynamics)
        trial = runtime._forecast_trial
        for action in (0, 1):
            runtime.snapshot([3.], planned_action=action)
        self.assertIs(runtime._forecast_trial, trial)
        self.assertIs(runtime.forecast_gate, gate)
        with self.assertRaises(ValueError):
            runtime.finish([1.], executed_action=False)
        self.assertIs(runtime._forecast_trial, trial)
        runtime.finish([1.], executed_action=1)
        self.assertEqual(runtime.forecast_gate.count, 25)
        runtime.interface.control.set_mode("off")
        step(runtime, 0, 0)
        self.assertEqual(runtime.paired_forecasts, 26)
        self.assertEqual(runtime.forecast_gate.count, 25)
        self.assertFalse(any(o.executed for o in runtime.operations))
        runtime.interface.control.set_mode("live")
        step(runtime, 1, 1)
        self.assertTrue(runtime.linear_dynamics)
        runtime.interface.control.set_mode("off")
        self.assertFalse(runtime.linear_dynamics)

    def test_missed_arm_mismatched_action_and_episode_cancellation_do_not_train(self):
        runtime = SelfInterfaceRuntime(forecast_choice=True)
        runtime.begin([1.], planned_action=1, predictor=predict)
        runtime.finish([1.], executed_action=0)
        runtime.begin([1.], planned_action=1, predictor=predict)
        runtime.end_episode()
        self.assertIsNone(runtime._forecast_trial)
        runtime.finish([1.], executed_action=1)
        self.assertEqual((runtime.paired_forecasts, runtime.forecast_gate.count), (0, 0))
        limited = SelfInterfaceRuntime(forecast_choice=True, max_pending_predictions=1)
        step(limited, 1, 1)
        self.assertEqual((limited.paired_forecasts, limited.forecast_gate.count), (0, 0))

    def test_current_version_and_issue_batch_are_required_even_at_the_same_clock(self):
        runtime = SelfInterfaceRuntime(forecast_choice=True)
        si = runtime.interface
        si.capabilities.register_program(si.capabilities.resolve("forecast_linear"),
                                         capability_id="forecast_linear", version="2")
        # An earlier issuance at this clock has a valid v1 linear forecast.
        # It cannot be paired with the later full forecast in a v2 batch.
        runtime.begin([1.], planned_action=1, predictor=predict)
        si.triggers = tuple(replace(t, version="2") if t.capability_id == "forecast_linear" else t
                            for t in si.triggers)
        step(runtime, 1, 1)
        self.assertEqual(len(si.residuals.reports), 4)
        self.assertTrue(all(r.status == "settled" for r in si.residuals.reports))
        self.assertEqual((runtime.paired_forecasts, runtime.forecast_gate.count), (0, 0))
