import json
import unittest

import numpy as np

from core.self_interface.checkpoint import (
    checkpoint_self_interface,
    restore_self_interface,
)
from core.self_interface.interface import SelfInterface
from core.self_interface.intrinsics import SnapshotView
from core.self_interface.residual import ResidualTracker


def _frame(clock, value=0.0):
    return SnapshotView(clock=clock, version=clock, core={"0": value})


def _prediction(value, *, clock=0, source="candidate", action=0, **kwargs):
    return {
        "clock": clock, "state_version": clock, "target": "core:0",
        "value": value, "source": source, "horizon": 1, "action_id": action,
        "capability_id": "estimate", "capability_version": "v1", **kwargs,
    }


class FactTrackerTests(unittest.TestCase):
    def test_only_branches_compatible_with_fact_receive_credit(self):
        tracker = ResidualTracker()
        tracker.issue((
            _prediction(3.0),
            _prediction(1.0, capability_id="alternative"),
            _prediction(3.0, action=1),
            _prediction(3.0, action="0", source="formal"),
            _prediction(3.0, action=None, capability_id="unbound"),
            _prediction(3.0, source="passive", action=None),
            _prediction(3.0, source="formal", action=None),
        ), _frame(0))
        reports = tracker.settle(_frame(1, 3.0), executed_action=0)
        self.assertEqual([r.status for r in reports], [
            "settled", "settled", "cancelled", "cancelled", "cancelled",
            "settled", "settled",
        ])
        self.assertEqual([r.gain for r in reports[:2]], [3.0, 1.0])
        self.assertEqual([r.reason for r in reports[2:5]], [
            "action_mismatch", "action_mismatch", "action_unverified",
        ])
        for report in reports[2:5]:
            self.assertIsNone(report.error)
            self.assertIsNone(report.actual)
            self.assertIsNone(report.gain)
            self.assertNotIn(report.attribution_key, tracker.attribution_snapshot())
        self.assertEqual(tracker.count("core:0"), 4)
        self.assertEqual(tracker.snapshot(), {"core:0": 0.5})
        self.assertEqual(tracker.settle(_frame(1), executed_action=1), ())

    def test_first_action_is_verified_once_even_when_due_later(self):
        tracker = ResidualTracker()
        tracker.issue((
            _prediction(7.0, action="left", horizon=3),
            _prediction(7.0, action="right", horizon=3),
        ), _frame(0, 2.0))
        self.assertEqual(tracker.settle(_frame(0)), ())
        cancelled, = tracker.settle(_frame(1), executed_action="left")
        self.assertEqual(cancelled.action_id, "right")
        self.assertEqual(cancelled.reason, "action_mismatch")
        self.assertTrue(tracker.pending[0].action_verified)
        self.assertEqual(tracker.settle(_frame(2), executed_action="right"), ())
        report, = tracker.settle(_frame(3, 7.0), executed_action="right")
        self.assertEqual(report.action_id, "left")
        self.assertEqual(report.horizon, 3)
        self.assertEqual(report.gain, 5.0)
        self.assertEqual(tracker.count("core:0"), 1)

    def test_unknown_first_action_and_late_facts_cannot_settle(self):
        tracker = ResidualTracker()
        tracker.issue((_prediction(1.0),), _frame(0))
        with self.assertRaises(ValueError):
            tracker.settle(_frame(1), executed_action=False)
        report, = tracker.settle(_frame(1))
        self.assertEqual(report.reason, "action_unverified")
        tracker.issue((
            _prediction(1.0, clock=1, horizon=2),
            _prediction(1.0, clock=1, action=None, source="passive"),
        ), _frame(1))
        late, skipped_first = tracker.settle(_frame(3, 1.0), executed_action=0)
        self.assertEqual(late.reason, "missed_due_clock")
        self.assertEqual(skipped_first.reason, "action_unverified")
        self.assertEqual(tracker.pending, ())
        self.assertEqual(tracker.snapshot(), {})
        self.assertEqual(tracker.attribution_snapshot(), {})

    def test_per_clock_ema_is_order_independent_and_attributed(self):
        def exercise(reverse):
            tracker = ResidualTracker(ema_rate=0.25)
            tracker.issue((
                _prediction(4.0),
                _prediction(8.0, horizon=2),
            ), _frame(0))
            tracker.settle(_frame(1), executed_action=0)
            batch = [
                _prediction(2.0, clock=1, action=1),
                _prediction(6.0, clock=1, action=1),
                _prediction(0.0, clock=1, action=1, capability_version="v2"),
            ]
            tracker.issue(batch[::-1] if reverse else batch, _frame(1, 1.0))
            tracker.settle(_frame(2), executed_action=1)
            return tracker

        forward, backward = exercise(False), exercise(True)
        self.assertEqual(forward.snapshot(), backward.snapshot())
        self.assertEqual(forward.error_ema("core:0"), 4.0)
        self.assertEqual(forward.count("core:0"), 5)
        stats = forward.attribution_snapshot()
        self.assertEqual(stats, backward.attribution_snapshot())
        self.assertEqual(len(stats), 4)
        self.assertEqual(stats["estimate", "v1", "core:0", 1, 0].count, 1)
        self.assertEqual(stats["estimate", "v1", "core:0", 2, 0].error_ema, 8.0)
        self.assertEqual(stats["estimate", "v2", "core:0", 1, 1].error_ema, 0.0)
        average = stats["estimate", "v1", "core:0", 1, 1]
        self.assertEqual(average.count, 2)
        self.assertEqual(average.error_ema, 4.0)
        self.assertEqual(average.baseline_ema, 1.0)
        forward.reset()
        self.assertEqual(forward.attribution_snapshot(), {})

    def test_attribution_is_bounded_and_ties_ignore_trigger_order(self):
        batch = [_prediction(i, capability_id=f"c{i}") for i in range(3)]
        trackers = [ResidualTracker(capacity=2) for _ in range(2)]
        for tracker, predictions in zip(trackers, (batch, batch[::-1])):
            tracker.issue(predictions, _frame(0))
            tracker.settle(_frame(1), executed_action=0)
            self.assertEqual(len(tracker.attribution_snapshot()), 2)
            self.assertEqual(tracker.error_ema("core:0"), 1.0)
            self.assertEqual(tracker.count("core:0"), 3)
        self.assertEqual(trackers[0].attribution_snapshot(),
                         trackers[1].attribution_snapshot())
        tracker = trackers[0]
        tracker.issue((_prediction(5.0, clock=1, capability_id="c1"),), _frame(1))
        tracker.settle(_frame(2), executed_action=0)
        tracker.issue((_prediction(1.0, clock=2, capability_id="new"),), _frame(2))
        tracker.settle(_frame(3), executed_action=0)
        origins = tracker.attribution_snapshot()
        self.assertEqual(len(origins), 2)
        self.assertEqual(origins["c1", "v1", "core:0", 1, 0].count, 2)
        self.assertEqual(origins["c1", "v1", "core:0", 1, 0].error_ema, 2.0)

    def test_issue_failure_cannot_consume_ids_or_evict_existing_records(self):
        tracker = ResidualTracker(max_pending=1)
        existing = tracker.issue((_prediction(1.0),), _frame(0))
        for invalid in (
            _prediction([]), _prediction(np.nan), _prediction(1.0, action=False),
            _prediction(1.0, capability_id=""), _prediction(1.0, capability_version=3),
        ):
            with self.assertRaises(ValueError):
                tracker.issue((_prediction(2.0), invalid), _frame(0))
            self.assertEqual(tracker.pending, existing)
            self.assertEqual(tracker.reports, ())
        preview = tracker.validate_issue((_prediction(3.0),), _frame(0))
        self.assertEqual(tracker.pending, existing)
        self.assertEqual(tracker.reports, ())
        self.assertEqual(preview[0].prediction_id, 2)
        self.assertEqual(tracker.issue((_prediction(3.0),), _frame(0)), preview)
        self.assertEqual(tracker.latest.reason, "pending_capacity")
        self.assertEqual(tracker.latest.capability_version, "v1")
        self.assertEqual(tracker.cancel_pending()[0].action_id, 0)

    def test_vectors_are_frozen_on_issue_and_through_public_accessors(self):
        tracker = ResidualTracker()
        prediction = np.array([2.0, 4.0])
        baseline = np.array([1.0, 3.0])
        actual = np.array([2.0, 5.0])
        item, = tracker.issue((_prediction(prediction),), _frame(0, baseline))
        prediction[:] = baseline[:] = -10
        for vector in (item.predicted, tracker.pending[0].baseline):
            with self.assertRaises(ValueError):
                vector[0] = 0
            with self.assertRaises(ValueError):
                vector.setflags(write=True)
        self.assertIsNot(item.predicted, tracker.pending[0].predicted)
        self.assertIsNot(tracker.pending[0].baseline, tracker.pending[0].baseline)
        report, = tracker.settle(_frame(1, actual), executed_action=0)
        actual[:] = -10
        self.assertEqual(report.error, 0.5)
        self.assertEqual(report.gain, 1.0)
        np.testing.assert_array_equal(tracker.latest.actual, [2.0, 5.0])
        self.assertIsNot(report.actual, tracker.latest.actual)
        self.assertIsNot(tracker.reports[0].predicted, tracker.latest.predicted)
        for vector in (report.predicted, tracker.reports[0].baseline, tracker.latest.actual):
            with self.assertRaises(ValueError):
                vector.setflags(write=True)

    def test_checkpoint_keeps_action_verification_and_separate_statistics(self):
        interface = SelfInterface()
        interface.residuals.issue((
            _prediction(1.0, action="go"),
            _prediction(2.0, action="go", horizon=2, capability_version="v2"),
        ), _frame(0))
        interface.finish_step(_frame(1, 1.0), executed_action="go")
        data = json.loads(json.dumps(checkpoint_self_interface(interface)))
        restored = SelfInterface()
        restore_self_interface(restored, data)
        self.assertEqual(restored.residuals.attribution_snapshot(),
                         interface.residuals.attribution_snapshot())
        self.assertEqual(restored.residuals.latest.action_id, "go")
        self.assertTrue(restored.residuals.pending[0].action_verified)
        report, = restored.finish_step(_frame(2, 2.0), executed_action="stop")
        self.assertEqual(report.attribution_key, ("estimate", "v2", "core:0", 2, "go"))
        self.assertEqual(report.gain, 2.0)
        bad = data["residuals"]["attribution"][0]
        bad["count"] = -1
        with self.assertRaises(ValueError):
            restore_self_interface(restored, data)
        self.assertEqual(restored.residuals.latest, report)

    def test_legacy_checkpoint_does_not_invent_attribution_or_actions(self):
        interface = SelfInterface()
        interface.residuals.issue((
            _prediction(1.0, source="formal", action=None),
            _prediction(2.0, action=0, horizon=2),
            _prediction(2.0, source="passive", action=0, horizon=2),
            _prediction(2.0, source="formal", action=0, horizon=2),
            _prediction(2.0, source="component", action=0, horizon=2),
        ), _frame(0))
        interface.finish_step(_frame(1, 1.0), executed_action=0)
        data = checkpoint_self_interface(interface)
        residuals = data["residuals"]
        residuals.pop("attribution")
        for entry in residuals["pending"] + residuals["reports"]:
            for key in ("action_id", "action_verified", "capability_id", "capability_version"):
                entry.pop(key, None)
        restored = SelfInterface()
        restore_self_interface(restored, data)
        self.assertEqual(restored.residuals.count("core:0"), 1)
        self.assertEqual(restored.residuals.attribution_snapshot(), {})
        exported = json.loads(json.dumps(checkpoint_self_interface(restored)))
        for entry in exported["residuals"]["pending"]:
            self.assertNotIn("action_id", entry)
        reloaded = SelfInterface()
        restore_self_interface(reloaded, exported)
        reports = reloaded.finish_step(_frame(2, 2.0), executed_action=0)
        self.assertEqual(len(reports), 4)
        for report in reports:
            self.assertEqual(report.status, "cancelled")
            self.assertEqual(report.reason, "action_unverified")
            self.assertIsNone(report.gain)
        self.assertEqual(reloaded.residuals.count("core:0"), 1)
        self.assertEqual(reloaded.residuals.snapshot(), {"core:0": 0.0})
        self.assertEqual(reloaded.residuals.attribution_snapshot(), {})
        self.assertEqual(reloaded.residuals.reports[0].gain, 1.0)

    def test_explicit_null_action_stays_unconditional_across_checkpoints(self):
        interface = SelfInterface()
        interface.residuals.issue((
            _prediction(1.0, source="passive", action=None),
            _prediction(1.0, source="formal", action=None),
        ), _frame(0))
        data = json.loads(json.dumps(checkpoint_self_interface(interface)))
        for entry in data["residuals"]["pending"]:
            self.assertIsNone(entry["action_id"])
        restored = SelfInterface()
        restore_self_interface(restored, data)
        reports = restored.finish_step(_frame(1, 1.0), executed_action=1)
        self.assertEqual([r.gain for r in reports], [1.0, 1.0])
