import unittest

import numpy as np

from core.arch import SystemConfig, build_search_system
from core.arch.types import State
from core.self_interface.adapters import build_snapshot_view
from core.self_interface.attributes import AttributeEntry, ProgramAttributeStore
from core.self_interface.audit import ProgramAuditLog
from core.self_interface.intrinsics import SnapshotView
from core.self_interface.interface import (
    MAX_PROGRAM_TRIGGERS,
    SelfInterface,
    SelfInterfaceConfig,
)
from core.self_interface.isa import MISSING
from core.self_interface.programs import (
    passive_prediction_program,
    residual_gate_program,
    self_monitor_program,
    threshold_gate_program,
)
from core.self_interface.residual import (
    PendingPrediction,
    ResidualReport,
    ResidualTracker,
)
from core.self_interface.session import ProgramTrigger, StepReport
from tests.test_stage_recall import Stream


def _staged(target, value, *, clock=0, version=0, source="passive", horizon=1):
    return {
        "target": target,
        "value": value,
        "clock": clock,
        "state_version": version,
        "source": source,
        "horizon": horizon,
    }


class _Predictor:
    def __init__(self, values):
        self.values = dict(values)
        self.calls = []

    def predict(self, snapshot, action, *, targets=None, horizon=1):
        self.calls.append((snapshot, action, targets, horizon))
        if targets is None:
            return dict(self.values)
        return {target: self.values[target] for target in targets}


class AttributeStoreTests(unittest.TestCase):
    def test_commit_update_settle_capacity_and_copies(self):
        store = ProgramAttributeStore(capacity=2)
        committed = store.commit((
            {
                "layer": "passive", "key": "a", "value": 1.0,
                "clock": 0, "confidence": 0.5,
            },
            {
                "layer": "residual", "key": "b", "value": [1.0, 2.0],
                "clock": 0,
            },
        ))
        self.assertEqual(len(committed), 2)
        self.assertEqual(len(store), 2)
        first = store.get("passive", "a")
        self.assertIsInstance(first, AttributeEntry)
        self.assertEqual(first.status, "pending")
        self.assertEqual(first.source, "program")
        self.assertEqual(first.confidence, 0.5)
        self.assertEqual(first.count, 1)
        self.assertEqual(store.as_mapping()["passive:a"], 1.0)
        np.testing.assert_array_equal(
            store.as_mapping()["residual:b"], [1.0, 2.0],
        )
        copied = store.value("residual", "b")
        copied[0] = 99.0
        np.testing.assert_array_equal(store.value("residual", "b"), [1.0, 2.0])

        updated = store.commit((
            {"layer": "passive", "key": "a", "value": 3.0, "clock": 1},
        ))
        self.assertEqual(updated[0].count, 2)
        self.assertEqual(store.value("passive", "a"), 3.0)
        self.assertEqual(store.settle_before(1), 1)
        self.assertEqual(store.get("residual", "b").status, "settled")
        self.assertEqual(store.get("passive", "a").status, "pending")

        store.commit((
            {"layer": "control", "key": "c", "value": 7.0, "clock": 2},
        ))
        self.assertEqual(len(store), 2)
        self.assertIsNone(store.get("residual", "b"))
        self.assertIsNotNone(store.get("passive", "a"))
        self.assertIsNotNone(store.get("control", "c"))
        self.assertEqual(
            [entry.qualified_key for entry in store.entries],
            ["control:c", "passive:a"],
        )
        store.clear()
        self.assertEqual(len(store), 0)
        self.assertEqual(store.as_mapping(), {})

    def test_attribute_store_validation(self):
        with self.assertRaises(ValueError):
            ProgramAttributeStore(capacity=0)
        store = ProgramAttributeStore()
        with self.assertRaises(TypeError):
            store.commit("not-a-sequence")
        with self.assertRaises(TypeError):
            store.commit((object(),))
        for bad in (
            {"layer": "passive", "key": "x", "value": 1.0},
            {"layer": "passive", "key": "x", "value": 1.0, "clock": -1},
            {"layer": "core", "key": "x", "value": 1.0, "clock": 0},
            {"layer": "passive", "key": "", "value": 1.0, "clock": 0},
            {"layer": "passive", "key": "x", "value": True, "clock": 0},
            {"layer": "passive", "key": "x", "value": float("nan"), "clock": 0},
            {
                "layer": "passive", "key": "x", "value": 1.0, "clock": 0,
                "confidence": 1.5,
            },
        ):
            with self.assertRaises(ValueError):
                store.commit((bad,))
        self.assertEqual(len(store), 0)


class ResidualTrackerTests(unittest.TestCase):
    def test_issue_settle_baseline_gain_invalid_and_horizon(self):
        tracker = ResidualTracker(ema_rate=0.25)
        snapshot0 = SnapshotView(
            clock=0,
            version=0,
            core={"0": 1.0, "1": 2.0},
            channels={"world.norm": 4.0, "vec": np.asarray([1.0, 2.0])},
        )
        issued = tracker.issue((
            _staged("core:0", 1.5),
            _staged("self:world.norm", 3.0),
            _staged("self:vec", [1.5, 2.0]),
            _staged("core:99", 2.0),
            _staged("core:1", 2.5, horizon=2),
        ), snapshot0)
        self.assertEqual(len(issued), 5)
        self.assertEqual(len(tracker.pending), 5)
        self.assertIsInstance(issued[0], PendingPrediction)

        snapshot1 = SnapshotView(
            clock=1,
            version=1,
            core={"0": 2.0, "1": 20.0},
            channels={
                "world.norm": 2.0,
                "vec": np.asarray([2.0, 2.0]),
            },
        )
        reports = tracker.settle(snapshot1)
        self.assertEqual(len(reports), 4)
        by_target = {report.target: report for report in reports}
        core0 = by_target["core:0"]
        self.assertEqual(core0.status, "settled")
        self.assertAlmostEqual(core0.error, 0.5)
        self.assertAlmostEqual(core0.baseline_error, 1.0)
        self.assertAlmostEqual(core0.gain, 0.5)
        self.assertTrue(core0.improved)
        self.assertEqual(core0.actual, 2.0)
        world = by_target["self:world.norm"]
        self.assertAlmostEqual(world.error, 1.0)
        self.assertAlmostEqual(world.baseline_error, 2.0)
        self.assertTrue(world.improved)
        vec = by_target["self:vec"]
        self.assertAlmostEqual(vec.error, 0.25)
        self.assertAlmostEqual(vec.baseline_error, 0.5)
        self.assertTrue(vec.improved)
        missing = by_target["core:99"]
        self.assertEqual(missing.status, "invalid")
        self.assertEqual(missing.reason, "missing_target")
        self.assertIsNone(missing.error)
        self.assertEqual(len(tracker.pending), 1)
        self.assertEqual(tracker.pending[0].target, "core:1")

        snapshot2 = SnapshotView(
            clock=2, version=2,
            core={"0": 2.0, "1": 5.0},
        )
        later = tracker.settle(snapshot2)
        self.assertEqual(len(later), 1)
        self.assertEqual(later[0].target, "core:1")
        self.assertEqual(later[0].status, "settled")
        self.assertAlmostEqual(later[0].error, 2.5)
        self.assertAlmostEqual(later[0].baseline_error, 3.0)
        self.assertAlmostEqual(later[0].gain, 0.5)
        self.assertTrue(later[0].improved)
        self.assertAlmostEqual(tracker.error_ema("core:0"), 0.5)
        self.assertAlmostEqual(tracker.error_ema("core:1"), 2.5)
        self.assertEqual(tracker.count("core:0"), 1)
        self.assertEqual(tracker.count("core:1"), 1)
        self.assertEqual(tracker.snapshot()["core:0"], 0.5)
        self.assertEqual(tracker.latest.target, "core:1")

        tracker.reset()
        self.assertEqual(tracker.reports, ())
        self.assertEqual(tracker.pending, ())
        self.assertIsNone(tracker.latest)
        self.assertEqual(tracker.snapshot(), {})

    def test_shape_mismatch_capacity_cancel_and_validation(self):
        snapshot0 = SnapshotView(
            clock=0, version=0, channels={"vec": np.asarray([1.0, 2.0])},
        )
        snapshot1 = SnapshotView(
            clock=1, version=1, channels={"vec": np.asarray([1.0, 2.0])},
        )
        shape_tracker = ResidualTracker()
        with self.assertRaises(ValueError):
            shape_tracker.issue((_staged("core:0", 1.0, clock=1),), snapshot0)
        with self.assertRaises(ValueError):
            shape_tracker.issue((
                {
                    "target": "core:0", "value": 1.0, "clock": 0,
                    "state_version": 0, "source": "passive",
                },
            ), snapshot0)
        with self.assertRaises(TypeError):
            shape_tracker.issue("bad", snapshot0)
        shape_tracker.issue((_staged("self:vec", [1.0, 2.0, 3.0]),), snapshot0)
        reports = shape_tracker.settle(snapshot1)
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0].status, "invalid")
        self.assertEqual(reports[0].reason, "shape_mismatch")

        tracker = ResidualTracker(max_pending=1, capacity=2)
        tracker.issue((_staged("self:vec", [1.0, 2.0]),), snapshot0)
        tracker.issue((_staged("self:vec", [1.0, 2.0]),), snapshot0)
        self.assertEqual(len(tracker.pending), 1)
        cancelled = tracker.reports[0]
        self.assertEqual(cancelled.status, "cancelled")
        self.assertEqual(cancelled.reason, "pending_capacity")

        tracker.issue((_staged("self:vec", [1.0, 2.0], horizon=2),), snapshot0)
        self.assertEqual(len(tracker.pending), 1)
        cancelled = tracker.cancel_pending("episode_end", clock=7)
        self.assertEqual(len(cancelled), 1)
        self.assertEqual(cancelled[0].status, "cancelled")
        self.assertEqual(cancelled[0].reason, "episode_end")
        self.assertEqual(tracker.pending, ())
        self.assertEqual(tracker.cancel_pending("episode_end"), ())

        with self.assertRaises(ValueError):
            tracker.cancel_pending("", clock=0)
        with self.assertRaises(ValueError):
            ResidualTracker(capacity=0)
        with self.assertRaises(ValueError):
            ResidualTracker(max_pending=0)
        with self.assertRaises(ValueError):
            ResidualTracker(ema_rate=0.0)
        with self.assertRaises(ValueError):
            PendingPrediction(
                1, 0, 1, 0, "passive", "core:0", 1.0, MISSING, 0,
            )
        with self.assertRaises(ValueError):
            ResidualReport(
                1, "core:0", 0, 1, 1, "passive", "bad",
            )
        with self.assertRaises(ValueError):
            ResidualReport(
                1, "core:0", 0, 1, 1, "passive", "invalid", error=0.5,
            )
        with self.assertRaises(ValueError):
            ResidualReport(
                1, "core:0", 0, 1, 1, "passive", "cancelled",
            )


class SelfInterfaceLifecycleTests(unittest.TestCase):
    def test_begin_step_runs_triggers_commits_and_isolates_failures(self):
        interface = SelfInterface(
            triggers=(
                ProgramTrigger("monitor"),
                ProgramTrigger(
                    "gate",
                    inputs={"threshold": 1.5},
                    input_refs={"value": "self:probe.value"},
                ),
                ProgramTrigger("missing"),
                ProgramTrigger("gate_error"),
            ),
            audit=ProgramAuditLog(capacity=8),
        )
        interface.capabilities.register_program(
            self_monitor_program(
                "self:probe.value", name="monitor", attribute_key="seen",
                confidence=0.25,
            ),
            capability_id="monitor",
        )
        interface.capabilities.register_program(
            threshold_gate_program(), capability_id="gate",
        )
        interface.capabilities.register_program(
            residual_gate_program("core:0"), capability_id="gate_error",
        )
        snapshot = SnapshotView(
            clock=0, version=3,
            core={"0": 1.0},
            channels={"probe.value": 2.0},
        )
        report = interface.begin_step(snapshot)
        self.assertIsInstance(report, StepReport)
        self.assertEqual(report.clock, 0)
        self.assertEqual(report.state_version, 3)
        self.assertEqual(len(report.results), 2)
        self.assertEqual(
            [failure[0] for failure in report.failures],
            ["missing", "gate_error"],
        )
        self.assertEqual(report.results[1].outputs, {"active": True})
        self.assertEqual(report.committed_attributes, 1)
        self.assertEqual(report.issued_predictions, 0)
        self.assertEqual(len(interface.audit), 3)
        self.assertEqual(interface.audit.entries[-1].status, "error")
        entry = interface.attributes.get("passive", "seen")
        self.assertIsNotNone(entry)
        self.assertEqual(entry.value, 2.0)
        self.assertEqual(entry.status, "pending")
        self.assertEqual(entry.confidence, 0.25)

        snapshot1 = SnapshotView(clock=1, version=4)
        self.assertEqual(interface.finish_step(snapshot1), ())
        self.assertEqual(interface.clock, 1)
        self.assertEqual(
            interface.attributes.get("passive", "seen").status, "settled",
        )
        view = build_snapshot_view(
            State(np.asarray([1.0])),
            clock=1,
            version=4,
            program_attributes=interface.attributes,
            residuals=interface.residuals.snapshot(),
        )
        self.assertEqual(view.attributes["passive:seen"], 2.0)

        with self.assertRaises(ValueError):
            interface.begin_step(SnapshotView(clock=0, version=0))
        with self.assertRaises(TypeError):
            interface.begin_step(object())
        with self.assertRaises(TypeError):
            ProgramTrigger("monitor", input_refs={"value": 1.0})
        with self.assertRaises(ValueError):
            ProgramTrigger("monitor", input_refs={"value": "badref"})
        with self.assertRaises(ValueError):
            ProgramTrigger("monitor", input_refs={"value": "bogus:x"})
        with self.assertRaises(ValueError):
            ProgramTrigger(
                "monitor",
                inputs={"x": 1.0},
                input_refs={"x": "core:0"},
            )
        with self.assertRaises(ValueError):
            ProgramTrigger("bad id")
        with self.assertRaises(ValueError):
            ProgramTrigger("monitor", version="")
        with self.assertRaises(ValueError):
            interface.register_trigger(ProgramTrigger("monitor"))
        with self.assertRaises(TypeError):
            interface.register_trigger(object())
        with self.assertRaises(ValueError):
            SelfInterfaceConfig(program_triggers=(
                ProgramTrigger("monitor"), ProgramTrigger("monitor"),
            ))
        with self.assertRaises(TypeError):
            SelfInterfaceConfig(program_triggers=(object(),))
        with self.assertRaises(ValueError):
            SelfInterfaceConfig(program_triggers=tuple(
                ProgramTrigger(f"p{index}")
                for index in range(MAX_PROGRAM_TRIGGERS + 1)
            ))
        with self.assertRaises(ValueError):
            SelfInterfaceConfig(attribute_capacity=0)
        with self.assertRaises(ValueError):
            SelfInterfaceConfig(residual_capacity=0)
        with self.assertRaises(ValueError):
            SelfInterfaceConfig(max_pending_predictions=0)
        interface.clear_triggers()
        self.assertEqual(interface.triggers, ())

    def test_frozen_snapshot_prevents_same_step_attribute_feedback(self):
        interface = SelfInterface(
            triggers=(
                ProgramTrigger("emit"),
                ProgramTrigger("read_same_step"),
            ),
        )
        interface.capabilities.register_program(
            self_monitor_program(
                "self:probe.value", name="emit", attribute_key="seen",
            ),
            capability_id="emit",
        )
        interface.capabilities.register_program(
            self_monitor_program(
                "attr:passive:seen", name="read_same_step",
                attribute_key="echo",
            ),
            capability_id="read_same_step",
        )
        report = interface.begin_step(SnapshotView(
            clock=0, version=0, channels={"probe.value": 1.0},
        ))
        self.assertEqual(len(report.results), 1)
        self.assertEqual(len(report.failures), 1)
        self.assertEqual(report.failures[0][0], "read_same_step")
        self.assertIsNotNone(interface.attributes.get("passive", "seen"))
        self.assertIsNone(interface.attributes.get("passive", "echo"))

    def test_prediction_lifecycle_begin_finish_and_episode_cancel(self):
        interface = SelfInterface(
            triggers=(
                ProgramTrigger(
                    "predict_core",
                    inputs={"action": MISSING},
                ),
            ),
        )
        interface.capabilities.register_program(
            passive_prediction_program("core:0", horizon=1),
            capability_id="predict_core",
        )
        predictor = _Predictor({"core:0": 2.0})
        snapshot0 = SnapshotView(
            clock=0, version=0, core={"0": 1.0},
        )
        report = interface.begin_step(snapshot0, predictor=predictor)
        self.assertEqual(report.issued_predictions, 1)
        self.assertEqual(report.committed_attributes, 1)
        self.assertEqual(len(interface.residuals.pending), 1)
        self.assertEqual(len(predictor.calls), 1)
        self.assertIsNone(predictor.calls[0][1])
        self.assertEqual(predictor.calls[0][2], ("core:0",))

        snapshot1 = SnapshotView(
            clock=1, version=1, core={"0": 2.5},
        )
        settled = interface.finish_step(snapshot1)
        self.assertEqual(len(settled), 1)
        self.assertEqual(settled[0].status, "settled")
        self.assertAlmostEqual(settled[0].error, 0.5)
        self.assertAlmostEqual(settled[0].baseline_error, 1.5)
        self.assertAlmostEqual(settled[0].gain, 1.0)
        self.assertTrue(settled[0].improved)
        self.assertEqual(interface.residuals.pending, ())
        self.assertEqual(interface.residuals.snapshot(), {"core:0": 0.5})
        self.assertEqual(
            interface.attributes.get("passive", "prediction:core:0").status,
            "settled",
        )

        # Standalone begin_step can settle due predictions itself.
        interface2 = SelfInterface(triggers=(
            ProgramTrigger("predict_core", inputs={"action": MISSING}),
        ))
        interface2.capabilities.register_program(
            passive_prediction_program("core:0", horizon=2),
            capability_id="predict_core",
        )
        report0 = interface2.begin_step(
            SnapshotView(clock=0, version=0, core={"0": 1.0}),
            predictor=_Predictor({"core:0": 2.0}),
        )
        self.assertEqual(report0.issued_predictions, 1)
        report1 = interface2.begin_step(
            SnapshotView(clock=1, version=1, core={"0": 2.0}),
            predictor=_Predictor({"core:0": 3.0}),
        )
        self.assertEqual(len(report1.residuals), 0)
        report2 = interface2.begin_step(
            SnapshotView(clock=2, version=2, core={"0": 3.0}),
            predictor=_Predictor({"core:0": 4.0}),
        )
        self.assertEqual(len(report2.residuals), 1)
        self.assertEqual(report2.residuals[0].status, "settled")
        self.assertEqual(report2.issued_predictions, 1)

        interface3 = SelfInterface(triggers=(
            ProgramTrigger("predict_core", inputs={"action": MISSING}),
        ))
        interface3.capabilities.register_program(
            passive_prediction_program("core:0", horizon=3),
            capability_id="predict_core",
        )
        interface3.begin_step(
            SnapshotView(clock=0, version=0, core={"0": 1.0}),
            predictor=_Predictor({"core:0": 2.0}),
        )
        cancelled = interface3.end_episode(reason="terminated")
        self.assertEqual(len(cancelled), 1)
        self.assertEqual(cancelled[0].status, "cancelled")
        self.assertEqual(cancelled[0].reason, "terminated")
        self.assertEqual(interface3.residuals.pending, ())

        interface3.reset_runtime_state()
        self.assertEqual(interface3.clock, 0)
        self.assertEqual(interface3.audit.entries, ())
        self.assertEqual(len(interface3.attributes), 0)
        self.assertEqual(interface3.residuals.reports, ())
        self.assertEqual(len(interface3.triggers), 1)
        self.assertIn("predict_core", interface3.capabilities)


class LoopLifecycleIntegrationTests(unittest.TestCase):
    def test_collect_round_runs_configured_triggers_and_reports(self):
        trigger = ProgramTrigger("monitor")
        system = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=3, steps_per_round=3,
                         horizon=1, epsilon=0.0),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
            self_interface=SelfInterfaceConfig(
                components=True,
                audit_capacity=8,
                attribute_capacity=16,
                residual_capacity=16,
                max_pending_predictions=8,
                program_triggers=(trigger,),
            ),
        )
        system.self_interface.capabilities.register_program(
            self_monitor_program(
                "self:world.state_dim",
                name="monitor",
                attribute_key="world_dim",
                confidence=0.5,
            ),
            capability_id="monitor",
        )
        self.assertTrue(system.self_interface.has_lifecycle)
        rows = system.collect_round(3)
        self.assertEqual(len(rows), 3)
        for row in rows:
            summary = row.info["self_interface"]
            self.assertEqual(summary["triggered"], 1)
            self.assertEqual(summary["failed"], 0)
            self.assertEqual(summary["committed_attributes"], 1)
            self.assertEqual(summary["issued_predictions"], 0)
        self.assertGreaterEqual(len(system.self_interface.audit), 3)
        entry = system.self_interface.attributes.get("passive", "world_dim")
        self.assertIsNotNone(entry)
        self.assertEqual(entry.confidence, 0.5)
        self.assertGreater(system.self_interface.clock, 0)
        system.reset_run_state()
        self.assertEqual(system.self_interface.clock, 0)
        self.assertEqual(len(system.self_interface.attributes), 0)
        self.assertEqual(system.self_interface.audit.entries, ())
        self.assertTrue(system.self_interface.triggers)


if __name__ == "__main__":
    unittest.main()
