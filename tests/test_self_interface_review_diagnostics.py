import unittest

import numpy as np

from core.arch import SystemConfig, build_search_system
from core.arch.control_review import ReviewWorlds
from core.self_interface.evaluation import (
    ReviewShadowCollector,
    merge_shadow_diagnostic,
    new_shadow_diagnostic,
    record_shadow_reports,
    shadow_diagnostic_summary,
)
from core.self_interface.interface import SelfInterfaceConfig
from core.self_interface.isa import (
    Effect,
    Instruction,
    OperandRef,
    ProgramSpec,
    ValueType,
)
from core.self_interface.residual import ResidualReport
from core.self_interface.session import ProgramTrigger
from tests.test_stage_recall import Stream


def _predict_program():
    return ProgramSpec(
        "emit_prediction",
        inputs=(("value", ValueType("scalar")),),
        outputs=(("out", ValueType("scalar")),),
        instructions=(
            Instruction(
                "add",
                (OperandRef.input("value"), OperandRef.const(1.0)),
                ("guess",),
            ),
            Instruction(
                "emit_prediction",
                (OperandRef.temp("guess"),),
                ("emitted",),
                {"target": "core:0", "source": "passive", "horizon": 1},
            ),
            Instruction(
                "copy", (OperandRef.temp("guess"),), ("out",),
            ),
        ),
        output_map={"out": OperandRef.temp("out")},
        max_effect=Effect.EMIT,
        max_fuel=8,
    )


class _FakeReflection:
    trial_version = None
    approved_version = None
    last_review = None

    def review(self, version, worlds, run_world, *, seed_base,
               pairs_per_window, confidence):
        rows = tuple(
            run_world(seed_base + index)
            for index in range(2)
        )
        return {
            "version": version,
            "approved": False,
            "windows": [],
            "ledger": [],
            "rows": rows,
        }


class ReviewShadowDiagnosticTests(unittest.TestCase):
    def _system(self):
        system = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=2, steps_per_round=2,
                         horizon=1, epsilon=0.0),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
            self_interface=SelfInterfaceConfig(
                components=True,
                audit_capacity=16,
                attribute_capacity=16,
                residual_capacity=16,
                program_triggers=(
                    ProgramTrigger(
                        "guess", input_refs={"value": "core:0"},
                    ),
                ),
            ),
        )
        system.self_interface.capabilities.register_program(
            _predict_program(), capability_id="guess", authority="none",
        )
        return system

    def test_review_shadow_collector_is_accumulating_and_isolated(self):
        system = self._system()
        before = system.self_interface.checkpoint()
        frozen = system._stage_review_view()
        collector = frozen._review_shadow_collector
        self.assertIsInstance(collector, ReviewShadowCollector)
        self.assertFalse(collector.has_activity)

        first = frozen._evaluate(1, 7100, False, review=True)
        self.assertEqual(len(first), 4)
        self.assertTrue(collector.has_activity)
        first_summary = collector.summary()
        self.assertEqual(first_summary["mode"], "shadow")
        self.assertGreater(first_summary["steps"], 0)
        self.assertEqual(
            first_summary["issued_predictions"], first_summary["steps"],
        )
        self.assertEqual(
            first_summary["triggered"], first_summary["steps"],
        )
        self.assertGreater(first_summary["settled_predictions"], 0)
        steps_first = first_summary["steps"]

        second_view = frozen._stage_review_view()
        self.assertIs(second_view._review_shadow_collector, collector)
        second_view._evaluate(1, 7300, False, review=True)
        second_summary = collector.summary()
        self.assertGreater(second_summary["steps"], steps_first)
        self.assertEqual(
            second_summary["issued_predictions"],
            second_summary["steps"],
        )
        self.assertEqual(system.self_interface.checkpoint(), before)

    def test_review_method_attaches_shadow_diagnostics(self):
        system = self._system()
        reflection = _FakeReflection()
        system._reflection = lambda: reflection
        system._review_worlds = ReviewWorlds(system.config.seed)
        before = system.self_interface.checkpoint()
        report = system.review_search_control(
            seed_base=7500, pairs_per_window=1,
        )
        self.assertIn("self_interface", report)
        summary = report["self_interface"]
        self.assertEqual(summary["mode"], "shadow")
        self.assertEqual(summary["worlds"], 2)
        self.assertGreater(summary["steps"], 0)
        self.assertEqual(
            summary["issued_predictions"], summary["steps"],
        )
        self.assertEqual(summary["triggered"], summary["steps"])
        self.assertGreater(summary["valid_predictions"], 0)
        self.assertEqual(
            summary["mean_error"] >= 0.0, True,
        )
        # The stored review copy stays consistent with the returned report.
        self.assertEqual(reflection.last_review, report)
        self.assertIsNot(reflection.last_review, report)
        self.assertEqual(system.self_interface.checkpoint(), before)

        # Without a self interface / triggers, review behavior is unchanged.
        plain = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=2, steps_per_round=2,
                         horizon=1, epsilon=0.0),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
        )
        plain._reflection = lambda: _FakeReflection()
        plain._review_worlds = ReviewWorlds(plain.config.seed)
        plain_report = plain.review_search_control(
            seed_base=7600, pairs_per_window=1,
        )
        self.assertNotIn("self_interface", plain_report)

    def test_diagnostic_merge_and_summary_helpers(self):
        left = new_shadow_diagnostic()
        right = new_shadow_diagnostic()
        report = ResidualReport(
            1, "core:0", 0, 1, 1, "passive", "settled",
            error=0.5, baseline_error=1.0, gain=0.5,
            improved=True,
        )
        record_shadow_reports(left, (report,))
        record_shadow_reports(left, (
            ResidualReport(2, "core:1", 0, 1, 1, "passive", "invalid"),
            ResidualReport(
                3, "core:2", 0, 2, 2, "passive", "cancelled",
                reason="episode_end",
            ),
        ))
        left["worlds"] = 1
        left["steps"] = 2
        left["triggered"] = 3
        left["failed"] = 1
        left["failure_samples"] = [("a", "e1"), ("b", "e2")]
        right["worlds"] = 2
        right["steps"] = 4
        right["triggered"] = 5
        right["failure_samples"] = [
            ("c", "e3"), ("d", "e4"), ("e", "e5"), ("f", "e6"),
        ]
        merge_shadow_diagnostic(left, right)
        self.assertEqual(left["worlds"], 3)
        self.assertEqual(left["steps"], 6)
        self.assertEqual(left["triggered"], 8)
        self.assertEqual(left["failed"], 1)
        self.assertEqual(len(left["failure_samples"]), 4)

        summary = shadow_diagnostic_summary(left)
        self.assertEqual(summary["worlds"], 3)
        self.assertEqual(summary["steps"], 6)
        self.assertEqual(summary["reports"], 3)
        self.assertEqual(summary["settled_predictions"], 1)
        self.assertEqual(summary["valid_predictions"], 1)
        self.assertEqual(summary["invalid_predictions"], 1)
        self.assertEqual(summary["cancelled_predictions"], 1)
        self.assertAlmostEqual(summary["mean_error"], 0.5)
        self.assertAlmostEqual(summary["mean_baseline_error"], 1.0)
        self.assertAlmostEqual(summary["mean_gain"], 0.5)
        self.assertAlmostEqual(summary["improved_rate"], 1.0)
        collector = ReviewShadowCollector()
        self.assertFalse(collector.has_activity)
        collector.merge(left)
        self.assertTrue(collector.has_activity)
        self.assertEqual(collector.summary()["steps"], 6)
        with self.assertRaises(TypeError):
            record_shadow_reports(left, (object(),))
        with self.assertRaises(TypeError):
            merge_shadow_diagnostic(left, "bad")
        with self.assertRaises(TypeError):
            shadow_diagnostic_summary("bad")


if __name__ == "__main__":
    unittest.main()
