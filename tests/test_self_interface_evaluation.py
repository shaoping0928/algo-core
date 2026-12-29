import unittest

from core.arch import SystemConfig, build_search_system
from core.self_interface.control import InternalControlConfig, InternalController
from core.self_interface.intrinsics import SnapshotView
from core.self_interface.interface import SelfInterface, SelfInterfaceConfig
from core.self_interface.isa import (
    Effect,
    Instruction,
    OperandRef,
    ProgramSpec,
    ValueType,
)
from core.self_interface.programs import (
    residual_gate_program,
    self_monitor_program,
)
from core.self_interface.session import ProgramTrigger
from tests.test_stage_recall import Stream


def _guess_program():
    return ProgramSpec(
        "emit_guess",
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
                "copy",
                (OperandRef.temp("guess"),),
                ("out",),
            ),
        ),
        output_map={"out": OperandRef.temp("out")},
        max_effect=Effect.EMIT,
        max_fuel=8,
    )


def _propose_program():
    return ProgramSpec(
        "propose_reset_bias",
        inputs=(("score", ValueType("scalar")),),
        outputs=(("ok", ValueType("scalar")),),
        instructions=(
            Instruction(
                "propose_operation",
                (OperandRef.input("score"),),
                ("ok",),
                {
                    "component": "world",
                    "operation": "reset_bias",
                    "params": {},
                },
            ),
        ),
        output_map={"ok": OperandRef.temp("ok")},
        max_effect=Effect.PROPOSE,
        max_fuel=4,
    )


class EvaluationShadowTests(unittest.TestCase):
    def _system(self):
        system = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=3, steps_per_round=3,
                         horizon=1, epsilon=0.0),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
            self_interface=SelfInterfaceConfig(
                components=True,
                audit_capacity=32,
                attribute_capacity=32,
                residual_capacity=32,
                max_pending_predictions=16,
                internal_control=InternalControlConfig(
                    mode="live",
                    max_executions_per_step=1,
                    max_step_cost=1.0,
                ),
                program_triggers=(
                    ProgramTrigger("monitor"),
                    ProgramTrigger(
                        "guess", input_refs={"value": "core:0"},
                    ),
                    ProgramTrigger("propose", inputs={"score": 1.0}),
                    ProgramTrigger("broken"),
                ),
            ),
        )
        capabilities = system.self_interface.capabilities
        capabilities.register_program(
            self_monitor_program(
                "self:world.state_dim", name="monitor",
                attribute_key="world_dim", confidence=0.5,
            ),
            capability_id="monitor",
            authority="none",
        )
        capabilities.register_program(
            _guess_program(), capability_id="guess", authority="none",
        )
        capabilities.register_program(
            _propose_program(), capability_id="propose",
            authority="propose_only",
        )
        capabilities.register_program(
            residual_gate_program("core:0"), capability_id="broken",
            authority="none",
        )
        return system

    def test_evaluation_shadow_is_isolated_and_forces_shadow_mode(self):
        source = SelfInterface(
            control=InternalController(InternalControlConfig(mode="live")),
            triggers=(ProgramTrigger("monitor"),),
        )
        source.clock = 7
        shadow = source.evaluation_shadow()
        self.assertIsInstance(shadow, SelfInterface)
        self.assertEqual(shadow.control.mode, "shadow")
        self.assertIsNot(shadow.control, source.control)
        self.assertIsNot(shadow.audit, source.audit)
        self.assertIsNot(shadow.attributes, source.attributes)
        self.assertIsNot(shadow.residuals, source.residuals)
        self.assertIsNot(shadow.edges, source.edges)
        self.assertIs(shadow.capabilities, source.capabilities)
        self.assertIs(shadow.components, source.components)
        self.assertEqual(shadow.triggers, source.triggers)
        self.assertEqual(shadow.clock, 0)
        self.assertEqual(source.control.mode, "live")
        self.assertEqual(source.clock, 7)
        shadow.clock = 3
        shadow.control.set_mode("off")
        self.assertEqual(source.clock, 7)
        self.assertEqual(source.control.mode, "live")

    def test_evaluate_details_runs_isolated_shadow_diagnostics_without_mutation(self):
        system = self._system()
        # Seed real self-interface state that evaluation must not touch.
        system.self_interface.execute_capability(
            "monitor",
            snapshot=SnapshotView(
                clock=5, version=5,
                channels={"world.state_dim": 1.0},
            ),
        )
        before = system.self_interface.checkpoint()
        result = system.evaluate(worlds=2, seed_base=4321, details=True)
        self.assertIn("self_interface", result)
        report = result["self_interface"]
        self.assertEqual(report["mode"], "shadow")
        self.assertEqual(report["worlds"], 2)
        self.assertGreater(report["steps"], 0)
        self.assertGreater(report["triggered"], 0)
        self.assertGreater(report["failures"], 0)
        self.assertEqual(report["issued_predictions"], report["steps"])
        self.assertEqual(report["committed_attributes"], report["steps"])
        self.assertGreater(report["settled_predictions"], 0)
        self.assertEqual(report["valid_predictions"], report["steps"])
        self.assertGreaterEqual(report["mean_error"], 0.0)
        self.assertGreaterEqual(report["mean_baseline_error"], 0.0)
        self.assertGreaterEqual(report["improved_rate"], 0.0)
        self.assertLessEqual(report["improved_rate"], 1.0)
        self.assertEqual(report["control_selected"], report["steps"])
        self.assertEqual(report["control_receipts"], report["steps"])
        self.assertGreater(report["audit_events"], 0)
        self.assertTrue(report["failure_samples"])
        self.assertLessEqual(len(report["failure_samples"]), 4)
        self.assertTrue(all(
            capability_id == "broken"
            for capability_id, _ in report["failure_samples"]
        ))
        # Real interface state, receipts and control mode remain untouched.
        self.assertEqual(system.self_interface.checkpoint(), before)
        self.assertEqual(system.self_interface.control.mode, "live")
        self.assertEqual(system.self_interface.control.receipts, ())

        # details=False does not run the shadow diagnostic.
        plain = system.evaluate(worlds=1, seed_base=5555, details=False)
        self.assertNotIn("self_interface", plain)
        self.assertEqual(system.self_interface.checkpoint(), before)

    def test_evaluate_shadow_settles_without_altering_attributes(self):
        system = self._system()
        before = system.self_interface.checkpoint()
        result = system.evaluate(worlds=1, seed_base=9001, details=True)
        report = result["self_interface"]
        self.assertGreater(report["reports"], 0)
        self.assertEqual(report["invalid_predictions"], 0)
        self.assertGreaterEqual(report["cancelled_predictions"], 0)
        self.assertGreater(report["control_selected"], 0)
        self.assertEqual(report["graph_receipts"], 0)
        self.assertEqual(system.self_interface.checkpoint(), before)
        self.assertEqual(len(system.self_interface.attributes), 0)
        self.assertEqual(system.self_interface.residuals.reports, ())


if __name__ == "__main__":
    unittest.main()
