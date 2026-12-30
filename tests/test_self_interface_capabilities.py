import unittest

from core.self_interface.capabilities import CapabilityLibrary, CapabilitySpec
from core.self_interface.intrinsics import SnapshotView
from core.self_interface.isa import (
    Effect,
    Instruction,
    MISSING,
    OperandRef,
    ProgramSpec,
    ValueType,
)
from core.self_interface.machine import (
    ProgramError,
    ProgramRuntime,
    ProgramValidationError,
)
from core.self_interface.programs import (
    passive_prediction_program,
    residual_gate_program,
    scalar_change_program,
    self_monitor_program,
    threshold_gate_program,
)


class _Predictor:
    def __init__(self, values):
        self.values = dict(values)
        self.calls = []

    def predict(self, snapshot, action, *, targets=None, horizon=1):
        self.calls.append((snapshot, action, targets, horizon))
        if targets is None:
            return dict(self.values)
        return {target: self.values[target] for target in targets}


class CapabilityLibraryTests(unittest.TestCase):
    def test_authority_contract_is_checked_at_construction(self):
        propose = ProgramSpec(
            "proposer",
            inputs=(("score", ValueType("scalar")),),
            outputs=(("ok", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "propose_operation",
                    (OperandRef.input("score"),),
                    ("ok",),
                    {"component": "c", "operation": "op"},
                ),
            ),
            output_map={"ok": OperandRef.temp("ok")},
            max_effect=Effect.PROPOSE,
        )
        with self.assertRaises(ValueError):
            CapabilitySpec("propose", propose, authority="none")
        with self.assertRaises(ValueError):
            CapabilitySpec("bad id", scalar_change_program(), authority="none")
        with self.assertRaises(ValueError):
            CapabilitySpec("x", scalar_change_program(), authority="root")
        with self.assertRaises(TypeError):
            CapabilitySpec("x", object())
        valid = CapabilitySpec(
            "change", scalar_change_program(version="7"),
            authority="none", metadata={"source": "test"},
        )
        self.assertEqual(valid.version, "7")
        self.assertEqual(valid.metadata, {"source": "test"})

        emitter = ProgramSpec(
            "emitter",
            inputs=(("value", ValueType("scalar")),),
            outputs=(("ok", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "emit_attribute",
                    (OperandRef.input("value"),),
                    ("ok",),
                    {"layer": "passive", "key": "x"},
                ),
            ),
            output_map={"ok": OperandRef.temp("ok")},
            max_effect=Effect.EMIT,
        )
        spec = CapabilitySpec("emitter", emitter, authority="none")
        self.assertEqual(spec.authority, "none")
        accepted = CapabilitySpec(
            "proposer", propose, authority="propose_only",
        )
        self.assertEqual(accepted.authority, "propose_only")

    def test_register_versions_resolve_execute_and_unregister(self):
        runtime = ProgramRuntime()
        library = CapabilityLibrary(runtime)
        v1 = scalar_change_program(version="1")
        v2 = scalar_change_program(version="2")
        registered = library.register_program(v1, capability_id="change")
        self.assertIs(registered.program, v1)
        library.register_program(v2, capability_id="change")
        self.assertEqual(len(library), 2)
        self.assertIn("change", library)
        self.assertEqual(library.ids, ("change",))
        self.assertEqual(library.versions("change"), ("1", "2"))
        self.assertIs(library.get("change").program, v2)
        self.assertIs(library.get("change", "1").program, v1)
        self.assertIs(library.resolve("change", "2"), v2)
        self.assertEqual(set(library.specs), {("change", "1"), ("change", "2")})
        self.assertEqual(list(library), ["change"])

        result = library.execute(
            "change", {"current": 5.0, "previous": 2.0}, version="1",
        )
        self.assertEqual(result.outputs["delta"], 3.0)
        self.assertEqual(result.outputs["magnitude"], 3.0)
        result = library.execute("change", {"current": 2.0, "previous": 5.0})
        self.assertEqual(result.outputs["delta"], -3.0)
        self.assertEqual(result.outputs["magnitude"], 3.0)

        with self.assertRaises(ValueError):
            library.register_program(v2, capability_id="change")
        with self.assertRaises(KeyError):
            library.get("missing")
        with self.assertRaises(KeyError):
            library.get("change", "9")
        with self.assertRaises(KeyError):
            library.versions("missing")
        with self.assertRaises(KeyError):
            library.unregister("missing")
        with self.assertRaises(KeyError):
            library.unregister("change", "9")

        removed = library.unregister("change")
        self.assertEqual(removed.version, "2")
        self.assertIs(library.get("change").program, v1)
        library.unregister("change", "1")
        self.assertNotIn("change", library)
        self.assertEqual(len(library), 0)
        self.assertEqual(library.ids, ())
        with self.assertRaises(TypeError):
            library.register(object())
        with self.assertRaises(TypeError):
            CapabilityLibrary(runtime=object())

    def test_invalid_programs_are_rejected_before_registration(self):
        library = CapabilityLibrary()
        broken = ProgramSpec(
            "broken",
            instructions=(Instruction("unknown_opcode"),),
        )
        with self.assertRaises(ProgramValidationError):
            library.register_program(broken)
        self.assertEqual(len(library), 0)
        with self.assertRaises(TypeError):
            library.register_program(object())


class BuiltinProgramTests(unittest.TestCase):
    def setUp(self):
        self.library = CapabilityLibrary()

    def test_scalar_change_and_threshold_gate(self):
        self.library.register_program(scalar_change_program())
        result = self.library.execute(
            "scalar_change", {"current": 1.25, "previous": 2.0},
        )
        self.assertEqual(result.outputs, {"delta": -0.75, "magnitude": 0.75})

        self.library.register_program(threshold_gate_program())
        self.assertTrue(self.library.execute(
            "threshold_gate", {"value": 2.0, "threshold": 1.5},
        ).outputs["active"])
        self.assertFalse(self.library.execute(
            "threshold_gate", {"value": 1.5, "threshold": 1.5},
        ).outputs["active"])

    def test_passive_prediction_program_stages_only(self):
        program = passive_prediction_program(
            "core:0", horizon=2, confidence=0.25,
        )
        self.assertEqual(program.max_effect, Effect.EMIT)
        self.assertLessEqual(program.max_fuel, 16)
        spec = self.library.register_program(program, authority="none")
        self.assertEqual(spec.program, program)

        snapshot = SnapshotView(
            clock=4, version=9,
            core={"0": 1.0},
            channels={"world.norm": 2.0},
        )
        predictor = _Predictor({"core:0": 2.5})
        result = self.library.execute(
            "passive_prediction_core_0",
            {"action": MISSING},
            snapshot=snapshot,
            predictor=predictor,
        )
        self.assertEqual(result.outputs["prediction"], 2.5)
        self.assertEqual(result.staged_predictions, ({
            "clock": 4,
            "state_version": 9,
            "action_id": None,
            "capability_id": spec.capability_id,
            "capability_version": spec.version,
            "target": "core:0",
            "value": 2.5,
            "source": "passive",
            "horizon": 2,
        },))
        self.assertEqual(result.staged_attributes, ({
            "clock": 4,
            "state_version": 9,
            "layer": "passive",
            "key": "prediction:core:0",
            "value": 2.5,
            "confidence": 0.25,
        },))
        self.assertEqual(result.staged_proposals, ())
        self.assertEqual(snapshot.core, {"0": 1.0})
        self.assertEqual(snapshot.channels, {"world.norm": 2.0})
        self.assertIsNone(predictor.calls[0][1])
        self.assertEqual(predictor.calls[0][2], ("core:0",))

        for kwargs in (
            {"target": ""},
            {"target": "core:0", "horizon": 0},
            {"target": "core:0", "source": "core"},
            {"target": "core:0", "attribute_layer": "core"},
            {"target": "core:0", "confidence": 1.5},
            {"target": "core:0", "attribute_key": "bad key"},
        ):
            with self.assertRaises(ValueError):
                passive_prediction_program(**kwargs)

    def test_residual_gate_emits_only_when_over_threshold(self):
        program = residual_gate_program("core:0", confidence=0.5)
        self.library.register_program(program, capability_id="gate")

        active = self.library.execute(
            "gate",
            {"threshold": 0.1},
            residuals={"core:0": -0.5},
        )
        self.assertEqual(active.outputs, {"magnitude": 0.5, "active": True})
        self.assertEqual(active.staged_attributes, ({
            "clock": 0,
            "state_version": 0,
            "layer": "residual",
            "key": "residual:core:0",
            "value": 0.5,
            "confidence": 0.5,
        },))

        quiet = self.library.execute(
            "gate",
            {"threshold": 0.75},
            residuals={"core:0": 0.5},
        )
        self.assertEqual(quiet.outputs, {"magnitude": 0.5, "active": False})
        self.assertEqual(quiet.staged_attributes, ())
        self.assertEqual(quiet.staged_predictions, ())

        with self.assertRaises(ProgramError):
            self.library.execute("gate", {"threshold": 0.1})
        with self.assertRaises(ValueError):
            residual_gate_program("bad target")
        with self.assertRaises(ValueError):
            residual_gate_program("core:0", attribute_layer="core")
        with self.assertRaises(ValueError):
            residual_gate_program("core:0", confidence=-0.1)

    def test_self_monitor_program_reads_snapshot_and_emits_attribute(self):
        program = self_monitor_program(
            "self:world.norm", attribute_key="weight_norm", confidence=1.0,
        )
        self.library.register_program(program, capability_id="monitor")
        snapshot = SnapshotView(
            clock=3, version=2,
            channels={"world.norm": 4.5},
        )
        result = self.library.execute("monitor", snapshot=snapshot)
        self.assertEqual(result.outputs, {"value": 4.5})
        self.assertEqual(result.staged_attributes, ({
            "clock": 3,
            "state_version": 2,
            "layer": "passive",
            "key": "weight_norm",
            "value": 4.5,
            "confidence": 1.0,
        },))
        self.assertEqual(snapshot.channels, {"world.norm": 4.5})
        with self.assertRaises(ProgramError):
            self.library.execute("monitor", snapshot=SnapshotView())
        for ref in ("nocolon", "self: bad", ""):
            with self.assertRaises(ValueError):
                self_monitor_program(ref)


if __name__ == "__main__":
    unittest.main()
