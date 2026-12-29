import unittest

from core.self_interface.capabilities import (
    CapabilityLibrary,
    CapabilitySpec,
    required_authority,
)
from core.self_interface.composition import ProgramCall, compose_programs
from core.self_interface.isa import (
    Effect,
    Instruction,
    OperandRef,
    ProgramSpec,
    ValueType,
)
from core.self_interface.machine import ProgramRuntime, ProgramValidationError
from core.self_interface.programs import threshold_gate_program
from core.self_interface.protocol import (
    ActionSpec,
    ChannelSpec,
    ComponentRegistry,
    ComponentSpec,
)


def _add_one_program(version="1"):
    return ProgramSpec(
        "add_one",
        version=version,
        inputs=(("x", ValueType("scalar")),),
        outputs=(("y", ValueType("scalar")),),
        instructions=(
            Instruction(
                "add",
                (OperandRef.input("x"), OperandRef.const(1.0)),
                ("y",),
            ),
        ),
        output_map={"y": OperandRef.temp("y")},
        max_fuel=4,
        max_cost=2.0,
    )


def _scale_program():
    return ProgramSpec(
        "scale",
        inputs=(
            ("value", ValueType("scalar")),
            ("factor", ValueType("scalar")),
        ),
        outputs=(("out", ValueType("scalar")),),
        instructions=(
            Instruction(
                "mul",
                (OperandRef.input("value"), OperandRef.input("factor")),
                ("out",),
            ),
        ),
        output_map={"out": OperandRef.temp("out")},
        max_fuel=4,
        max_cost=2.0,
    )


def _branch_program():
    return ProgramSpec(
        "branch_choice",
        inputs=(
            ("flag", ValueType("bool")),
            ("x", ValueType("scalar")),
        ),
        outputs=(("result", ValueType("scalar")),),
        instructions=(
            Instruction(
                "branch_if",
                (OperandRef.input("flag"),),
                (),
                target="left",
            ),
            Instruction(
                "copy", (OperandRef.input("x"),), ("choice",),
            ),
            Instruction("jump", (), (), target="end"),
            Instruction(
                "const", (), ("ten",), {"value": 10.0}, label="left",
            ),
            Instruction(
                "copy", (OperandRef.temp("ten"),), ("choice",),
            ),
            Instruction(
                "copy", (OperandRef.temp("choice"),), ("result",),
                label="end",
            ),
        ),
        output_map={"result": OperandRef.temp("result")},
        max_fuel=12,
    )


class CompositionTests(unittest.TestCase):
    def test_compose_scalar_pipeline_and_metadata(self):
        add_program = _add_one_program(version="2")
        scale_program = _scale_program()
        composed = compose_programs(
            "pipeline",
            (
                ProgramCall(
                    "add",
                    add_program,
                    inputs={"x": OperandRef.input("x")},
                    outputs={"y": "mid"},
                ),
                ProgramCall(
                    "scale",
                    scale_program,
                    inputs={
                        "value": OperandRef.temp("mid"),
                        "factor": OperandRef.input("factor"),
                    },
                    outputs={"out": "result"},
                ),
            ),
            version="3",
            inputs=(
                ("x", ValueType("scalar")),
                ("factor", ValueType("scalar")),
            ),
            outputs=(("result", ValueType("scalar")),),
            max_effect=Effect.PURE,
        )
        self.assertEqual(composed.version, "3")
        self.assertEqual(composed.max_effect, Effect.PURE)
        self.assertEqual(composed.max_depth, 1)
        self.assertEqual(composed.max_fuel, 10)
        self.assertEqual(composed.max_cost, 6.0)
        self.assertEqual(composed.metadata, {
            "composed": True,
            "parts": (
                ("add", "add_one", "2"),
                ("scale", "scale", "1"),
            ),
        })
        self.assertIn("add:add_one@2", composed.description)
        self.assertIn("scale:scale@1", composed.description)

        library = CapabilityLibrary()
        library.register_program(
            composed,
            capability_id="pipeline",
            authority=required_authority(composed.max_effect),
        )
        result = library.execute(
            "pipeline", {"x": 2.0, "factor": 3.0},
        )
        self.assertEqual(result.outputs["result"], 9.0)
        self.assertEqual(result.fuel_used, 4)

    def test_compose_renames_labels_and_preserves_branch_semantics(self):
        branch = _branch_program()
        composed = compose_programs(
            "two_branch",
            (
                ProgramCall(
                    "first",
                    branch,
                    inputs={
                        "flag": OperandRef.input("first"),
                        "x": OperandRef.input("x"),
                    },
                    outputs={"result": "a_out"},
                ),
                ProgramCall(
                    "second",
                    branch,
                    inputs={
                        "flag": OperandRef.input("second"),
                        "x": OperandRef.temp("a_out"),
                    },
                    outputs={"result": "b_out"},
                ),
            ),
            inputs=(
                ("first", ValueType("bool")),
                ("second", ValueType("bool")),
                ("x", ValueType("scalar")),
            ),
            outputs=(("result", ValueType("scalar")),),
            output_map={"result": OperandRef.temp("b_out")},
        )
        labels = [
            instruction.label
            for instruction in composed.instructions
            if instruction.label is not None
        ]
        self.assertIn("first__left", labels)
        self.assertIn("first__end", labels)
        self.assertIn("second__left", labels)
        self.assertIn("second__end", labels)
        self.assertEqual(len(set(labels)), len(labels))

        runtime = ProgramRuntime()
        runtime.validate(composed)
        false_true = runtime.execute(
            composed, {"first": False, "second": True, "x": 2.0},
        )
        self.assertEqual(false_true.outputs["result"], 10.0)
        false_false = runtime.execute(
            composed, {"first": False, "second": False, "x": 2.0},
        )
        self.assertEqual(false_false.outputs["result"], 2.0)
        true_true = runtime.execute(
            composed, {"first": True, "second": True, "x": 2.0},
        )
        self.assertEqual(true_true.outputs["result"], 10.0)

    def test_composition_effect_ceiling_and_authority_floor(self):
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
        call = ProgramCall(
            "emit_part",
            emitter,
            inputs={"value": OperandRef.input("value")},
            outputs={"ok": "emitted"},
        )
        composed = compose_programs(
            "emit_composed",
            (call,),
            inputs=(("value", ValueType("scalar")),),
            outputs=(("emitted", ValueType("scalar")),),
        )
        self.assertEqual(composed.max_effect, Effect.EMIT)
        with self.assertRaises(ValueError):
            compose_programs(
                "emit_too_low",
                (call,),
                inputs=(("value", ValueType("scalar")),),
                outputs=(("emitted", ValueType("scalar")),),
                max_effect=Effect.PURE,
            )
        self.assertEqual(required_authority(Effect.PURE), "none")
        self.assertEqual(required_authority(Effect.EMIT), "none")
        self.assertEqual(required_authority(Effect.PROPOSE), "propose_only")
        self.assertEqual(required_authority(Effect.SYSTEM), "controlled")
        with self.assertRaises(TypeError):
            required_authority("emit")

    def test_call_binding_and_compose_validation(self):
        add = _add_one_program()
        with self.assertRaises(ValueError):
            ProgramCall("bad alias", add,
                        inputs={"x": OperandRef.input("x")},
                        outputs={"y": "mid"})
        with self.assertRaises(ValueError):
            ProgramCall("bad.alias", add,
                        inputs={"x": OperandRef.input("x")},
                        outputs={"y": "mid"})
        with self.assertRaises(TypeError):
            ProgramCall("ok", object(), inputs={}, outputs={})
        with self.assertRaises(ValueError):
            ProgramCall("add", add, inputs={}, outputs={"y": "mid"})
        with self.assertRaises(ValueError):
            ProgramCall("add", add,
                        inputs={"x": OperandRef.input("x")},
                        outputs={})
        with self.assertRaises(ValueError):
            ProgramCall("add", add,
                        inputs={"x": OperandRef.input("x"), "extra": OperandRef.const(1.0)},
                        outputs={"y": "mid"})
        with self.assertRaises(TypeError):
            ProgramCall("add", add,
                        inputs={"x": "not-an-operand"},
                        outputs={"y": "mid"})
        with self.assertRaises(ValueError):
            ProgramCall("add", add,
                        inputs={"x": OperandRef.input("x")},
                        outputs={"y": "bad.dest"})
        with self.assertRaises(TypeError):
            compose_programs("bad", "not-a-sequence")

        call = ProgramCall(
            "add",
            add,
            inputs={"x": OperandRef.input("x")},
            outputs={"y": "mid"},
        )
        with self.assertRaises(ValueError):
            compose_programs("empty", ())
        with self.assertRaises(TypeError):
            compose_programs("badcall", (object(),))
        with self.assertRaises(ValueError):
            compose_programs("duplicate-alias", (call, call))
        with self.assertRaises(ValueError):
            compose_programs(
                "duplicate-dest",
                (
                    call,
                    ProgramCall(
                        "add2",
                        add,
                        inputs={"x": OperandRef.input("x")},
                        outputs={"y": "mid"},
                    ),
                ),
                inputs=(("x", ValueType("scalar")),),
                outputs=(("mid", ValueType("scalar")),),
            )
        with self.assertRaises(ValueError):
            compose_programs(
                "dest-collides-temp",
                (
                    ProgramCall(
                        "add",
                        add,
                        inputs={"x": OperandRef.input("x")},
                        outputs={"y": "add__y"},
                    ),
                ),
                inputs=(("x", ValueType("scalar")),),
                outputs=(("add__y", ValueType("scalar")),),
            )
        with self.assertRaises(ValueError):
            compose_programs(
                "depth-too-small",
                (call,),
                inputs=(("x", ValueType("scalar")),),
                outputs=(("mid", ValueType("scalar")),),
                max_depth=0,
            )
        with self.assertRaises(ValueError):
            compose_programs(
                "fuel-zero",
                (call,),
                inputs=(("x", ValueType("scalar")),),
                outputs=(("mid", ValueType("scalar")),),
                max_fuel=0,
            )


class _FakeComponent:
    def __init__(self, spec, value=1.0):
        self._spec = spec
        self.value = float(value)
        self.feedback = []

    def spec(self):
        return self._spec

    def read(self, context=None):
        return {"value": self.value}

    def invoke(self, action, context=None):
        return {"action": action}

    def settle(self, feedback):
        self.feedback.append(dict(feedback))


class ComponentProgramTests(unittest.TestCase):
    def test_component_programs_register_execute_and_unregister(self):
        library = CapabilityLibrary()
        library.register_program(
            ProgramSpec(
                "external",
                inputs=(("x", ValueType("scalar")),),
                outputs=(("y", ValueType("scalar")),),
                instructions=(
                    Instruction(
                        "copy", (OperandRef.input("x"),), ("y",),
                    ),
                ),
                output_map={"y": OperandRef.temp("y")},
            ),
            capability_id="external",
        )
        gate = CapabilitySpec("gate", threshold_gate_program(), authority="none")
        spec = ComponentSpec(
            "probe",
            channels=(ChannelSpec("value"),),
            actions=(ActionSpec("noop"),),
            programs=(gate,),
        )
        registry = ComponentRegistry(capabilities=library)
        self.assertIs(registry.capabilities, library)
        self.assertEqual(registry.register(_FakeComponent(spec)).name, "probe")
        self.assertEqual(registry.programs, ("probe.gate",))
        self.assertIs(registry.program_spec("probe.gate").program, gate.program)
        result = registry.execute_program(
            "probe.gate", {"value": 2.0, "threshold": 1.5},
        )
        self.assertEqual(result.outputs, {"active": True})
        self.assertEqual(registry.read()["probe.value"], 1.0)
        self.assertEqual(
            registry.invoke("probe.noop"), {"action": "noop"},
        )

        registry.unregister("probe")
        self.assertEqual(registry.programs, ())
        self.assertEqual(registry.channels, ())
        self.assertNotIn("probe.gate", library)
        self.assertIn("external", library)

    def test_component_program_registration_is_atomic_and_validates(self):
        gate = CapabilitySpec("gate", threshold_gate_program(), authority="none")
        spec = ComponentSpec(
            "probe",
            channels=(ChannelSpec("value"),),
            actions=(ActionSpec("noop"),),
            programs=(gate,),
        )
        library = CapabilityLibrary()
        library.register_program(
            threshold_gate_program(), capability_id="probe.gate",
        )
        registry = ComponentRegistry(capabilities=library)
        with self.assertRaises(ValueError):
            registry.register(_FakeComponent(spec))
        self.assertEqual(registry.components, ())
        self.assertEqual(registry.channels, ())
        self.assertEqual(registry.actions, ())
        self.assertEqual(registry.programs, ())
        self.assertEqual(library.versions("probe.gate"), ("1",))

        bad_program = ProgramSpec(
            "bad",
            instructions=(Instruction("not_an_opcode"),),
        )
        bad_spec = ComponentSpec(
            "broken",
            channels=(ChannelSpec("value"),),
            programs=(CapabilitySpec("bad", bad_program),),
        )
        fresh = ComponentRegistry()
        with self.assertRaises(ProgramValidationError):
            fresh.register(_FakeComponent(bad_spec))
        self.assertEqual(fresh.components, ())
        self.assertEqual(fresh.channels, ())
        self.assertEqual(fresh.programs, ())
        self.assertNotIn("broken.bad", fresh.capabilities)

        with self.assertRaises(TypeError):
            ComponentSpec("probe", programs=("not-a-capability",))
        with self.assertRaises(ValueError):
            ComponentSpec(
                "probe",
                programs=(
                    CapabilitySpec("gate", threshold_gate_program()),
                    CapabilitySpec("gate", threshold_gate_program()),
                ),
            )
        with self.assertRaises(TypeError):
            ComponentRegistry(capabilities=object())

    def test_component_can_expose_multiple_versions(self):
        spec = ComponentSpec(
            "probe",
            channels=(ChannelSpec("value"),),
            programs=(
                CapabilitySpec(
                    "gate", threshold_gate_program(version="1"), version="1",
                ),
                CapabilitySpec(
                    "gate", threshold_gate_program(version="2"), version="2",
                ),
            ),
        )
        registry = ComponentRegistry()
        registry.register(_FakeComponent(spec))
        self.assertEqual(registry.programs, ("probe.gate", "probe.gate"))
        self.assertEqual(
            registry.capabilities.versions("probe.gate"), ("1", "2"),
        )
        result = registry.execute_program(
            "probe.gate",
            {"value": 2.0, "threshold": 1.5},
            version="1",
        )
        self.assertTrue(result.outputs["active"])


if __name__ == "__main__":
    unittest.main()
