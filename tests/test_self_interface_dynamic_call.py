import unittest

from core.self_interface.capabilities import CapabilityLibrary
from core.self_interface.intrinsics import SnapshotView
from core.self_interface.isa import (
    Effect,
    Instruction,
    OperandRef,
    ProgramSpec,
    ValueType,
)
from core.self_interface.machine import (
    ProgramError,
    ProgramRuntime,
    ProgramValidationError,
)
from core.self_interface.programs import passive_prediction_program


def _inc_program():
    return ProgramSpec(
        "inc",
        version="1",
        inputs=(("x", ValueType("scalar")),),
        outputs=(("y", ValueType("scalar")),),
        instructions=(
            Instruction("const", (), ("one",), {"value": 1.0}),
            Instruction(
                "add",
                (OperandRef.input("x"), OperandRef.temp("one")),
                ("y",),
            ),
        ),
        output_map={"y": OperandRef.temp("y")},
        max_fuel=4,
    )


def _mid_program():
    return ProgramSpec(
        "mid",
        inputs=(("x", ValueType("scalar")),),
        outputs=(("y", ValueType("scalar")),),
        instructions=(
            Instruction(
                "call",
                (OperandRef.input("x"),),
                ("y",),
                {"capability_id": "inc", "version": "1"},
            ),
        ),
        output_map={"y": OperandRef.temp("y")},
        max_depth=1,
        max_fuel=6,
    )


def _caller_program(
    *, target="inc", version="1", max_depth=1, max_effect=Effect.PURE,
    max_fuel=10, inputs=None, call_inputs=None, call_outputs=("tmp",),
    tail=True,
):
    input_specs = inputs if inputs is not None else (
        ("x", ValueType("scalar")),
    )
    inputs_operand = call_inputs if call_inputs is not None else (
        OperandRef.input("x"),
    )
    call = Instruction(
        "call",
        tuple(inputs_operand),
        tuple(call_outputs),
        {"capability_id": target, "version": version},
    )
    if tail:
        instructions = (
            Instruction("const", (), ("base",), {"value": 1.0}),
            call,
            Instruction(
                "add",
                (OperandRef.temp("tmp"), OperandRef.const(2.0)),
                ("out",),
            ),
        )
        output_map = {"out": OperandRef.temp("out")}
    else:
        instructions = (call,)
        output_map = {"out": OperandRef.temp("tmp")}
    return ProgramSpec(
        "caller",
        inputs=tuple(input_specs),
        outputs=(("out", ValueType("scalar")),),
        instructions=instructions,
        output_map=output_map,
        max_depth=max_depth,
        max_effect=max_effect,
        max_fuel=max_fuel,
    )


class _Resolver:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = []

    def __call__(self, capability_id, version):
        self.calls.append((capability_id, version))
        return self.mapping[(capability_id, version)]


class DynamicCallTests(unittest.TestCase):
    def setUp(self):
        self.runtime = ProgramRuntime()
        self.inc = _inc_program()
        self.resolver = _Resolver({("inc", "1"): self.inc})

    def test_nested_call_executes_and_shares_top_budget(self):
        caller = _caller_program()
        result = self.runtime.execute(
            caller, {"x": 2.0}, call_resolver=self.resolver,
        )
        # caller: const + call + add = 3, inc: const + add = 2
        self.assertEqual(result.outputs, {"out": 5.0})
        self.assertEqual(result.fuel_used, 5)
        self.assertEqual(result.cost, 5.0)
        self.assertTrue(self.resolver.calls)
        self.assertTrue(all(
            call == ("inc", "1") for call in self.resolver.calls
        ))

        starved = _caller_program(max_fuel=4)
        with self.assertRaises(ProgramError):
            self.runtime.execute(
                starved, {"x": 2.0}, call_resolver=self.resolver,
            )
        exact = _caller_program(max_fuel=5)
        self.assertEqual(self.runtime.execute(
            exact, {"x": 2.0}, call_resolver=self.resolver,
        ).outputs["out"], 5.0)

        mid = _mid_program()
        nested_resolver = _Resolver({
            ("inc", "1"): self.inc,
            ("mid", "1"): mid,
        })
        nested = ProgramSpec(
            "nested",
            inputs=(("x", ValueType("scalar")),),
            outputs=(("out", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "call",
                    (OperandRef.input("x"),),
                    ("tmp",),
                    {"capability_id": "mid", "version": "1"},
                ),
            ),
            output_map={"out": OperandRef.temp("tmp")},
            max_depth=2,
            max_fuel=10,
        )
        result = self.runtime.execute(
            nested, {"x": 4.0}, call_resolver=nested_resolver,
        )
        self.assertEqual(result.outputs["out"], 5.0)
        self.assertEqual(result.fuel_used, 4)

    def test_call_validation_errors(self):
        caller = _caller_program()
        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(caller)
        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(
                caller,
                call_resolver=lambda cid, version: object(),
            )
        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(
                caller,
                call_resolver=lambda cid, version: (_ for _ in ()).throw(
                    KeyError("missing")
                ),
            )

        for instruction in (
            Instruction(
                "call", (OperandRef.input("x"),), ("tmp",),
                {"capability_id": "", "version": "1"},
            ),
            Instruction(
                "call", (OperandRef.input("x"),), ("tmp",),
                {"capability_id": "bad id", "version": "1"},
            ),
            Instruction(
                "call", (OperandRef.input("x"),), ("tmp",),
                {"capability_id": "inc", "version": ""},
            ),
            Instruction(
                "call", (OperandRef.input("x"),), ("tmp",),
                {"capability_id": "inc", "version": "1", "extra": 1},
            ),
        ):
            program = ProgramSpec(
                "bad_call",
                inputs=(("x", ValueType("scalar")),),
                outputs=(("out", ValueType("scalar")),),
                instructions=(instruction,),
                output_map={"out": OperandRef.temp("tmp")},
                max_depth=1,
            )
            with self.assertRaises(ProgramValidationError):
                self.runtime.validate(program, call_resolver=self.resolver)

        bad_arity = ProgramSpec(
            "bad_arity",
            inputs=(("x", ValueType("scalar")),),
            outputs=(("out", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "call", (), ("tmp",),
                    {"capability_id": "inc", "version": "1"},
                ),
            ),
            output_map={"out": OperandRef.temp("tmp")},
            max_depth=1,
        )
        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(bad_arity, call_resolver=self.resolver)

        bad_outputs = ProgramSpec(
            "bad_outputs",
            inputs=(("x", ValueType("scalar")),),
            outputs=(("out", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "call",
                    (OperandRef.input("x"),),
                    ("a", "b"),
                    {"capability_id": "inc", "version": "1"},
                ),
            ),
            output_map={"out": OperandRef.temp("a")},
            max_depth=1,
        )
        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(bad_outputs, call_resolver=self.resolver)

        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(
                _caller_program(max_effect=Effect.PURE),
                call_resolver=_Resolver({("inc", "1"): ProgramSpec(
                    "emitter",
                    inputs=(("x", ValueType("scalar")),),
                    outputs=(("y", ValueType("scalar")),),
                    instructions=(
                        Instruction(
                            "copy", (OperandRef.input("x"),), ("y",),
                        ),
                    ),
                    output_map={"y": OperandRef.temp("y")},
                    max_effect=Effect.EMIT,
                )}),
            )

        too_shallow = _caller_program(max_depth=0)
        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(too_shallow, call_resolver=self.resolver)
        mid = _mid_program()
        shallow_nested = _caller_program(
            target="mid", max_depth=1,
        )
        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(
                shallow_nested,
                call_resolver=_Resolver({("mid", "1"): mid}),
            )

        bool_input = ProgramSpec(
            "bad_type",
            inputs=(("x", ValueType("bool")),),
            outputs=(("out", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "call",
                    (OperandRef.input("x"),),
                    ("tmp",),
                    {"capability_id": "inc", "version": "1"},
                ),
            ),
            output_map={"out": OperandRef.temp("tmp")},
            max_depth=1,
        )
        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(bool_input, call_resolver=self.resolver)

        bool_out = ProgramSpec(
            "bool_out",
            inputs=(("x", ValueType("scalar")),),
            outputs=(("out", ValueType("bool")),),
            instructions=(
                Instruction(
                    "call",
                    (OperandRef.input("x"),),
                    ("flag",),
                    {"capability_id": "inc", "version": "1"},
                ),
            ),
            output_map={"out": OperandRef.temp("flag")},
            max_depth=1,
        )
        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(bool_out, call_resolver=self.resolver)

        # Direct and mutual recursion are rejected.
        recursive = ProgramSpec(
            "recursive",
            inputs=(("x", ValueType("scalar")),),
            outputs=(("out", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "call",
                    (OperandRef.input("x"),),
                    ("tmp",),
                    {"capability_id": "recursive", "version": "1"},
                ),
            ),
            output_map={"out": OperandRef.temp("tmp")},
            max_depth=4,
        )
        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(
                recursive,
                call_resolver=_Resolver({("recursive", "1"): recursive}),
            )

        prog_b = ProgramSpec(
            "b",
            inputs=(("x", ValueType("scalar")),),
            outputs=(("out", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "call",
                    (OperandRef.input("x"),),
                    ("tmp",),
                    {"capability_id": "a", "version": "1"},
                ),
            ),
            output_map={"out": OperandRef.temp("tmp")},
            max_depth=1,
        )
        prog_a = ProgramSpec(
            "a",
            inputs=(("x", ValueType("scalar")),),
            outputs=(("out", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "call",
                    (OperandRef.input("x"),),
                    ("tmp",),
                    {"capability_id": "b", "version": "1"},
                ),
            ),
            output_map={"out": OperandRef.temp("tmp")},
            max_depth=2,
        )
        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(
                prog_a,
                call_resolver=_Resolver({
                    ("a", "1"): prog_a, ("b", "1"): prog_b,
                }),
            )

    def test_library_call_resolution_staging_predictor_and_version_pin(self):
        library = CapabilityLibrary()
        leaf = ProgramSpec(
            "leaf",
            version="1",
            inputs=(("value", ValueType("scalar")),),
            outputs=(("echo", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "emit_attribute",
                    (OperandRef.input("value"),),
                    ("emitted",),
                    {"layer": "passive", "key": "seen"},
                ),
                Instruction(
                    "copy",
                    (OperandRef.input("value"),),
                    ("echo",),
                ),
            ),
            output_map={"echo": OperandRef.temp("echo")},
            max_effect=Effect.EMIT,
            max_fuel=6,
        )
        library.register_program(leaf, authority="none")
        caller = ProgramSpec(
            "caller",
            version="1",
            inputs=(("value", ValueType("scalar")),),
            outputs=(("out", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "call",
                    (OperandRef.input("value"),),
                    ("echo",),
                    {"capability_id": "leaf", "version": "1"},
                ),
            ),
            output_map={"out": OperandRef.temp("echo")},
            max_effect=Effect.EMIT,
            max_depth=1,
            max_fuel=10,
        )
        library.register_program(caller, authority="none")
        snapshot = SnapshotView(clock=5, version=2)
        result = library.execute("caller", {"value": 3.0}, snapshot=snapshot)
        self.assertEqual(result.outputs, {"out": 3.0})
        self.assertEqual(result.fuel_used, 3)
        self.assertEqual(result.cost, 3.0)
        self.assertEqual(result.staged_attributes, ({
            "clock": 5,
            "state_version": 2,
            "layer": "passive",
            "key": "seen",
            "value": 3.0,
            "confidence": None,
        },))

        # Newer called versions do not affect a pinned call version.
        leaf2 = ProgramSpec(
            "leaf2",
            version="2",
            inputs=(("value", ValueType("scalar")),),
            outputs=(("echo", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "const", (), ("ten",), {"value": 10.0},
                ),
            ),
            output_map={"echo": OperandRef.temp("ten")},
            max_effect=Effect.EMIT,
            max_fuel=4,
        )
        library.register_program(
            leaf2, capability_id="leaf", version="2", authority="none",
        )
        pinned = library.execute("caller", {"value": 3.0}, snapshot=snapshot)
        self.assertEqual(pinned.outputs["out"], 3.0)
        library.unregister("leaf", "1")
        with self.assertRaises(ProgramValidationError):
            library.execute("caller", {"value": 3.0}, snapshot=snapshot)

        # Called program staging and predictor calls propagate to the caller.
        pred_library = CapabilityLibrary()
        pred_caller = ProgramSpec(
            "pred_caller",
            version="1",
            inputs=(("action", ValueType("any")),),
            outputs=(("pred", ValueType("any")),),
            instructions=(
                Instruction(
                    "call",
                    (OperandRef.input("action"),),
                    ("pred",),
                    {"capability_id": "leaf_pred", "version": "1"},
                ),
            ),
            output_map={"pred": OperandRef.temp("pred")},
            max_effect=Effect.EMIT,
            max_depth=1,
            max_fuel=12,
        )
        with self.assertRaises(ProgramValidationError):
            pred_library.register_program(pred_caller, authority="none")
        pred_library.register_program(
            passive_prediction_program("core:0", version="1"),
            capability_id="leaf_pred",
            authority="none",
        )
        pred_library.register_program(pred_caller, authority="none")

        class Predictor:
            def __init__(self):
                self.calls = []

            def predict(self, snapshot, action, *, targets=None, horizon=1):
                self.calls.append((action, targets, horizon))
                return {"core:0": 2.5}

        predictor = Predictor()
        pred_result = pred_library.execute(
            "pred_caller",
            {"action": "external:0"},
            snapshot=SnapshotView(clock=1, version=1, core={"0": 1.0}),
            predictor=predictor,
        )
        self.assertEqual(pred_result.outputs["pred"], 2.5)
        self.assertEqual(len(pred_result.staged_predictions), 1)
        self.assertEqual(
            pred_result.staged_predictions[0]["target"], "core:0",
        )
        self.assertEqual(len(pred_result.staged_attributes), 1)
        self.assertEqual(predictor.calls[0][0], "external:0")


if __name__ == "__main__":
    unittest.main()
