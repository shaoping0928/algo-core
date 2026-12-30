import unittest

import numpy as np

from core.self_interface.intrinsics import (
    MAX_GRAPH_FANOUT,
    EdgeView,
    IntrinsicContext,
    SnapshotView,
    default_intrinsics,
    intrinsic_specs,
    resolve_snapshot_ref,
)
from core.self_interface.isa import (
    Effect,
    Instruction,
    InstructionSpec,
    MISSING,
    OperandRef,
    ProgramSpec,
    ValueType,
    default_instruction_specs,
)
from core.self_interface.machine import (
    ProgramError,
    ProgramRuntime,
    ProgramValidationError,
)


def _scalar(name):
    return (name, ValueType("scalar"))


class _Predictor:
    def __init__(self, values):
        self.values = dict(values)
        self.calls = []

    def predict(self, snapshot, action, *, targets=None, horizon=1):
        self.calls.append((snapshot, action, targets, horizon))
        if targets is None:
            return dict(self.values)
        return {target: self.values[target] for target in targets}


class SelfInterfaceValueTests(unittest.TestCase):
    def test_value_types_are_strict_and_copy_vectors(self):
        scalar = ValueType("scalar")
        self.assertTrue(scalar.accepts(1))
        self.assertTrue(scalar.accepts(1.5))
        self.assertEqual(scalar.coerce(2), 2.0)
        for bad in (True, np.bool_(True), float("nan"), float("inf"), "1"):
            self.assertFalse(scalar.accepts(bad))
            with self.assertRaises(ValueError):
                scalar.coerce(bad)

        vector = ValueType("vector", 2)
        source = np.array([1.0, 2.0])
        coerced = vector.coerce(source)
        self.assertTrue(np.array_equal(coerced, source))
        coerced[0] = 9.0
        self.assertEqual(source[0], 1.0)
        with self.assertRaises(ValueError):
            vector.coerce([1.0])
        with self.assertRaises(ValueError):
            vector.coerce([1.0, float("nan")])

        boolean = ValueType("bool")
        self.assertTrue(boolean.accepts(True))
        self.assertFalse(boolean.accepts(1))
        integer = ValueType("integer")
        self.assertTrue(integer.accepts(2))
        self.assertFalse(integer.accepts(True))
        key = ValueType("key")
        self.assertTrue(key.accepts("self:a.b"))
        self.assertFalse(key.accepts(""))
        missing = ValueType("missing")
        self.assertTrue(missing.accepts(MISSING))
        self.assertFalse(missing.accepts(0.0))

        with self.assertRaises(ValueError):
            ValueType("unknown")
        with self.assertRaises(ValueError):
            ValueType("vector", 0)
        with self.assertRaises(ValueError):
            ValueType("scalar", 2)

    def test_operand_refs_and_instruction_spec_validation(self):
        self.assertEqual(OperandRef.input("x").ref, "x")
        self.assertEqual(OperandRef.temp("t").ref, "t")
        self.assertEqual(OperandRef.core(3).ref, "3")
        self.assertEqual(OperandRef.self_channel("world", "norm").ref, "world.norm")
        self.assertEqual(OperandRef.attribute("passive", "core:0").ref, "passive:core:0")
        with self.assertRaises(ValueError):
            OperandRef.input("a.b")
        with self.assertRaises(ValueError):
            OperandRef.self_channel("a.b", "c")
        with self.assertRaises(ValueError):
            OperandRef.attribute("passive.layer", "x")
        with self.assertRaises(ValueError):
            OperandRef("unknown")
        with self.assertRaises(ValueError):
            InstructionSpec("x", cost=-1.0)
        with self.assertRaises(ValueError):
            InstructionSpec("x", cost=float("nan"))
        with self.assertRaises(TypeError):
            InstructionSpec("x", inputs=("not-a-type",))

        specs = default_instruction_specs()
        for opcode in (
            "add", "sub", "mul", "div", "clamp", "select", "concat2",
            "slice", "gather", "scatter", "branch_if", "loop_bounded",
            "snapshot_read", "predict", "emit_prediction", "emit_attribute",
            "propose_operation", "query_residual",
        ):
            self.assertIn(opcode, specs)
        self.assertEqual(set(intrinsic_specs()), set(default_intrinsics()))


class SelfInterfaceProgramContractTests(unittest.TestCase):
    def test_program_spec_rejects_malformed_definitions(self):
        with self.assertRaises(ValueError):
            ProgramSpec("empty", instructions=())
        with self.assertRaises(ValueError):
            ProgramSpec(
                "duplicate-labels",
                instructions=(
                    Instruction("stop", label="same"),
                    Instruction("stop", label="same"),
                ),
            )
        with self.assertRaises(ValueError):
            ProgramSpec(
                "unknown-target",
                instructions=(
                    Instruction("jump", target="missing"),
                ),
            )
        with self.assertRaises(ValueError):
            ProgramSpec(
                "bad-output-map",
                outputs=(("x", ValueType("scalar")),),
                instructions=(Instruction("const", (), ("x",), {"value": 1.0}),),
                output_map={"y": OperandRef.temp("x")},
            )
        with self.assertRaises(ValueError):
            ProgramSpec("bad-fuel", instructions=(Instruction("stop"),), max_fuel=0)

    def test_validation_rejects_unknown_bad_effect_and_bad_params(self):
        runtime = ProgramRuntime()
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "unknown",
                instructions=(Instruction("no_such_opcode"),),
            ))
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "arity",
                instructions=(
                    Instruction("add", (OperandRef.const(1.0),), ("x",)),
                ),
            ))
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "effect",
                instructions=(
                    Instruction(
                        "snapshot_read", (), ("x",), {"ref": "core:0"},
                    ),
                ),
                max_effect=Effect.PURE,
            ))
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "const",
                instructions=(Instruction("const", (), ("x",)),),
            ))
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "loop",
                instructions=(
                    Instruction(
                        "loop_bounded", (OperandRef.const(True),), (),
                        label="start", target="start",
                    ),
                ),
            ))

    def test_validation_checks_addresses_types_and_intrinsic_params(self):
        runtime = ProgramRuntime()
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "undeclared-input",
                instructions=(
                    Instruction(
                        "copy", (OperandRef.input("missing"),), ("x",),
                    ),
                ),
            ))
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "undefined-temp",
                instructions=(
                    Instruction("copy", (OperandRef.temp("missing"),), ("x",)),
                ),
            ))
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "bad-branch-type",
                inputs=(_scalar("x"),),
                instructions=(
                    Instruction(
                        "branch_if", (OperandRef.input("x"),), (),
                        target="end", label="start",
                    ),
                    Instruction("stop", label="end"),
                ),
            ))
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "bad-output-type",
                inputs=(("x", ValueType("integer")),),
                outputs=(("flag", ValueType("bool")),),
                instructions=(Instruction("stop"),),
                output_map={"flag": OperandRef.input("x")},
            ))
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "bad-snapshot-ref",
                instructions=(
                    Instruction(
                        "snapshot_read", (), ("x",), {"ref": "core0"},
                    ),
                ),
                max_effect=Effect.READ,
            ))
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "bad-attribute-layer",
                instructions=(
                    Instruction(
                        "emit_attribute",
                        (OperandRef.const(1.0),),
                        ("x",),
                        {"layer": "core", "key": "y"},
                    ),
                ),
                max_effect=Effect.EMIT,
            ))
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "bad-predict-params",
                instructions=(
                    Instruction(
                        "predict", (OperandRef.const(1.0),), ("x",),
                        {"target": "core:0", "targets": ("core:1",)},
                    ),
                ),
                max_effect=Effect.READ,
            ))
        with self.assertRaises(ProgramValidationError):
            runtime.validate(ProgramSpec(
                "bad-proposal",
                instructions=(
                    Instruction(
                        "propose_operation",
                        (OperandRef.const(1.0),),
                        ("ok",),
                        {"component": "", "operation": "op"},
                    ),
                ),
                max_effect=Effect.PROPOSE,
            ))

        # Integer constants remain integers and can feed integer-only operands.
        gather = ProgramSpec(
            "integer_const_index",
            inputs=(("vector", ValueType("vector", 2)),),
            outputs=(_scalar("picked"),),
            instructions=(
                Instruction(
                    "gather",
                    (OperandRef.input("vector"), OperandRef.const(1)),
                    ("picked",),
                ),
            ),
            output_map={"picked": OperandRef.temp("picked")},
        )
        self.assertEqual(
            runtime.execute(gather, {"vector": [2.0, 3.0]}).outputs["picked"],
            3.0,
        )


class SelfInterfaceRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.runtime = ProgramRuntime()

    def test_pure_arithmetic_program_and_copies_outputs(self):
        program = ProgramSpec(
            "abs_diff",
            inputs=(_scalar("x"), _scalar("y")),
            outputs=(_scalar("magnitude"), _scalar("larger")),
            instructions=(
                Instruction(
                    "sub",
                    (OperandRef.input("x"), OperandRef.input("y")),
                    ("diff",),
                ),
                Instruction("abs", (OperandRef.temp("diff"),), ("magnitude",)),
                Instruction(
                    "max",
                    (OperandRef.input("x"), OperandRef.input("y")),
                    ("larger",),
                ),
            ),
            output_map={
                "magnitude": OperandRef.temp("magnitude"),
                "larger": OperandRef.temp("larger"),
            },
            max_fuel=8,
        )
        result = self.runtime.execute(program, {"x": 2, "y": 5})
        self.assertEqual(result.outputs, {"magnitude": 3.0, "larger": 5.0})
        self.assertEqual(result.cost, 3.0)
        self.assertEqual(result.fuel_used, 3)
        self.assertEqual(result.staged_predictions, ())
        self.assertEqual(result.staged_attributes, ())
        self.assertEqual(result.staged_proposals, ())

        with self.assertRaises(ProgramError):
            self.runtime.execute(program, {"x": 2})
        with self.assertRaises(ProgramError):
            self.runtime.execute(program, {"x": 2, "y": 5, "extra": 1})
        with self.assertRaises(ProgramError):
            self.runtime.execute(program, {"x": "bad", "y": 5})

    def test_vector_structure_and_boolean_ops(self):
        program = ProgramSpec(
            "vector_ops",
            inputs=(
                ("left", ValueType("vector", 2)),
                ("right", ValueType("vector", 2)),
                ("index", ValueType("integer")),
                ("replacement", ValueType("scalar")),
                _scalar("probe"),
            ),
            outputs=(
                ("picked", ValueType("scalar")),
                ("scattered", ValueType("vector", 2)),
                ("size", ValueType("integer")),
                ("positive", ValueType("bool")),
                ("clipped", ValueType("scalar")),
            ),
            instructions=(
                Instruction(
                    "concat2",
                    (OperandRef.input("left"), OperandRef.input("right")),
                    ("joined",),
                ),
                Instruction(
                    "slice", (OperandRef.temp("joined"),), ("mid",),
                    {"start": 1, "length": 2},
                ),
                Instruction(
                    "gather",
                    (OperandRef.temp("mid"), OperandRef.input("index")),
                    ("picked",),
                ),
                Instruction(
                    "scatter",
                    (
                        OperandRef.temp("mid"),
                        OperandRef.input("index"),
                        OperandRef.input("replacement"),
                    ),
                    ("scattered",),
                ),
                Instruction(
                    "length", (OperandRef.temp("joined"),), ("size",),
                ),
                Instruction(
                    "gt",
                    (OperandRef.input("probe"), OperandRef.const(0.0)),
                    ("positive",),
                ),
                Instruction(
                    "select",
                    (
                        OperandRef.temp("positive"),
                        OperandRef.input("probe"),
                        OperandRef.const(0.0),
                    ),
                    ("clipped",),
                ),
            ),
            output_map={
                "picked": OperandRef.temp("picked"),
                "scattered": OperandRef.temp("scattered"),
                "size": OperandRef.temp("size"),
                "positive": OperandRef.temp("positive"),
                "clipped": OperandRef.temp("clipped"),
            },
            max_fuel=16,
        )
        result = self.runtime.execute(program, {
            "left": [1.0, 2.0],
            "right": [3.0, 4.0],
            "index": 1,
            "replacement": -1.0,
            "probe": -2.0,
        })
        self.assertEqual(result.outputs["picked"], 3.0)
        self.assertTrue(np.array_equal(
            result.outputs["scattered"], np.array([2.0, -1.0]),
        ))
        self.assertEqual(result.outputs["size"], 4)
        self.assertFalse(result.outputs["positive"])
        self.assertEqual(result.outputs["clipped"], 0.0)

        with self.assertRaises(ProgramError):
            self.runtime.execute(program, {
                "left": [1.0, 2.0],
                "right": [3.0, 4.0],
                "index": 3,
                "replacement": -1.0,
                "probe": 1.0,
            })

    def test_branch_jump_loop_fuel_and_cost_caps(self):
        countdown = ProgramSpec(
            "countdown",
            inputs=(_scalar("n"),),
            outputs=(_scalar("remaining"),),
            instructions=(
                Instruction(
                    "copy", (OperandRef.input("n"),), ("acc",), label="start",
                ),
                Instruction(
                    "le",
                    (OperandRef.temp("acc"), OperandRef.const(0.0)),
                    ("done",),
                    label="check",
                ),
                Instruction(
                    "branch_if",
                    (OperandRef.temp("done"),),
                    (),
                    target="end",
                ),
                Instruction(
                    "sub",
                    (OperandRef.temp("acc"), OperandRef.const(1.0)),
                    ("acc",),
                ),
                Instruction("jump", (), (), target="check"),
                Instruction(
                    "copy", (OperandRef.temp("acc"),), ("remaining",),
                    label="end",
                ),
            ),
            output_map={"remaining": OperandRef.temp("remaining")},
            max_fuel=30,
        )
        result = self.runtime.execute(countdown, {"n": 3})
        self.assertEqual(result.outputs["remaining"], 0.0)
        self.assertLessEqual(result.fuel_used, 30)

        with self.assertRaises(ProgramError):
            self.runtime.execute(countdown, {"n": 100})

        self_loop = ProgramSpec(
            "bounded_loop",
            instructions=(
                Instruction(
                    "loop_bounded",
                    (OperandRef.const(True),),
                    (),
                    {"max_iterations": 2},
                    label="again",
                    target="again",
                ),
                Instruction("stop"),
            ),
            max_fuel=10,
        )
        with self.assertRaises(ProgramError):
            self.runtime.execute(self_loop, {})

        cheap = ProgramSpec(
            "cost_cap",
            inputs=(_scalar("x"),),
            outputs=(_scalar("y"),),
            instructions=(
                Instruction(
                    "add",
                    (OperandRef.input("x"), OperandRef.const(1.0)),
                    ("y",),
                ),
            ),
            output_map={"y": OperandRef.temp("y")},
            max_fuel=4,
            max_cost=0.5,
        )
        with self.assertRaises(ProgramError):
            self.runtime.execute(cheap, {"x": 1.0})

    def test_runtime_rejects_bad_values_and_output_types(self):
        divide = ProgramSpec(
            "divide",
            inputs=(_scalar("a"), _scalar("b")),
            outputs=(_scalar("out"),),
            instructions=(
                Instruction(
                    "div",
                    (OperandRef.input("a"), OperandRef.input("b")),
                    ("out",),
                ),
            ),
            output_map={"out": OperandRef.temp("out")},
            max_fuel=4,
        )
        with self.assertRaises(ProgramError):
            self.runtime.execute(divide, {"a": 1.0, "b": 0.0})
        with self.assertRaises(ProgramError):
            self.runtime.execute(divide, {"a": 1.0, "b": 2**2000})

        bad_output = ProgramSpec(
            "bad_output",
            inputs=(("x", ValueType("integer")),),
            outputs=(("flag", ValueType("bool")),),
            instructions=(Instruction("copy", (OperandRef.input("x"),), ("y",)),),
            output_map={"flag": OperandRef.temp("y")},
            max_fuel=4,
        )
        with self.assertRaises(ProgramError):
            self.runtime.execute(bad_output, {"x": 1})

        nan_const = ProgramSpec(
            "nan_const",
            outputs=(_scalar("x"),),
            instructions=(
                Instruction(
                    "const", (), ("x",), {"value": float("nan")},
                ),
            ),
            output_map={"x": OperandRef.temp("x")},
            max_fuel=2,
        )
        with self.assertRaises(ProgramError):
            self.runtime.execute(nan_const, {})


class SelfInterfaceIntrinsicTests(unittest.TestCase):
    def setUp(self):
        self.runtime = ProgramRuntime()

    def test_snapshot_lookup_and_missing_values(self):
        snapshot = SnapshotView(
            clock=7,
            version=3,
            core={"0": 1.5, 1: 2.5},
            channels={"world.norm": 4.0},
            attributes={"passive:core:0.prediction": 3.0},
            residuals={"core:0": 0.25},
        )
        self.assertEqual(resolve_snapshot_ref(snapshot, "core:0"), 1.5)
        self.assertEqual(resolve_snapshot_ref(snapshot, "core:1"), 2.5)
        self.assertEqual(resolve_snapshot_ref(snapshot, "self:world.norm"), 4.0)
        self.assertEqual(
            resolve_snapshot_ref(snapshot, "attr:passive:core:0.prediction"),
            3.0,
        )
        self.assertEqual(
            resolve_snapshot_ref(snapshot, "residual:core:0"), 0.25,
        )
        self.assertIs(resolve_snapshot_ref(snapshot, "core:99"), MISSING)
        with self.assertRaises(ValueError):
            resolve_snapshot_ref(snapshot, "unknown:0")
        with self.assertRaises(ValueError):
            resolve_snapshot_ref(snapshot, "core0")

        lookup = ProgramSpec(
            "lookup",
            outputs=(_scalar("core_value"),),
            instructions=(
                Instruction(
                    "snapshot_read", (), ("value",), {"ref": "core:0"},
                ),
            ),
            output_map={"core_value": OperandRef.temp("value")},
            max_effect=Effect.READ,
            max_fuel=4,
        )
        self.assertEqual(
            self.runtime.execute(lookup, {}, snapshot=snapshot).outputs[
                "core_value"
            ],
            1.5,
        )

        missing_program = ProgramSpec(
            "missing",
            outputs=(("value", ValueType("missing")),),
            instructions=(
                Instruction(
                    "snapshot_read", (), ("value",), {"ref": "core:99"},
                ),
            ),
            output_map={"value": OperandRef.temp("value")},
            max_effect=Effect.READ,
            max_fuel=4,
        )
        self.assertIs(
            self.runtime.execute(
                missing_program, {}, snapshot=snapshot,
            ).outputs["value"],
            MISSING,
        )
        bad_math = ProgramSpec(
            "missing_math",
            outputs=(_scalar("value"),),
            instructions=(
                Instruction(
                    "snapshot_read", (), ("value",), {"ref": "core:99"},
                ),
                Instruction(
                    "add",
                    (OperandRef.temp("value"), OperandRef.const(1.0)),
                    ("sum",),
                ),
            ),
            output_map={"value": OperandRef.temp("sum")},
            max_effect=Effect.READ,
            max_fuel=4,
        )
        with self.assertRaises(ProgramError):
            self.runtime.execute(bad_math, {}, snapshot=snapshot)

    def test_predict_emit_and_propose_are_staged_only(self):
        snapshot = SnapshotView(
            clock=7,
            version=3,
            core={"0": 1.5},
            channels={"world.norm": 2.0},
            attributes={"passive:core:0.prediction": 4.0},
            residuals={"core:0": 0.25},
        )
        predictor = _Predictor({"core:0": 2.5})
        program = ProgramSpec(
            "passive_program",
            inputs=(("action", ValueType("any")),),
            outputs=(
                ("core_value", ValueType("scalar")),
                ("prediction", ValueType("scalar")),
                ("residual", ValueType("scalar")),
            ),
            instructions=(
                Instruction(
                    "snapshot_read", (), ("core",), {"ref": "core:0"},
                ),
                Instruction(
                    "query_residual", (), ("residual",),
                    {"target": "core:0"},
                ),
                Instruction(
                    "predict",
                    (OperandRef.input("action"),),
                    ("prediction",),
                    {"target": "core:0", "horizon": 1},
                ),
                Instruction(
                    "emit_prediction",
                    (OperandRef.temp("prediction"),),
                    ("emitted",),
                    {"target": "core:0", "source": "passive", "horizon": 1},
                ),
                Instruction(
                    "emit_attribute",
                    (OperandRef.temp("prediction"),),
                    ("attributed",),
                    {"layer": "passive", "key": "prediction", "confidence": 0.5},
                ),
                Instruction(
                    "propose_operation",
                    (OperandRef.temp("prediction"),),
                    ("proposed",),
                    {
                        "component": "rule_pool",
                        "operation": "select",
                        "params": {"weight": 1.0},
                    },
                ),
            ),
            output_map={
                "core_value": OperandRef.temp("core"),
                "prediction": OperandRef.temp("prediction"),
                "residual": OperandRef.temp("residual"),
            },
            max_effect=Effect.PROPOSE,
            max_fuel=16,
        )
        result = self.runtime.execute(
            program, {"action": MISSING}, snapshot=snapshot,
            predictor=predictor, residuals={"core:0": 0.25},
        )
        self.assertEqual(result.outputs, {
            "core_value": 1.5, "prediction": 2.5, "residual": 0.25,
        })
        self.assertEqual(len(predictor.calls), 1)
        _, action, targets, horizon = predictor.calls[0]
        self.assertIsNone(action)
        self.assertEqual(targets, ("core:0",))
        self.assertEqual(horizon, 1)

        self.assertEqual(result.staged_predictions, ({
            "clock": 7,
            "state_version": 3,
            "action_id": None,
            "target": "core:0",
            "value": 2.5,
            "source": "passive",
            "horizon": 1,
        },))
        self.assertEqual(result.staged_attributes, ({
            "clock": 7,
            "state_version": 3,
            "layer": "passive",
            "key": "prediction",
            "value": 2.5,
            "confidence": 0.5,
        },))
        self.assertEqual(result.staged_proposals, ({
            "clock": 7,
            "state_version": 3,
            "component": "rule_pool",
            "operation": "select",
            "score": 2.5,
            "params": {"weight": 1.0},
        },))
        self.assertEqual(snapshot.core, {"0": 1.5})
        self.assertEqual(snapshot.channels, {"world.norm": 2.0})
        self.assertEqual(
            snapshot.attributes, {"passive:core:0.prediction": 4.0},
        )

        with_action = ProgramSpec(
            "action_program",
            inputs=(("action", ValueType("any")),),
            outputs=(("prediction", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "predict",
                    (OperandRef.input("action"),),
                    ("prediction",),
                    {"target": "core:0"},
                ),
            ),
            output_map={"prediction": OperandRef.temp("prediction")},
            max_effect=Effect.READ,
            max_fuel=4,
        )
        self.runtime.execute(
            with_action, {"action": "external:1"}, snapshot=snapshot,
            predictor=predictor,
        )
        self.assertEqual(predictor.calls[-1][1], "external:1")

    def test_effect_ceilings_and_attribute_validation(self):
        propose_under_emit = ProgramSpec(
            "propose_under_emit",
            instructions=(
                Instruction(
                    "propose_operation",
                    (OperandRef.const(1.0),),
                    ("ok",),
                    {"component": "c", "operation": "op"},
                ),
            ),
            max_effect=Effect.EMIT,
        )
        with self.assertRaises(ProgramValidationError):
            self.runtime.execute(propose_under_emit, {})

        bad_source = ProgramSpec(
            "bad_source",
            inputs=(_scalar("score"),),
            instructions=(
                Instruction(
                    "emit_prediction",
                    (OperandRef.input("score"),),
                    ("ok",),
                    {"target": "core:0", "source": "core"},
                ),
            ),
            max_effect=Effect.EMIT,
        )
        with self.assertRaises(ProgramError):
            self.runtime.execute(bad_source, {"score": 1.0})

        bad_layer = ProgramSpec(
            "bad_layer",
            inputs=(_scalar("score"),),
            instructions=(
                Instruction(
                    "emit_attribute",
                    (OperandRef.input("score"),),
                    ("ok",),
                    {"layer": "core", "key": "x"},
                ),
            ),
            max_effect=Effect.EMIT,
        )
        with self.assertRaises(ProgramError):
            self.runtime.execute(bad_layer, {"score": 1.0})

        bad_confidence = ProgramSpec(
            "bad_confidence",
            inputs=(_scalar("score"),),
            instructions=(
                Instruction(
                    "emit_attribute",
                    (OperandRef.input("score"),),
                    ("ok",),
                    {"layer": "passive", "key": "x", "confidence": 1.5},
                ),
            ),
            max_effect=Effect.EMIT,
        )
        with self.assertRaises(ProgramError):
            self.runtime.execute(bad_confidence, {"score": 1.0})

        missing_predictor = ProgramSpec(
            "predict_without_service",
            inputs=(("action", ValueType("any")),),
            outputs=(("prediction", ValueType("any")),),
            instructions=(
                Instruction(
                    "predict",
                    (OperandRef.input("action"),),
                    ("prediction",),
                    {"target": "core:0"},
                ),
            ),
            output_map={"prediction": OperandRef.temp("prediction")},
            max_effect=Effect.READ,
        )
        with self.assertRaises(ProgramError):
            self.runtime.execute(missing_predictor, {"action": MISSING})

    def test_mapping_predict_and_emit_fans_out_targets(self):
        snapshot = SnapshotView(clock=2, version=1, core={"0": 1.0})
        predictor = _Predictor({"core:0": 2.0, "core:1": 3.0})
        program = ProgramSpec(
            "multi_target",
            inputs=(("action", ValueType("any")),),
            outputs=(("predictions", ValueType("any")),),
            instructions=(
                Instruction(
                    "predict",
                    (OperandRef.input("action"),),
                    ("predictions",),
                    {"targets": ("core:0", "core:1"), "horizon": 2},
                ),
                Instruction(
                    "emit_prediction",
                    (OperandRef.temp("predictions"),),
                    ("emitted",),
                    {"source": "component", "horizon": 2},
                ),
                Instruction(
                    "emit_attribute",
                    (OperandRef.temp("predictions"),),
                    ("attributed",),
                    {"layer": "control"},
                ),
            ),
            output_map={"predictions": OperandRef.temp("predictions")},
            max_effect=Effect.EMIT,
            max_fuel=8,
        )
        result = self.runtime.execute(
            program, {"action": "external:0"}, snapshot=snapshot,
            predictor=predictor,
        )
        self.assertEqual(
            result.outputs["predictions"],
            {"core:0": 2.0, "core:1": 3.0},
        )
        self.assertEqual(
            [item["target"] for item in result.staged_predictions],
            ["core:0", "core:1"],
        )
        self.assertEqual(
            [item["value"] for item in result.staged_predictions],
            [2.0, 3.0],
        )
        self.assertEqual(
            [item["key"] for item in result.staged_attributes],
            ["core:0", "core:1"],
        )
        self.assertEqual(predictor.calls[0][2], ("core:0", "core:1"))
        self.assertEqual(predictor.calls[0][3], 2)

    def test_intrinsic_context_defaults(self):
        context = IntrinsicContext(snapshot=SnapshotView(clock=1, version=1))
        self.assertEqual(default_intrinsics()["current_cost"]((), {}, context), 0.0)
        self.assertEqual(
            default_intrinsics()["remaining_fuel"]((), {}, context), 0,
        )


class SelfInterfaceGraphTests(unittest.TestCase):
    def setUp(self):
        self.runtime = ProgramRuntime()
        self.snapshot = SnapshotView(
            clock=11,
            version=5,
            edges=(
                EdgeView("a", "b", "cooccur", 0.5, 2.0),
                EdgeView("a", "c", "cooccur", 1.5, 4.0),
                EdgeView("d", "c", "cooccur", 2.0, None),
                EdgeView("a", "b", "assoc", -0.25, None),
            ),
        )

    def _neighbor_program(
        self, reducer, direction="in", field="weight", name=None,
        max_fanout=None,
    ):
        params = {
            "reducer": reducer,
            "direction": direction,
            "field": field,
        }
        if max_fanout is not None:
            params["max_fanout"] = max_fanout
        return ProgramSpec(
            name or f"neighbor_{reducer}_{direction}_{field}",
            inputs=(("node", ValueType("key")),),
            outputs=(("value", ValueType("any")),),
            instructions=(
                Instruction(
                    "neighbor_reduce",
                    (OperandRef.input("node"), OperandRef.key("cooccur")),
                    ("value",),
                    params,
                ),
            ),
            output_map={"value": OperandRef.temp("value")},
            max_effect=Effect.READ,
            max_fuel=4,
        )

    def test_neighbor_reduce_reducers_fields_directions_and_missing(self):
        for reducer, expected in (
            ("sum", 3.5), ("mean", 1.75), ("max", 2.0), ("min", 1.5),
        ):
            program = self._neighbor_program(reducer)
            result = self.runtime.execute(
                program, {"node": "c"}, snapshot=self.snapshot,
            )
            self.assertAlmostEqual(result.outputs["value"], expected)

        value_mean = self.runtime.execute(
            self._neighbor_program("mean", field="value"),
            {"node": "c"}, snapshot=self.snapshot,
        )
        self.assertEqual(value_mean.outputs["value"], 4.0)
        out_sum = self.runtime.execute(
            self._neighbor_program("sum", direction="out", name="out_sum"),
            {"node": "a"}, snapshot=self.snapshot,
        )
        self.assertEqual(out_sum.outputs["value"], 2.0)
        both_sum = self.runtime.execute(
            self._neighbor_program("sum", direction="both", name="both_sum"),
            {"node": "a"}, snapshot=self.snapshot,
        )
        self.assertEqual(both_sum.outputs["value"], 2.0)
        isolated = self.runtime.execute(
            self._neighbor_program("sum", name="isolated"),
            {"node": "z"}, snapshot=self.snapshot,
        )
        self.assertIs(isolated.outputs["value"], MISSING)

    def test_neighbor_reduce_fanout_is_deterministic_and_bounded(self):
        edges = tuple(
            EdgeView(f"s{index}", "hub", "cooccur", float(index), None)
            for index in range(1, 6)
        )
        snapshot = SnapshotView(clock=2, version=1, edges=edges)
        top_two = self.runtime.execute(
            self._neighbor_program(
                "sum", name="fanout_sum", max_fanout=2,
            ),
            {"node": "hub"}, snapshot=snapshot,
        )
        self.assertEqual(top_two.outputs["value"], 9.0)
        top_two_mean = self.runtime.execute(
            self._neighbor_program(
                "mean", name="fanout_mean", max_fanout=2,
            ),
            {"node": "hub"}, snapshot=snapshot,
        )
        self.assertEqual(top_two_mean.outputs["value"], 4.5)

        for params in (
            {"reducer": "median"},
            {"direction": "sideways"},
            {"field": "payload"},
            {"max_fanout": 0},
            {"max_fanout": MAX_GRAPH_FANOUT + 1},
            {"max_fanout": True},
        ):
            with self.assertRaises(ProgramValidationError):
                self.runtime.validate(ProgramSpec(
                    "bad_graph_params",
                    inputs=(("node", ValueType("key")),),
                    outputs=(("value", ValueType("any")),),
                    instructions=(
                        Instruction(
                            "neighbor_reduce",
                            (OperandRef.input("node"), OperandRef.key("cooccur")),
                            ("value",),
                            params,
                        ),
                    ),
                    output_map={"value": OperandRef.temp("value")},
                    max_effect=Effect.READ,
                ))

    def test_edge_weight_and_edge_update_are_read_only_and_staged(self):
        snapshot = SnapshotView(
            clock=13,
            version=6,
            edges=(
                EdgeView("a", "b", "cooccur", 0.5),
                EdgeView("a", "b", "cooccur", 0.25),
                EdgeView("c", "d", "assoc", -1.0),
            ),
        )
        weight_program = ProgramSpec(
            "edge_weight",
            inputs=(
                ("src", ValueType("key")),
                ("dst", ValueType("key")),
                ("kind", ValueType("key")),
            ),
            outputs=(("weight", ValueType("any")),),
            instructions=(
                Instruction(
                    "edge_weight",
                    (
                        OperandRef.input("src"),
                        OperandRef.input("dst"),
                        OperandRef.input("kind"),
                    ),
                    ("weight",),
                ),
            ),
            output_map={"weight": OperandRef.temp("weight")},
            max_effect=Effect.READ,
            max_fuel=4,
        )
        self.assertEqual(self.runtime.execute(
            weight_program,
            {"src": "a", "dst": "b", "kind": "cooccur"},
            snapshot=snapshot,
        ).outputs["weight"], 0.75)
        self.assertEqual(self.runtime.execute(
            weight_program,
            {"src": "c", "dst": "d", "kind": "assoc"},
            snapshot=snapshot,
        ).outputs["weight"], -1.0)
        self.assertIs(self.runtime.execute(
            weight_program,
            {"src": "x", "dst": "y", "kind": "cooccur"},
            snapshot=snapshot,
        ).outputs["weight"], MISSING)

        update_program = ProgramSpec(
            "edge_update",
            inputs=(
                ("src", ValueType("key")),
                ("dst", ValueType("key")),
                ("kind", ValueType("key")),
                ("delta", ValueType("scalar")),
            ),
            outputs=(("ok", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "edge_update",
                    (
                        OperandRef.input("src"),
                        OperandRef.input("dst"),
                        OperandRef.input("kind"),
                        OperandRef.input("delta"),
                    ),
                    ("ok",),
                ),
            ),
            output_map={"ok": OperandRef.temp("ok")},
            max_effect=Effect.EMIT,
            max_fuel=4,
        )
        result = self.runtime.execute(
            update_program,
            {"src": "a", "dst": "b", "kind": "cooccur", "delta": -0.25},
            snapshot=snapshot,
        )
        self.assertEqual(result.outputs["ok"], 1.0)
        self.assertEqual(result.staged_edge_updates, ({
            "clock": 13,
            "state_version": 6,
            "src": "a",
            "dst": "b",
            "kind": "cooccur",
            "delta": -0.25,
            "previous_weight": 0.75,
            "candidate_weight": 0.5,
        },))
        self.assertEqual(result.staged_graph_edits, ())
        self.assertEqual(len(snapshot.edges), 3)

        fresh = self.runtime.execute(
            update_program,
            {"src": "x", "dst": "y", "kind": "cooccur", "delta": 0.4},
            snapshot=snapshot,
        )
        self.assertIsNone(fresh.staged_edge_updates[0]["previous_weight"])
        self.assertEqual(fresh.staged_edge_updates[0]["candidate_weight"], 0.4)

    def test_bind_and_unbind_edges_require_propose_effect_and_stay_staged(self):
        edit_program = ProgramSpec(
            "graph_edit",
            inputs=(
                ("src", ValueType("key")),
                ("dst", ValueType("key")),
                ("kind", ValueType("key")),
                ("weight", ValueType("scalar")),
            ),
            outputs=(("ok", ValueType("scalar")),),
            instructions=(
                Instruction(
                    "bind_edge",
                    (
                        OperandRef.input("src"),
                        OperandRef.input("dst"),
                        OperandRef.input("kind"),
                        OperandRef.input("weight"),
                    ),
                    ("bound",),
                ),
                Instruction(
                    "unbind_edge",
                    (
                        OperandRef.input("src"),
                        OperandRef.input("dst"),
                        OperandRef.input("kind"),
                    ),
                    ("unbound",),
                ),
                Instruction(
                    "yield_value",
                    (OperandRef.temp("bound"),),
                    ("ok",),
                ),
            ),
            output_map={"ok": OperandRef.temp("ok")},
            max_effect=Effect.PROPOSE,
            max_fuel=8,
        )
        result = self.runtime.execute(
            edit_program,
            {"src": "a", "dst": "z", "kind": "memory", "weight": 0.75},
            snapshot=self.snapshot,
        )
        self.assertEqual(result.outputs["ok"], 1.0)
        self.assertEqual(result.staged_graph_edits, (
            {
                "op": "bind",
                "clock": 11,
                "state_version": 5,
                "src": "a",
                "dst": "z",
                "kind": "memory",
                "weight": 0.75,
            },
            {
                "op": "unbind",
                "clock": 11,
                "state_version": 5,
                "src": "a",
                "dst": "z",
                "kind": "memory",
            },
        ))
        self.assertEqual(len(self.snapshot.edges), 4)

        with self.assertRaises(ProgramValidationError):
            self.runtime.validate(ProgramSpec(
                "graph_edit_too_low",
                inputs=edit_program.inputs,
                outputs=edit_program.outputs,
                instructions=edit_program.instructions,
                output_map=edit_program.output_map,
                max_effect=Effect.EMIT,
            ))

    def test_edge_view_validation_and_yield_value_copy(self):
        for kwargs in (
            {"src": "", "dst": "b", "kind": "k"},
            {"src": "a", "dst": "b", "kind": "bad kind"},
            {"src": "a", "dst": "b", "kind": "k", "weight": float("nan")},
            {"src": "a", "dst": "b", "kind": "k", "weight": True},
            {"src": "a", "dst": "b", "kind": "k", "value": float("inf")},
        ):
            with self.assertRaises(ValueError):
                EdgeView(**kwargs)

        program = ProgramSpec(
            "yield_copy",
            inputs=(("vector", ValueType("vector", 2)),),
            outputs=(("copy", ValueType("vector", 2)),),
            instructions=(
                Instruction(
                    "yield_value",
                    (OperandRef.input("vector"),),
                    ("copy",),
                ),
            ),
            output_map={"copy": OperandRef.temp("copy")},
        )
        result = self.runtime.execute(program, {"vector": [1.0, 2.0]})
        self.assertTrue(np.array_equal(result.outputs["copy"], [1.0, 2.0]))


if __name__ == "__main__":
    unittest.main()
