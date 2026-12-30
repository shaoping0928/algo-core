"""Prediction and operation provenance through ISA control and data flow."""
import unittest

import numpy as np

from core.self_interface.capabilities import CapabilityLibrary
from core.self_interface.interface import SelfInterface
from core.self_interface.intrinsics import SnapshotView
from core.self_interface.isa import (
    MISSING, Effect, Instruction, OperandRef as Ref, ProgramSpec, ValueType,
)
from core.self_interface.machine import (
    ProgramError, ProgramRuntime, ProgramValidationError,
)
from core.self_interface.programs import passive_prediction_program
from core.self_interface.session import ProgramTrigger


def _predict(action, name):
    return Instruction("predict", (Ref.const(action),), (name,), {"target": "core:0"})


def _emit(name, target="core:0"):
    return Instruction("emit_prediction", (Ref.temp(name),), (), {"target": target})


def _fixed_prediction(snapshot, action, *, targets, horizon):
    # Equal numeric results must not imply equal actions.
    return {key: 1.0 for key in targets}


class PredictionOriginTests(unittest.TestCase):
    def test_select_constants_inherit_condition_and_wrong_action_gets_no_credit(self):
        program = ProgramSpec("conditional", instructions=(
            _predict(1, "p"),
            Instruction("gt", (Ref.temp("p"), Ref.const(0)), ("cond",)),
            Instruction("select", (Ref.temp("cond"), Ref.const(42), Ref.const(-1)), ("x",)),
            _emit("x"),
        ), max_effect=Effect.EMIT)
        interface = SelfInterface(triggers=(ProgramTrigger("conditional"),))
        interface.capabilities.register_program(program)
        interface.begin_step(SnapshotView(), predictor=_fixed_prediction, raise_errors=True)
        report, = interface.finish_step(
            SnapshotView(clock=1, version=1, core={"0": 42}), executed_action=0,
        )
        self.assertEqual((report.action_id, report.reason), (1, "action_mismatch"))
        self.assertFalse(interface.residuals.attribution_snapshot())

    def test_branch_marks_both_assigned_and_skipped_values_until_rejoin(self):
        program = ProgramSpec("skip", instructions=(
            _predict(1, "p"),
            Instruction("gt", (Ref.temp("p"), Ref.const(0)), ("cond",)),
            Instruction("const", (), ("x",), {"value": 42}),
            Instruction("branch_if", (Ref.temp("cond"),), target="join"),
            Instruction("const", (), ("x",), {"value": -1}),
            Instruction("emit_prediction", (Ref.temp("x"),), (), {"target": "core:0"},
                        label="join"),
            _predict(0, "independent"), _emit("independent"),
        ), max_effect=Effect.EMIT)
        for predicted, expected in ((1, 42), (-1, -1)):
            def forecast(*args, **kwargs):
                return {"core:0": predicted}

            result = ProgramRuntime().execute(program, predictor=forecast)
            self.assertEqual(
                [(p["action_id"], p["value"]) for p in result.staged_predictions],
                [(1, expected), (0, predicted)],
            )

    def test_guard_reaches_nested_emission_and_returned_constant_only_on_branch(self):
        library = CapabilityLibrary()
        library.register_program(ProgramSpec(
            "leaf", instructions=(
                Instruction("emit_prediction", (Ref.const(5),), (), {"target": "core:0"}),
            ), outputs=(("x", ValueType("integer")),),
            output_map={"x": Ref.const(3)}, max_effect=Effect.EMIT,
        ))
        library.register_program(ProgramSpec(
            "parent", instructions=(
                _predict(1, "p"),
                Instruction("gt", (Ref.temp("p"), Ref.const(0)), ("cond",)),
                Instruction("branch_if", (Ref.temp("cond"),), target="enter"),
                Instruction("const", (), ("x",), {"value": 2}),
                Instruction("jump", target="join"),
                Instruction("call", (), ("x",), {"capability_id": "leaf"}, label="enter"),
                Instruction("copy", (Ref.temp("x"),), ("out",), label="join"),
                _emit("out"), _predict(0, "z"), _emit("z"),
            ), max_depth=1, max_effect=Effect.EMIT,
        ))
        result = library.execute("parent", predictor=_fixed_prediction)
        self.assertEqual(
            [(p["capability_id"], p["action_id"]) for p in result.staged_predictions],
            [("leaf", 1), ("parent", 1), ("parent", 0)],
        )

    def test_loop_guard_tracks_repeated_body_and_releases_after_exit(self):
        program = ProgramSpec("loop", instructions=(
            Instruction("emit_prediction", (Ref.const(3),), (), {"target": "core:0"},
                        label="start"),
            _predict(1, "p"),
            Instruction("gt", (Ref.temp("p"), Ref.const(0)), ("cond",)),
            Instruction("loop_bounded", (Ref.temp("cond"),), (), {"max_iterations": 2},
                        target="start"),
            _predict(0, "independent"), _emit("independent"),
        ), max_effect=Effect.EMIT)
        values = iter((1, -1, 0))
        result = ProgramRuntime().execute(
            program, predictor=lambda *a, **k: {"core:0": next(values)},
        )
        self.assertEqual([row["action_id"] for row in result.staged_predictions], [None, 1, 0])

    def test_guard_and_different_prediction_action_are_ambiguous(self):
        program = ProgramSpec("mixed", instructions=(
            _predict(1, "p"),
            Instruction("gt", (Ref.temp("p"), Ref.const(0)), ("cond",)),
            _predict(0, "x"),
            Instruction("branch_if", (Ref.temp("cond"),), target="emit"),
            Instruction("stop"),
            Instruction("emit_prediction", (Ref.temp("x"),), (), {"target": "core:0"},
                        label="emit"),
        ), max_effect=Effect.EMIT)
        with self.assertRaisesRegex(ProgramError, "mixed"):
            ProgramRuntime().execute(program, predictor=_fixed_prediction)

    def test_two_heads_for_executed_action_settle_against_same_fact(self):
        interface = SelfInterface()
        for head in ("hold", "trend"):
            spec = interface.capabilities.register_program(
                passive_prediction_program("core:0", head=head)
            )
            interface.register_trigger(ProgramTrigger(
                spec.capability_id, inputs={"action": 0},
            ))

        def forecast(snapshot, action, *, targets, horizon, head):
            self.assertEqual((action, targets, horizon), (0, ("core:0",), 1))
            return {"core:0": snapshot.core["0"] + {"hold": 0, "trend": 2}[head]}

        step = interface.begin_step(
            SnapshotView(core={"0": 1.0}), predictor=forecast, raise_errors=True,
        )
        self.assertEqual(step.issued_predictions, 2)
        self.assertEqual(len(interface.attributes), 2)
        reports = interface.finish_step(
            SnapshotView(clock=1, version=1, core={"0": 3.0}), executed_action=0,
        )
        self.assertEqual([row.error for row in reports], [2.0, 0.0])
        self.assertEqual(len(interface.residuals.attribution_snapshot()), 2)

    def test_invalid_head_rejected_at_construction_and_validation(self):
        for head in ("", "  ", 0, False):
            with self.subTest(head=head):
                with self.assertRaisesRegex(ValueError, "head"):
                    passive_prediction_program("core:0", head=head)
                with self.assertRaisesRegex(ProgramValidationError, "head"):
                    ProgramRuntime().validate(ProgramSpec(
                        "bad_head", instructions=(
                            Instruction("predict", (Ref.const(0),), (), {"head": head}),
                        ), max_effect=Effect.READ,
                    ))

    def test_predictions_follow_data_flow_and_overwrite(self):
        program = ProgramSpec(
            "flow",
            instructions=(
                _predict(np.int64(0), "a"), _predict("turn", "b"),
                Instruction("add", (Ref.temp("a"), Ref.const(2)), ("shifted",)),
                Instruction("copy", (Ref.temp("b"),), ("second",)),
                Instruction("select", (
                    Ref.const(False), Ref.temp("b"), Ref.temp("a"),
                ), ("chosen",)),
                _emit("shifted"), _emit("second"), _emit("chosen"),
                Instruction("const", (), ("b",), {"value": 4.0}),
                _emit("b"), _predict(MISSING, "a"), _emit("a"),
            ),
            max_effect=Effect.EMIT,
        )
        result = ProgramRuntime().execute(program, predictor=_fixed_prediction)
        self.assertEqual(
            [row["action_id"] for row in result.staged_predictions],
            [0, "turn", 0, None, None],
        )
        self.assertIs(type(result.staged_predictions[0]["action_id"]), int)

    def test_mixed_actions_and_unsupported_ids_cannot_issue(self):
        runtime = ProgramRuntime()
        for action in ("", True, False, 1.5, ["x"]):
            with self.subTest(action=action):
                runtime.execute(ProgramSpec(
                    "read", instructions=(_predict(action, "p"),),
                    max_effect=Effect.READ,
                ), predictor=_fixed_prediction)
                with self.assertRaisesRegex(ProgramError, "action IDs"):
                    runtime.execute(ProgramSpec(
                        "emit", instructions=(_predict(action, "p"), _emit("p")),
                        max_effect=Effect.EMIT,
                    ), predictor=_fixed_prediction)
        for other in (1, "0"):
            with self.assertRaisesRegex(ProgramError, "mixed"):
                runtime.execute(ProgramSpec(
                    "mix", instructions=(
                        _predict(0, "a"), _predict(other, "b"),
                        Instruction("add", (Ref.temp("a"), Ref.temp("b")), ("a",)),
                        _emit("a"),
                    ), max_effect=Effect.EMIT,
                ), predictor=_fixed_prediction)

    def test_nested_emitter_uses_registered_versions_and_forwards_origins(self):
        library = CapabilityLibrary()
        leaf = ProgramSpec(
            "leaf_program", version="embedded",
            inputs=(("x", ValueType("any")),),
            outputs=(("pred", ValueType("any")),),
            instructions=(
                Instruction("emit_prediction", (Ref.input("x"),), (), {"target": "core:1"}),
                _predict("right", "pred"),
            ),
            max_effect=Effect.EMIT,
        )
        for version in ("first", "latest"):
            library.register_program(leaf, capability_id="leaf", version=version)
        library.register_program(ProgramSpec(
            "caller_program",
            instructions=(
                _predict(0, "x"),
                Instruction("call", (Ref.temp("x"),), ("p",), {"capability_id": "leaf"}),
                Instruction("call", (Ref.temp("x"),), ("q",), {
                    "capability_id": "leaf", "version": "first",
                }),
                _emit("p"),
            ),
            max_depth=1, max_effect=Effect.EMIT,
        ), capability_id="main", version="registered")
        result = library.execute("main", predictor=_fixed_prediction)
        self.assertEqual([
            (row["capability_id"], row["capability_version"], row["action_id"])
            for row in result.staged_predictions
        ], [("leaf", "latest", 0), ("leaf", "first", 0), ("main", "registered", "right")])

    def test_operation_and_graph_sources_belong_to_issuer(self):
        library = CapabilityLibrary()
        edge = (Ref.key("from"), Ref.key("to"), Ref.key("type"))
        library.register_program(ProgramSpec(
            "issue",
            instructions=(
                Instruction("propose_operation", (Ref.const(1.0),), (), {
                    "component": "memory", "operation": "write",
                }),
                Instruction("edge_update", (*edge, Ref.const(1.0))),
                Instruction("bind_edge", (*edge, Ref.const(1.0))),
                Instruction("unbind_edge", edge),
            ), max_effect=Effect.PROPOSE,
        ), capability_id="issuer", version="v2", authority="propose_only")
        library.register_program(ProgramSpec(
            "call_issuer", instructions=(
                Instruction("call", (), (), {"capability_id": "issuer"}),
            ), max_depth=1, max_effect=Effect.PROPOSE,
        ), authority="propose_only")
        result = library.execute("call_issuer")
        rows = result.staged_proposals + result.staged_edge_updates + result.staged_graph_edits
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["capability_id"], "issuer")
            self.assertEqual(row["capability_version"], "v2")

    def test_targets_checked_for_static_and_mapping_emissions(self):
        runtime = ProgramRuntime()
        for target in ("bad", "other:0", "self:", "attr:bad key"):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    passive_prediction_program(target)
                with self.assertRaises(ProgramValidationError):
                    runtime.validate(ProgramSpec(
                        "static", instructions=(_predict(1, "x"), _emit("x", target)),
                        max_effect=Effect.EMIT,
                    ))
        fanout = ProgramSpec(
            "fanout",
            instructions=(
                Instruction("predict", (Ref.const(1),), ("p",)),
                Instruction("emit_prediction", (Ref.temp("p"),)),
            ), max_effect=Effect.EMIT,
        )
        for invalid in ({"bad": 1}, {"core:1": []}, {"core:1": {"x": 1}}):
            with self.subTest(invalid=invalid), self.assertRaises(ProgramError):
                runtime.execute(fanout, predictor=lambda *a, **k: {"core:0": 0, **invalid})
        result = runtime.execute(
            fanout, predictor=lambda *a, **k: {"core:0": np.float32(0), "residual:core:0": 1},
        )
        self.assertEqual([p["action_id"] for p in result.staged_predictions], [1, 1])

    def test_callback_cannot_mutate_snapshot_or_earlier_result(self):
        snapshot = SnapshotView(clock=7, core={"0": np.array([3.0])})
        shared = np.zeros(1)
        seen = []

        def predict(view, action, **kwargs):
            seen.append((view.clock, float(view.core["0"][0])))
            view.clock = 99
            view.core["0"][0] = 7.0
            shared[0] = action
            return {"core:0": shared}

        result = ProgramRuntime().execute(ProgramSpec(
            "independent",
            instructions=(_predict(1, "a"), _predict(2, "b"), _emit("a"), _emit("b")),
            max_effect=Effect.EMIT,
        ), snapshot=snapshot, predictor=predict)
        self.assertEqual(seen, [(7, 3.0), (7, 3.0)])
        self.assertEqual(snapshot.clock, 7)
        self.assertEqual(snapshot.core["0"][0], 3.0)
        self.assertEqual([p["value"][0] for p in result.staged_predictions], [1.0, 2.0])
