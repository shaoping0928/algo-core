"""Prediction origins and versioned calls across capability boundaries."""
import unittest

import numpy as np

from core.self_interface.capabilities import CapabilityLibrary
from core.self_interface.control import InternalControlConfig, InternalController
from core.self_interface.interface import SelfInterface
from core.self_interface.intrinsics import SnapshotView
from core.self_interface.isa import (
    Effect, Instruction, OperandRef as Ref, ProgramSpec, ValueType,
)
from core.self_interface.machine import ProgramRuntime, ProgramValidationError
from core.self_interface.protocol import (
    ActionSpec, ComponentAdapter, ComponentRegistry, ComponentSpec,
)
from core.self_interface.session import ProgramTrigger


def _predict(action, name="p"):
    return Instruction("predict", (Ref.const(action),), (name,), {"target": "core:0"})


def _emit(value=Ref.const(7)):
    return Instruction("emit_prediction", (value,), (), {"target": "core:0"})


def _propose(score=Ref.const(1), **kwargs):
    return Instruction("propose_operation", (score,), (), {
        "component": "probe", "operation": "run",
    }, **kwargs)


def _forecast(snapshot, action, **kwargs):
    return {"core:0": 1.0}


def _interface(instructions, leaf=(_emit(),)):
    library = CapabilityLibrary()
    library.register_program(ProgramSpec(
        "leaf", instructions=leaf, max_effect=Effect.EMIT,
    ), version="registered")
    library.register_program(ProgramSpec(
        "main", instructions=instructions, max_depth=1, max_effect=Effect.PROPOSE,
    ), authority="propose_only")
    registry = ComponentRegistry(library)
    registry.register(ComponentAdapter(ComponentSpec(
        "probe", actions=(ActionSpec("run", program="leaf"),),
    )))
    return SelfInterface(
        components=registry, capabilities=library, runtime=library.runtime,
        control=InternalController(InternalControlConfig(mode="live")),
        triggers=(ProgramTrigger("main"),),
    )


def _guarded(bound):
    return (
        _predict(1),
        Instruction("gt", (Ref.temp("p"), Ref.const(0)), ("positive",)),
        Instruction("branch_if", (Ref.temp("positive"),), target="run"),
        Instruction("stop"),
        _propose(label="run") if bound else Instruction(
            "call", params={"capability_id": "leaf"}, label="run",
        ),
    )


class BoundPredictionTests(unittest.TestCase):
    def test_guard_applies_to_direct_and_bound_emissions(self):
        for bound in (False, True):
            for action, reason in ((0, "action_mismatch"), (None, "action_unverified"),
                                   (1, None)):
                with self.subTest(bound=bound, action=action):
                    interface = _interface(_guarded(bound))
                    interface.begin_step(
                        SnapshotView(core={"0": 0}), predictor=_forecast, raise_errors=True,
                    )
                    report, = interface.finish_step(
                        SnapshotView(clock=1, core={"0": 7}), executed_action=action,
                    )
                    self.assertEqual((report.action_id, report.reason), (1, reason))
                    self.assertEqual(report.capability_id, "leaf")
                    self.assertEqual(report.capability_version, "registered")
                    if reason:
                        self.assertEqual(report.status, "cancelled")
                        self.assertIsNone(report.gain)
                        self.assertFalse(interface.residuals.attribution_snapshot())
                    else:
                        self.assertEqual((report.status, report.gain), ("settled", 7))

    def test_selected_score_carries_its_own_action_by_both_execution_paths(self):
        interface = _interface((
            _predict("left"), _propose(Ref.temp("p")),
            _predict(0), Instruction("add", (Ref.temp("p"), Ref.const(1)), ("score",)),
            _propose(Ref.temp("score")), _emit(),
        ))
        snapshot = SnapshotView()
        step = interface.begin_step(snapshot, predictor=_forecast, raise_errors=True)
        self.assertEqual([p.action_id for p in interface.residuals.pending], [None, 0])
        self.assertEqual([p.get("action_id") for p in step.staged_proposals], ["left", 0])
        # The controller can also execute the binding without a SelfInterface.
        report = interface.control.run(
            step.staged_proposals, snapshot=snapshot, registry=interface.components,
        )
        receipt, = report.receipts
        self.assertEqual(receipt.proposal_index, 1)
        self.assertEqual(receipt.params, {})
        result, = report.action_results
        self.assertEqual(result.staged_predictions[0]["action_id"], 0)

    def test_mixed_actions_fail_without_publishing_partial_predictions(self):
        for bound in (False, True):
            with self.subTest(bound=bound):
                interface = _interface(
                    _guarded(bound), leaf=(_emit(), _predict(0), _emit(Ref.temp("p"))),
                )
                step = interface.begin_step(SnapshotView(), predictor=_forecast)
                self.assertEqual(step.issued_predictions, 0)
                self.assertFalse(interface.residuals.pending)
                if bound:
                    receipt, = step.control_report.receipts
                    self.assertEqual(receipt.status, "failed")
                    self.assertIn("mixed", receipt.error)
                else:
                    self.assertIn("mixed", step.failures[0][1])

    def test_numpy_scalar_scores_keep_action_and_reject_boolean_or_nonfinite(self):
        scalar = ValueType("scalar")
        for value in (np.float32(1), np.float64(1), np.int64(1)):
            with self.subTest(value=type(value)):
                interface = _interface((_predict("left"), _propose(Ref.temp("p"))))
                step = interface.begin_step(
                    SnapshotView(), predictor=lambda *a, **kw: {"core:0": value},
                    raise_errors=True,
                )
                self.assertIs(type(step.staged_proposals[0]["score"]), float)
                self.assertEqual(interface.residuals.pending[0].action_id, "left")
        for value in (True, np.bool_(True), np.float32(np.nan), np.float64(np.inf)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                scalar.coerce(value)

    def test_mixed_or_unsupported_proposal_origin_cannot_start_an_operation(self):
        for other in ("1", True):
            with self.subTest(other=other):
                interface = _interface((
                    _predict(1, "a"), _predict(other, "b"),
                    Instruction("add", (Ref.temp("a"), Ref.temp("b")), ("score",)),
                    _propose(Ref.temp("score")),
                ))
                step = interface.begin_step(SnapshotView(), predictor=_forecast)
                self.assertIsNone(step.control_report)
                self.assertIn("action IDs", step.failures[0][1])
                self.assertFalse(interface.residuals.pending)


class ValidatedCallTests(unittest.TestCase):
    def test_resolve_each_requested_version_once_per_execution(self):
        lookups = []
        child = ProgramSpec("leaf", instructions=(_emit(),), max_effect=Effect.EMIT)

        def resolve(name, version):
            lookups.append((name, version))
            return child, version or str(len(lookups))

        latest = Instruction("call", params={"capability_id": "leaf"})
        exact = Instruction("call", params={"capability_id": "leaf", "version": "first"})
        caller = ProgramSpec(
            "caller", instructions=(latest, exact, latest), max_depth=1,
            max_effect=Effect.EMIT,
        )
        result = ProgramRuntime().execute(caller, call_resolver=resolve)
        self.assertEqual(lookups, [("leaf", None), ("leaf", "first")])
        self.assertEqual(
            [p["capability_version"] for p in result.staged_predictions],
            ["1", "first", "1"],
        )

    def test_registering_new_child_in_predictor_cannot_raise_caller_authority(self):
        library = CapabilityLibrary()
        library.register_program(ProgramSpec(
            "child", instructions=(Instruction("stop"),),
        ), version="old")
        library.register_program(ProgramSpec(
            "caller", instructions=(
                _predict(0), Instruction("call", params={"capability_id": "child"}),
            ), max_depth=1, max_effect=Effect.READ,
        ))

        def register(*args, **kwargs):
            library.register_program(ProgramSpec(
                "child", instructions=(_propose(),), max_effect=Effect.PROPOSE,
            ), version="new", authority="propose_only")
            return _forecast(*args, **kwargs)

        result = library.execute("caller", predictor=register)
        self.assertFalse(result.staged_proposals)
        with self.assertRaisesRegex(ProgramValidationError, "effect"):
            library.execute("caller", predictor=_forecast)

    def test_nested_calls_pin_program_and_registered_version_for_one_execution(self):
        library = CapabilityLibrary()
        library.register_program(ProgramSpec(
            "leaf", instructions=(_emit(),), max_effect=Effect.EMIT,
        ), version="old")
        call = Instruction("call", params={"capability_id": "leaf"})
        library.register_program(ProgramSpec(
            "middle", instructions=(call,), max_depth=1, max_effect=Effect.EMIT,
        ))
        library.register_program(ProgramSpec(
            "caller", instructions=(
                call, _predict(0), Instruction("call", params={"capability_id": "middle"}),
            ), max_depth=2, max_effect=Effect.EMIT,
        ))

        def replace(*args, **kwargs):
            library.unregister("leaf", "old")
            library.register_program(ProgramSpec(
                "leaf", instructions=(_emit(Ref.const(8)),), max_effect=Effect.EMIT,
            ), version="new")
            return _forecast(*args, **kwargs)

        for predictor, expected in ((replace, ("old", 7)), (_forecast, ("new", 8))):
            result = library.execute("caller", predictor=predictor)
            self.assertEqual([
                (p["capability_version"], p["value"]) for p in result.staged_predictions
            ], [expected, expected])
