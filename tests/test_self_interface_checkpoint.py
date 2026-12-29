import copy
import json
import unittest

import numpy as np

from core.self_interface.attributes import ProgramAttributeStore
from core.self_interface.audit import ProgramAuditEntry, ProgramAuditLog
from core.self_interface.capabilities import CapabilityLibrary
from core.self_interface.checkpoint import (
    CHECKPOINT_VERSION,
    checkpoint_self_interface,
    decode_checkpoint_value,
    encode_checkpoint_value,
    restore_self_interface,
)
from core.self_interface.control import (
    InternalControlConfig,
    InternalController,
    OperationReceipt,
)
from core.self_interface.graph import ProgramGraphStore
from core.self_interface.intrinsics import EdgeView, SnapshotView
from core.self_interface.interface import SelfInterface
from core.self_interface.isa import MISSING
from core.self_interface.programs import passive_prediction_program
from core.self_interface.protocol import (
    ActionSpec,
    ChannelSpec,
    ComponentRegistry,
    ComponentSpec,
)
from core.self_interface.residual import ResidualTracker
from core.self_interface.session import ProgramTrigger


class _FakeComponent:
    def __init__(self, spec):
        self._spec = spec
        self.invoked = []
        self.feedback = []

    def spec(self):
        return self._spec

    def read(self, context=None):
        return {"value": 1.0}

    def invoke(self, action, context=None):
        self.invoked.append((action, dict(context or {})))
        return {"done": True}

    def settle(self, feedback):
        self.feedback.append(dict(feedback))


class _Predictor:
    def __init__(self, values):
        self.values = dict(values)

    def predict(self, snapshot, action, *, targets=None, horizon=1):
        if targets is None:
            return dict(self.values)
        return {target: self.values[target] for target in targets}


def _make_interface(
    *, control_mode="shadow", history_capacity=4, with_component=True,
):
    library = CapabilityLibrary()
    registry = ComponentRegistry(capabilities=library) if with_component else None
    if registry is not None:
        spec = ComponentSpec(
            "probe",
            channels=(ChannelSpec("value"),),
            actions=(ActionSpec("noop", cost=0.0),),
        )
        registry.register(_FakeComponent(spec))
    interface = SelfInterface(
        components=registry,
        runtime=library.runtime,
        capabilities=library,
        audit=ProgramAuditLog(capacity=4),
        attributes=ProgramAttributeStore(capacity=4),
        residuals=ResidualTracker(capacity=4, max_pending=4),
        edges=ProgramGraphStore(capacity=4, history_capacity=4),
        control=InternalController(InternalControlConfig(
            mode=control_mode, history_capacity=history_capacity,
        )),
        triggers=(ProgramTrigger("predict", inputs={"action": MISSING}),),
    )
    interface.capabilities.register_program(
        passive_prediction_program("core:0", horizon=2),
        capability_id="predict",
        authority="none",
    )
    return interface, registry


class CheckpointCodecTests(unittest.TestCase):
    def test_codec_roundtrip_preserves_tagged_values(self):
        values = (
            MISSING,
            np.asarray([1.0, 2.0]),
            (1, [2, 3]),
            {"missing": MISSING, "vector": np.asarray([3.0])},
            2.5,
            True,
            None,
            "text",
        )
        for value in values:
            encoded = encode_checkpoint_value(value)
            roundtripped = json.loads(json.dumps(encoded))
            decoded = decode_checkpoint_value(roundtripped)
            if value is MISSING:
                self.assertIs(decoded, MISSING)
            elif isinstance(value, np.ndarray):
                np.testing.assert_array_equal(decoded, value)
            elif isinstance(value, tuple):
                self.assertIsInstance(decoded, tuple)
                self.assertEqual(decoded, value)
            elif isinstance(value, dict):
                self.assertEqual(set(decoded), set(value))
                self.assertIs(decoded["missing"], MISSING)
                np.testing.assert_array_equal(
                    decoded["vector"], value["vector"],
                )
            else:
                self.assertEqual(decoded, value)

        with self.assertRaises(TypeError):
            encode_checkpoint_value(object())
        with self.assertRaises(ValueError):
            encode_checkpoint_value(float("nan"))
        with self.assertRaises(ValueError):
            encode_checkpoint_value(np.asarray([float("inf")]))
        for bad in (
            [1, 2],
            {"unknowntag": 1},
            {"$ndarray": {"shape": [2], "data": [1.0]}},
            {"$map": [[[], 1.0]]},
            {"$list": "bad"},
            {"$tuple": "bad"},
        ):
            with self.assertRaises((ValueError, TypeError)):
                decode_checkpoint_value(bad)


class CheckpointRestoreTests(unittest.TestCase):
    def _populated_interface(self):
        interface, registry = _make_interface(control_mode="shadow")
        snapshot0 = SnapshotView(clock=0, version=0, core={"0": 1.0})
        report = interface.begin_step(
            snapshot0, predictor=_Predictor({"core:0": 2.0}),
        )
        self.assertEqual(report.issued_predictions, 1)
        self.assertEqual(report.committed_attributes, 1)

        control_report = interface.control.run(
            ({
                "clock": 0,
                "state_version": 0,
                "component": "probe",
                "operation": "noop",
                "score": 1.0,
                "params": {},
            },),
            snapshot=snapshot0,
            registry=registry,
        )
        self.assertEqual(control_report.receipts[0].status, "shadow")

        graph_report = interface.edges.commit(
            (),
            ({
                "op": "bind",
                "clock": 0,
                "state_version": 0,
                "src": "2",
                "dst": "0",
                "kind": "association",
                "weight": 1.5,
            },),
            snapshot=snapshot0,
            mode="live",
        )
        self.assertEqual(graph_report.receipts[0].status, "applied")

        interface.audit.append(ProgramAuditEntry(
            clock=7,
            state_version=7,
            capability_id="extra",
            capability_version="1",
            authority="none",
            status="ok",
            cost=0.0,
            fuel_used=0,
            outputs={
                "missing": MISSING,
                "vector": np.asarray([1.0, 2.0]),
                "tuple": (1, 2),
            },
        ))
        return interface

    def test_checkpoint_roundtrip_preserves_state_and_settles_after_restore(self):
        interface1 = self._populated_interface()
        data = interface1.checkpoint()
        self.assertEqual(data["schema_version"], CHECKPOINT_VERSION)
        serialized = json.dumps(data)
        decoded = json.loads(serialized)
        self.assertEqual(checkpoint_self_interface(interface1), data)

        interface2, _ = _make_interface(control_mode="off")
        restore_self_interface(interface2, decoded)
        self.assertEqual(interface2.clock, 0)
        self.assertEqual(interface2.triggers, interface1.triggers)
        self.assertEqual(len(interface2.audit), 2)
        v1_entries = interface1.audit.entries
        v2_entries = interface2.audit.entries
        for left, right in zip(v1_entries, v2_entries):
            self.assertEqual(left.clock, right.clock)
            self.assertEqual(left.capability_id, right.capability_id)
            self.assertEqual(left.status, right.status)
            self.assertEqual(left.cost, right.cost)
        rich = v2_entries[-1].outputs
        self.assertIs(rich["missing"], MISSING)
        np.testing.assert_array_equal(rich["vector"], [1.0, 2.0])
        self.assertIsInstance(rich["tuple"], tuple)
        self.assertEqual(rich["tuple"], (1, 2))

        self.assertEqual(
            interface2.attributes.get("passive", "prediction:core:0"),
            interface1.attributes.get("passive", "prediction:core:0"),
        )
        self.assertEqual(len(interface2.residuals.pending), 1)
        self.assertEqual(
            interface2.residuals.pending[0].target,
            interface1.residuals.pending[0].target,
        )
        self.assertEqual(
            interface2.edges.snapshot_edges(),
            (EdgeView("2", "0", "association", 1.5),),
        )
        self.assertEqual(interface2.edges.receipts, interface1.edges.receipts)
        self.assertEqual(
            interface2.control.receipts, interface1.control.receipts,
        )
        # Control permissions are host-local and never granted by a checkpoint.
        self.assertEqual(interface2.control.mode, "off")

        next_snapshot = SnapshotView(clock=2, version=2, core={"0": 3.0})
        left_reports = interface1.finish_step(next_snapshot)
        right_reports = interface2.finish_step(next_snapshot)
        self.assertEqual(len(left_reports), 1)
        self.assertEqual(len(right_reports), 1)
        self.assertEqual(left_reports[0], right_reports[0])
        self.assertEqual(right_reports[0].status, "settled")
        self.assertAlmostEqual(right_reports[0].error, 1.0)
        self.assertAlmostEqual(right_reports[0].baseline_error, 2.0)
        self.assertAlmostEqual(right_reports[0].gain, 1.0)
        self.assertTrue(right_reports[0].improved)
        self.assertEqual(
            interface2.residuals.snapshot(), interface1.residuals.snapshot(),
        )
        self.assertEqual(
            interface2.attributes.get("passive", "prediction:core:0").status,
            "settled",
        )
        self.assertEqual(interface2.clock, 2)

    def test_checkpoint_restore_validation_and_atomicity(self):
        interface = self._populated_interface()
        base = interface.checkpoint()
        self.assertEqual(
            restore_self_interface(interface, copy.deepcopy(base)), None,
        )

        def bad(mutator):
            data = copy.deepcopy(base)
            mutator(data)
            return data

        mutations = [
            lambda d: d.__setitem__("schema_version", 2),
            lambda d: d["capabilities"].pop("predict"),
            lambda d: d["capabilities"].__setitem__("predict", ["2"]),
            lambda d: d["triggers"].append(copy.deepcopy(d["triggers"][0])),
            lambda d: d["triggers"].__setitem__(0, "bad"),
            lambda d: d["audit"].__setitem__("capacity", 5),
            lambda d: d["audit"]["entries"].append("bad"),
            lambda d: d["attributes"].__setitem__("capacity", 5),
            lambda d: d["attributes"]["entries"].append({
                "layer": "core", "key": "x", "value": 1.0,
                "clock": 0, "status": "pending", "source": "program",
                "count": 1, "confidence": None,
            }),
            lambda d: d["residuals"].__setitem__("capacity", 5),
            lambda d: d["residuals"].__setitem__("max_pending", 5),
            lambda d: d["residuals"].__setitem__("ema_rate", 0.5),
            lambda d: d["residuals"].__setitem__("next_id", 0),
            lambda d: d["residuals"]["error_ema"].__setitem__("x", -1.0),
            lambda d: d["residuals"]["counts"].__setitem__("x", -1),
            lambda d: d["residuals"]["pending"].append("bad"),
            lambda d: d["edges"].__setitem__("capacity", 5),
            lambda d: d["edges"].__setitem__("history_capacity", 5),
            lambda d: d["edges"]["weights"].append({
                "src": "0", "dst": "1", "kind": "k", "weight": float("nan"),
            }),
            lambda d: d["edges"]["blocked"].append({
                "src": "2", "dst": "0", "kind": "association",
            }),
            lambda d: d["edges"]["touched"].append({
                "src": "0", "dst": "1", "kind": "other", "tick": 0,
            }),
            lambda d: d["edges"].__setitem__("sequence", 0),
            lambda d: d["edges"]["receipts"].append("bad"),
            lambda d: d["control"].__setitem__("history_capacity", 5),
            lambda d: d["control"]["receipts"].append("bad"),
            lambda d: d["audit"]["entries"][0].__setitem__("status", "bad"),
            lambda d: d.__setitem__("clock", -1),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                with self.assertRaises((ValueError, TypeError)):
                    restore_self_interface(interface, bad(mutate))
                # Failed restore must leave state unchanged.
                self.assertEqual(interface.checkpoint(), base)

        with self.assertRaises(ValueError):
            restore_self_interface(interface, "not-a-checkpoint")
        with self.assertRaises(ValueError):
            restore_self_interface(interface, {})

        # A valid restore replaces state; a later invalid load keeps it.
        current = interface.checkpoint()
        next_state = copy.deepcopy(current)
        next_state["clock"] = 9
        restore_self_interface(interface, next_state)
        self.assertEqual(interface.clock, 9)
        before_failed = interface.checkpoint()
        broken = copy.deepcopy(next_state)
        broken["schema_version"] = 99
        with self.assertRaises(ValueError):
            interface.load_checkpoint(broken)
        self.assertEqual(interface.checkpoint(), before_failed)

        interface.clock = -1
        with self.assertRaises(ValueError):
            interface.checkpoint()


if __name__ == "__main__":
    unittest.main()
