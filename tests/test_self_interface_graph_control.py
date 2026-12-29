import unittest

import numpy as np

from core.arch import SystemConfig, build_search_system
from core.arch.types import State
from core.self_interface.adapters import build_snapshot_view
from core.self_interface.control import InternalControlConfig, InternalController
from core.self_interface.graph import (
    GraphCommitReport,
    GraphEditReceipt,
    ProgramGraphStore,
)
from core.self_interface.intrinsics import EdgeView, SnapshotView
from core.self_interface.interface import SelfInterface, SelfInterfaceConfig
from core.self_interface.isa import Effect, Instruction, OperandRef, ProgramSpec, ValueType
from core.self_interface.session import ProgramTrigger
from tests.test_stage_recall import Stream


def _update(src, dst, kind, delta, previous, candidate, *, clock=0, version=0):
    return {
        "clock": clock,
        "state_version": version,
        "src": src,
        "dst": dst,
        "kind": kind,
        "delta": delta,
        "previous_weight": previous,
        "candidate_weight": candidate,
    }


def _edit(op, src, dst, kind, *, weight=None, clock=0, version=0):
    record = {
        "op": op,
        "clock": clock,
        "state_version": version,
        "src": src,
        "dst": dst,
        "kind": kind,
    }
    if weight is not None:
        record["weight"] = weight
    return record


def _bind_program():
    return ProgramSpec(
        "bind_one",
        outputs=(("ok", ValueType("scalar")),),
        instructions=(
            Instruction(
                "bind_edge",
                (
                    OperandRef.key("0"),
                    OperandRef.key("1"),
                    OperandRef.key("association"),
                    OperandRef.const(0.75),
                ),
                ("ok",),
            ),
        ),
        output_map={"ok": OperandRef.temp("ok")},
        max_effect=Effect.PROPOSE,
        max_fuel=4,
    )


class ProgramGraphStoreTests(unittest.TestCase):
    def test_commit_modes_update_bind_unbind_and_snapshot_merge(self):
        base = (
            EdgeView("0", "1", "association", 1.0),
            EdgeView("1", "2", "association", 0.5),
        )
        snapshot = SnapshotView(clock=0, version=0, edges=base)
        updates = (_update("0", "1", "association", 0.5, 1.0, 1.5),)
        edits = (
            _edit("bind", "2", "0", "association", weight=2.0),
            _edit("unbind", "1", "2", "association"),
        )
        store = ProgramGraphStore(capacity=4, history_capacity=2)

        off = store.commit(
            updates, edits, snapshot=snapshot, mode="off",
        )
        self.assertEqual(off.mode, "off")
        self.assertEqual(off.considered, 3)
        self.assertEqual(off.receipts, ())
        self.assertEqual(len(store), 0)
        self.assertEqual(store.receipts, ())

        shadow = store.commit(
            updates, edits, snapshot=snapshot, mode="shadow",
        )
        self.assertEqual(shadow.mode, "shadow")
        self.assertEqual(len(shadow.receipts), 3)
        self.assertEqual(
            [receipt.status for receipt in shadow.receipts],
            ["shadow", "shadow", "shadow"],
        )
        self.assertEqual(
            [(receipt.op, receipt.weight) for receipt in shadow.receipts],
            [("update", 1.5), ("bind", 2.0), ("unbind", None)],
        )
        self.assertEqual(len(store), 0)
        self.assertEqual(len(store.receipts), 2)
        self.assertEqual(store.latest.op, "unbind")
        self.assertEqual(len(store.snapshot_edges(base)), 2)

        live = store.commit(
            updates, edits, snapshot=snapshot, mode="live",
        )
        self.assertEqual(
            [receipt.status for receipt in live.receipts],
            ["applied", "applied", "applied"],
        )
        self.assertEqual(len(store), 3)
        merged = store.snapshot_edges(base)
        self.assertEqual(
            [(edge.src, edge.dst, edge.kind, edge.weight) for edge in merged],
            [
                ("2", "0", "association", 2.0),
                ("0", "1", "association", 1.5),
            ],
        )
        self.assertEqual(store.latest.status, "applied")

        # Rebinding a blocked key clears the tombstone; unbinding removes it.
        rebound = store.commit(
            (),
            (_edit("bind", "1", "2", "association", weight=0.75),),
            snapshot=snapshot, mode="live",
        )
        self.assertEqual(rebound.receipts[0].status, "applied")
        self.assertIn(
            ("1", "2", "association"),
            {
                (edge.src, edge.dst, edge.kind)
                for edge in store.snapshot_edges(base)
            },
        )
        store.commit(
            (),
            (_edit("unbind", "1", "2", "association"),),
            snapshot=snapshot, mode="live",
        )
        self.assertNotIn(
            ("1", "2", "association"),
            {
                (edge.src, edge.dst, edge.kind)
                for edge in store.snapshot_edges(base)
            },
        )
        store.clear_edges()
        self.assertEqual(len(store), 0)
        store.clear_receipts()
        self.assertEqual(store.receipts, ())
        store.reset()

    def test_rejections_limits_capacity_and_validation(self):
        snapshot = SnapshotView(clock=2, version=3)
        store = ProgramGraphStore(capacity=2, history_capacity=8)
        report = store.commit(
            (_update("0", "1", "k", 1.0, None, 1.0, clock=1),),
            (
                _edit("bind", "bad key", "1", "k", weight=1.0,
                      clock=2, version=3),
                _edit("bind", "0", "1", "k", weight=1.0,
                      clock=2, version=3),
                _edit("bind", "1", "2", "k", weight=2.0,
                      clock=2, version=3),
            ),
            snapshot=snapshot,
            mode="live",
            max_edits=1,
        )
        reasons = [receipt.reason for receipt in report.receipts]
        self.assertEqual(
            reasons,
            ["stale_snapshot", "invalid_key", None, "step_capacity"],
        )
        self.assertEqual(report.receipts[2].status, "applied")
        self.assertEqual(report.receipts[2].op, "bind")
        self.assertEqual(len(store), 1)

        # Capacity evicts the oldest-touched entry deterministically.
        store.commit(
            (),
            (_edit("bind", "1", "2", "k", weight=2.0,
                   clock=2, version=3),),
            snapshot=snapshot, mode="live",
        )
        store.commit(
            (),
            (_edit("bind", "2", "3", "k", weight=3.0,
                   clock=2, version=3),),
            snapshot=snapshot, mode="live",
        )
        self.assertEqual(len(store), 2)
        keys = [
            (edge.src, edge.dst) for edge in store.snapshot_edges()
        ]
        self.assertEqual(keys, [("2", "3"), ("1", "2")])

        with self.assertRaises(TypeError):
            store.commit(
                "bad", snapshot=snapshot, mode="live",
            )
        with self.assertRaises(TypeError):
            store.commit(
                "bad", (), snapshot=snapshot, mode="live",
            )
        with self.assertRaises(TypeError):
            store.commit(
                (_update("0", "1", "k", 1.0, None, 1.0), "bad"),
                snapshot=snapshot, mode="live",
            )
        with self.assertRaises(TypeError):
            store.commit(
                (), (object(),), snapshot=snapshot, mode="live",
            )
        with self.assertRaises(ValueError):
            store.commit(
                (), (_edit("bad", "0", "1", "k"),),
                snapshot=snapshot, mode="live",
            )
        with self.assertRaises(ValueError):
            store.commit(
                (), (_edit("bind", "0", "1", "k"),),
                snapshot=snapshot, mode="live",
            )
        with self.assertRaises(ValueError):
            store.commit(
                (_update("0", "1", "k", 1.0, None, float("nan")),),
                snapshot=snapshot, mode="live",
            )
        with self.assertRaises(ValueError):
            store.commit((), snapshot=snapshot, mode="bad")
        with self.assertRaises(ValueError):
            store.commit((), snapshot=snapshot, mode="live", max_edits=0)
        with self.assertRaises(TypeError):
            store.commit((), snapshot=object(), mode="live")
        with self.assertRaises(ValueError):
            ProgramGraphStore(capacity=0)
        with self.assertRaises(ValueError):
            ProgramGraphStore(history_capacity=0)

        for args, kwargs in (
            ((0, 0, "bad", "0", "1", "k", "live", "applied"), {}),
            ((0, 0, "bind", "0", "1", "k", "off", "applied"), {}),
            ((0, 0, "bind", "0", "1", "k", "live", "bad"), {}),
            ((0, 0, "bind", "0", "1", "k", "live", "rejected"), {}),
            ((0, 0, "bind", "0", "1", "k", "live", "applied", 1.0, "x"), {}),
            ((0, 0, "bind", "0", "1", "k", "live", "applied", None), {}),
            ((0, 0, "unbind", "0", "1", "k", "live", "applied", 1.0), {}),
        ):
            with self.assertRaises((ValueError, TypeError)):
                GraphEditReceipt(*args, **kwargs)
        with self.assertRaises(ValueError):
            GraphCommitReport("off", considered=-1)
        with self.assertRaises(ValueError):
            GraphCommitReport("bad")
        with self.assertRaises(TypeError):
            GraphCommitReport("live", receipts=(object(),))

    def test_snapshot_adapter_merges_program_edges_and_caps(self):
        base = (EdgeView("0", "1", "association", 1.0),)
        store = ProgramGraphStore(capacity=4)
        snapshot = SnapshotView(clock=0, version=0, edges=base)
        store.commit(
            (),
            (_edit("bind", "0", "2", "association", weight=3.0),),
            snapshot=snapshot, mode="live",
        )
        view = build_snapshot_view(
            State(np.asarray([1.0])),
            clock=1,
            version=1,
            edges=base,
            program_edges=store,
            max_edges=5,
        )
        self.assertEqual(
            [(edge.src, edge.dst, edge.weight) for edge in view.edges],
            [("0", "2", 3.0), ("0", "1", 1.0)],
        )
        capped = build_snapshot_view(
            State(np.asarray([1.0])),
            clock=1,
            version=1,
            edges=base,
            program_edges=store,
            max_edges=1,
        )
        self.assertEqual(len(capped.edges), 1)
        self.assertEqual(capped.edges[0].weight, 3.0)
        with self.assertRaises(TypeError):
            build_snapshot_view(
                State(np.asarray([1.0])), program_edges=object(),
            )

    def test_begin_step_graph_control_modes_and_loop_integration(self):
        def make_interface(mode):
            interface = SelfInterface(
                control=InternalController(InternalControlConfig(mode=mode)),
                triggers=(ProgramTrigger("binder"),),
            )
            interface.capabilities.register_program(
                _bind_program(),
                capability_id="binder",
                authority="propose_only",
            )
            return interface

        snapshot = SnapshotView(clock=0, version=0)
        off = make_interface("off")
        off_report = off.begin_step(snapshot)
        self.assertEqual(len(off_report.staged_graph_edits), 1)
        self.assertIsNone(off_report.graph_report)
        self.assertEqual(len(off.edges), 0)
        self.assertEqual(off.edges.receipts, ())

        shadow = make_interface("shadow")
        shadow_report = shadow.begin_step(snapshot)
        self.assertEqual(shadow_report.graph_report.mode, "shadow")
        self.assertEqual(
            [r.status for r in shadow_report.graph_report.receipts],
            ["shadow"],
        )
        self.assertEqual(len(shadow.edges), 0)
        self.assertEqual(len(shadow.edges.receipts), 1)

        live = make_interface("live")
        live_report = live.begin_step(snapshot)
        self.assertEqual(live_report.graph_report.mode, "live")
        self.assertEqual(
            [r.status for r in live_report.graph_report.receipts],
            ["applied"],
        )
        self.assertEqual(len(live.edges), 1)
        self.assertEqual(
            live.edges.snapshot_edges(),
            (EdgeView("0", "1", "association", 0.75),),
        )
        live.reset_runtime_state()
        self.assertEqual(len(live.edges), 0)
        self.assertEqual(live.edges.receipts, ())
        self.assertEqual(live.control.mode, "live")

        for kwargs in (
            {"edge_capacity": 0},
            {"edge_receipt_capacity": 0},
            {"max_graph_edits_per_step": 0},
        ):
            with self.assertRaises(ValueError):
                SelfInterfaceConfig(**kwargs)
        with self.assertRaises(TypeError):
            SelfInterface(edges=object())
        with self.assertRaises(ValueError):
            SelfInterface(max_graph_edits_per_step=0)

        system = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=2, steps_per_round=2,
                         horizon=1, epsilon=0.0),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
            self_interface=SelfInterfaceConfig(
                components=True,
                internal_control=InternalControlConfig(mode="live"),
                program_triggers=(ProgramTrigger("binder"),),
                edge_capacity=16,
                max_graph_edits_per_step=2,
            ),
        )
        system.self_interface.capabilities.register_program(
            _bind_program(),
            capability_id="binder",
            authority="propose_only",
        )
        rows = system.collect_round(2)
        self.assertEqual(len(rows), 2)
        for row in rows:
            summary = row.info["self_interface"]
            self.assertEqual(summary["graph_applied"], 1)
            self.assertEqual(summary["graph_receipts"], 1)
        self.assertEqual(len(system.self_interface.edges), 1)
        env = Stream(system.config.seed)
        state = system.state(env.reset(), np.zeros(0, dtype=float))
        view = system.build_self_snapshot(state, clock=3, version=3)
        self.assertTrue(any(
            edge.src == "0"
            and edge.dst == "1"
            and edge.kind == "association"
            and abs(edge.weight - 0.75) < 1e-12
            for edge in view.edges
        ))
        system.reset_run_state()
        self.assertEqual(len(system.self_interface.edges), 0)
        self.assertEqual(system.self_interface.edges.receipts, ())


if __name__ == "__main__":
    unittest.main()
