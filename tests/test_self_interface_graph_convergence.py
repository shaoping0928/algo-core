import json
import unittest

import numpy as np

from core.arch import EdgeBank, SystemConfig, build_search_system
from core.arch.types import State
from core.self_interface.control import InternalControlConfig
from core.self_interface.graph import ProgramGraphStore
from core.self_interface.intrinsics import SnapshotView
from core.self_interface.interface import SelfInterfaceConfig
from core.self_interface.isa import Effect, Instruction, OperandRef, ProgramSpec, ValueType
from core.self_interface.session import ProgramTrigger
from tests.test_stage_recall import Stream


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


def _bind_edit(src, dst, kind, weight, *, clock=0, version=0):
    return {
        "op": "bind",
        "clock": clock,
        "state_version": version,
        "src": src,
        "dst": dst,
        "kind": kind,
        "weight": weight,
    }


def _unbind_edit(src, dst, kind, *, clock=0, version=0):
    return {
        "op": "unbind",
        "clock": clock,
        "state_version": version,
        "src": src,
        "dst": dst,
        "kind": kind,
    }


def _update(src, dst, kind, candidate, *, clock=0, version=0):
    return {
        "clock": clock,
        "state_version": version,
        "src": src,
        "dst": dst,
        "kind": kind,
        "delta": candidate,
        "previous_weight": None,
        "candidate_weight": candidate,
    }


class EdgeBankExplicitTests(unittest.TestCase):
    def test_explicit_override_block_restore_and_reset(self):
        bank = EdgeBank()
        bank.observe_association(0, 1, amount=2)
        original = bank.edges_of("association", source=0, target=1)[0]
        self.assertAlmostEqual(original.weight, 2.0 / 3.0)
        self.assertEqual(original.support, 2)

        overridden = bank.set_explicit_edge(0, 1, "association", -0.9)
        self.assertIs(overridden, original)
        self.assertEqual(overridden.sign, -1)
        self.assertAlmostEqual(overridden.fixed_weight, 0.9)
        self.assertAlmostEqual(overridden.weight, 0.9)
        self.assertEqual(overridden.uncertainty, 0.0)
        self.assertEqual(overridden.support, 2)

        created = bank.set_explicit_edge(0, 2, "association", 1.5)
        self.assertTrue(created.program_created)
        self.assertEqual(created.sign, 1)
        self.assertAlmostEqual(created.weight, 1.5)
        self.assertEqual(len(bank.edges_of("association")), 2)
        directed = list(bank.directed_links())
        self.assertEqual(len(directed), 4)  # associations are symmetric

        self.assertTrue(bank.clear_explicit_edge(0, 1, "association"))
        self.assertIsNone(bank.edges_of(
            "association", source=0, target=1,
        )[0].fixed_weight)
        self.assertAlmostEqual(
            bank.edges_of("association", source=0, target=1)[0].weight,
            2.0 / 3.0,
        )
        self.assertEqual(
            bank.edges_of("association", source=0, target=1)[0].sign, 1,
        )
        self.assertTrue(bank.clear_explicit_edge(0, 2, "association"))
        self.assertFalse(bank.edges_of(
            "association", source=0, target=2,
        ))
        self.assertFalse(bank.clear_explicit_edge(0, 2, "association"))

        self.assertTrue(bank.block_explicit_edge(0, 1, "association"))
        self.assertFalse(bank.block_explicit_edge(0, 1, "association"))
        self.assertEqual(
            bank.edges_of("association", source=0, target=1), [],
        )
        self.assertEqual(bank.summary()["blocked"], 1)
        hidden = bank.observe_association(0, 1)
        self.assertIs(hidden, original)
        self.assertEqual(hidden.support, 3)
        self.assertEqual(
            bank.edges_of("association", source=0, target=1), [],
        )
        self.assertTrue(bank.unblock_edge(0, 1, "association"))
        self.assertFalse(bank.unblock_edge(0, 1, "association"))
        restored = bank.edges_of("association", source=0, target=1)[0]
        self.assertIs(restored, original)
        self.assertAlmostEqual(restored.weight, 3.0 / 4.0)
        self.assertEqual(bank.summary()["blocked"], 0)

        # Association keys are symmetric: explicit edits must canonicalize so
        # unsorted endpoints override/block the stored host edge in place.
        reversed_override = bank.set_explicit_edge(1, 0, "association", -0.4)
        self.assertIs(reversed_override, original)
        self.assertEqual((reversed_override.source, reversed_override.target), (0, 1))
        self.assertEqual(reversed_override.sign, -1)
        self.assertAlmostEqual(reversed_override.fixed_weight, 0.4)
        self.assertEqual(len(bank.edges_of("association")), 1)
        self.assertTrue(bank.clear_explicit_edge(1, 0, "association"))
        self.assertAlmostEqual(original.weight, 3.0 / 4.0)
        self.assertEqual(original.sign, 1)
        self.assertTrue(bank.block_explicit_edge(1, 0, "association"))
        self.assertEqual(bank.edges_of("association"), [])
        self.assertTrue(bank.unblock_edge(1, 0, "association"))
        self.assertEqual(len(bank.edges_of("association")), 1)

        with self.assertRaises(ValueError):
            bank.set_explicit_edge(0, 1, "unknown_kind", 0.5)
        with self.assertRaises(ValueError):
            bank.set_explicit_edge(0, 1, "association", float("nan"))
        with self.assertRaises(TypeError):
            bank.set_explicit_edge(True, 1, "association", 0.5)
        with self.assertRaises(ValueError):
            bank.block_explicit_edge(0, 1, "unknown_kind")
        bank.reset()
        self.assertEqual(bank.summary()["edges"], 0)
        self.assertEqual(bank.summary()["blocked"], 0)


class GraphConvergenceTests(unittest.TestCase):
    def test_program_graph_binding_writeback_unsupported_and_cleanup(self):
        bank = EdgeBank()
        bank.observe_association(0, 1, amount=2)
        store = ProgramGraphStore(capacity=8)
        self.assertFalse(store.host_bound)
        store.bind_edge_bank(bank)
        self.assertTrue(store.host_bound)
        snapshot = SnapshotView(clock=0, version=0)

        report = store.commit(
            (_update("0", "1", "association", 3.0),),
            (
                _bind_edit("0", "2", "association", -1.5),
                _bind_edit("world.norm", "pattern", "association", 1.0),
                _bind_edit("0", "1", "cooccur", 1.0),
            ),
            snapshot=snapshot,
            mode="live",
        )
        self.assertEqual(
            [item.status for item in report.receipts],
            ["applied", "applied", "applied", "applied"],
        )
        host_01 = bank.edges_of("association", source=0, target=1)[0]
        self.assertAlmostEqual(host_01.fixed_weight, 3.0)
        self.assertEqual(host_01.sign, 1)
        host_02 = bank.edges_of("association", source=0, target=2)[0]
        self.assertTrue(host_02.program_created)
        self.assertEqual(host_02.sign, -1)
        self.assertAlmostEqual(host_02.weight, 1.5)
        # Unsupported keys stay overlay-only but snapshot still sees them.
        snapshot_keys = {
            (edge.src, edge.dst, edge.kind)
            for edge in store.snapshot_edges()
        }
        self.assertIn(("pattern", "world.norm", "association"), snapshot_keys)
        self.assertIn(("0", "1", "cooccur"), snapshot_keys)
        writeback = store.writeback_to_edge_bank()
        by_key = {
            (item.src, item.dst, item.kind): item
            for item in writeback.receipts
        }
        self.assertEqual(by_key[("0", "1", "association")].status, "applied")
        self.assertEqual(
            by_key[("pattern", "world.norm", "association")].status,
            "skipped",
        )
        self.assertEqual(
            by_key[("pattern", "world.norm", "association")].reason,
            "unsupported_node",
        )
        self.assertEqual(by_key[("0", "1", "cooccur")].reason, "unsupported_kind")
        self.assertEqual(writeback.skipped, 2)

        store.commit(
            (), (_unbind_edit("0", "1", "association"),),
            snapshot=snapshot, mode="live",
        )
        self.assertEqual(
            bank.edges_of("association", source=0, target=1), [],
        )
        store.commit(
            (), (_bind_edit("0", "1", "association", 0.25),),
            snapshot=snapshot, mode="live",
        )
        rebound = bank.edges_of("association", source=0, target=1)[0]
        self.assertFalse(rebound.program_created)
        self.assertAlmostEqual(rebound.fixed_weight, 0.25)
        self.assertEqual(rebound.support, 2)
        self.assertEqual(rebound.sign, 1)

        store.clear_edges()
        self.assertEqual(len(store), 0)
        self.assertTrue(store.host_bound)
        self.assertEqual(
            bank.edges_of("association", source=0, target=2), [],
        )
        host_01 = bank.edges_of("association", source=0, target=1)[0]
        self.assertIsNone(host_01.fixed_weight)
        self.assertAlmostEqual(host_01.weight, 2.0 / 3.0)
        self.assertEqual(host_01.sign, 1)
        self.assertEqual(bank.summary()["blocked"], 0)
        self.assertEqual(
            bank.edges_of("association", source=0, target=1)[0].support, 2,
        )

        with self.assertRaises(TypeError):
            store.bind_edge_bank(object())
        other = EdgeBank()
        with self.assertRaises(RuntimeError):
            store.bind_edge_bank(other)
        store.unbind_edge_bank(cleanup=True)
        self.assertFalse(store.host_bound)
        with self.assertRaises(RuntimeError):
            store.writeback_to_edge_bank()
        store.commit(
            (), (_bind_edit("0", "2", "association", 1.0),),
            snapshot=snapshot, mode="live",
        )
        explicit = store.writeback_to_edge_bank(bank)
        self.assertEqual(explicit.applied, 1)
        self.assertEqual(
            bank.edges_of("association", source=0, target=2)[0].fixed_weight,
            1.0,
        )

    def test_factory_binds_graph_store_reset_and_checkpoint_restore_syncs(self):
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
        store = system.self_interface.edges
        self.assertTrue(store.host_bound)
        system.self_interface.capabilities.register_program(
            _bind_program(), capability_id="binder",
            authority="propose_only",
        )
        rows = system.collect_round(2)
        self.assertEqual(len(rows), 2)
        host_edge = system.edge_bank.edges_of(
            "association", source=0, target=1,
        )[0]
        self.assertAlmostEqual(host_edge.fixed_weight, 0.75)
        state = system.state(
            Stream(system.config.seed).reset(), np.zeros(0, dtype=float),
        )
        view = system.build_self_snapshot(state, clock=0, version=0)
        self.assertTrue(any(
            edge.src == "0"
            and edge.dst == "1"
            and edge.kind == "association"
            and abs(edge.weight - 0.75) < 1e-12
            for edge in view.edges
        ))

        system.reset_run_state()
        self.assertEqual(len(store), 0)
        self.assertTrue(all(
            edge.fixed_weight is None
            for edge in system.edge_bank.edges.values()
        ))
        self.assertEqual(system.edge_bank.summary()["blocked"], 0)

        # Bound graph state round-trips through checkpoint and resyncs host.
        snapshot = SnapshotView(clock=3, version=3)
        store.commit(
            (),
            (_bind_edit(
                "0", "2", "association", 1.25, clock=3, version=3,
            ),),
            snapshot=snapshot, mode="live",
        )
        self.assertTrue(
            system.edge_bank.edges_of("association", source=0, target=2)
        )
        data = json.loads(json.dumps(system.self_interface.checkpoint()))
        # Replace current overlay with a different host override first.
        store.commit(
            (),
            (_bind_edit(
                "0", "3", "association", 2.0, clock=3, version=3,
            ),),
            snapshot=snapshot, mode="live",
        )
        self.assertTrue(
            system.edge_bank.edges_of("association", source=0, target=3)
        )
        system.self_interface.load_checkpoint(data)
        self.assertEqual(
            system.edge_bank.edges_of("association", source=0, target=3), [],
        )
        restored = system.edge_bank.edges_of(
            "association", source=0, target=2,
        )[0]
        self.assertAlmostEqual(restored.fixed_weight, 1.25)


if __name__ == "__main__":
    unittest.main()
