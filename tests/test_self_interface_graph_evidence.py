import json
import unittest

import numpy as np

from core.arch.edges import EdgeBank
from core.arch.node_features import NodeFeatureMap
from core.arch.nodes import Node, NodeBank
from core.self_interface.graph import ProgramGraphStore
from core.self_interface.interface import SelfInterface
from core.self_interface.intrinsics import (
    EdgeView, IntrinsicContext, SnapshotView, default_intrinsics,
)
from core.self_interface.isa import MISSING


def edit(store, src, dst, weight, kind="association"):
    item = dict(
        src=str(src), dst=str(dst), kind=kind, clock=0, state_version=0,
        op="unbind" if weight is None else "bind", weight=weight,
    )
    return store.commit(
        graph_edits=[item], snapshot=SnapshotView(), mode="live",
    ).receipts[0]


class GraphEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.bank = EdgeBank()
        self.store = ProgramGraphStore()
        self.store.bind_edge_bank(self.bank)

    def test_program_only_links_have_no_support_and_remain_visible(self):
        edit(self.store, 0, 1, -0.9)
        self.store.writeback_to_edge_bank()
        self.assertEqual(self.bank.prune(min_support=1), 0)
        edge, = self.bank.edges_of()
        self.assertEqual(edge.support, 0)
        self.assertEqual(
            list(self.bank.directed_links()), [(0, 1, edge), (1, 0, edge)],
        )
        self.store.reset()
        self.assertEqual(self.bank.edges_of(), [])

    def test_new_override_and_cleanup_never_evict_facts_at_capacity(self):
        for blocked in (False, True):
            with self.subTest(blocked=blocked):
                bank = EdgeBank(max_edges=1)
                store = ProgramGraphStore()
                store.bind_edge_bank(bank)
                if blocked:
                    edit(store, 0, 1, -0.9)
                    edit(store, 1, 0, None)
                observed = bank.observe_association(2, 3, amount=12)
                if not blocked:
                    request = edit(store, 0, 1, -0.9)
                    self.assertEqual(request.host_status, "skipped")
                store.reset()
                self.assertEqual(bank.edges_of(), [observed])
                self.assertEqual(bank.summary()["blocked"], 0)

    def test_block_capacity_cannot_silently_erase_previous_hidden_facts(self):
        bank = EdgeBank(max_edges=1)
        store = ProgramGraphStore()
        store.bind_edge_bank(bank)
        observed = bank.observe_association(0, 1)
        edit(store, 0, 1, None)
        second = edit(store, 1, 2, None)
        self.assertEqual(second.host_status, "skipped")
        store.reset()
        self.assertEqual(bank.edges_of(), [observed])

    def test_observations_under_override_survive_reset(self):
        bank = NodeBank([
            Node(i, str(i), "observed", i, i + 1, True) for i in range(2)
        ], circuit_field=True)
        features = NodeFeatureMap(bank, self.bank, include_rbf=False)

        def assert_readers(weight):
            matrix = bank.circuit_field.coupling_matrix(bank.nodes, self.bank)
            expected = bank.circuit_field.coupling_gain * weight
            self.assertAlmostEqual(matrix[0, 1], expected)
            association = features._edge_layout(bank.nodes)[3]
            self.assertAlmostEqual(association[0, 1], weight)

        edit(self.store, 0, 1, -0.9)
        assert_readers(-0.9)
        for _ in range(12):
            edge = self.bank.observe_association(1, 0)
        assert_readers(-0.9)
        self.assertEqual(edge.sign * edge.weight, -0.9)
        self.assertEqual(edge.support, 12)
        self.assertEqual(
            self.store.snapshot_edges(), (EdgeView("0", "1", "association", -0.9),),
        )
        self.store.reset()
        restored, = self.bank.edges_of()
        self.assertIs(restored, edge)
        self.assertEqual((restored.sign, restored.support), (1, 12))
        self.assertIsNone(restored.fixed_weight)
        self.assertAlmostEqual(restored.weight, 12 / 13)
        self.assertAlmostEqual(restored.uncertainty, 1 / 13)
        assert_readers(12 / 13)

    def test_latest_observed_sign_survives_rebind_and_overlay_eviction(self):
        store = ProgramGraphStore(capacity=1)
        store.bind_edge_bank(self.bank)
        edge = self.bank.observe_derivation(1, 0, amount=2, sign=1)
        edit(store, 1, 0, 0.7, "derivation")
        self.bank.observe_derivation(1, 0, sign=-1)
        self.assertEqual(edge.sign * edge.weight, 0.7)
        edit(store, 1, 0, 0.8, "derivation")
        edit(store, 0, 1, -0.5, "derivation")
        self.assertIsNone(edge.fixed_weight)
        self.assertEqual((edge.sign, edge.support, edge.weight), (-1, 3, 0.75))

    def test_hidden_transition_keeps_observations_and_normalizes_on_restore(self):
        args = dict(action=3, lag=2, region=7)
        other = self.bank.observe_transition(0, 2, **args)
        edge = self.bank.set_explicit_edge(0, 1, "action", -0.5, **args)
        self.bank.observe_transition(0, 1, delta=[2], outcome={"pain": 3}, **args)
        self.bank.block_explicit_edge(0, 1, "action", **args)
        self.bank.observe_transition(0, 1, delta=[4], outcome={"pain": 1}, **args)
        self.assertEqual(self.bank.edges_of(), [other])
        self.assertEqual(other.weight, 1.)
        self.bank.unblock_edge(0, 1, "action", **args)
        self.bank.clear_explicit_edge(0, 1, "action", **args)
        self.assertEqual(self.bank.edges_of(target=1), [edge])
        self.assertEqual((edge.sign, edge.support), (1, 2))
        self.assertEqual(edge.outcome, {"pain": 2.})
        np.testing.assert_allclose(edge.mean_delta, [3.])
        self.assertAlmostEqual(edge.weight, 2 / 3)
        self.assertAlmostEqual(other.weight, 1 / 3)

    def test_observations_first_seen_while_hidden_surface_on_cleanup(self):
        edit(self.store, 1, 0, None)
        self.bank.observe(1, 0, "association", amount=3, sign=-1)
        self.assertEqual(list(self.bank.directed_links()), [])
        self.store.reset()
        restored, = self.bank.edges_of()
        self.assertEqual((restored.source, restored.target), (0, 1))
        self.assertEqual((restored.support, restored.sign), (3, -1))

    def test_local_error_correction_counts_once_under_override_and_block(self):
        edit(self.store, 1, 0, -0.5, "transition")
        edge = self.bank.correct_transition(1, 0, "transition", None, 0, [3], .5)
        self.assertEqual((edge.support, edge.sign, edge.weight), (1, -1, .5))
        edit(self.store, 1, 0, None, "transition")
        self.bank.correct_transition(1, 0, "transition", None, 0, [1], .5)
        self.assertFalse(self.bank.edges_of())
        self.store.reset()
        restored, = self.bank.edges_of()
        self.assertEqual(
            (restored.support, restored.sign, restored.weight), (2, 1, 1.),
        )
        np.testing.assert_allclose(restored.mean_delta, [2.])

    def test_opposite_association_edits_share_one_key_in_both_layers(self):
        base = (EdgeView("2", "10", "association", 0.2),)
        edit(self.store, 10, 2, -0.9)
        self.assertEqual(
            self.store.snapshot_edges(base),
            (EdgeView("2", "10", "association", -0.9),),
        )
        self.assertFalse(edit(self.store, 2, 10, -0.9).changed)
        self.assertEqual(
            self.bank.edges_of("association", 10, 2), self.bank.edges_of(),
        )
        edit(self.store, 2, 10, None)
        self.assertEqual(len(self.store), 1)
        self.assertEqual(self.store.snapshot_edges(base), ())
        self.assertEqual(self.store.writeback_to_edge_bank().applied, 1)
        self.assertFalse(self.bank.edges_of())
        self.store.reset()
        self.assertEqual(self.bank.summary()["blocked"], 0)
        self.assertFalse(self.bank.edges_of())

    def test_only_associations_are_symmetric(self):
        for kind in ("transition", "action", "membership", "derivation"):
            edit(self.store, 1, 0, -0.8, kind)
            edit(self.store, 0, 1, 0.5, kind)
            edit(self.store, 1, 0, None, kind)
            self.assertIn(EdgeView("0", "1", kind, 0.5), self.store.snapshot_edges())
            edge, = self.bank.edges_of(kind)
            self.assertEqual((edge.source, edge.target), (0, 1))

    def test_reverse_read_and_update_respect_relation_type(self):
        ops = default_intrinsics()
        snapshot = SnapshotView(edges=(
            EdgeView("a", "b", "association", -0.75),
            EdgeView("a", "b", "derivation", 0.25),
        ))
        ctx = IntrinsicContext(snapshot)
        key = ("b", "a", "association")
        self.assertEqual(ops["edge_weight"](key, {}, ctx), -0.75)
        self.assertIs(ops["edge_weight"](("b", "a", "derivation"), {}, ctx), MISSING)
        for direction in ("in", "out", "both"):
            self.assertEqual(ops["neighbor_reduce"](
                ("b", "association"), {"direction": direction}, ctx,
            ), -0.75)
        self.assertIs(ops["neighbor_reduce"](
            ("b", "derivation"), {"direction": "out"}, ctx,
        ), MISSING)
        ops["edge_update"]((*key, 0.25), {}, ctx)
        report = self.store.commit(
            edge_updates=ctx.staged_edge_updates, snapshot=snapshot, mode="live",
        )
        receipt, = report.receipts
        self.assertEqual((receipt.src, receipt.dst), ("b", "a"))
        self.assertEqual(receipt.weight, -0.5)
        self.assertEqual(
            self.store.snapshot_edges(snapshot.edges),
            (EdgeView("a", "b", "association", -0.5), snapshot.edges[1]),
        )

    def test_restore_legacy_reverse_association_keeps_last_edit_and_host_facts(self):
        interface = SelfInterface(edges=self.store)
        self.bank.observe_association(0, 1)
        edit(self.store, 0, 1, None)
        data = json.loads(json.dumps(interface.checkpoint()))
        # Older checkpoints could store opposite orientations independently.
        edges = data["edges"]
        previous = dict(src="1", dst="0", kind="association")
        edges["weights"].append(dict(previous, weight=-0.9))
        edges["touched"][0]["tick"] = 1
        edges["touched"].append(dict(previous, tick=0))
        edges["sequence"] = 2
        self.bank.observe_association(0, 1)
        interface.load_checkpoint(data)
        self.assertEqual(len(self.store), 1)
        self.assertEqual(self.store.snapshot_edges(), ())
        self.assertFalse(self.bank.edges_of())
        self.assertEqual(interface.checkpoint()["edges"]["weights"], [])
        edges["touched"][1]["tick"] = 1
        with self.assertRaises(ValueError):
            interface.load_checkpoint(data)
        self.assertFalse(self.bank.edges_of())
        self.store.reset()
        edge, = self.bank.edges_of()
        self.assertEqual((edge.sign, edge.support), (1, 2))


if __name__ == "__main__":
    unittest.main()
