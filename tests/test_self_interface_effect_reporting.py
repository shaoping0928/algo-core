import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from core.arch.edges import EdgeBank
from core.arch.reference import ResidualBias
from core.self_interface.attributes import ProgramAttributeStore
from core.self_interface.checkpoint import restore_self_interface
from core.self_interface.control import InternalControlConfig, InternalController
from core.self_interface.graph import ProgramGraphStore
from core.self_interface.interface import SelfInterface
from core.self_interface.intrinsics import SnapshotView
from core.self_interface.protocol import WorldModelComponent


class AttributeCommitTests(unittest.TestCase):
    def test_invalid_batch_neither_evicts_nor_updates(self):
        store = ProgramAttributeStore(capacity=1)
        initial = dict(layer="passive", key="a", clock=1, value=1.)
        store.commit([initial])
        store.settle_before(2)
        previous = store.entries
        valid = [dict(initial, clock=2, value=2.), dict(initial, key="b")]
        invalid = valid + [dict(initial, value=[np.nan])]
        self.assertIsNone(store.validate_commit(valid))
        self.assertEqual(store.entries, previous)
        for operation in (store.validate_commit, store.commit):
            with self.assertRaises(ValueError):
                operation(invalid)
            self.assertEqual(store.entries, previous)

    def test_overwrites_see_earlier_entries_in_batch(self):
        store = ProgramAttributeStore(capacity=1)
        a = dict(layer="passive", key="a", clock=1, value=1.)
        b = dict(a, key="b")
        batch = [a, a, b, b, a]
        store.validate_commit(batch)
        self.assertEqual(len(store), 0)
        entries = store.commit(batch)
        self.assertEqual([entry.count for entry in entries], [1, 2, 1, 2, 1])
        self.assertEqual(store.entries, entries[-1:])


class GraphEffectTests(unittest.TestCase):
    def setUp(self):
        self.store = ProgramGraphStore()
        self.snapshot = SnapshotView(clock=0, version=0)
        self.edit = dict(
            op="bind", src="0", dst="1", kind="association",
            weight=.5, clock=0, state_version=0,
        )

    def commit(self, *edits, mode="live"):
        return self.store.commit(
            graph_edits=edits, snapshot=self.snapshot, mode=mode,
        ).receipts

    def test_live_receipts_separate_overlay_change_from_host_write(self):
        self.store.bind_edge_bank(EdgeBank())
        block = dict(self.edit, op="unbind")
        receipts = self.commit(
            self.edit, self.edit, dict(self.edit, weight=.75),
            block, block, self.edit,
        )
        self.assertEqual(
            [item.changed for item in receipts],
            [True, False, True, True, False, True],
        )
        for item in receipts:
            self.assertEqual(item.status, "applied")
            self.assertEqual(item.host_status, "applied")
            self.assertIsNone(item.host_reason)
        repeat, = self.store.commit(
            edge_updates=[dict(self.edit, candidate_weight=.5)],
            snapshot=self.snapshot, mode="live",
        ).receipts
        self.assertFalse(repeat.changed)
        self.assertEqual(repeat.host_status, "applied")

    def test_skipped_host_reports_preserve_overlay_status(self):
        host = Mock(spec=EdgeBank)
        host.set_explicit_edge.side_effect = RuntimeError()
        self.store.bind_edge_bank(host)
        receipts = self.commit(
            dict(self.edit, src="unknown"), dict(self.edit, kind="custom"),
            self.edit,
        )
        self.assertEqual(len(self.store.snapshot_edges()), 3)
        self.assertEqual(
            [item.host_reason for item in receipts],
            ["unsupported_node", "unsupported_kind", "host_error:RuntimeError"],
        )
        for item in receipts:
            self.assertTrue(item.changed)
            self.assertEqual(item.status, "applied")
            self.assertEqual(item.host_status, "skipped")
        host.set_explicit_edge.side_effect = None
        retry, = self.commit(self.edit)
        self.assertFalse(retry.changed)
        self.assertEqual(retry.host_status, "applied")

    def test_unattempted_writebacks_are_distinct_from_skips(self):
        local, = self.commit(self.edit)
        self.assertTrue(local.changed)
        self.store.bind_edge_bank(EdgeBank())
        shadow, = self.commit(self.edit, mode="shadow")
        stale, = self.commit(dict(self.edit, clock=2))
        self.assertIsNone(shadow.changed)
        self.assertIsNone(stale.changed)
        for item in (local, shadow, stale):
            self.assertIsNone(item.host_status)
            self.assertIsNone(item.host_reason)

    def test_malformed_graph_batch_does_not_leak_to_host(self):
        host = Mock(spec=EdgeBank)
        self.store.bind_edge_bank(host)
        with self.assertRaises(ValueError):
            self.commit(self.edit, dict(self.edit, weight=np.nan))
        self.assertEqual(self.store.receipts, ())
        self.assertEqual(len(self.store), 0)
        host.set_explicit_edge.assert_not_called()


class WorldEffectTests(unittest.TestCase):
    def test_reset_reports_missing_idle_and_active_bias(self):
        world = SimpleNamespace(residual_bias=None)
        adapter = WorldModelComponent(world)
        missing = adapter.invoke("reset_bias")
        self.assertFalse(missing["done"])
        self.assertFalse(missing["changed"])
        bias = world.residual_bias = ResidualBias(2)
        for vector in (bias.offset, bias.previous):
            vector[0] = 1.
            self.assertTrue(adapter.invoke("reset_bias")["changed"])
            self.assertEqual(vector[0], 0.)
            repeated = adapter.invoke("reset_bias")
            self.assertTrue(repeated["done"])
            self.assertFalse(repeated["changed"])


class ProposalAttributionTests(unittest.TestCase):
    def test_receipts_index_original_candidates_even_when_reranked(self):
        registry = Mock(actions=("test.run", "test.costly"), action_program=None)
        registry.action_spec.side_effect = lambda name: SimpleNamespace(
            cost=2. if name == "test.costly" else 0.,
        )
        registry.invoke.side_effect = [RuntimeError(), {}]
        ordinary = dict(
            component="test", operation="run", clock=0, state_version=0, score=0.,
        )
        proposals = [
            ordinary, dict(ordinary, score=2.), dict(ordinary, score=1.),
            dict(ordinary, score=3.), dict(ordinary, clock=1),
            dict(ordinary, score=-1.), dict(ordinary, operation="missing"),
            dict(ordinary, operation="costly", score=4.),
        ]
        controller = InternalController(InternalControlConfig(
            mode="live", max_candidates=4, max_executions_per_step=2,
        ))
        snapshot = SnapshotView(clock=0, version=0)
        live = controller.run(proposals, snapshot=snapshot, registry=registry)
        # Index 2 ranks within candidate capacity but receives no execution.
        self.assertEqual(
            {item.proposal_index: item.reason or item.status for item in live.receipts},
            {0: "candidate_capacity", 1: "executed", 3: "failed",
             4: "stale_snapshot", 5: "low_score", 6: "unknown_action",
             7: "cost_budget"},
        )
        controller.set_mode("shadow")
        shadow = controller.run(proposals, snapshot=snapshot, registry=registry)
        self.assertEqual(
            [item.proposal_index for item in shadow.receipts if item.status == "shadow"],
            [3, 1],
        )

    def test_control_and_graph_receipts_survive_checkpoint_and_old_format(self):
        interface = SelfInterface()
        interface.control.set_mode("live")
        snapshot = SnapshotView(clock=0, version=0)
        interface.control.run(
            [dict(component="a", operation="b", clock=0, state_version=0)],
            snapshot=snapshot, registry=Mock(actions=()),
        )
        interface.edges.bind_edge_bank(EdgeBank())
        interface.edges.commit(
            graph_edits=[dict(op="bind", src="unknown", dst="1", kind="action",
                              weight=1., clock=0, state_version=0)],
            mode="live", snapshot=snapshot,
        )
        checkpoint = interface.checkpoint()
        restored = SelfInterface()
        restore_self_interface(restored, checkpoint)
        self.assertEqual(restored.edges.receipts, interface.edges.receipts)
        self.assertEqual(restored.control.receipts, interface.control.receipts)
        del checkpoint["control"]["receipts"][0]["proposal_index"]
        for key in ("changed", "host_status", "host_reason"):
            del checkpoint["edges"]["receipts"][0][key]
        restore_self_interface(restored, checkpoint)
        self.assertIsNone(restored.control.latest.proposal_index)
        self.assertIsNone(restored.edges.latest.changed)
        self.assertIsNone(restored.edges.latest.host_status)
