"""End-to-end agreement of recorded, imagined and live node states."""
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import (
    EdgeBank, Node, NodeBank, PointMass, SlotNodeBank, State,
    SystemConfig, build_search_system,
)
from core.arch.node_features import NodeFeatureMap
from core.arch.readout import ReadoutBank
from core.arch.sequence_planner import SequenceSearchPlanner


def bank():
    return NodeBank([
        Node(id=i, name=str(i), kind="observed", start=i, stop=i+1, observed=True)
        for i in range(2)
    ], circuit_field=True)


class CircuitReplayTests(unittest.TestCase):
    def test_snapshot_readout_and_normalization_ignore_live_cursor(self):
        system = build_search_system(PointMass, SystemConfig(max_episode_steps=8),
                                     node_circuit_gpu=False, node_normalize=True)
        rows = system.collect_round(8)
        encoded = system.encode_transitions(rows)
        provider = system.value.feature_provider
        provider.fit(encoded)
        a = system.value._transitions(encoded)
        system.node_bank.step_circuit(np.array([999.]))
        provider.fit(encoded)
        b = system.value._transitions(encoded)
        for old, new, row in zip(a, b, rows):
            for side, key in (("state", "circuit_values"), ("next_state", "next_circuit_values")):
                vec = getattr(new, side).as_array()
                np.testing.assert_allclose(vec, getattr(old, side).as_array())
                block = vec[:-1] * provider._std + provider._mean
                np.testing.assert_allclose(block[-4:], row.info[key], atol=1e-12)

    def test_ancestry_coupling_stride_and_no_speculative_write(self):
        nodes = bank()
        edges = EdgeBank()
        edges.observe(0, 1, kind="association")
        cf = nodes.circuit_field
        cf.step([1., 0.], nodes.nodes, edges)
        initial = cf.snapshot()
        provider = NodeFeatureMap(nodes, edges, include_edges=False, include_circuit=True,
                                  include_rbf=False, normalize=False)

        class World:
            def predict_batch(self, states, actions, histories):
                return states + np.column_stack((actions, 1-actions))

        class Field:
            read_only = True
            def predict_batch(self, features):
                return np.zeros(len(features)), features[:, -2]

        value = ReadoutBank(Field(), provider, node_bank=nodes)
        planner = SequenceSearchPlanner(horizon=6, max_horizon=6, step_stride=2,
                                        fine_steps=1, beam_width=3, stage_bridge=None)
        selected = []
        planner.selected_path_sink = selected.append
        root = State([1., 0.], info={"circuit": initial.copy()})
        with patch.object(ReadoutBank, "decision_batch", wraps=value.decision_batch) as calls:
            plan = planner.plan(root, World(), value, None, (0, 1), np.zeros(0))
        np.testing.assert_array_equal(initial, cf.snapshot())
        self.assertEqual(len(calls.call_args_list), 6)
        for i, (_, obs, _) in enumerate(selected[0]):
            cf.step(obs, nodes.nodes, edges)
            if i == 0:
                np.testing.assert_allclose(plan.states[0].info["circuit"], cf.snapshot())
            args = calls.call_args_list[i]
            self.assertTrue(any(np.allclose(x, obs) and np.allclose(snap, cf.snapshot())
                                for x, snap in zip(args.args[0], args.kwargs["circuits"])))
        np.testing.assert_array_equal(initial, root.info["circuit"])

    def test_rc_feedback_only_affects_future_frames(self):
        system = build_search_system(PointMass, SystemConfig(max_episode_steps=8),
                                     node_circuit_gpu=False)
        system.fit(system.collect_round(8))
        nodes = system.node_bank
        cf = nodes.circuit_field
        system._reset_node_circuit(np.array([.2]))
        old_r = cf.R.copy()
        obs = np.array([.6])
        expected = cf.advance_batch(obs[None], nodes.nodes, cf.snapshot()[None],
                                    cf.coupling_matrix(nodes.nodes, system.edge_bank))
        system._step_node_circuit(obs, predicted=State([.1]))
        np.testing.assert_allclose(cf.snapshot(), expected[0])
        self.assertFalse(np.array_equal(old_r, cf.R))

    def test_inactive_slots_do_not_shift_channel_ids(self):
        slots = SlotNodeBank(3, active=[0, 2], circuit_field=True)
        slots.step_circuit([1., 999., 2.])
        self.assertEqual(slots.circuit_snapshot().shape, (12,))
        np.testing.assert_allclose(slots.circuit_snapshot()[4:8], 0.)
        self.assertEqual(slots.circuit_snapshot()[8], 2.)

    def test_node_errors_do_not_require_belief_memory(self):
        nodes = NodeBank([Node(id=0, name="x", kind="observed", start=0, stop=1,
                               observed=True)], region_growth=True)
        system = build_search_system(PointMass, SystemConfig(max_episode_steps=8),
                                     node_bank=nodes, node_include_circuit=False,
                                     n_trees=2, max_depth=1)
        self.assertFalse(system.predictive_memory)
        first = system.collect_round(8)
        self.assertFalse(any(x.node_error.size for x in system.fit(first)))
        with patch.object(nodes, "observe_regions", wraps=nodes.observe_regions) as obs:
            rows = system.collect_round(8)
            encoded = system.encode_transitions(rows)
        self.assertEqual(obs.call_count, len(rows))
        for row, item in zip(rows, encoded):
            pred = system.world.predict(item.state, row.action, row.history)
            np.testing.assert_allclose(item.node_error, abs(row.next_obs - pred.as_array()))
            self.assertAlmostEqual(row.prediction_error, item.prediction_error)
        self.assertGreater(max(x.prediction_error for x in encoded), 0.)
