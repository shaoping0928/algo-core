"""Association storage, circuit propagation and rule operands share a layout."""
import pickle
import unittest
from types import SimpleNamespace

import numpy as np

from core.arch import (ConceptGraph, EdgeBank, Node, NodeBank, NodeFeatureMap, NullMemory,
                       Signal, SlotNodeBank, State, SystemConfig, Transition, WindowMemory,
                       build_search_system, build_symbol_world)
from core.arch.conditional_transition import MAX_SHARED


def nodes(ids, observed=None):
    observed = len(ids) if observed is None else observed
    return NodeBank([
        Node(id=key, name=str(key), kind="observed" if i < observed else "latent",
             observed=i < observed, start=i, stop=i + 1)
        for i, key in enumerate(ids)
    ], circuit_field=True)


class RelationshipTests(unittest.TestCase):
    def test_id_permutation_reciprocity_and_directed_link(self):
        traces = []
        for a, b, c in ((3, 8, 6), (8, 3, 6)):
            bank = nodes([a, b, c])
            edges = EdgeBank()
            edges.observe_association(a, b, amount=99)
            edges.observe_transition(b, c)
            cf = bank.circuit_field
            coupling = cf.coupling_matrix(bank.nodes, edges)
            self.assertGreater(coupling[1, 0], 0.)
            self.assertEqual(coupling[0, 1], coupling[1, 0])
            self.assertGreater(coupling[1, 2], 0.)
            self.assertEqual(coupling[2, 1], 0.)
            cf.step(np.array([1., 0., 0.]), bank.nodes, edges)
            cf.step(np.zeros(3), bank.nodes, edges)
            self.assertGreater(cf.v_cap[1], 0.)
            traces.append(cf.snapshot())
            self.assertEqual(len(edges.edges_of(kind="association")), 1)
        np.testing.assert_array_equal(*traces)

    def test_dense_conduction_below_leak_and_sparse_implementation_matches(self):
        model = build_symbol_world(list("abcdefghi"), propagation="circuit")
        cf = model.circuit
        cf.R[:] = cf.r_max
        for i in range(9):
            for j in range(i):
                model.edge_bank.observe_association(i, j, amount=100)
        model.edge_bank.observe_transition(7, 0)
        dense = model._get_coupling()
        self.assertTrue(np.all(np.abs(dense).sum(axis=0) < 1. / cf.R))
        _, src, values, dst = model._get_coupling_csr()
        reconstructed = np.zeros_like(dense)
        reconstructed[src, dst] = values
        np.testing.assert_allclose(reconstructed, dense)

    def test_pressure_cochange_counted_once(self):
        bank, edges = nodes([0, 1]), EdgeBank()
        pain = bank.input_ids["pain"]
        edges.observe_state_transition(bank, State(np.zeros(2)),
                                       State(np.array([1., 0.]), node_values={pain: 1.}),
                                       1, Signal(pain=1.))
        pairs = {e.target: e.support for e in edges.edges_of("association", source=pain)}
        self.assertEqual(pairs, {0: 1, 1: 1})

    def test_edge_features_change_with_partner_and_remain_frozen_until_fit(self):
        bank, edges = nodes([7, 0, 8]), EdgeBank()
        edges.observe_association(7, 0)
        features = NodeFeatureMap(bank, edges, include_values=False, include_regions=False,
                                  include_rbf=False, normalize=False)
        states = np.array([[1., -1., 0.], [1., 1., 1.]])
        values = features.transform_batch(states)
        self.assertLess(values[0, 2], 0.)
        self.assertGreater(values[1, 2], 0.)
        self.assertTrue(np.all(values[:, 14:21] == 0.))
        edges.observe_transition(8, 7)
        np.testing.assert_array_equal(features.transform_batch(states), values)
        features.fit([])
        latest = features.transform_batch(states)
        self.assertGreater(latest[1, 4], 0.)
        self.assertTrue(np.all(latest[:, 14:21] == 0.))

    def test_rule_layout_skips_current_duplicate_and_filters_feedback(self):
        bank = nodes([87, 3, 89, 2, 37, 4, 51, 22], observed=2)
        system = build_search_system(lambda seed: SimpleNamespace(obs_dim=2, action_space=(0, 1)),
                                     node_bank=bank, memory=WindowMemory(2, 3),
                                     residual_rules=True, node_circuit_gpu=False)
        world, edges = system.world, system.edge_bank
        learner = world.rule_bank.learners[0]
        self.assertEqual(learner.binding[1:], ((87, 3, 37, 4, 51, 22, None), 87))
        frozen = pickle.dumps(world.rule_bank)
        edges.observe_association(87, 37)
        for relay in (89, bank.input_ids["pain"]):
            edges.observe_association(87, relay)
            edges.observe_association(relay, 4)
        self.assertEqual(learner._related()["x2"], .5)
        self.assertEqual(learner._related()["x3"], 0.)
        self.assertEqual(learner._related()["x6"], 0.)
        for action in (0, 1):
            edges.observe_transition(87, 87, action=action)
        self.assertGreater(learner._related()["x6"], 0.)
        self.assertEqual(pickle.dumps(world.rule_bank), frozen)
        restored, graph = pickle.loads(pickle.dumps((world, edges)))
        self.assertIs(restored.rule_bank.association_graph, graph)
        self.assertEqual(restored.rule_bank.learners[0]._related(), learner._related())

    def test_refresh_uses_this_replay_before_fitting_value_features(self):
        system = build_search_system(lambda seed: SimpleNamespace(obs_dim=2, action_space=(0, 1)),
                                     SystemConfig(edge_refresh=True), memory=NullMemory(),
                                     node_include_circuit=False, node_include_input_edges=False,
                                     node_select_features=False, n_trees=2, ensemble_rounds=1)
        provider = system.value.feature_provider
        query = np.array([[1., 1.], [1., -1.]])
        provider.transform_batch(query)  # start with an empty cached graph
        for episode, slope in enumerate((1., 0., 1.)):
            states = np.arange(13)[:, None] * np.array([1., slope])
            system.fit([Transition(before, i % 2, after, Signal(done=i == 11), episode, i)
                        for i, (before, after) in enumerate(zip(states, states[1:]))])
            result = provider.transform_batch(query)
            self.assertEqual(bool(np.ptp(result[:, 1])), bool(slope))

    def test_vector_node_owners_survive_slot_activation(self):
        slots = SlotNodeBank(3, slot_dim=2, active=[0, 1], kinds=["observed"])
        system = build_search_system(lambda seed: SimpleNamespace(obs_dim=2, action_space=(0, 1)),
                                     node_bank=slots, memory=WindowMemory(2, 2),
                                     residual_rules=True, node_circuit_gpu=False)
        schema = system.world.rule_bank.learners[0].binding[1]
        self.assertEqual(schema, (0, 0, 2, 2, None))
        np.testing.assert_array_equal(slots.node_ids[-2:], [-1, -1])
        slots.activate(2)
        ids = system.world.concept_inputs(slots.node_ids[None, :])[0]
        self.assertEqual(tuple(ids), schema[:-1])

    def test_full_fitted_registry_still_accepts_new_proposals_for_validation(self):
        bank = nodes([0])
        bank.concept_capacity = MAX_SHARED
        graph = ConceptGraph()
        x = graph.add("input", value=0)
        graph.roots = [graph.add("add", x, graph.add("const", value=i))
                       for i in range(MAX_SHARED)]
        bank.register_concepts(graph, 1, "frame")
        fixed = bank.derived_columns(np.array([[2.]]))
        fresh = graph.add("mul", x, x)
        graph.roots += [fresh, graph.add("action", value=1)]
        bank.register_concepts(graph, 1, "stage")
        view = bank.stage_concepts(None, 1)
        self.assertIn(fresh, view.roots)
        self.assertNotIn(fresh, bank.derived_graph.roots)
        self.assertEqual(len(view.roots), MAX_SHARED)
        self.assertEqual(view.roots, bank.stage_concepts(None, 1).roots)
        np.testing.assert_array_equal(bank.derived_columns(np.array([[2.]])), fixed)
        bank.register_concepts(None, 1, "stage")
        self.assertNotIn(fresh, bank.stage_concepts(None, 1).roots)
