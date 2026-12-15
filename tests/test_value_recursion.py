import unittest
from copy import deepcopy
from dataclasses import replace

import numpy as np

from core.arch import RegisterConfig
from core.arch.concepts import ConceptGraph, observation_pool
from core.arch.value_concepts import select_observed_columns
from tests.test_register_shared import make


class ValueRecursionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(78).normal(size=(600, 5))
        self.held = np.arange(len(self.x)) >= 450
        self.actions = np.arange(len(self.x)) % 2
        self.pool = observation_pool(None, self.x[~self.held], self.actions[~self.held], 0)

    def select(self, graph, y, enabled=True):
        return select_observed_columns(
            self.pool, graph, self.held, self.actions, y, self.x,
            obs_dim=5, ridge=1.e-4, capacity=1, recursive=enabled)

    def test_old_product_can_be_extended_without_mutating_either_source(self):
        old = ConceptGraph()
        old.roots = [old.add("mul", old.add("input", value=0), old.add("input", value=1))]
        y = self.x[:, :3].prod(axis=1)
        snapshots = [g.snapshot(g.roots) for g in (old, self.pool)]
        _, base = self.select(old, y, False)
        graph, report = self.select(old, y)
        self.assertEqual(report["scored"], base["scored"])
        self.assertEqual(report["recursive_selected"], graph.roots)
        self.assertIn(old.roots[0], graph.nodes[graph.roots[0]]["children"])
        self.assertTrue(report["accepted"])
        np.testing.assert_allclose(graph.columns(self.x)[:, 0], y)
        self.assertEqual(snapshots, [g.snapshot(g.roots) for g in (old, self.pool)])
        # An adverse later segment can reject the slate but cannot change its composition.
        y[self.held] *= -1
        kept, rejected = self.select(old, y)
        self.assertEqual(rejected["shortlist"], report["shortlist"])
        self.assertFalse(rejected["accepted"])
        self.assertIs(kept, old)

    def test_boolean_parent_and_older_revision_keep_their_original_threshold(self):
        old = ConceptGraph()
        left = old.add("gt", old.add("input", value=0), old.add("const", value=.45))
        right = old.add("gt", old.add("input", value=1), old.add("const", value=-.3))
        old.roots = [left, right]
        y = np.logical_xor(self.x[:, 0] > .45, self.x[:, 1] > -.3).astype(float)
        result, report = self.select(old, y)
        self.assertTrue(report["accepted"])
        self.assertEqual(result.nodes[result.roots[0]]["op"], "xor")
        self.assertCountEqual(result.nodes[result.roots[0]]["children"], old.roots)
        np.testing.assert_array_equal(ConceptGraph.restore(result.snapshot(result.roots)).columns(self.x)[:,0], y)

    def test_require_budget_and_reject_action_parent(self):
        with self.assertRaises(ValueError):
            RegisterConfig(recursive_value=True)
        old = ConceptGraph()
        old.roots = [old.add("action", value=1)]
        with self.assertRaises(ValueError):
            self.select(old, self.x[:, 0])

    def test_equivalent_rescaling_does_not_retire_a_validated_root(self):
        old = ConceptGraph()
        a, b = (old.add("input", value=i) for i in range(2))
        old.roots = [old.add("mul", a, b)]
        self.pool = ConceptGraph.restore(old.snapshot(old.roots))
        # A wider column wins the training score with ridge, while both
        # give the same least-squares predictions on held-out rows.
        key = self.pool.add("mul", old.roots[0], self.pool.add("const", value=7.))
        self.pool.roots = [key]
        y = self.x[:, 0]*self.x[:, 1] + .1*self.x[:, 2]**2
        actual, report = self.select(old, y, False)
        self.assertEqual(report["shortlist"], [key])
        self.assertAlmostEqual(report["candidate"], report["previous"])
        self.assertFalse(report["accepted"])
        self.assertIs(actual, old)

    def test_world_credit_and_replay_stay_isolated(self):
        m = make()
        rows = m.collect_round(6*160)
        m.fit(rows)
        rows.extend(m.collect_round(6*96))
        ref = deepcopy(m)
        reg = m.value.state_map
        reg.config = replace(reg.config, recursive_value=True)
        ref.fit(rows)
        m.fit(rows)
        self.assertGreater(reg.value_report["recursive_proposed"], 0)
        self.assertEqual(reg.value_report["scored"], ref.value.state_map.value_report["scored"])
        self.assertEqual(m.experience_tree.concept_rounds, ref.experience_tree.concept_rounds)
        np.testing.assert_array_equal(m.world.weights, ref.world.weights)
        np.testing.assert_array_equal(m._register_evidence.weights, ref._register_evidence.weights)
        self.assertEqual(reg.retention, ref.value.state_map.retention)
        old = reg.value_graph
        m.fit(rows)
        self.assertIs(reg.value_graph, old)
