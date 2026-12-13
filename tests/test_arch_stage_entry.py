"""Independent stage feature selection and strict temporal isolation."""
from dataclasses import replace
import unittest

import numpy as np

from core.arch import (ConceptGraph, ExperienceTree, Signal, StageBridge, SystemConfig,
                       Transition, build_search_system)
from core.arch.concepts import _propose, observation_pool
from core.arch.stage_entry import EntryTrial, StageEntryShadow, entries
from core.arch.stage_memory import build_passage_memory
from tests.test_arch_concepts import NestedStream


def history(first, tree, reverse=False, at_entry=False):
    # Exactly one earlier closed segment. Its two signs predict a later
    # destination by parity. The new entry observation is always identical.
    grouped = {}
    for ep in range(first, first+20):
        x, y = ep % 2, ep // 2 % 2
        parity = bool(x ^ y) != reverse
        entry = [x, y, 5] if at_entry else [0, 0, 5]
        obs = np.array([[x, y, 0], entry, [0, 0, 5],
                        [5*parity, 5*(not parity), 5], [0, 0, 5]], dtype=float)
        grouped[ep] = []
        for j in range(4):
            row = Transition(obs[j], j % 2, obs[j+1],
                             Signal(dopamine=ep, done=j == 3), ep, j)
            tree.append(row)
            grouped[ep].append(row)
    b = StageBridge()
    b._obs_dim = b._ext_dim = 3
    b.admitted = {"jump_0": 1., "jump_1": 1., "jump_2": 1., "done": 1.}
    b._jump_thresholds = np.full(3, 2.)
    ids = (0, 1, 2)
    b.memory = build_passage_memory(b._build_trajectories(grouped, ids), b.admitted, ids)
    return b


class EntryTests(unittest.TestCase):
    def test_only_instantaneous_validated_expressions_return_to_frame_bank(self):
        for at_entry in (False, True):
            tree = ExperienceTree()
            b = history(0, tree, at_entry=at_entry)
            train = np.asarray([f.before for f in tree.frames])
            pool = observation_pool(None, train, np.zeros(len(train)), 0)
            shadow = StageEntryShadow()
            shadow.advance(b, tree, pool, False)
            b = history(20, tree, at_entry=at_entry)
            shadow.advance(b, tree, pool, False)
            self.assertIn("jump_2", shadow.qualified)
            graph = shadow.qualified_observations()
            if not at_entry:
                self.assertIsNone(graph)
            else:
                self.assertTrue(graph.roots)
                self.assertTrue(set(graph.roots) <= set(pool.roots))

    def test_same_pool_when_frame_residual_zero_and_actions_hidden(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(2200, 3))
        actions = np.arange(len(x)) % 2
        snapshots = []
        roots = _propose(ConceptGraph(), x, actions, np.zeros_like(x), 91,
                         on_pool=snapshots.append)
        self.assertEqual(roots, [])
        pool = observation_pool(None, x, actions, 91)
        self.assertEqual(pool.roots, snapshots[0].roots)
        self.assertTrue(pool.roots)
        self.assertNotIn("action", {node["op"] for node in pool.nodes.values()})

    def test_previous_passage_independently_qualifies_and_freezes(self):
        tree = ExperienceTree()
        b = history(0, tree)
        train = np.asarray([f.before for f in tree.frames])
        graph = observation_pool(None, train, np.zeros(len(train)), 0)
        with self.assertRaises(ValueError):
            EntryTrial.fit(b, tree, 79, graph, False)
        trial = EntryTrial.fit(b, tree, 80, graph, False)
        self.assertLess(len(trial.graph.roots), len(graph.roots))
        model = trial.forecasts["jump_2"]
        self.assertGreaterEqual(model.expanded.column, 12+len(trial.graph.roots))
        b.admitted.clear()
        b._jump_thresholds[:] = 100.
        history(20, tree)
        history(40, tree, reverse=True)
        check = trial.subsequent(tree, 80, 160)
        reverse = trial.subsequent(tree, 160, 240)
        self.assertIn("jump_2", trial.qualify(check))
        self.assertNotIn("jump_2", trial.qualify(reverse))
        # Different outcomes after the same entry cannot change its input.
        a, losses = model.compare(check, "jump_2")
        c, _ = model.compare(reverse, "jump_2")
        np.testing.assert_array_equal(check.columns[a], reverse.columns[c])
        self.assertEqual(float(losses[:, 2].sum()), 0.)
        self.assertGreater(float(losses[:, 1].sum()), 0.)
        np.testing.assert_array_equal(check.columns[::3, 3:12], 0.)
        with self.assertRaises(ValueError):
            trial.subsequent(tree, 79, 160)

    def test_clipped_episode_not_presented_as_new_start(self):
        tree = ExperienceTree()
        b = history(0, tree)
        ids = (0, 1, 2)
        grouped = {0: [Transition(np.array(f.before), f.action, np.array(f.after),
                                  Signal(done=f.done), f.episode, f.step) for f in tree.frames[1:4]]}
        mem = build_passage_memory(b._build_trajectories(grouped, ids), b.admitted, ids)
        self.assertTrue(mem.segments)
        self.assertFalse(entries(mem, tree, ConceptGraph(), False).indices)

    def test_live_shadow_does_not_change_collection_or_frame_selection(self):
        cfg = SystemConfig(max_episode_steps=8, seed=21)
        def build(shadow):
            return build_search_system(NestedStream, replace(cfg, stage_entry_shadow=shadow),
                                       stage_search=True, concept_growth=True,
                                       node_circuit_gpu=False, n_trees=2, ensemble_rounds=1)
        a, b = build(False), build(True)
        for _ in range(3):
            left, right = a.collect_round(96), b.collect_round(96)
            self.assertEqual([r.action for r in left], [r.action for r in right])
            a.fit(left)
            b.fit(right)
            self.assertEqual(a.experience_tree.concept_rounds, b.experience_tree.concept_rounds)
            self.assertEqual(a.stage_bridge.exit_conditions, b.stage_bridge.exit_conditions)
        shadow = b.stage_entry_shadow
        self.assertEqual(shadow.checking.stop, 192)
        self.assertEqual(shadow.pending.stop, 288)
        self.assertGreater(shadow.report["proposed"], 0)
        b.fit(right)
        self.assertEqual(shadow.checking.stop, 192)
