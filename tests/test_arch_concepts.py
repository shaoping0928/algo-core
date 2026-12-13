import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from core.arch import (ConceptGraph, ExperienceTree, Signal, State, SystemConfig,
                       WindowMemory, build_search_system)


class NestedStream:
    obs_dim = 4
    action_space = (0, 1)

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.obs = self.rng.integers(0, 2, 4).astype(float)
        return self.obs.copy()

    def step(self, action):
        a, b, c = self.obs[:3].astype(bool)
        self.obs = np.r_[self.rng.integers(0, 2, 3), float((a and b) != c)]
        return self.obs.copy(), Signal(), False


class ActionStream(NestedStream):
    def step(self, action):
        last = self.obs[0]
        self.obs = self.rng.integers(0, 2, 4).astype(float)
        self.obs[-1] = float(last != action)
        return self.obs.copy(), Signal(), False


class LagStream(NestedStream):
    def reset(self):
        self.previous = 0.
        return super().reset()

    def step(self, action):
        current = self.obs[0]
        self.obs = self.rng.uniform(-1., 1., 4)
        self.obs[-1] = abs(current - self.previous)
        self.previous = current
        return self.obs.copy(), Signal(), False


class ConceptTests(unittest.TestCase):
    def test_registry_preserves_versions_and_excludes_actions_and_missing_lags(self):
        system = build_search_system(NestedStream, concept_growth=True, shared_concept_slots=2)
        bank = system.node_bank
        graph = ConceptGraph()
        current = graph.add("input", value=0)
        lagged = graph.add("input", value=4)
        first = graph.add("gt", current, graph.add("const", value=.25))
        second = graph.add("gt", current, graph.add("const", value=.75))
        graph.roots = [graph.add("action", value=1), graph.add("mul", current, lagged), first]
        bank.register_concepts(graph, 4, "stage")
        previous = bank.derived_graph
        self.assertEqual(previous.roots, [first])
        graph.roots = [second, first]
        bank.register_concepts(graph, 4, "frame")
        self.assertEqual(previous.roots, [first])
        self.assertEqual(bank.derived_graph.roots, [first, second])
        self.assertEqual(bank.derived_nodes[first].identity, bank.derived_nodes[second].identity)
        self.assertEqual(bank.derived_nodes[first].origin, "stage")
        np.testing.assert_array_equal(bank.derived_columns(np.array([[.5, 0, 0, 0]])), [[1., 0.]])

    def test_validated_frame_nodes_are_shared_with_value_and_stage(self):
        cfg = SystemConfig(max_episode_steps=64, experience_frame_window=32)
        system = build_search_system(NestedStream, cfg, stage_search=True, concept_growth=True,
                                     shared_concept_slots=6, node_circuit_gpu=False, beam_width=4)
        provider = system.value.feature_provider
        dim = provider.dim
        rows = system.collect_round(512)
        system.fit(rows)
        bank = system.node_bank
        self.assertTrue(bank.derived_nodes)
        self.assertEqual(list(bank.derived_nodes), system.world.concepts.roots)
        self.assertEqual(list(bank.derived_nodes), system.stage_bridge._shared.roots)
        x = np.stack([r.obs for r in rows[:16]])
        block = provider.transform_batch(x)
        self.assertEqual(block.shape, (16, dim))
        np.testing.assert_array_equal(block[:, -7:-1], bank.derived_columns(x))
        system.fit(rows)
        self.assertEqual(list(bank.derived_nodes), system.world.concepts.roots)

    def test_action_budget_is_equivariant_to_renaming(self):
        from core.arch.concepts import _propose

        def sampled(actions, seed):
            graph = ConceptGraph()
            _propose(graph, np.zeros((len(actions), 1)), actions,
                     np.ones((len(actions), 1)), seed)
            return {node["value"] for node in graph.nodes.values() if node["op"] == "action"}

        actions = np.repeat(np.arange(16), 4)
        seen = set()
        for seed in range(12):
            chosen = sampled(actions, seed)
            self.assertEqual(len(chosen), 8)
            self.assertEqual(sampled(101 - actions, seed), {101 - a for a in chosen})
            seen.update(chosen)
        self.assertEqual(seen, set(range(16)))


    def test_action_concept_reaches_search_without_writing_tree(self):
        system = build_search_system(ActionStream, SystemConfig(horizon=1, max_episode_steps=64),
                                     concept_growth=True, step_stride=1, node_circuit_gpu=False)
        rng = np.random.default_rng(47)
        system.behavior.act = lambda state, history: int(rng.integers(2))
        system.fit(system.collect_round(512))
        self.assertTrue(any(n["op"] == "action" for n in system.world.concepts.nodes.values()))

        class Readout:
            def predict_batch(self, x):
                return np.zeros(len(x)), x[:, -1]

        for bit in (0, 1):
            plan = system.planner.plan(State(np.array([bit, 0, 0, 0.])), system.world,
                                       Readout(), system.objective, (0, 1), np.zeros(0))
            self.assertEqual(plan.first_action, 1 - bit)
        self.assertEqual(len(system.experience_tree.frames), 512)

    def test_previous_frame_in_training_and_rollout(self):
        memory = WindowMemory(4)
        system = build_search_system(LagStream, SystemConfig(max_episode_steps=64),
                                     memory=memory, concept_growth=True, node_circuit_gpu=False)
        system.fit(system.collect_round(512))
        x = np.zeros((2, 12))
        x[:, 0] = x[:, 4] = .6
        x[:, 8] = [-.1, .8]
        snapshot = memory.vector()
        nxt = system.world.predict_batch(x, [0, 1])
        np.testing.assert_allclose(nxt[:, 3], [.7, .2], atol=1e-5)
        np.testing.assert_array_equal(nxt[:, 8:], x[:, 4:8])
        np.testing.assert_array_equal(snapshot, memory.vector())
        self.assertEqual(system.experience_tree.concept_input(64, True)[4:], [0.] * 4)

    def test_sharing_versions_and_logic(self):
        g = ConceptGraph()
        x, y = [g.add("input", value=i) for i in range(2)]
        distance = g.add("abs", g.add("sub", x, y))
        near = g.add("lt", distance, g.add("const", value=2))
        wider = g.add("lt", distance, g.add("const", value=3))
        self.assertNotEqual(near, wider)
        self.assertEqual(g.nodes[near]["identity"], g.nodes[wider]["identity"])
        rule = g.add("and", wider, g.add("not", near))
        self.assertEqual(g.add("and", g.add("not", near), wider), rule)
        g = ConceptGraph.restore(json.loads(json.dumps(g.snapshot([rule]))))
        np.testing.assert_array_equal(g.columns([[1, 1], [2, 0], [-4, 0]])[:, 0], [0, 1, 0])
        with self.assertRaises(ValueError):
            g.add("or", x, rule)
        with self.assertRaises(KeyError):
            g.add("abs", "missing")

    def test_growth_in_real_fit_and_branch_replay(self):
        system = build_search_system(NestedStream, SystemConfig(max_episode_steps=64),
                                     concept_growth=True, node_circuit_gpu=False, beam_width=4)
        rows = system.collect_round(512)
        system.fit(rows)
        tree = system.experience_tree
        model = system.world
        self.assertTrue(model.concepts.roots)
        self.assertEqual(tree.concept_values(0), {})
        system.fit(rows)
        self.assertEqual(len(tree.concept_rounds), 1)
        states = np.array([[a, b, c, 0] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
        actions = np.zeros(len(states), dtype=int)
        pred = model.predict_batch(states, actions)
        expected = (states[:, 0] & states[:, 1]) ^ states[:, 2]
        np.testing.assert_allclose(pred[:, 3], expected, atol=1e-4)
        for x, y in zip(states, pred):
            np.testing.assert_allclose(model.predict(State(x), 0, np.zeros(0)).as_array(), y)
        self.assertEqual(len(tree.frames), 512)
        system.collect_round(4)
        values = tree.concept_values(512)
        self.assertEqual(list(values), model.concepts.roots)
        self.assertIsNotNone(tree.frames[512].prediction)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "memory.json"
            tree.save(path)
            loaded = ExperienceTree.load(path)
        self.assertEqual(loaded.concept_values(512), values)
        self.assertEqual(loaded.concept_rounds, tree.concept_rounds)

    def test_heldout_reversal_does_not_promote(self):
        system = build_search_system(NestedStream, SystemConfig(max_episode_steps=1),
                                     concept_growth=True, node_circuit_gpu=False)
        rows = system.collect_round(256)
        for row, frame in zip(rows[192:], system.experience_tree.frames[192:]):
            row.next_obs[3] = 1 - row.next_obs[3]
            frame.after[3] = row.next_obs[3]
        system.fit(rows)
        self.assertFalse(system.experience_tree.concept_rounds[-1]["graph"]["roots"])
