"""Guard the data boundaries and trace diagnostics, not particular model scores."""
import unittest

import numpy as np

from core.arch import build_search_system, build_symbol_world, SystemConfig, WindowMemory
from core.arch.split_thresholds import binary_midpoint
from probes.learning_quality_audit import (
    BITS, BitsWorld, RandomActions, TEST_ORDER, TRAIN_ORDER, exact_rules, records,
    rule, snapshots, table, ConceptGraph, control_run,
)


class RuleAuditTests(unittest.TestCase):
    def test_balanced_and_disjoint_orders(self):
        self.assertFalse(set(map(tuple, TRAIN_ORDER)) & set(map(tuple, TEST_ORDER)))
        for check in (False, True):
            items, bits = records("select", np.random.default_rng(17), 8, check)
            unique, counts = np.unique(bits, return_counts=True, axis=0)
            np.testing.assert_array_equal(unique, BITS)
            np.testing.assert_array_equal(counts, np.full(16, 8))
            np.testing.assert_array_equal(items[:, -1], rule("select", bits)+12)
            changed = bits.copy()
            changed[:, 3] ^= 1
            np.testing.assert_array_equal(rule("select", bits) != rule("select", changed),
                                          bits[:, 0] != bits[:, 1])

    def test_snapshot_excludes_own_answer_across_chunks(self):
        rows, _ = records("xor", np.random.default_rng(3), 10)
        m = build_symbol_world(list("0123456789abcd"), propagation="conditional",
                               trace_scale=8., hidden_dim=16)
        m.fit_stream(rows.ravel(), epochs=1)
        original = snapshots(m, rows)
        rows[128, -1] = 25-rows[128, -1]
        changed = snapshots(m, rows)
        for a, b in zip(original, changed):
            np.testing.assert_array_equal(a[:129], b[:129])
        self.assertTrue(np.any(original[0][129] != changed[0][129]))

    def test_action_truth_and_column_order(self):
        for task in ("choice", "triple_choice"):
            order = np.array([3, 2, 0, 1])
            x, acts, targets = table(task, order, False)
            env = BitsWorld(42, task, order)
            obs = env.reset()
            for i in range(32):
                action = i % 2
                idx = (x == obs).all(axis=1) & (acts == action)
                obs, signal, _ = env.step(action)
                self.assertTrue(idx.any())
                self.assertTrue(np.all(targets[idx] == signal.dopamine))
                self.assertEqual(obs[0] > 0, bool(signal.dopamine))

    def test_complement_is_an_exact_predictor(self):
        g = ConceptGraph()
        a = g.add("input", value=0)
        mask = g.add("gt", a, g.add("const", value=0))
        g.roots = [mask, g.add("not", mask)]
        values = g.evaluate(2.*BITS-1)
        self.assertEqual(len(exact_rules(g, g.roots, values, BITS[:, 0])), 2)
        self.assertFalse(exact_rules(g, g.roots, values, BITS[:, 1]))

    def test_binary_splits_keep_endpoints_separate(self):
        self.assertEqual(binary_midpoint(np.array([3., 7., 7., 7.])), 5.)
        for values in ([1., 2., 3.], [5., 5.], [1., np.nan], [-np.inf, 1.]):
            self.assertIsNone(binary_midpoint(np.array(values)))
        low = np.nextafter(1., 0.)
        self.assertEqual(binary_midpoint(np.array([low, 1.])), low)

    def test_window_concepts_match_replay_and_roll_forward(self):
        order = np.arange(4)
        system = build_search_system(
            lambda seed: BitsWorld(seed, "lag2", order),
            config=SystemConfig(seed=7, max_episode_steps=128, max_history=0, steps_per_round=256),
            memory=WindowMemory(4, history=3), concept_growth=True, node_circuit_gpu=False, n_trees=2)
        system.behavior = RandomActions(7)
        system.begin_training_round()
        batch = system.collect_round()
        encoded = system.fit(batch)
        world, tree = system.world, system.experience_tree
        self.assertEqual(world.concept_lag, 2)
        states = np.stack([row.state.as_array() for row in encoded])
        expected = [tree.concept_input(i, 2) for i in range(len(batch))]
        np.testing.assert_array_equal(world.concept_inputs(states), expected)
        with self.assertRaises(ValueError):
            world.concept_inputs(states[:, :12])
        x, actions, target = table("lag2", order, False)
        nxt = world.predict_batch(x, actions)
        np.testing.assert_array_equal(nxt[:, 3] > 0, target)
        np.testing.assert_array_equal(world.concept_inputs(nxt)[:, 4:], x[:, 4:12])

    def test_closed_loop_and_baseline_stay_separate(self):
        results = control_run("choice", 7)["rows"]
        self.assertEqual([r["n"] for r in results], list(range(256, 1537, 256)))
        self.assertIsNone(results[0]["real_before_fit"])
        for run in results:
            self.assertEqual(len(run["decisions"]), 16)
            self.assertEqual(len(run["plan_trace"]["midpoint"]), 16)
        final = results[-1]
        self.assertEqual(final["actual_ties"], 0)
        self.assertEqual(final["changed_thresholds"], 0)
        self.assertEqual(final["plan_trace"]["chosen"], final["plan_trace"]["expected"])
        for label in ("endpoint", "inside", "outside"):
            self.assertEqual(final[label + "_correct"], 1.)
        for k in ("frozen_returns", "shadow_returns"):
            self.assertEqual(len(results[-1][k]), 2)
            self.assertTrue(all(0 <= v <= 256 for v in results[-1][k]))
