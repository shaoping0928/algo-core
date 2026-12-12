from dataclasses import asdict
import pickle
import unittest

import numpy as np

from core.arch import ConceptGraph, Signal, State, SystemConfig, build_search_system
from core.arch.reference import RidgeWorldModel
from core.arch.transition_patches import TransitionPatches
from core.arch.types import StateTransition


class PatchTests(unittest.TestCase):
    def test_product_guard_without_a_single_column_separator(self):
        # Vary scale so absolute sums and differences overlap across groups.
        magnitudes = np.array([[1., 1.], [2., 9.], [9., 2.], [5., 5.]])
        same = np.vstack([magnitudes, -magnitudes])
        opposite = same * [1., -1.]
        x = np.vstack([same, opposite, opposite, opposite])
        residual = np.where(x[:, 0] * x[:, 1] > 0., 7., 0.)
        bank = TransitionPatches()
        bank.fit(x, np.zeros(len(x)), residual[:, None])
        pred = bank.apply(np.array([[1., 1.], [-1., 1.]]), [0, 0], np.zeros((2, 1)))
        np.testing.assert_allclose(pred[:, 0], [7., 0.])

    def test_numeric_effect_reuses_a_derived_concept(self):
        graph = ConceptGraph()
        a, b = (graph.add("input", value=i) for i in (1, 2))
        graph.roots = [graph.add("add", a, b)]
        x = np.random.default_rng(6).uniform(1., 3., (80, 4))
        x[:, 0] = 0.
        x[:16, 0] = 1.
        residual = x[:, 0] * (x[:, 1] + x[:, 2]) * x[:, 3]
        bank = TransitionPatches()
        bank.fit(x, np.zeros(80), residual[:, None], concepts=graph)
        pred = bank.apply(np.array([[1., 3., 4., 5.], [0., 3., 4., 5.]]),
                          [0, 0], np.zeros((2, 1)))
        np.testing.assert_allclose(pred[:, 0], [35., 0.])

    def test_pair_budget_can_find_late_columns_after_permutation(self):
        rng = np.random.default_rng(91)
        # Neither operand alone separates the two groups.
        x = rng.normal(size=(80, 56))
        x[:64, -2:] = [[-1., -1.], [1., 1.]] * 32
        x[64:, -2:] = [[-9., 9.], [9., -9.]] * 8
        actions = np.full(len(x), 17)
        target = (x[:, -2] - x[:, -1])[:, None]
        query = x[[0, 64, 65]].copy()
        query[:, -2:] = [[3., 3.], [12., -4.], [-8., 5.]]
        for order in (np.arange(56), np.arange(56)[::-1], rng.permutation(56)):
            bank = TransitionPatches()
            bank.fit(x[:, order], actions, target)
            pred = bank.apply(query[:, order], [17]*3, np.zeros((3, 1)))
            np.testing.assert_allclose(pred[:, 0], [0., 16., -13.])

    def test_live_system_two_modes_and_replay_has_no_credit(self):
        class Stream:
            obs_dim = 2
            action_space = (0, 1)

            def __init__(self, seed):
                self.x = np.array([float(seed % 40), np.sin(seed)])

            def reset(self):
                return self.x

            def step(self, action):
                y = self.x.copy()
                y[1] += {0: -3., 39: 4.}.get(self.x[0], 0.)
                return y, Signal(), False

        system = build_search_system(Stream, SystemConfig(max_episode_steps=1),
                                     transition_patches=True, node_circuit_gpu=False, beam_width=3)
        system.behavior.act = lambda state, history: 0
        rows = system.collect_round(240)
        system.fit(rows)
        model = system.world
        self.assertEqual(len(model.patches.rules), 2)
        preds = model.predict_batch([[0, 0], [39, 0], [18, 0]], [0, 0, 0])
        np.testing.assert_allclose(preds[:, 1], [-3, 4, 0], atol=1e-5)
        self.assertFalse(any(s.visits for s in model.patches.evidence.values()))
        more = system.collect_round(80)
        self.assertTrue(all(s.visits == 2 and s.credit > 0 for s in model.patches.evidence.values()))
        system.fit(rows + more)
        system.evaluate(2)
        self.assertEqual([r.visits for r in model.patches.evidence.values()], [2, 2])

    def setUp(self):
        # Two previously disjoint guards can meet in a later observation.
        self.x = np.array([[0., 0.]] * 8 + [[1., 0.]] * 2 + [[0., 1.]] * 2)
        self.a = np.zeros(len(self.x), dtype=int)
        self.y = (3*self.x[:, 0] - 5*self.x[:, 1])[:, None]

    def test_competition_credit_and_real_only_settlement(self):
        bank = TransitionPatches()
        bank.fit(self.x, self.a, self.y)
        self.assertEqual(len(bank.rules), 2)
        self.assertEqual({r.target for r in bank.rules}, {0})
        np.testing.assert_allclose(bank.apply(self.x, self.a, np.zeros_like(self.y)), self.y)
        both = np.ones((1, 2))
        def decision():
            return bank.apply(both, [0], np.array([[10.]]))[0, 0]
        self.assertEqual(decision(), 10.)
        self.assertFalse(any(s.visits for s in bank.evidence.values()))
        bank.observe((1, 0), both, 0, [10.], [13.])
        self.assertEqual(decision(), 13.)
        bank.rules = bank.rules[::-1]
        self.assertEqual(decision(), 13.)
        bank.observe((1, 0), both, 0, [10.], [5.])
        self.assertEqual([s.visits for s in bank.evidence.values()], [1, 1])
        # Reverse the relation. The old winner cannot get credit for the
        # prediction of its competitor, or overwrite the output twice.
        bank.observe((1, 1), both, 0, [decision()], [5.])
        bank.observe((1, 2), both, 0, [decision()], [5.])
        self.assertEqual(decision(), 5.)
        self.assertEqual(bank.apply([[1., 0.]], [0], np.array([[10.]]))[0, 0], 10.)

    def test_credit_survives_refit_but_not_changed_effect(self):
        bank = TransitionPatches()
        bank.fit(self.x, self.a, self.y)
        for step in range(2):
            bank.observe((0, step), [[1., 0.]], 0, [3.], [0.])
        restored = pickle.loads(pickle.dumps(bank))
        restored.fit(self.x, self.a, self.y)
        out = restored.apply(self.x, self.a, np.zeros_like(self.y))
        self.assertEqual(out[8, 0], 0.)
        self.assertEqual(out[10, 0], -5.)
        restored.fit(self.x, self.a, self.y*2)
        self.assertTrue(all(s.visits == 0 for s in restored.evidence.values()))

    def test_one_channel_can_mix_constant_and_transfer(self):
        x = np.array([[0., 0.]]*8 + [[1., 0.], [2., 0.], [0., 1.], [0., 2.]])
        residual = np.where(x[:, 0] > 0, 7., x[:, 1] - x[:, 0])[:, None]
        bank = TransitionPatches()
        bank.fit(x, self.a, residual)
        np.testing.assert_allclose(bank.apply([[3., 0.], [0., 4.]], [0, 0], np.zeros((2, 1))),
                                   [[7.], [4.]])

    def test_multi_write_is_simultaneous_and_rejects_unrelated_noise(self):
        x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]] * 3)
        a = np.arange(len(x)) % 2
        delta = np.zeros((len(x), 4))
        delta[:, 0] = 10*x[:, 0]
        delta[:, 1] = 2*a
        delta[:, 2] = (x[:, 0] - x[:, 1])
        delta[2, 3] = 4.
        bank = TransitionPatches()
        bank.fit(x, a, delta)
        self.assertEqual([r.target for r in bank.rules], [0, 1, 2])
        expected = delta.copy()
        expected[:, 3] = 0.
        base = np.zeros_like(delta)
        np.testing.assert_allclose(bank.apply(x, a, base.copy()), expected)
        bank.rules = bank.rules[::-1]
        np.testing.assert_allclose(bank.apply(x, a, base.copy()), expected)

    def test_existing_graph_used_as_guard_and_refit_forgets(self):
        x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]] * 3)
        a = np.zeros(len(x), dtype=int)
        g = ConceptGraph()
        atoms = [g.add("gt", g.add("input", value=i), g.add("const", value=.5)) for i in range(2)]
        g.roots = [g.add("and", *atoms)]
        bank = TransitionPatches()
        y = g.columns(x)*2.
        bank.fit(x, a, y, g)
        self.assertEqual(bank.rules[0].guard, g.roots[0])
        bank.fit(x, a, np.zeros_like(y), g)
        self.assertFalse(bank.rules)

    def test_robust_refit_memory_order_replay_and_isolation(self):
        def rows(n):
            return [StateTransition(State(np.array([float(i), 1.])), 0,
                                    State(np.array([float(i + 1 + (7 if i >= 100 else 0)), 0.])),
                                    Signal(), 0, i) for i in range(n)]

        model = RidgeWorldModel(2, [0], obs_dim=1, memory_step_fn=lambda mem, obs: mem+obs,
                                robust_mad=8., transition_patches=True)
        model.fit(rows(101)*2)
        self.assertFalse(model.patches.rules)
        model.fit(rows(103))
        bank = model.patches
        self.assertEqual(len(bank.rules), 1)
        self.assertEqual(bank.rules[0].support, 3)
        self.assertEqual(pickle.loads(pickle.dumps(bank)).rules, bank.rules)
        before = [asdict(r) for r in bank.rules]
        np.testing.assert_allclose(model.predict_batch([[1., 1.], [103., 1.]], [0, 0]),
                                   [[2., 3.], [111., 112.]], atol=1e-5)
        self.assertEqual(before, [asdict(r) for r in bank.rules])
