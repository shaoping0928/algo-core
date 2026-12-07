import inspect
import unittest
import numpy as np

from core.arch import (
    Constraint,
    EdgeModel,
    FeatureSpec,
    PrecisionReport,
    StateNode,
    StateTaxonomy,
    state_taxonomy,
)


class StateTaxonomyTests(unittest.TestCase):
    def test_constraint_matching_and_split_boundary(self):
        rng = np.random.RandomState(0)
        states = rng.uniform(-1.0, 1.0, size=(200, 3))
        actions = rng.randint(0, 2, size=200)
        episodes = np.repeat(np.arange(10), 20)

        tax = StateTaxonomy(min_support=5, max_features=3)
        tax.fit(states, actions, episodes)
        left, right = tax.split(0, Constraint(feature=0, op="<=", threshold=0.0))
        assigned = tax.assign(states)
        self.assertTrue(np.all((assigned == left) | (assigned == right)))
        self.assertTrue(np.all(states[assigned == left, 0] <= 0.0))
        self.assertTrue(np.all(states[assigned == right, 0] >= 0.0))

    def test_switching_system_precision_jumps_after_split(self):
        rng = np.random.RandomState(1)
        states, actions, episodes = [], [], []
        for ep in range(30):
            x = np.asarray([rng.uniform(-1.0, 1.0), rng.uniform(-0.5, 0.5)], dtype=float)
            for _ in range(25):
                a = int(rng.randint(0, 2))
                states.append(x.copy())
                actions.append(a)
                episodes.append(ep)
                if x[0] <= 0.0:
                    x = np.asarray([0.8 * x[0] + 0.3 * a + 0.1, 0.6 * x[1] - 0.2 * a])
                else:
                    x = np.asarray([-0.7 * x[0] - 0.4 * a + 0.2, 0.9 * x[1] + 0.3 * a])
        S = np.asarray(states)
        A = np.asarray(actions)
        E = np.asarray(episodes)

        tax = StateTaxonomy(precision_target=0.9, min_support=20, max_features=4, auto_split=False)
        rep_root = tax.fit(S, A, E)
        self.assertLess(rep_root.weighted_precision, 0.8)

        tax_auto = StateTaxonomy(precision_target=0.9, min_support=20, max_features=4, auto_split=True)
        rep_split = tax_auto.fit(S, A, E)
        self.assertGreater(len(tax_auto.nodes), 1)
        self.assertGreater(rep_split.weighted_precision, 0.98)
        self.assertGreater(rep_split.retained_edges, 0)
        pred, dst, prec = tax_auto.predict(S[0], int(A[0]))
        self.assertEqual(pred.shape, (2,))
        self.assertIn(dst, tax_auto.nodes)
        self.assertGreater(prec, 0.9)

    def test_smooth_continuous_system_stops_at_root(self):
        rng = np.random.RandomState(2)
        states, actions, episodes = [], [], []
        for ep in range(25):
            x = np.asarray([rng.uniform(-1.0, 1.0), rng.uniform(-0.5, 0.5)], dtype=float)
            for _ in range(20):
                a = int(rng.randint(0, 2))
                states.append(x.copy())
                actions.append(a)
                episodes.append(ep)
                x = np.asarray([0.85 * x[0] + 0.2 * a, 0.9 * x[1] - 0.1 * a])
        tax = StateTaxonomy(precision_target=0.9, min_support=20, max_features=4, auto_split=True)
        rep = tax.fit(np.asarray(states), np.asarray(actions), np.asarray(episodes))
        self.assertEqual(len(tax.nodes), 1)
        self.assertGreater(rep.weighted_precision, 0.99)

    def test_parent_abstraction_keeps_deep_features_when_ablation_improves(self):
        rng = np.random.RandomState(3)
        states, actions, episodes = [], [], []
        for ep in range(40):
            x = np.asarray([rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)], dtype=float)
            for _ in range(25):
                a = int(rng.randint(0, 2))
                states.append(x.copy())
                actions.append(a)
                episodes.append(ep)
                # Coupled bilinear parent transition: x_next depends on x0 * x1
                nx0 = 0.4 * x[0] + 0.8 * (x[0] * x[1]) + 0.2 * a
                nx1 = 0.5 * x[1] - 0.3 * (x[0] * x[1]) - 0.1 * a
                x = np.clip(np.asarray([nx0, nx1]), -1.5, 1.5)
        tax = StateTaxonomy(
            precision_target=0.98,
            min_support=25,
            max_features=4,
            auto_split=True,
            abstract_parents=True,
            min_ablation_gain=0.05,
        )
        tax.fit(np.asarray(states), np.asarray(actions), np.asarray(episodes))
        diag = tax.diagnostics()
        self.assertGreater(len(diag["parent_abstractions"]), 0)
        root_abs = diag["parent_abstractions"][0]
        self.assertTrue(root_abs["kept_deep"])
        self.assertGreater(root_abs["with_deep_precision"], root_abs["stable_only_precision"] + 0.05)
        self.assertGreater(len(root_abs["deep_ops"]), 0)

    def test_cross_task_same_api_smoke(self):
        from core.arch.world import make_flappy_env
        from core.legacy.env.cartpole_env import DelayedCartPole

        rng = np.random.RandomState(7)
        for name, make_fn in (
            ("flappy", make_flappy_env(max_t=200, lag=3)),
            ("cartpole", lambda s: DelayedCartPole(seed=s, lag=0)),
        ):
            states, actions, episodes = [], [], []
            for ep in range(15):
                env = make_fn(ep)
                obs = env.reset()
                done = False
                while not done and len(states) < 600:
                    a = int(rng.randint(0, 2))
                    states.append(np.asarray(obs, dtype=float))
                    actions.append(a)
                    episodes.append(ep)
                    obs, _, done = env.step(a)
            tax = StateTaxonomy(precision_target=0.9, min_support=20, max_features=6, auto_split=True)
            rep = tax.fit(np.asarray(states), np.asarray(actions), np.asarray(episodes))
            self.assertGreater(rep.total_edges, 0, msg=name)
            self.assertGreater(rep.weighted_precision, 0.7, msg=name)

    def test_explicit_next_states_and_val_zero_support(self):
        rng = np.random.RandomState(11)
        n = 60
        X = rng.randn(n, 3)
        A = rng.randint(0, 2, size=n)
        E = np.arange(n) // 10
        Y = X * 0.9 + np.column_stack([A * 0.2, -A * 0.1, np.zeros(n)])

        tax0 = StateTaxonomy(auto_split=False, val_fraction=0.0, ridge=1e-6)
        rep0 = tax0.fit(X, A, E, next_states=Y)
        self.assertEqual(rep0.edge_summaries[0]["support"], n)
        self.assertGreater(rep0.weighted_precision, 0.999)

        tax_refit = StateTaxonomy(auto_split=False, val_fraction=0.3, ridge=1e-6, refit_full=True)
        rep_refit = tax_refit.fit(X, A, E, next_states=Y)
        self.assertEqual(rep_refit.edge_summaries[0]["support"], n)
        self.assertGreater(rep_refit.weighted_precision, 0.999)

    def test_source_has_no_task_specific_tokens(self):
        src = inspect.getsource(state_taxonomy).lower()
        for token in ("flappy", "cartpole", "pendulum", "mountaincar", "pipe_"):
            self.assertNotIn(token, src)


if __name__ == "__main__":
    unittest.main()
