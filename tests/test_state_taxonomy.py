import inspect
import unittest
import numpy as np

from core.arch import (
    Constraint,
    EdgeModel,
    FeatureSpec,
    PrecisionReport,
    RidgeWorldModel,
    Signal,
    State,
    StateNode,
    StateTaxonomy,
    StateTransition,
    TaxonomyWorldModel,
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
        self.assertTrue(np.all(states[assigned == right, 0] > 0.0))
        left_mask = tax.nodes[left].matches(states)
        right_mask = tax.nodes[right].matches(states)
        self.assertFalse(np.any(left_mask & right_mask))
        self.assertTrue(np.all(left_mask | right_mask))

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

    def test_source_and_parent_models_are_fitted_and_action_aware(self):
        rng = np.random.RandomState(4)
        states, actions, episodes = [], [], []
        for ep in range(30):
            x = np.asarray([rng.uniform(-1.0, 1.0), rng.uniform(-0.5, 0.5)])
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

        tax = StateTaxonomy(
            precision_target=0.9, min_support=20, max_features=4,
            auto_split=True, abstract_parents=True,
        )
        tax.fit(S, A, E)
        diag = tax.diagnostics()
        self.assertGreater(len(diag["source_edges"]), 0)
        self.assertGreater(len(diag["parent_edges"]), 0)
        root_parent = [
            row for row in diag["parent_edges"] if row["src"] == 0
        ]
        self.assertEqual(len(root_parent), 1)
        self.assertGreater(root_parent[0]["precision"], 0.25)
        self.assertGreater(len(tax.nodes[0].parent_model.feature_spec.deep_ops), 0)

        state = np.asarray([-0.5, 0.1])
        pred0, src0, _ = tax.predict(state, 0)
        pred1, src1, _ = tax.predict(state, 1)
        self.assertEqual(src0, src1)
        self.assertGreater(float(np.linalg.norm(pred0 - pred1)), 0.0)
        full0, _, _ = tax.predict_state(state, 0)
        full1, _, _ = tax.predict_state(state, 1)
        self.assertEqual(full0.shape, state.shape)
        self.assertGreater(float(np.linalg.norm(full0 - full1)), 0.0)
        parent_pred, parent_id, parent_prec = tax.predict_parent(state, 0)
        self.assertEqual(parent_id, 0)
        self.assertEqual(
            parent_pred.shape[0], tax.nodes[0].feature_spec.dim,
        )
        self.assertGreater(parent_prec, 0.25)
        batch = tax.predict_batch(np.vstack([state, state]), np.asarray([0, 1]))
        self.assertEqual(batch.shape, (2, 2))
        self.assertGreater(float(np.linalg.norm(batch[0] - batch[1])), 0.0)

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
        self.assertFalse(rep0.edge_summaries[0]["held_out"])
        self.assertGreater(rep0.weighted_precision, 0.999)

        tax_refit = StateTaxonomy(auto_split=False, val_fraction=0.3, ridge=1e-6, refit_full=True)
        rep_refit = tax_refit.fit(X, A, E, next_states=Y)
        self.assertEqual(rep_refit.edge_summaries[0]["support"], n)
        self.assertTrue(rep_refit.edge_summaries[0]["held_out"])
        self.assertGreater(rep_refit.weighted_precision, 0.999)

        tax_strict = StateTaxonomy(
            auto_split=False, val_fraction=0.0, ridge=1e-6,
            require_held_out=True,
        )
        rep_strict = tax_strict.fit(X, A, E, next_states=Y)
        self.assertEqual(rep_strict.retained_edges, 0)

    def test_taxonomy_world_model_maps_predictions_back_to_full_state(self):
        rng = np.random.RandomState(12)
        transitions = []
        for ep in range(12):
            x = rng.randn(3) * 0.5
            for step in range(15):
                action = int(rng.randint(0, 2))
                nxt = 0.9 * x + np.asarray([0.2 * action, -0.1 * action, 0.0])
                transitions.append(StateTransition(
                    state=State(x.copy()),
                    action=action,
                    next_state=State(nxt.copy()),
                    signal=Signal(),
                    episode=ep,
                    step=step,
                ))
                x = nxt
        world = TaxonomyWorldModel(
            3, (0, 1), drop_terminal=True,
            auto_split=False, val_fraction=0.25, ridge=1e-6,
        )
        world.fit(transitions)
        self.assertEqual(world.last_fit_rows, len(transitions))
        state = State(np.asarray([0.2, -0.3, 0.4]))
        pred0 = world.predict(state, 0, np.zeros(0)).as_array()
        pred1 = world.predict(state, 1, np.zeros(0)).as_array()
        self.assertEqual(pred0.shape, state.as_array().shape)
        self.assertGreater(float(np.linalg.norm(pred0 - pred1)), 0.0)
        batch = world.predict_batch(
            np.vstack([state.as_array(), state.as_array()]),
            np.asarray([0, 1]),
        )
        self.assertEqual(batch.shape, (2, 3))
        self.assertGreater(float(np.linalg.norm(batch[0] - batch[1])), 0.0)

    def test_taxonomy_world_model_robust_filter_drops_outlier(self):
        rng = np.random.RandomState(13)
        transitions = []
        for index in range(24):
            state = rng.randn(3) * 0.1
            nxt = 0.9 * state
            transitions.append(StateTransition(
                state=State(state),
                action=int(index % 2),
                next_state=State(nxt),
                signal=Signal(),
                episode=index // 8,
                step=index % 8,
            ))
        transitions.append(StateTransition(
            state=State(np.zeros(3)),
            action=0,
            next_state=State(np.asarray([100.0, 100.0, 100.0])),
            signal=Signal(),
            episode=99,
            step=0,
        ))
        world = TaxonomyWorldModel(
            3, (0, 1), drop_terminal=True, robust_mad=8.0,
            auto_split=False, val_fraction=0.25, ridge=1e-6,
        )
        world.fit(transitions)
        self.assertLess(world.last_fit_rows, len(transitions))

    def test_flat_taxonomy_matches_ridge_on_shared_data(self):
        rng = np.random.RandomState(14)
        n = 180
        states = rng.randn(n, 3)
        actions = rng.randint(0, 2, size=n)
        episodes = np.arange(n) // 20
        next_states = 0.9 * states + np.column_stack([
            actions * 0.2,
            -actions * 0.1,
            np.zeros(n),
        ])
        transitions = [
            StateTransition(
                state=State(states[index]),
                action=int(actions[index]),
                next_state=State(next_states[index]),
                signal=Signal(),
                episode=int(episodes[index]),
                step=index,
            )
            for index in range(n)
        ]
        tax = StateTaxonomy(
            auto_split=False,
            abstract_parents=False,
            val_fraction=0.0,
            ridge=1e-6,
            refit_full=True,
        )
        tax.fit(states, actions, episodes, next_states=next_states)
        ridge = RidgeWorldModel(
            3, (0, 1), ridge=1e-6, history_dim=0,
            drop_terminal=False, robust_mad=0.0,
        )
        ridge.fit(transitions)
        tax_weights = tax.nodes[0].source_model.weights
        ridge_weights = ridge.weights
        self.assertEqual(tax_weights.shape, ridge_weights.shape)
        self.assertLess(float(np.max(np.abs(tax_weights - ridge_weights))), 1e-9)

    def test_taxonomy_rejects_unobserved_actions(self):
        rng = np.random.RandomState(0)
        states = rng.uniform(-1.0, 1.0, size=(40, 3))
        episodes = np.repeat(np.arange(4), 10)
        actions = np.zeros(40, dtype=int)
        tax = StateTaxonomy(
            min_support=3, max_features=3, auto_split=False,
        )
        tax.fit(states, actions, episodes, action_space=(0, 1))
        tax.predict(states[0], 0)
        with self.assertRaises(ValueError):
            tax.predict(states[0], 1)
        with self.assertRaises(ValueError):
            tax.predict_batch(states[:2], np.asarray([0, 1]))

    def test_root_model_covers_all_state_dimensions(self):
        rng = np.random.RandomState(1)
        states = rng.normal(size=(100, 10))
        next_states = states + 1.0
        actions = rng.randint(0, 2, size=100)
        episodes = np.repeat(np.arange(5), 20)
        tax = StateTaxonomy(
            min_support=3, max_features=3, auto_split=False,
        )
        tax.fit(
            states, actions, episodes, next_states=next_states,
        )
        predicted = tax.predict_batch(states[:5], actions[:5])
        self.assertFalse(
            np.allclose(predicted[:, 9], states[:5, 9])
        )

    def test_taxonomy_fails_loudly_when_unfitted(self):
        tax = StateTaxonomy()
        with self.assertRaises(ValueError):
            tax.predict(np.zeros(3), 0)
        with self.assertRaises(ValueError):
            tax.predict_batch(np.zeros((1, 3)), np.asarray([0]))

    def test_taxonomy_world_fails_loudly_when_unfitted(self):
        world = TaxonomyWorldModel(3, (0, 1))
        state = State(np.zeros(3))
        history = np.zeros(0)
        with self.assertRaises(RuntimeError):
            world.predict(state, 0, history)
        with self.assertRaises(RuntimeError):
            world.predict_batch(np.zeros((1, 3)), np.asarray([0]))
        with self.assertRaises(NotImplementedError):
            world.predict_signal(state, 0, history)

    def test_taxonomy_world_selects_history_when_delayed(self):
        rng = np.random.RandomState(42)
        rows = []
        for ep in range(8):
            x = 0.0
            h = np.zeros(0, dtype=float)
            for step in range(15):
                a = int(rng.randint(0, 2))
                delayed_a = int(h[1]) if len(h) >= 2 else 0
                x_next = 0.9 * x + (0.4 if delayed_a == 1 else -0.4)
                rows.append(StateTransition(
                    state=State([x]), action=a, next_state=State([x_next]),
                    signal=Signal(dopamine=1.0, pain=0.0, done=False),
                    episode=ep, step=step, history=h.copy(),
                ))
                x = x_next
                h = np.concatenate([np.asarray([float(a)]), h])[:3]
        world = TaxonomyWorldModel(
            1, (0, 1), history_dim=3, select_history=True,
            auto_split=False, ridge=1e-6, drop_terminal=False,
        )
        world.fit(rows)
        self.assertEqual(world.active_history_dim, 3)
        pred = world.predict_batch(
            np.asarray([[0.0], [0.0]]),
            np.asarray([0, 0]),
            np.asarray([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
        )
        self.assertGreater(float(pred[0, 0]), 0.3)
        self.assertLess(float(pred[1, 0]), -0.3)

    def test_taxonomy_diagnostics_reports_served_precision(self):
        rng = np.random.RandomState(9)
        states = rng.uniform(-1.0, 1.0, size=(80, 2))
        actions = rng.randint(0, 2, size=80)
        episodes = np.repeat(np.arange(8), 10)
        next_states = states * 0.8 + np.column_stack([actions * 0.5, np.zeros(80)])
        tax = StateTaxonomy(auto_split=False, ridge=1e-6)
        tax.fit(states, actions, episodes, next_states=next_states)
        diag = tax.diagnostics()
        self.assertIn("served_precision", diag)
        self.assertGreater(diag["served_precision"], 0.99)

    def test_taxonomy_world_robust_mad_preserves_observed_actions(self):
        rng = np.random.RandomState(13)
        rows = []
        for i in range(40):
            a = 1 if i == 39 else 0
            x = float(rng.uniform(-0.5, 0.5))
            x_next = x + (1.0 if a == 1 else 0.0)
            rows.append(StateTransition(
                state=State([x]), action=a, next_state=State([x_next]),
                signal=Signal(dopamine=1.0, pain=0.0, done=False),
                episode=i // 10, step=i % 10,
            ))
        world = TaxonomyWorldModel(
            1, (0, 1), robust_mad=3.0, auto_split=False, drop_terminal=False,
        )
        world.fit(rows)
        pred = world.predict_batch(np.asarray([[0.0], [0.0]]), np.asarray([0, 1]))
        self.assertEqual(pred.shape, (2, 1))

    def test_source_has_no_task_specific_tokens(self):
        src = inspect.getsource(state_taxonomy).lower()
        for token in ("flappy", "cartpole", "pendulum", "mountaincar", "pipe_"):
            self.assertNotIn(token, src)


if __name__ == "__main__":
    unittest.main()
