"""Tests for prediction-side static feature extraction."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch import (
    PointMass,
    Signal,
    State,
    StateTransition,
    StaticStateFeatures,
    SystemConfig,
    build_search_system,
)


def _rows() -> list[StateTransition]:
    rows = []
    for episode in range(2):
        for step in range(5):
            x = np.asarray([float(step), float(step * (episode + 1))])
            y = np.asarray([
                float(step + 1), float((step + 1) * (episode + 1)),
            ])
            rows.append(StateTransition(
                state=State(x), action=0, next_state=State(y),
                signal=Signal(), episode=episode, step=step,
            ))
    return rows


class StaticFeatureTests(unittest.TestCase):
    def test_transform_matches_explicit_expansion(self) -> None:
        features = StaticStateFeatures(
            drop_drift=False, augment_abs=True, augment_quadratic=True,
        )
        features.fit([])
        X = np.asarray([[1.0, 2.0], [3.0, 4.0]])
        expected = np.concatenate([
            X,
            np.abs(X),
            X[:, :1] ** 2,
            X[:, 1:] ** 2,
            (X[:, :1] * X[:, 1:]),
        ], axis=1)
        np.testing.assert_allclose(features.transform(X), expected)

    def test_detects_pure_clock_but_keeps_informative_channel(self) -> None:
        features = StaticStateFeatures(drop_drift=True)
        features.fit(_rows())
        self.assertEqual(features.keep_cols, [1])

    def test_explicit_keep_columns_are_used(self) -> None:
        features = StaticStateFeatures(
            drop_drift=False, augment_abs=False, augment_quadratic=False,
        )
        X = np.asarray([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(
            features.transform(X, keep_cols=[0, 2]),
            [[1.0, 3.0]],
        )

    def test_factory_shares_one_extractor_with_field_and_bank(self) -> None:
        config = SystemConfig(
            rounds=1, steps_per_round=1, max_episode_steps=1,
            horizon=1, seed=0,
        )
        system = build_search_system(
            lambda seed: PointMass(seed=seed), config,
            n_trees=2, max_depth=1, ensemble_rounds=1,
        )
        extractor = system.value.feature_extractor
        self.assertIsInstance(extractor, StaticStateFeatures)
        self.assertIs(system.value.field.features, extractor)
        X = np.asarray([[1.0, -2.0]])
        np.testing.assert_allclose(
            extractor.transform(X),
            system.value.field._augment(X),
        )

    def test_target_builder_and_readout_bank_ownership(self) -> None:
        from core.arch.forest_field import LocalForestValue
        from core.arch.targets import TargetBuilder

        rows = _rows()
        builder = TargetBuilder(value_gamma=0.9, pain_gamma=0.8, pain_horizon=1)
        built = builder.build(rows)
        self.assertEqual(built.xs.shape, (10, 2))
        self.assertEqual(built.has_next.tolist(), [True, True, True, True, False] * 2)

        f1 = LocalForestValue(
            n_trees=4, max_depth=2, drop_drift=False, use_boundary_rules=False, seed=0,
        )
        f1.fit(rows)
        f2 = LocalForestValue(
            n_trees=4, max_depth=2, drop_drift=False, use_boundary_rules=False, seed=0,
        )
        f2.features.fit(rows)
        f2.fit(rows, targets=f2.target_builder.build(rows), fit_features=False)
        probe = np.array([[0.2, 0.1], [0.4, 0.3]])
        p1, v1 = f1.predict_batch(probe)
        p2, v2 = f2.predict_batch(probe)
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_array_equal(v1, v2)

        config = SystemConfig(
            rounds=1, steps_per_round=10, max_episode_steps=5,
            horizon=1, seed=0,
        )
        system = build_search_system(
            lambda seed: PointMass(seed=seed), config,
            n_trees=2, max_depth=2, ensemble_rounds=1,
        )
        self.assertIsNotNone(system.value.target_builder)
        del system.value.field.__dict__["target_builder"]
        system.value.field.__setstate__(system.value.field.__dict__)
        self.assertIsNotNone(system.value.field.target_builder)

    def test_interaction_design_and_ensemble_std(self) -> None:
        from core.arch.forest_field import LocalForestValue

        Z = np.asarray([[1.0, -2.0], [0.5, 3.0]])
        np.testing.assert_allclose(
            StaticStateFeatures.interaction_design(Z, quadratic=False), Z,
        )
        quad = StaticStateFeatures.interaction_design(Z, quadratic=True)
        self.assertEqual(quad.shape, (2, 5))
        field = LocalForestValue(
            n_trees=2, max_depth=1, drop_drift=False,
            use_boundary_rules=False, risk_model="quadratic", seed=0,
        )
        np.testing.assert_allclose(field._risk_design(Z), quad)
        field_lin = LocalForestValue(
            n_trees=2, max_depth=1, drop_drift=False,
            use_boundary_rules=False, risk_model="linear", seed=0,
        )
        np.testing.assert_allclose(field_lin._risk_design(Z), Z)

        forest = LocalForestValue(
            n_trees=2, max_depth=1, drop_drift=False,
            use_boundary_rules=False, ensemble_rounds=2, seed=0,
        )
        forest.fit(_rows())
        np.testing.assert_allclose(forest.predict_ensemble_std(Z), [0.0, 0.0])
        rows_b = [
            StateTransition(
                state=r.state, action=r.action, next_state=r.next_state,
                signal=Signal(dopamine=r.signal.dopamine, pain=1.0, done=True),
            )
            for r in _rows()
        ]
        forest.fit(rows_b)
        stds = forest.predict_ensemble_std(np.asarray([[0.0, 0.0], [1.0, 1.0]]))
        self.assertEqual(stds.shape, (2,))
        self.assertTrue(np.all(stds > 0.0))

    def test_circuit_memory_integrator_and_differentiator(self) -> None:
        from core.arch.reference import CircuitMemory

        mem = CircuitMemory(2)
        self.assertEqual(mem.dim, 4)
        mem.update(np.asarray([1.0, -2.0]))
        np.testing.assert_allclose(mem.vector(), [1.0, -2.0, 0.0, 0.0])
        mem.update(np.asarray([2.0, -4.0]))
        vec = mem.vector()
        self.assertGreater(vec[2], 0.0)
        self.assertLess(vec[3], 0.0)
        mem.reset()
        np.testing.assert_allclose(mem.vector(), [0.0, 0.0, 0.0, 0.0])

        config = SystemConfig(
            rounds=1, steps_per_round=2, max_episode_steps=2,
            horizon=1, seed=0,
        )
        system = build_search_system(
            lambda seed: PointMass(seed=seed), config,
            n_trees=2, max_depth=1, ensemble_rounds=1,
            circuit_memory=True,
        )
        self.assertIsInstance(system.memory, CircuitMemory)
        self.assertEqual(
            system.node_bank.dim,
            system.encoder.dim + system.memory.dim,
        )

    def test_circuit_memory_step_batch_and_extra_col_filtering(self) -> None:
        from core.arch.reference import CircuitMemory, RidgeWorldModel

        mem = CircuitMemory(2)
        mem.update(np.asarray([1.0, 2.0]))
        v0 = mem.vector()[None, :]
        next_obs = np.asarray([[3.0, -1.0]])
        stepped = mem.step_batch(v0, next_obs)
        mem.update(next_obs[0])
        np.testing.assert_allclose(stepped[0], mem.vector())

        world = RidgeWorldModel(
            6, (0, 1), obs_dim=2, memory_step_fn=mem.step_batch,
        )
        rows = []
        for i in range(25):
            s = np.asarray([float(i) * 0.1, 0.5, 0.0, 0.0, 0.0, 0.0])
            ns = np.asarray([float(i + 1) * 0.1, 0.5, 0.0, 0.0, 0.0, 0.0])
            rows.append(StateTransition(
                state=State(s), action=0, next_state=State(ns),
                signal=Signal(dopamine=0.0, pain=0.0, done=False),
                episode=0, step=i,
            ))
        world.fit(rows)
        self.assertEqual(world.weights.shape[1], 2)
        pred = world.predict_batch(
            np.asarray([[0.0, 0.5, 0.0, 0.0, 0.0, 0.0]]), np.asarray([0]),
        )
        self.assertEqual(pred.shape, (1, 6))

        rng = np.random.RandomState(0)
        filt_rows = []
        for i in range(40):
            x0 = float(rng.randn())
            x_useful = float(rng.randn())
            x_noise = float(rng.randn())
            s = np.asarray([x0, 2.0 * x0, x_useful, x_noise])
            filt_rows.append(StateTransition(
                state=State(s), action=0, next_state=State(s),
                signal=Signal(dopamine=3.0 * x_useful, pain=0.0, done=False),
                episode=i // 10, step=i % 10,
            ))
        extractor = StaticStateFeatures(
            drop_drift=False, core_dim=1, min_extra_corr=0.2,
        )
        extractor.fit(filt_rows)
        self.assertIn(0, extractor.keep_cols)
        self.assertNotIn(1, extractor.keep_cols)
        self.assertIn(2, extractor.keep_cols)
        self.assertNotIn(3, extractor.keep_cols)


if __name__ == "__main__":
    unittest.main()
