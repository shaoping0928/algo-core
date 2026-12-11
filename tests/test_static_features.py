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


if __name__ == "__main__":
    unittest.main()
