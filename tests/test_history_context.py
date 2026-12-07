import unittest

from pathlib import Path

import numpy as np

from core.arch import (
    ContextualPredictiveState,
    ContextualPredictiveStateConfig,
    HistoryContext,
    HistoryContextConfig,
    PredictiveState,
    PredictiveStateConfig,
)


def _delayed_episodes(
    seed=0, episodes=80, length=30, latent=3, obs=5, actions=2, delay=2,
):
    rng = np.random.RandomState(seed)
    matrix = np.diag(rng.uniform(0.75, 0.95, size=latent))
    control = rng.normal(0.0, 0.2, size=(latent, actions))
    emission = rng.normal(0.0, 1.0, size=(obs, latent))
    states = []
    acts = []
    episode_ids = []
    for episode in range(episodes):
        state = rng.normal(0.0, 1.0, size=latent)
        queue = [0] * delay
        for _step in range(length):
            states.append(emission @ state + 0.005 * rng.normal(size=obs))
            action = int(rng.randint(actions))
            acts.append(action)
            episode_ids.append(episode)
            effective = queue.pop(0)
            queue.append(action)
            state = (
                matrix @ state
                + control[:, effective]
                + 0.005 * rng.normal(size=latent)
            )
    return (
        np.vstack(states),
        np.asarray(acts),
        np.asarray(episode_ids),
        emission.shape[1],
    )


def _split(episodes, seed=0):
    unique = sorted(set(int(item) for item in episodes))
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    train_cut = int(0.6 * len(unique))
    return set(unique[:train_cut]), set(unique[train_cut:])


def _evaluate(model, states, actions, episodes, test_eps, horizon, raw_dim):
    errors = []
    actual = []
    grouped = {}
    for index, episode in enumerate(episodes):
        grouped.setdefault(int(episode), []).append(index)
    for episode in sorted(test_eps):
        indices = np.asarray(grouped[episode], dtype=int)
        for position in range(len(indices) - horizon):
            start = indices[position]
            action_seq = [
                int(actions[indices[position + offset]])
                for offset in range(horizon)
            ]
            prediction = model.rollout(states[start], action_seq)
            errors.append(np.asarray(prediction)[:raw_dim])
            actual.append(states[indices[position + horizon]][:raw_dim])
    errors = np.vstack(errors)
    actual = np.vstack(actual)
    variance = np.var(actual, axis=0) + 1e-8
    return float(np.mean(np.mean((errors - actual) ** 2, axis=0) / variance))


class HistoryContextTests(unittest.TestCase):
    def test_transform_respects_episode_boundaries(self):
        states = np.arange(12, dtype=float).reshape(6, 2)
        actions = np.asarray([0, 1, 2, 0, 1, 2])
        episodes = np.asarray([0, 0, 0, 1, 1, 1])
        context = HistoryContext(HistoryContextConfig(
            strides=(1, 2), include_current=True,
        )).fit(states, actions[:, None], episodes)
        augmented = context.transform(states, actions[:, None], episodes)
        self.assertEqual(augmented.shape[0], 6)
        self.assertEqual(
            augmented.shape[1],
            2 + 2 * 2 + 2 * 1,
        )
        # The first row of each episode must not contain the previous episode.
        np.testing.assert_allclose(augmented[0, 2:4], 0.0)
        np.testing.assert_allclose(augmented[3, 2:4], 0.0)
        np.testing.assert_allclose(augmented[2, 2:4], states[1])
        self.assertEqual(len(context.feature_names()), augmented.shape[1])

    def test_history_recovers_delayed_action_effect(self):
        states, actions, episodes, raw_dim = _delayed_episodes()
        train_eps, test_eps = _split(episodes)
        train = np.isin(episodes, list(train_eps))
        test = np.isin(episodes, list(test_eps))

        raw_model = PredictiveState(PredictiveStateConfig(
            horizons=(1, 5, 10), max_dim=min(8, states.shape[1]),
            val_fraction=0.2, seed=0,
        )).fit(states[train], actions[train], episodes[train])
        raw_error = _evaluate(
            raw_model, states, actions, episodes, test_eps, 10, raw_dim,
        )

        context = HistoryContext(HistoryContextConfig(
            strides=(1, 2, 3), include_current=True,
        )).fit(states[train], actions[train, None], episodes[train])
        augmented = context.transform(states, actions[:, None], episodes)
        history_model = PredictiveState(PredictiveStateConfig(
            horizons=(1, 5, 10), max_dim=min(8, augmented.shape[1]),
            val_fraction=0.2, seed=0,
        )).fit(
            augmented[train], actions[train], episodes[train],
        )
        history_error = _evaluate(
            history_model, augmented, actions, episodes, test_eps, 10, raw_dim,
        )
        self.assertLess(history_error, raw_error)

    def test_contextual_wrapper_selects_history_for_delay(self):
        states, actions, episodes, raw_dim = _delayed_episodes()
        train_eps, test_eps = _split(episodes)
        train = np.isin(episodes, list(train_eps))
        model = ContextualPredictiveState(
            ContextualPredictiveStateConfig(
                val_fraction=0.2,
                seed=0,
            ),
        ).fit(states[train], actions[train], episodes[train])
        diagnostics = model.diagnostics()
        self.assertTrue(diagnostics["chosen_strides"])
        self.assertGreaterEqual(diagnostics["model"]["dim"], 1)

        features = model.transform(states, actions, episodes)
        errors = []
        actual = []
        grouped = {}
        for index, episode in enumerate(episodes):
            grouped.setdefault(int(episode), []).append(index)
        for episode in sorted(test_eps):
            indices = np.asarray(grouped[episode], dtype=int)
            for position in range(len(indices) - 10):
                start = indices[position]
                action_seq = [
                    int(actions[indices[position + offset]])
                    for offset in range(10)
                ]
                prediction = model.rollout(features[start], action_seq)
                errors.append(np.asarray(prediction)[:raw_dim])
                actual.append(states[indices[position + 10]][:raw_dim])
        errors = np.vstack(errors)
        actual = np.vstack(actual)
        variance = np.var(actual, axis=0) + 1e-8
        nmse = float(np.mean(np.mean((errors - actual) ** 2, axis=0) / variance))
        self.assertLess(nmse, 0.2)

    def test_contextual_wrapper_diagnostics_are_generic(self):
        states, actions, episodes, _raw_dim = _delayed_episodes(
            episodes=30, length=12,
        )
        model = ContextualPredictiveState(
            ContextualPredictiveStateConfig(val_fraction=0.25, seed=2),
        ).fit(states, actions, episodes)
        diagnostics = model.diagnostics()
        self.assertIn("chosen_strides", diagnostics)
        self.assertIn("candidates", diagnostics)
        self.assertGreaterEqual(len(diagnostics["candidates"]), 1)
        source = Path(
            __import__(
                "core.arch.contextual_predictive_state",
                fromlist=["x"],
            ).__file__,
        ).read_text(encoding="utf-8").lower()
        for token in ("flappy", "pipe", "bird", "gap", "view1"):
            self.assertNotIn(token, source)

    def test_source_has_no_task_specific_tokens(self):
        import core.arch.history_context as module

        source = Path(module.__file__).read_text(encoding="utf-8").lower()
        for token in ("flappy", "pipe", "bird", "gap", "view1"):
            self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
