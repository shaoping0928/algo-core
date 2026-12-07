import unittest

from pathlib import Path

import numpy as np

from core.arch import (
    ContextualPredictiveState,
    ContextualPredictiveStateConfig,
    EventContext,
    EventContextConfig,
    PredictiveState,
    PredictiveStateConfig,
)


def _switching_episodes(seed=0, episodes=80, length=30, actions=2):
    rng = np.random.RandomState(seed)
    latent = 2
    matrices = [
        np.asarray([[0.92, 0.05], [-0.04, 0.88]]),
        np.asarray([[0.80, -0.08], [0.10, 0.95]]),
    ]
    control = rng.normal(0.0, 0.15, size=(latent, actions))
    emission = np.eye(latent)
    states = []
    acts = []
    events = []
    episode_ids = []
    for episode in range(episodes):
        state = rng.normal(0.0, 0.5, size=latent)
        regime = episode % 2
        for step in range(length):
            states.append(emission @ state + 0.005 * rng.normal(size=latent))
            action = int(rng.randint(actions))
            acts.append(action)
            events.append([1.0, 0.0] if regime == 0 else [0.0, 1.0])
            episode_ids.append(episode)
            state = (
                matrices[regime] @ state
                + control[:, action]
                + 0.005 * rng.normal(size=latent)
            )
    return (
        np.vstack(states),
        np.asarray(acts),
        np.asarray(events),
        np.asarray(episode_ids),
    )


def _split(episodes, seed=0):
    unique = sorted(set(int(item) for item in episodes))
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    cut = int(0.6 * len(unique))
    return set(unique[:cut]), set(unique[cut:])


def _evaluate(model, states, actions, episodes, test_eps, raw_dim):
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
            prediction = model.rollout(states[start], action_seq)
            errors.append(np.asarray(prediction)[:raw_dim])
            actual.append(states[indices[position + 10]][:raw_dim])
    errors = np.vstack(errors)
    actual = np.vstack(actual)
    variance = np.var(actual, axis=0) + 1e-8
    return float(np.mean(np.mean((errors - actual) ** 2, axis=0) / variance))


class EventContextTests(unittest.TestCase):
    def test_transform_shapes_and_boundaries(self):
        states = np.arange(12, dtype=float).reshape(6, 2)
        actions = np.asarray([0, 1, 0, 1, 0, 1])
        events = np.asarray([0, 1, 0, 0, 1, 0])
        episodes = np.asarray([0, 0, 0, 1, 1, 1])
        context = EventContext(EventContextConfig(
            max_time=10.0,
        )).fit(states, actions, events, episodes)
        augmented = context.transform(
            states, actions, events, episodes,
        )
        self.assertEqual(augmented.shape[0], 6)
        self.assertEqual(augmented.shape[1], context.dim)
        self.assertEqual(len(context.feature_names()), context.dim)
        # The first row of each episode has no previous event age.
        np.testing.assert_allclose(augmented[0, 3], 1.0)
        np.testing.assert_allclose(augmented[3, 3], 1.0)

    def test_event_context_helps_switching_dynamics(self):
        states, actions, events, episodes = _switching_episodes()
        train_eps, test_eps = _split(episodes)
        train = np.isin(episodes, list(train_eps))
        raw = PredictiveState(PredictiveStateConfig(
            horizons=(1, 5, 10), max_dim=min(6, states.shape[1]),
            val_fraction=0.2, seed=0,
        )).fit(states[train], actions[train], episodes[train])
        raw_error = _evaluate(
            raw, states, actions, episodes, test_eps, states.shape[1],
        )

        context = EventContext(EventContextConfig(
            include_interactions=True,
            include_action_interactions=True,
        )).fit(states[train], actions[train], events[train], episodes[train])
        augmented = context.transform(states, actions, events, episodes)
        model = PredictiveState(PredictiveStateConfig(
            horizons=(1, 5, 10), max_dim=min(10, augmented.shape[1]),
            val_fraction=0.2, seed=0,
        )).fit(
            augmented[train], actions[train], episodes[train],
        )
        event_error = _evaluate(
            model, augmented, actions, episodes, test_eps, states.shape[1],
        )
        self.assertLess(event_error, raw_error)

    def test_auto_event_selection_uses_informative_events(self):
        states, actions, events, episodes = _switching_episodes()
        train_eps, test_eps = _split(episodes)
        train = np.isin(episodes, list(train_eps))
        model = ContextualPredictiveState(
            ContextualPredictiveStateConfig(
                predictive=PredictiveStateConfig(
                    horizons=(1, 5, 10), max_dim=10,
                    val_fraction=0.2, seed=0,
                ),
                val_fraction=0.2,
                seed=0,
            ),
        ).fit(
            states[train], actions[train], episodes[train], events[train],
        )
        diagnostics = model.diagnostics()
        self.assertTrue(any(
            candidate["events"]
            for candidate in diagnostics["candidates"]
        ))
        self.assertTrue(any(
            not candidate["events"]
            for candidate in diagnostics["candidates"]
        ))
        features = model.transform(
            states, actions, episodes,
            events if diagnostics["chosen_events"] else None,
        )
        error = _evaluate(
            model, features, actions, episodes, test_eps, states.shape[1],
        )
        self.assertLess(error, 0.35)

    def test_source_has_no_task_specific_tokens(self):
        import core.arch.event_context as module

        source = Path(module.__file__).read_text(encoding="utf-8").lower()
        for token in ("flappy", "pipe", "bird", "gap", "view1"):
            self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
