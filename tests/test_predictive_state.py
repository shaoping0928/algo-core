import unittest

import numpy as np

from core.arch import PredictiveState, PredictiveStateConfig


def _linear_episodes(
    seed=0, episodes=80, length=25, latent=3, obs=6, actions=2,
):
    rng = np.random.RandomState(seed)
    matrix = np.diag(rng.uniform(0.7, 0.95, size=latent))
    control = rng.normal(0.0, 0.2, size=(latent, actions))
    emission = rng.normal(0.0, 1.0, size=(obs, latent))
    states = []
    acts = []
    episodes_out = []
    for episode in range(episodes):
        state = rng.normal(0.0, 1.0, size=latent)
        for _step in range(length):
            states.append(emission @ state + 0.005 * rng.normal(size=obs))
            action = int(rng.randint(actions))
            acts.append(action)
            episodes_out.append(episode)
            state = (
                matrix @ state
                + control[:, action]
                + 0.005 * rng.normal(size=latent)
            )
    return np.vstack(states), np.asarray(acts), np.asarray(episodes_out)


class PredictiveStateTests(unittest.TestCase):
    def test_source_has_no_task_specific_tokens(self):
        from pathlib import Path

        import core.arch.predictive_state as module

        source = Path(module.__file__).read_text(encoding="utf-8").lower()
        for token in ("flappy", "pipe", "bird", "gap", "view1"):
            self.assertNotIn(token, source)

    def test_selects_low_dim_and_rolls_out(self):
        states, actions, episodes = _linear_episodes()
        unique = sorted(set(episodes))
        rng = np.random.RandomState(7)
        rng.shuffle(unique)
        cut = int(0.6 * len(unique))
        train_episodes = set(unique[:cut])
        test_episodes = set(unique[cut:])
        train = np.isin(episodes, list(train_episodes))
        test = np.isin(episodes, list(test_episodes))
        model = PredictiveState(PredictiveStateConfig(
            horizons=(1, 5, 10),
            max_dim=6,
            val_fraction=0.2,
            seed=3,
        )).fit(states[train], actions[train], episodes[train])
        diagnostics = model.diagnostics()
        self.assertLessEqual(diagnostics["dim"], 4)
        self.assertGreaterEqual(diagnostics["dim"], 1)

        errors = []
        actual = []
        for episode in sorted(test_episodes):
            indices = np.where(episodes == episode)[0]
            for position in range(len(indices) - 10):
                prediction = model.rollout(
                    states[indices[position]],
                    actions[indices[position:position + 10]],
                )
                errors.append(prediction)
                actual.append(states[indices[position + 10]])
        errors = np.vstack(errors)
        actual = np.vstack(actual)
        variance = np.var(actual, axis=0) + 1e-8
        nmse = float(np.mean(np.mean((errors - actual) ** 2, axis=0) / variance))
        self.assertLess(nmse, 0.1)

    def test_handles_different_shapes_and_action_cardinality(self):
        states, actions, episodes = _linear_episodes(
            seed=2, episodes=40, length=15, latent=2, obs=4, actions=3,
        )
        model = PredictiveState(PredictiveStateConfig(
            horizons=(1, 5),
            max_dim=4,
            val_fraction=0.25,
            seed=1,
        )).fit(states, actions, episodes)
        diagnostics = model.diagnostics()
        self.assertIn(diagnostics["mode"], ("pca", "predictive"))
        self.assertGreaterEqual(diagnostics["dim"], 1)
        self.assertLessEqual(diagnostics["dim"], 4)
        latent = model.encode(states[:5])
        self.assertEqual(latent.shape, (5, diagnostics["dim"]))
        decoded = model.decode(latent)
        self.assertEqual(decoded.shape, (5, 4))
        prediction = model.rollout(states[0], [0, 1, 2])
        self.assertEqual(prediction.shape, (4,))
        self.assertTrue(np.all(np.isfinite(prediction)))


if __name__ == "__main__":
    unittest.main()
