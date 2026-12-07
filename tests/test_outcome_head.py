import unittest

from pathlib import Path

import numpy as np

from core.arch.outcome_head import (
    OutcomeHead,
    OutcomeHeadConfig,
    return_to_go,
    risk_report,
    terminal_within,
    value_report,
)


def _episodes(seed=0, episodes=60, length=20):
    rng = np.random.RandomState(seed)
    states = []
    feedback = []
    terminal = []
    episode_ids = []
    for episode in range(episodes):
        for step in range(length):
            states.append([step / length, 0.1 * rng.normal()])
            feedback.append(1.0)
            terminal.append(1.0 if step == length - 1 else 0.0)
            episode_ids.append(episode)
    return (
        np.asarray(states),
        np.asarray(feedback),
        np.asarray(terminal),
        np.asarray(episode_ids),
    )


class OutcomeHeadTests(unittest.TestCase):
    def test_targets_respect_episode_boundaries(self):
        feedback = np.asarray([1.0, 1.0, 1.0, 2.0, 2.0])
        episodes = np.asarray([0, 0, 0, 1, 1])
        returns = return_to_go(feedback, episodes, gamma=0.5)
        np.testing.assert_allclose(
            returns[:, 0],
            [1.75, 1.5, 1.0, 3.0, 2.0],
        )
        terminal = np.asarray([0, 1, 0, 0, 1])
        np.testing.assert_array_equal(
            terminal_within(terminal, episodes, 2),
            [True, False, False, True, False],
        )

    def test_value_and_risk_beat_baselines(self):
        states, feedback, terminal, episodes = _episodes()
        unique = sorted(set(episodes))
        rng = np.random.RandomState(3)
        rng.shuffle(unique)
        cut = int(0.7 * len(unique))
        train_eps = set(unique[:cut])
        test_eps = set(unique[cut:])
        train = np.isin(episodes, list(train_eps))
        test = np.isin(episodes, list(test_eps))
        head = OutcomeHead(OutcomeHeadConfig(
            gamma=0.9, risk_horizons=(1, 5), logistic_steps=30,
        )).fit(
            states[train], feedback[train], episodes[train], terminal[train],
        )
        value = head.predict_value(states[test])
        target = return_to_go(feedback[test], episodes[test], gamma=0.9)
        report = value_report(value, target)
        self.assertLess(report["nmse"], report["mean_baseline_nmse"] * 0.5)

        labels = terminal_within(terminal[test], episodes[test], 5)
        risk = head.predict_risk(states[test], 5)
        risk_stats = risk_report(risk, labels)
        self.assertGreater(risk_stats["auc"], 0.8)
        self.assertLess(risk_stats["brier"], 0.25)

    def test_vector_feedback_without_risk_head(self):
        states, feedback, _terminal, episodes = _episodes(episodes=20)
        vector_feedback = np.column_stack([feedback, 0.5 * feedback])
        head = OutcomeHead(OutcomeHeadConfig(
            gamma=0.95, risk_horizons=(1,),
        )).fit(states, vector_feedback, episodes)
        value = head.predict_value(states[:5])
        self.assertEqual(value.shape, (5, 2))
        self.assertEqual(head.diagnostics()["feedback_dim"], 2)
        self.assertFalse(head.diagnostics()["risk_horizons"])

    def test_quadratic_features_capture_nonlinear_feedback(self):
        rng = np.random.RandomState(4)
        states = rng.uniform(-1.0, 1.0, size=(800, 2))
        episodes = np.repeat(np.arange(40), 20)
        feedback = 1.0 + 3.0 * states[:, 0] * states[:, 1]
        train = episodes < 28
        test = ~train
        linear = OutcomeHead(OutcomeHeadConfig(
            gamma=0.0, risk_horizons=(), feature_mode="linear",
        )).fit(states[train], feedback[train], episodes[train])
        quadratic = OutcomeHead(OutcomeHeadConfig(
            gamma=0.0, risk_horizons=(), feature_mode="quadratic",
        )).fit(states[train], feedback[train], episodes[train])
        target = feedback[test]
        linear_error = value_report(
            linear.predict_value(states[test]), target,
        )["nmse"]
        quadratic_error = value_report(
            quadratic.predict_value(states[test]), target,
        )["nmse"]
        self.assertLess(quadratic_error, linear_error)
        self.assertEqual(
            quadratic.diagnostics()["feature_dim"], 5,
        )

    def test_source_has_no_task_specific_tokens(self):
        import core.arch.outcome_head as module

        source = Path(module.__file__).read_text(encoding="utf-8").lower()
        for token in ("flappy", "pipe", "bird", "gap", "view1"):
            self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
