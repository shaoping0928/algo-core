import unittest

import numpy as np

from core.self_interface.standalone import (
    OnlineMLPResidualModel,
    OnlineSelfController,
    SelfInterfaceRuntime,
)


class _TinyEnv:
    """Small deterministic environment for standalone online tests."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self.action_space = (0, 1)
        self.reset()

    def reset(self):
        self.state = np.zeros(2, dtype=float)
        self.t = 0
        self._pain = 0.0
        self._done = False
        return self.obs()

    def obs(self):
        return self.state.astype(np.float32)

    def step(self, action):
        x, y = self.state
        a = 1.0 if int(action) == 1 else -1.0
        self.state = np.asarray([
            0.8 * x + 0.1 * a,
            0.7 * y + 0.2 * a * a,
        ], dtype=float)
        self.t += 1
        self._done = bool(self.t >= 6 or abs(self.state[0]) > 3.0)
        self._pain = 1.0 if self._done else 0.0
        return self.obs(), (0.0 if self._done else 1.0), self._done

    def feedback(self):
        return {
            "pain": self._pain,
            "dopamine": 0.0 if self._done else 1.0,
        }


class OnlineMLPResidualModelTests(unittest.TestCase):
    def test_online_updates_learn_nonlinear_transition(self):
        rng = np.random.RandomState(5)
        x = rng.uniform(-1.0, 1.0, size=(160, 2))
        y = np.column_stack((
            x[:, 0] * x[:, 1],
            np.tanh(x[:, 1]) - 0.25 * x[:, 0],
        ))
        model = OnlineMLPResidualModel(
            2, 2, hidden_dims=(16, 8), learning_rate=0.01,
            batch_size=16, steps_per_frame=2, min_updates=8,
            weight_decay=1e-3, seed=0, buffer_capacity=128,
        )
        self.assertFalse(model.ready)
        self.assertEqual(model.enqueue_labeled(x[:100], y[:100]), 100)
        self.assertEqual(model.frames_observed, 100)
        self.assertEqual(model.buffer_count, 100)
        for _ in range(200):
            self.assertTrue(model.step())
        self.assertTrue(model.ready)
        prediction = model.predict(x[100:])
        self.assertEqual(prediction.shape, (60, 2))
        self.assertTrue(np.isfinite(prediction).all())
        baseline = np.mean((y[100:] - y[100:].mean(axis=0)) ** 2)
        self.assertLess(
            np.mean((prediction - y[100:]) ** 2), baseline * 0.5,
        )

        bounded = OnlineMLPResidualModel(
            2, 2, hidden_dims=(4,), batch_size=8,
            buffer_capacity=32, seed=0,
        )
        bounded.enqueue_labeled(x[:100], y[:100])
        self.assertEqual(bounded.buffer_count, 32)
        self.assertEqual(bounded.frames_observed, 100)
        self.assertTrue(bounded.step())
        self.assertTrue(np.isfinite(bounded.predict(x[:5])).all())

    def test_online_model_rejects_invalid_labeled_batches(self):
        model = OnlineMLPResidualModel(2, 1, hidden_dims=(4,), seed=0)
        with self.assertRaises(ValueError):
            model.enqueue_labeled(np.zeros((2, 2)), np.zeros((1, 1)))
        with self.assertRaises(ValueError):
            model.enqueue_labeled(np.zeros((2, 3)), np.zeros((2, 1)))
        with self.assertRaises(ValueError):
            model.enqueue_labeled(
                np.zeros((2, 2)), np.full((2, 1), np.inf),
            )


class OnlineSelfControllerTests(unittest.TestCase):
    def test_per_frame_online_updates_use_completed_episode_labels(self):
        runtime = SelfInterfaceRuntime()
        controller = OnlineSelfController(
            action_space=(0, 1),
            obs_dim=2,
            hidden_dims=(8, 4),
            update_mode="online",
            online_learning_rate=0.01,
            online_batch_size=16,
            online_steps_per_frame=2,
            online_min_updates=8,
            seed=0,
        )
        training = controller.train(
            _TinyEnv(0),
            total_frames=60,
            runtime=runtime,
            fit_every=500,
            gamma=0.85,
            seed=0,
            max_episode_steps=6,
        )
        self.assertEqual(training["frames"], 60)
        self.assertEqual(training["episodes"], 10)
        self.assertEqual(controller.learn_updates, 0)
        self.assertGreater(training["online_updates"], 0)
        self.assertEqual(
            training["online_gradient_steps"],
            training["online_updates"] * 2,
        )
        self.assertTrue(controller.model.ready)
        self.assertTrue(all(
            0.0 <= frame.hazard <= 1.0 for frame in controller.replay
        ))
        summary = runtime.summary()
        self.assertEqual(summary["failures"], 0)
        self.assertEqual(summary["replay_entries"], 60)
        evaluation = controller.evaluate(
            _TinyEnv, seeds=(0, 1), max_steps=6,
        )
        self.assertEqual(evaluation["worlds"], 2)
        self.assertTrue(np.isfinite(
            controller.model.predict(
                np.asarray([[0.0, 0.0, 1.0, 0.0], [0.1, 0.2, 0.0, 1.0]])
            )
        ).all())


if __name__ == "__main__":
    unittest.main()
