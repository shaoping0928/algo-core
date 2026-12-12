"""Adaptive stopping uses completed training episodes only."""
from __future__ import annotations

from types import SimpleNamespace
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import Signal, LineWalk, SystemConfig, build_search_system  # noqa: E402


class _FakeEval:
    def __init__(self, values):
        self.values = list(values)
        self.last = self.values[-1]
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.values:
            self.last = self.values.pop(0)
        return {
            "mean_steps": float(self.last),
            "pain_rate": 0.0,
            "timeout_rate": 0.0,
            "success_rate": 0.0,
            "mean_return": float(self.last),
            "mean_prediction_error": 0.0,
        }


def _system(convergence_worlds: int, max_rounds: int = 6, min_rounds: int = 2):
    config = SystemConfig(
        rounds=2, steps_per_round=40, max_episode_steps=20,
        horizon=3, epsilon=0.5, epsilon_decay=0.4, seed=0,
        adaptive_rounds=True, min_rounds=min_rounds, max_rounds=max_rounds,
        value_residual_threshold=0.02, value_residual_patience=2,
        convergence_validation_worlds=convergence_worlds,
        convergence_band=0.05,
    )
    return build_search_system(
        lambda seed: LineWalk(length=5, seed=seed), config, beam_width=16,
    )


def _training_returns(system, values):
    stream = iter(values)
    system.collect_round = lambda: [SimpleNamespace(
        episode=0, step=0, signal=Signal(dopamine=next(stream), done=True))]
    system.fit = lambda rows: None


class ConvergenceStoppingTests(unittest.TestCase):
    def test_stable_training_converges_at_patience(self):
        system = _system(convergence_worlds=2)
        system._value_residual = lambda training: 0.01
        _training_returns(system, [20.] * 6)
        system.evaluate = _FakeEval([10., 19.] * 3)
        history = system.run()
        # min_rounds=2, patience=2: the first check fills the window, the
        # second check confirms stability and stops.
        self.assertEqual(len(history), 3)
        self.assertEqual(history[-1]["validation_stable"], 1.0)

    def test_oscillating_training_never_stops_early(self):
        system = _system(convergence_worlds=2, max_rounds=6)
        system._value_residual = lambda training: 0.01
        _training_returns(system, [10., 19.] * 3)
        system.evaluate = _FakeEval([20.] * 6)
        history = system.run()
        self.assertEqual(len(history), 6)
        self.assertTrue(
            all(h.get("validation_stable", 0.0) == 0.0
                for h in history[1:]),
        )

    def test_partial_episodes_and_post_validation_cannot_stop_training(self):
        system = _system(convergence_worlds=2, max_rounds=4)
        system.config.slot_post_validate = True
        system._value_residual = lambda rows: 0.
        system.collect_round = lambda: [SimpleNamespace(episode=0, step=0, signal=Signal())]
        system.grow_slots = lambda rows: object()
        system.fit = lambda rows: None
        system.evaluate = _FakeEval([20., 10., 10., 10.])
        history = system.run()
        self.assertEqual(len(history), 4)
        self.assertEqual(system.evaluate.calls, 4)
        self.assertIsNone(history[-1]["training_mean_return"])

    def test_residual_above_threshold_keeps_running(self):
        system = _system(convergence_worlds=2, max_rounds=5)
        system._value_residual = lambda training: 0.5
        system.evaluate = _FakeEval([20.0] * 5)
        history = system.run()
        self.assertEqual(len(history), 5)

    def test_stable_collapse_does_not_stop(self):
        # 20 -> 20 -> 5 -> 5 ...: the window is stable at 5 but far below
        # the best seen (20), so the quality guard must keep the run going.
        system = _system(convergence_worlds=2, max_rounds=6)
        system._value_residual = lambda training: 0.01
        _training_returns(system, [20., 20.] + [5.] * 4)
        system.evaluate = _FakeEval([20.] * 6)
        history = system.run()
        self.assertEqual(len(history), 6)
        self.assertEqual(history[-1]["validation_stable"], 1.0)
        self.assertEqual(history[-1]["validation_quality"], 0.0)

    def test_default_off_keeps_residual_only_stopping(self):
        system = _system(convergence_worlds=0, max_rounds=6)
        system._value_residual = lambda training: 0.01
        system.evaluate = _FakeEval([20.0, 20.0, 20.0, 20.0])
        history = system.run()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[-1]["value_residual"], 0.01)

    def test_config_fields_are_opt_in(self):
        config = SystemConfig()
        self.assertEqual(config.convergence_validation_worlds, 0)
        self.assertAlmostEqual(config.convergence_band, 0.05)


if __name__ == "__main__":
    unittest.main()
