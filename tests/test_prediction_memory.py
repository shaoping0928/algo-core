"""Unit tests for transition-level prediction-failure memory (V1)."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from core.arch.prediction_memory import (
    PredictionFailureMemory,
    RunningScale,
)
from core.arch.types import Signal, State, StateTransition


class _FakeValue:
    value_gamma = 0.9

    def predict_batch(self, states):
        values = np.asarray(states, dtype=float)[:, 0]
        return np.zeros(len(values), dtype=float), values


class _FakeWorld:
    def predict(self, state, action, history):
        vector = state.as_array().copy()
        vector[0] += 1.0
        return State(vector)


class _FakeSystem:
    def __init__(self, world=True):
        self.value = _FakeValue()
        self.world = _FakeWorld() if world else None
        self.config = SimpleNamespace(gamma=0.9)


def _transition(episode, step, x=0.0, pain=0.0, dopamine=10.0):
    state = State(np.asarray([x], dtype=float))
    next_state = State(np.asarray([x], dtype=float))
    return StateTransition(
        state=state,
        action=0,
        next_state=next_state,
        signal=Signal(dopamine=dopamine, pain=pain, done=pain > 0.5),
        episode=int(episode),
        step=int(step),
    )


def _rows(episode, count):
    # A single large value-target error among near-zero errors gives the
    # robust scale a clear outlier to flag.
    rows = []
    for step in range(count):
        if step == count - 1:
            rows.append(
                _transition(episode, step, x=0.0, dopamine=100.0),
            )
        else:
            rows.append(
                _transition(episode, step, x=1.0, dopamine=0.0),
            )
    return rows


class RunningScaleTests(unittest.TestCase):
    def test_robust_score_and_warmup(self) -> None:
        scale = RunningScale(min_count=4)
        for value in (0.0, 0.1, 0.2, 0.1):
            scale.update(value)
        self.assertTrue(scale.ready)
        self.assertGreater(scale.score(10.0), 3.0)
        self.assertLess(scale.score(0.1), 1.0)

    def test_non_finite_values_are_ignored(self) -> None:
        scale = RunningScale(min_count=1)
        scale.update(float("nan"))
        scale.update(float("inf"))
        self.assertFalse(scale.ready)


class PredictionFailureMemoryTests(unittest.TestCase):
    def test_successful_episode_can_contribute(self) -> None:
        memory = PredictionFailureMemory(
            replay_size=100,
            surprise_fraction=0.5,
            threshold=1.0,
            warmup=2,
            context_steps=0,
        )
        rows = _rows(0, 6)
        memory.observe(rows, _FakeSystem(), 1)
        self.assertGreater(len(memory.records), 0)
        # No terminal pain anywhere; failures are prediction errors only.
        self.assertTrue(all(record.transition.signal.pain == 0.0 for record in memory.records.values()))
        self.assertTrue(all(record.head == "value" for record in memory.records.values()))

    def test_compose_deduplicates_and_respects_capacity(self) -> None:
        memory = PredictionFailureMemory(
            replay_size=8,
            surprise_fraction=0.5,
            threshold=1.0,
            warmup=1,
            context_steps=0,
        )
        rows = _rows(0, 10)
        memory.observe(rows, _FakeSystem(), 1)
        recent = rows + rows  # duplicates on purpose
        replay = memory.compose(recent)
        keys = [(row.episode, row.step) for row in replay]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertLessEqual(len(replay), memory.replay_size)
        self.assertGreater(len(replay), 0)

    def test_context_stays_inside_episode(self) -> None:
        memory = PredictionFailureMemory(
            replay_size=100,
            surprise_fraction=0.5,
            threshold=1.0,
            warmup=1,
            context_steps=1,
        )
        rows = _rows(0, 3) + _rows(1, 2)
        memory.observe(rows, _FakeSystem(), 1)
        self.assertGreater(len(memory.records), 0)
        for record in memory.records.values():
            episode = record.transition.episode
            self.assertTrue(all(row.episode == episode for row in record.context))

    def test_missing_world_model_is_tolerated(self) -> None:
        memory = PredictionFailureMemory(
            replay_size=100,
            surprise_fraction=0.5,
            threshold=1.0,
            warmup=1,
            context_steps=0,
        )
        memory.observe(
            _rows(0, 5),
            _FakeSystem(world=False),
            1,
        )
        self.assertGreater(len(memory.records), 0)

    def test_stats_and_capacity(self) -> None:
        memory = PredictionFailureMemory(
            replay_size=6,
            surprise_fraction=0.5,
            threshold=1.0,
            warmup=1,
            context_steps=0,
        )
        memory.observe(
            _rows(0, 12),
            _FakeSystem(),
            3,
        )
        stats = memory.stats()
        self.assertLessEqual(stats["records"], stats["capacity"])
        self.assertEqual(stats["last_round"], 3)
        self.assertEqual(sum(stats["by_head"].values()), stats["records"])


if __name__ == "__main__":
    unittest.main()
