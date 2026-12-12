"""Unit tests for ScorePolicy and SequenceSearchPlanner scoring parity."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch import (
    ScorePolicy,
    SequenceSearchPlanner,
    State,
)


class _DummyWorld:
    def predict(self, state, action, history):
        return State(np.asarray(state.vector, dtype=float) + float(action))


class _DummyValue:
    def predict_batch(self, states):
        arr = np.asarray(states, dtype=float)
        return np.zeros(len(arr)), arr[:, 0]


class ScorePolicyTests(unittest.TestCase):
    def test_risk_and_value_aggregations(self) -> None:
        max_p = np.array([0.2, 1.0])
        sum_p = np.array([0.5, 2.0])
        last_v = np.array([10.0, 10.0])
        sum_v = np.array([30.0, 30.0])
        sum_d = np.array([2.5, 2.5])
        stage = np.array([1.0, 1.0])
        curio = np.array([0.4, 0.4])

        pol = ScorePolicy(
            risk_weight=10.0,
            sum_pain_weight=0.5,
            value_weight=0.1,
            risk_stat="max_plus_sum",
            value_aggregation="blend",
            value_blend=0.5,
            stage_bonus_weight=2.0,
            curiosity_weight=0.5,
        )
        cost, local, risk, val = pol.score(
            max_p, sum_p, last_v, sum_v, sum_d, stage, curio,
            stage_signal="regime_0",
        )
        np.testing.assert_allclose(risk, [0.45, 2.0])
        np.testing.assert_allclose(val, [11.0, 11.0])
        np.testing.assert_allclose(local, [10.0 * 0.45 - 1.1 + 0.2, 10.0 * 2.0 - 1.1 + 0.2])
        # First beam gets the configured stage bonus (2.0); second is pain-gated (>=0.99)
        np.testing.assert_allclose(cost, [10.0 * 0.45 - 1.1 + 0.2 - 2.0, 10.0 * 2.0 - 1.1 + 0.2])

    def test_planner_accepts_custom_score_policy_and_backfills_missing(self) -> None:
        world = _DummyWorld()
        value = _DummyValue()
        obj = None
        custom = ScorePolicy(risk_weight=1.0, value_weight=2.0, value_aggregation="sum")
        planner = SequenceSearchPlanner(
            horizon=2, beam_width=4, score_policy=custom,
        )
        self.assertIs(planner.score_policy, custom)
        hist = np.zeros(0, dtype=float)
        plan = planner.plan(State([1.0]), world, value, obj, (0, 1), hist)
        self.assertIn(plan.actions[0], (0, 1))

        del planner.__dict__["score_policy"]
        plan_fallback = planner.plan(State([1.0]), world, value, obj, (0, 1), hist)
        self.assertIn(plan_fallback.actions[0], (0, 1))


if __name__ == "__main__":
    unittest.main()
