"""Tests for the training-time exploration mechanisms.

Curiosity (potential-based novelty shaping) and decision noise are opt-in,
training-time-only knobs: they may reshape which plans the collector
executes, but they must never leak into evaluation or into the learned
value/risk targets.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    InputNovelty,
    LineWalk,
    SequenceSearchPlanner,
    State,
    SystemConfig,
    build_search_system,
)
from core.arch.types import Plan  # noqa: E402


class InputNoveltyTests(unittest.TestCase):
    def test_autoscale_does_not_move_old_visits_to_unseen_states(self):
        n = InputNovelty(auto_scale=True)
        n.observe([0.])
        n.observe([1.])
        np.testing.assert_allclose(n.score_batch([[0.], [.5], [1.]]),
                                   [1/np.sqrt(2), 1., 1/np.sqrt(2)])
        for x in (2., 3., 4., 100., 7., -45., .5):
            before = n.score([x])
            self.assertEqual(n.observe([x]), before)
            self.assertLess(n.score([0.]), 1.)
            self.assertEqual(sum(n.counts.values()), n._count)

    def test_reindex_merges_and_restores_masked_history(self):
        n = InputNovelty(auto_scale=True, mask_drift=True)
        sample = np.array([1., 3.])
        n.observe(sample)
        sample[1] = 4.
        n.observe(sample)
        n.observe(sample)
        sample[:] = 12.
        n.set_masked_cols([1])
        self.assertAlmostEqual(n.score([1., 90.]), .5)
        n.set_masked_cols([])
        np.testing.assert_allclose(n.score_batch([[1., 3.], [1., 4.], [1., 5.]]),
                                   [1/np.sqrt(2), 1/np.sqrt(3), 1.])
        self.assertEqual(n._count, 3)

    def test_bounded_window_expires_one_visit_at_a_time(self):
        n = InputNovelty(auto_scale=True, max_patterns=3)
        for v in (1., 1., 2.):
            n.observe([v])
        n.refresh_scale()
        n.observe([3.])
        self.assertAlmostEqual(n.score([1.]), 1/np.sqrt(2))
        n.observe([2.])
        n.refresh_scale()
        self.assertEqual(n.score([1.]), 1.)
        self.assertAlmostEqual(n.score([2.]), 1/np.sqrt(3))
        self.assertEqual(sum(n.counts.values()), 3)

    def test_bad_observation_cannot_displace_retained_history(self):
        n = InputNovelty(auto_scale=True, max_patterns=2)
        n.observe([1.])
        n.observe([2.])
        for data in ([np.nan], [1., 2.], [[1.], [2.]]):
            with self.assertRaises(ValueError):
                n.observe(data)
        n.refresh_scale()
        self.assertEqual(n._count, 2)
        self.assertEqual(n.score([1.]), 1/np.sqrt(2))

    def test_repeated_observation_decays_score(self):
        model = InputNovelty(precision=2)
        first = model.observe([0.1, 0.2])
        second = model.observe([0.1, 0.2])
        third = model.observe([0.1, 0.2])
        unseen = model.score([0.9, 0.9])
        self.assertGreater(first, second)
        self.assertGreater(second, third)
        self.assertAlmostEqual(unseen, 1.0, places=9)

    def test_lazy_feature_dim_and_validation(self):
        model = InputNovelty()
        self.assertIsNone(model.feature_dim)
        model.observe([1.0, 2.0, 3.0])
        self.assertEqual(model.feature_dim, 3)
        with self.assertRaises(ValueError):
            model.score([1.0, 2.0])

    def test_batch_scores_match_single(self):
        model = InputNovelty(precision=1)
        model.observe([0.5, 0.5])
        batch = model.score_batch([[0.5, 0.5], [9.0, 9.0]])
        self.assertAlmostEqual(
            float(batch[0]), model.score([0.5, 0.5]), places=9,
        )
        self.assertAlmostEqual(float(batch[1]), 1.0, places=9)


class _StubValue:
    """Constant risk/value readout so only curiosity can separate plans."""

    def __init__(self, risk=0.0, value=1.0):
        self._risk = risk
        self._value = value
        self.value_gamma = 0.98

    def predict_batch(self, states):
        n = len(states)
        return (
            np.full(n, self._risk, dtype=float),
            np.full(n, self._value, dtype=float),
        )


class _StubWorld:
    history_dim = 0

    def predict(self, state, action, history):
        arr = np.asarray(state.as_array(), dtype=float).copy()
        arr[0] += 0.1 * (int(action) + 1)
        return State(arr)


class _StubObjective:
    def __init__(self, gamma=0.98, risk_weight=1.0):
        self.gamma = gamma
        self.risk_weight = risk_weight


def _plan(planner, start=(0.0, 0.0), actions=(0, 1)):
    state = State(np.asarray(start, dtype=float))
    return planner.plan(
        state, _StubWorld(), _StubValue(), _StubObjective(),
        actions, np.zeros(0, dtype=float),
    )


class CuriosityPlanTests(unittest.TestCase):
    def test_curiosity_prefers_low_evidence_endpoint(self):
        novelty = InputNovelty(precision=1)
        # Both action-0 endpoints (0.2 and 0.3) are familiar; action-1
        # endpoints (0.4 / 0.5) stay unseen, so its candidates must win.
        novelty.observe([0.2])
        novelty.observe([0.3])
        planner = SequenceSearchPlanner(
            horizon=2, step_stride=1, beam_width=8,
            risk_weight=100.0, value_weight=0.01,
            novelty_model=novelty, curiosity_weight=1.0,
        )
        planner.exploring = True
        plan = _plan(planner, start=(0.0,))
        self.assertEqual(int(plan.actions[0]), 1)

    def test_zero_weight_keeps_baseline_order(self):
        baseline = SequenceSearchPlanner(
            horizon=2, step_stride=1, beam_width=8,
            risk_weight=100.0, value_weight=0.01,
        )
        baseline_first = int(_plan(baseline, start=(0.0,)).actions[0])
        wired = SequenceSearchPlanner(
            horizon=2, step_stride=1, beam_width=8,
            risk_weight=100.0, value_weight=0.01,
            novelty_model=InputNovelty(precision=1),
            curiosity_weight=0.0,
        )
        wired.exploring = True
        self.assertEqual(int(_plan(wired, start=(0.0,)).actions[0]), baseline_first)

    def test_not_exploring_disables_curiosity(self):
        novelty = InputNovelty(precision=1)
        novelty.observe([0.2])
        planner = SequenceSearchPlanner(
            horizon=2, step_stride=1, beam_width=8,
            risk_weight=100.0, value_weight=0.01,
            novelty_model=novelty, curiosity_weight=1.0,
        )
        planner.exploring = False
        baseline = SequenceSearchPlanner(
            horizon=2, step_stride=1, beam_width=8,
            risk_weight=100.0, value_weight=0.01,
        )
        self.assertEqual(
            int(_plan(planner, start=(0.0,)).actions[0]),
            int(_plan(baseline, start=(0.0,)).actions[0]),
        )


class DecisionNoiseTests(unittest.TestCase):
    def test_noise_zero_is_deterministic(self):
        planner = SequenceSearchPlanner(
            horizon=2, step_stride=1, beam_width=8,
            risk_weight=100.0, value_weight=0.01,
            decision_noise=0.0,
        )
        planner.exploring = True
        first = _plan(planner, start=(0.0,))
        second = _plan(planner, start=(0.0,))
        self.assertEqual(int(first.actions[0]), int(second.actions[0]))

    def test_noise_adopt_lower_ranked_sometimes(self):
        outcomes = set()
        for seed in range(8):
            planner = SequenceSearchPlanner(
                horizon=2, step_stride=1, beam_width=8,
                risk_weight=100.0, value_weight=0.01,
                decision_noise=3.0, noise_seed=seed,
            )
            planner.exploring = True
            outcomes.add(int(_plan(planner, start=(0.0,)).actions[0]))
        self.assertGreater(len(outcomes), 1)

    def test_noise_off_when_not_exploring(self):
        planner = SequenceSearchPlanner(
            horizon=2, step_stride=1, beam_width=8,
            risk_weight=100.0, value_weight=0.01,
            decision_noise=3.0, noise_seed=0,
        )
        planner.exploring = False
        first = _plan(planner, start=(0.0,))
        second = _plan(planner, start=(0.0,))
        self.assertEqual(int(first.actions[0]), int(second.actions[0]))


class SystemWiringTests(unittest.TestCase):
    def _system(self, curiosity=0.0, noise=0.0):
        config = SystemConfig(
            rounds=2, steps_per_round=40, max_episode_steps=20,
            horizon=3, epsilon=0.5, epsilon_decay=0.4, seed=0,
            curiosity_weight=curiosity, decision_noise=noise,
        )
        return build_search_system(
            lambda seed: LineWalk(length=5, seed=seed), config,
            beam_width=16,
        )

    def test_knobs_reach_the_planner(self):
        system = self._system(curiosity=0.5, noise=0.2)
        planner = system.policy.planner
        self.assertEqual(float(planner.curiosity_weight), 0.5)
        self.assertEqual(float(planner.decision_noise), 0.2)
        self.assertIsNotNone(planner.novelty_model)
        self.assertIsNotNone(system.novelty)

    def test_default_knobs_are_off(self):
        system = self._system()
        planner = system.policy.planner
        self.assertEqual(float(planner.curiosity_weight), 0.0)
        self.assertEqual(float(planner.decision_noise), 0.0)

    def test_fit_reindexes_real_visits_once_and_evaluation_cannot_change_them(self):
        system = self._system(curiosity=.5)
        n = system.novelty
        rows = system.collect_round(steps=20)
        system.fit(rows)
        first = n._count
        np.testing.assert_allclose(n._mean, np.mean(n._history, axis=0))
        scale = n._scale.copy()
        rows += system.collect_round(steps=40)
        self.assertGreater(n._count, 2*first)
        np.testing.assert_array_equal(n._scale, scale)
        system.fit(rows)
        before = n.counts.copy()
        size = n._count
        self.assertEqual(size, sum(before.values()))
        system.fit(rows)
        system.evaluate(worlds=2)
        self.assertEqual(n.counts, before)
        self.assertEqual(n._count, size)
        self.assertTrue(np.all(n.score_batch(np.stack(n._history)) < 1.))

    def test_collect_sets_exploring_and_clears_after(self):
        system = self._system(curiosity=0.5, noise=0.2)
        planner = system.policy.planner
        self.assertFalse(bool(planner.exploring))
        system.collect_round(steps=20)
        self.assertFalse(bool(planner.exploring))
        # the novelty density must have grown from observed states
        self.assertGreater(len(system.novelty.counts), 0)

    def test_evaluate_restores_knobs(self):
        system = self._system(curiosity=0.5, noise=0.2)
        planner = system.policy.planner
        system.collect_round(steps=20)
        system.evaluate(worlds=2)
        self.assertEqual(float(planner.curiosity_weight), 0.5)
        self.assertEqual(float(planner.decision_noise), 0.2)
        self.assertFalse(bool(planner.exploring))


if __name__ == "__main__":
    unittest.main()
