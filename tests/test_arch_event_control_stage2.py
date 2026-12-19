"""Unit tests for Stage 2: controlled-variable active inquiry & localized event-rule control review."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import Signal, SystemConfig, WindowMemory, build_search_system
from core.arch.event_control import EventRiskGuard
from core.arch.event_rules import _Rule, _Test, _feature_names, _features
from core.arch.transition_shadow import _Origin
from tests.test_arch_risk_control import CostlySwitch, RiskWorld, predict


def _make_system(env_cls=RiskWorld, **extra):
    return build_search_system(
        env_cls,
        SystemConfig(seed=23, horizon=1, max_episode_steps=4, experience_tree=True),
        memory=WindowMemory(1, 2),
        step_stride=1,
        node_circuit_gpu=False,
        n_trees=2,
        ensemble_rounds=1,
        event_scene_shadow=True,
        event_rule_control_review=True,
        **extra,
    )


def _install_verified_pain_rule(system, col=0, threshold=0.5, above=False):
    """Install a prospectively verified pain rule: action 0 (arrival.x0 <= 0.5) => pain 1.0."""
    ev = system.transition_shadow.events
    ev.names = _feature_names(1)
    # _features(before, arrival, action, prev): col 0 is abs(arrival.x0), col 1 is arrival.x0
    rule = _Rule(0.5, _Test(col, threshold, above), (0.0, 1.0), True)
    ev.rules["pain"] = rule
    trial = SimpleNamespace(status="verified", rule=rule)
    ev.closed["pain"] = [trial]
    system.event_guard.advance_version()


class Stage2EventControlTests(unittest.TestCase):
    def test_factory_validation_for_stage2_flags(self) -> None:
        with self.assertRaisesRegex(ValueError, "active_inquiry_explore"):
            build_search_system(RiskWorld, active_inquiry_explore=True)
        with self.assertRaisesRegex(ValueError, "event_rule_control_review"):
            build_search_system(RiskWorld, event_rule_control_review=True)

    def test_localized_guard_is_strictly_zero_on_safe_branches(self) -> None:
        s = _make_system()
        _install_verified_pain_rule(s, col=1, threshold=0.5, above=False)
        guard = s.event_guard
        before = np.array([[0.0], [0.0]])
        after = np.array([[0.0], [1.0]])  # row 0 triggers pain rule, row 1 is safe!
        actions = np.array([0, 1])
        prev = np.array([0, 0])
        scores = guard.score_batch(before, after, actions, prev)
        self.assertGreaterEqual(scores[0], 0.9)
        # Safe branch gets strictly 0.0 (no tie-breaking noise!).
        self.assertEqual(scores[1], 0.0)
        # Without approval, control_allowed() is False.
        self.assertFalse(guard.control_allowed())

    def test_two_window_event_rule_review_authorizes_and_revokes_on_refit(self) -> None:
        s = _make_system(RiskWorld)
        _install_verified_pain_rule(s, col=1, threshold=0.5, above=False)
        with patch.object(s.world, "predict_batch", predict):
            # Before review, guard is NOT active -> baseline takes action 0 (pain -4.0).
            self.assertEqual(s.evaluate(1, 3100)["mean_net_return"], -4.0)
            report = s.review_event_rule_control(seed_base=3110, pairs_per_window=2)
            self.assertTrue(report["approved"])
            self.assertEqual([w["controlled_steps"] for w in report["windows"]], [8, 8])
            self.assertEqual([w["mean_gain"] for w in report["windows"]], [4.0, 4.0])
            self.assertTrue(s.event_guard.control_allowed())
            self.assertEqual(s.evaluate(1, 3130)["mean_net_return"], 0.0)
            # Duplicate review of same version raises RuntimeError.
            with self.assertRaises(RuntimeError):
                s.review_event_rule_control(seed_base=3150, pairs_per_window=2)
            # Version advance revokes authority immediately.
            s.event_guard.advance_version()
            self.assertFalse(s.event_guard.control_allowed())
            self.assertEqual(s.evaluate(1, 3131)["mean_net_return"], -4.0)

    def test_two_window_event_rule_review_denies_harmful_rule(self) -> None:
        s = _make_system(CostlySwitch)
        _install_verified_pain_rule(s, col=1, threshold=0.5, above=False)
        with patch.object(s.world, "predict_batch", predict):
            report = s.review_event_rule_control(seed_base=3210, pairs_per_window=2)
            self.assertFalse(report["approved"])
            self.assertEqual([w["mean_gain"] for w in report["windows"]], [-4.0, -4.0])
            self.assertFalse(s.event_guard.control_allowed())
            self.assertEqual(s.evaluate(1, 3230)["mean_net_return"], 0.0)

    def test_active_inquiry_replaces_only_random_exploration_steps(self) -> None:
        s = _make_system(RiskWorld, active_inquiry_explore=True)
        _install_verified_pain_rule(s)
        s.transition_shadow.scenes.anchor = _Test(0, 0.5, True)
        # Case 1: epsilon = 1.0 (pure random exploration) -> suggestion is used!
        s.behavior.epsilon = 1.0
        with patch.object(s.transition_shadow, "suggest_inquiry_action", return_value=1):
            rows = s.collect_round(4)
        self.assertTrue(all(r.action == 1 for r in rows))
        self.assertEqual(s._active_inquiry_stats["offered"], 4)

        # Case 2: fitted + epsilon = 0.0 (greedy policy) -> suggestion is NEVER called!
        if hasattr(s.behavior, "mark_fitted"):
            s.behavior.mark_fitted()
        s.behavior.epsilon = 0.0
        before_offered = s._active_inquiry_stats["offered"]
        with patch.object(s.transition_shadow, "suggest_inquiry_action",
                          side_effect=AssertionError("must not override greedy policy")):
            s.collect_round(4)
        self.assertEqual(s._active_inquiry_stats["offered"], before_offered)

    def test_active_inquiry_proactive_budget_bounds_safe_open_rival_tests(self) -> None:
        s = _make_system(RiskWorld, active_inquiry_explore=True, active_inquiry_budget=1)
        _install_verified_pain_rule(s)
        s.transition_shadow.scenes.anchor = _Test(0, 0.5, True)
        if hasattr(s.behavior, "mark_fitted"):
            s.behavior.mark_fitted()
        s.behavior.epsilon = 0.0
        calls = []

        def fake_suggest(before, hist, plan, *, require_open_rivals=False):
            calls.append(require_open_rivals)
            return 1  # differs from greedy action 0 on RiskWorld

        with (patch.object(s.world, "predict_batch", predict),
              patch.object(s.transition_shadow, "suggest_inquiry_action", side_effect=fake_suggest)):
            rows = s.collect_round(4)
        # Budget=1 limits proactive substitution to at most 1 step in the 4-step episode!
        self.assertEqual(calls, [True])
        self.assertEqual(s._active_inquiry_stats["proactive_used"], 1)
        self.assertEqual(sum(1 for r in rows if r.action == 1), 1)

    def test_maybe_review_event_control_allocates_disjoint_blocks(self) -> None:
        s = _make_system(RiskWorld, event_rule_online_review=True, event_rule_online_review_pairs=2)
        _install_verified_pain_rule(s, col=1, threshold=0.5, above=False)
        with patch.object(s.world, "predict_batch", predict):
            r1 = s.maybe_review_event_control()
            self.assertIsNotNone(r1)
            self.assertTrue(r1["approved"])
            # Second call on the same version returns cached review without re-reviewing.
            r1_again = s.maybe_review_event_control()
            self.assertEqual(r1_again["seed_base"], r1["seed_base"])
            # After version bump, next_free allocates a strictly disjoint block!
            s.event_guard.advance_version()
            r2 = s.maybe_review_event_control()
            self.assertTrue(r2["approved"])
            self.assertGreaterEqual(r2["seed_base"], r1["seed_base"] + 8)

    def test_allow_horizon_complete_accepts_treatment_cap_but_rejects_control_cap(self) -> None:
        class _SurvivalCapWorld:
            obs_dim = 1
            action_space = (0, 1)

            def __init__(self, seed=0):
                self.t = 0

            def reset(self):
                self.t = 0
                return np.array([0.0])

            def step(self, action):
                self.t += 1
                # Action 0 dies on step 1 (done=True, pain=1); Action 1 survives all 4 steps
                # with positive dopamine (+1/step) and hits the horizon cap with done=False!
                if action == 0:
                    return np.array([0.0]), Signal(dopamine=0.0, pain=1.0, done=True), True
                return np.array([1.0]), Signal(dopamine=1.0, pain=0.0, done=False), False

        s = _make_system(_SurvivalCapWorld)
        _install_verified_pain_rule(s, col=1, threshold=0.5, above=False)
        with patch.object(s.world, "predict_batch", predict):
            # Default (allow_horizon_complete=False): treatment hits cap -> done=False -> incomplete!
            r_strict = s.maybe_review_event_control(pairs_per_window=2, allow_horizon_complete=False)
            self.assertFalse(r_strict["approved"])
            self.assertTrue(all(not w["complete"] for w in r_strict["windows"]))

            # With allow_horizon_complete=True: treatment cap survival (net=+4 > control -1)
            # is strictly conservative and passes!
            s.event_guard.advance_version()
            r_cap = s.maybe_review_event_control(pairs_per_window=2, allow_horizon_complete=True)
            self.assertTrue(r_cap["approved"])
            self.assertTrue(all(w["complete"] and w["mean_gain"] == 5.0 for w in r_cap["windows"]))

        # Anti-conservative check: if CONTROL hits cap (done=False), even with allow_horizon_complete=True
        # it must remain incomplete (never overestimate gain against an uncensored control arm!).
        class _ControlCapWorld(_SurvivalCapWorld):
            def step(self, action):
                self.t += 1
                # Both action 0 (control) and action 1 survive with done=False!
                return np.array([float(action)]), Signal(dopamine=1.0 + float(action), pain=0.0, done=False), False

        s2 = _make_system(_ControlCapWorld)
        _install_verified_pain_rule(s2, col=1, threshold=0.5, above=False)
        with patch.object(s2.world, "predict_batch", predict):
            r_ctrl_cap = s2.maybe_review_event_control(pairs_per_window=2, allow_horizon_complete=True)
            self.assertFalse(r_ctrl_cap["approved"])
            self.assertTrue(all(not w["complete"] for w in r_ctrl_cap["windows"]))

    def test_review_event_rule_control_parallel_matches_sequential_exactly(self) -> None:
        s1 = _make_system(RiskWorld, event_rule_online_review=True, event_rule_online_review_pairs=4)
        s2 = _make_system(RiskWorld, event_rule_online_review=True, event_rule_online_review_pairs=4)
        _install_verified_pain_rule(s1, col=1, threshold=0.5, above=False)
        _install_verified_pain_rule(s2, col=1, threshold=0.5, above=False)
        with (patch.object(s1.world, "predict_batch", predict),
              patch.object(s2.world, "predict_batch", predict)):
            rep_seq = s1.maybe_review_event_control(pairs_per_window=4, seed_hint=50000, max_workers=1)
            rep_par = s2.maybe_review_event_control(pairs_per_window=4, seed_hint=50000, max_workers=4)
        self.assertEqual(rep_seq, rep_par)
        self.assertTrue(rep_par["approved"])


if __name__ == "__main__":
    unittest.main()
