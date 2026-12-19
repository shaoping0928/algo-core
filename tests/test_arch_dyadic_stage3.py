"""Unit tests for Stage 3: dyadic predictability stage boundaries and 4-step macro preview."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from core.arch.dyadic_preview import DyadicMacroPreview
from core.arch.dyadic_stages import DyadicStageObserver, DyadicStageView
from core.arch.dyadic_transition import DyadicTransition
from core.arch.event_control import EventRiskGuard
from core.arch.experience_tree import Frame
from core.arch.sequence_planner import SequenceSearchPlanner
from core.arch.stage_bridge import StageBridge
from core.arch.types import State


def _frame(ep, step, before, after, action, done=False):
    return Frame(ep, step, action, list(before), list(after), 0.0, float(done),
                 None, None, None, None, None, None, bool(done))


class Stage3DyadicTests(unittest.TestCase):
    def _build_linear_tree(self):
        # Smooth linear motion x_{t+1} = x_t + (0.1 if a==1 else -0.1), with a jump at step 12!
        frames = []
        rng = np.random.default_rng(7)
        for ep in range(8):
            x = np.array([0.0, 0.0])
            for step in range(25):
                a = int(rng.integers(0, 2))
                nxt = x + np.array([0.1 if a else -0.1, 0.05])
                if ep >= 6 and step == 12:
                    # Sharp discontinuity (like pipe switch!)
                    nxt = nxt + np.array([0.0, 0.8])
                done = step == 24
                frames.append(_frame(ep, step, x, nxt, a, done=done))
                x = nxt
        return SimpleNamespace(frames=frames)

    def test_dyadic_stage_observer_separates_smooth_motion_from_discontinuity(self) -> None:
        tree = self._build_linear_tree()
        dyadic = DyadicTransition(horizons=(1, 2, 4, 8, 16), history_size=1)
        # Fit on clean smooth episodes (0..5)
        dyadic.fit(SimpleNamespace(frames=[f for f in tree.frames if f.episode < 6]))
        obs = DyadicStageObserver()
        report = obs.analyze(dyadic, [f for f in tree.frames if f.episode >= 6])
        self.assertTrue(report["ready"])
        self.assertEqual(report["n_breaks"], 2)
        self.assertEqual([(b["episode"], b["step"]) for b in report["breaks"]], [(6, 12), (7, 12)])
        # Exact math on 24 non-terminal steps split at step 12: 5 before + 4 after = 9/24 = 0.375
        self.assertAlmostEqual(report["frac_span_ge_8"], 9 / 24)

    def test_dyadic_macro_preview_detects_long_horizon_contrast_and_settles_factually(self) -> None:
        # Linear dynamics: x_{t+1} = x_t + (0.1 if a==1 else -0.1)
        frames = []
        rng = np.random.default_rng(11)
        for ep in range(8):
            x = np.array([0.0])
            for step in range(20):
                a = int(rng.integers(0, 2))
                nxt = x + np.array([0.1 if a else -0.1])
                frames.append(_frame(ep, step, x, nxt, a, done=step == 19))
                x = nxt
        tree = SimpleNamespace(frames=frames)
        dyadic = DyadicTransition(horizons=(1, 2, 4, 8, 16), history_size=1)
        dyadic.fit(tree)

        class _Guard:
            def has_verified_rules(self):
                return True

            def score_batch(self, before, after, actions, prev):
                # Localized failure boundary at x <= -1.0 (only reached beyond fine search!)
                return np.where(after[:, 0] <= -1.0, 1.0, 0.0)

        preview = DyadicMacroPreview(macro_len=4, hops=3, max_primitives=2)
        # Only constant primitives [(0,0,0,0), (1,1,1,1)]
        preview.fit_primitives(dyadic, tree.frames)
        self.assertIn((0, 0, 0, 0), preview.primitives)
        self.assertIn((1, 1, 1, 1), preview.primitives)

        # Create a guard where BOTH primitives from chosen branch (ending at x=-1.1) fail,
        # while alt branch (ending at x=+0.2) survives via (1,1,1,1)!
        class _DoomedRightGuard:
            def has_verified_rules(self):
                return True

            def score_batch(self, before, after, actions, prev):
                # Fails if x <= -0.95 at any step beyond step 1
                return np.where(after[:, 0] <= -0.95, 1.0, 0.0)

        # Chosen branch ends at x=-0.90 (safe in fine search, but if only primitive is (0,0,0,0) it crashes at step 2!)
        preview.primitives = [(0, 0, 0, 0)]
        chosen_branch = [(0, np.array([-0.90]), 0.0)]
        alt_branch = [(1, np.array([0.50]), 0.0)]
        out = preview.preview(
            dyadic, _DoomedRightGuard(), episode=9, step=0,
            before=np.array([-0.80]), history=np.array([0.0]),
            action=0, branches=(chosen_branch, alt_branch),
        )
        self.assertIsNotNone(out)
        self.assertFalse(out["chosen_survivable"])
        self.assertTrue(out["alt_survivable"])
        self.assertTrue(out["long_contrast"])
        self.assertGreater(out["earliest_hazard"], 1)  # beyond 1-step fine branch!

        # Real episode terminates 3 steps later -> settles as TP!
        preview.observe(False)
        preview.observe(False)
        preview.observe(True)
        rep = preview.report()
        self.assertEqual(rep["counts"]["tp"], 1)
        self.assertEqual(rep["counts"]["long_contrast_beyond_fine"], 1)
        self.assertAlmostEqual(rep["contrast_term_rate"], 1.0)

    def test_event_guard_macro_frontier_matches_dyadic_and_gates_planner(self) -> None:
        # Linear 1D motion: x_{t+1} = x_t + (0.1 if a==1 else -0.1)
        frames = []
        rng = np.random.default_rng(19)
        for ep in range(8):
            x = np.array([0.0])
            for step in range(20):
                a = int(rng.integers(0, 2))
                nxt = x + np.array([0.1 if a else -0.1])
                frames.append(_frame(ep, step, x, nxt, a, done=step == 19))
                x = nxt
        tree = SimpleNamespace(frames=frames)
        dyadic = DyadicTransition(horizons=(1, 2, 4, 8, 16), history_size=2)
        dyadic.fit(tree)

        # 1) Verify vectorized _roll_word_batch matches DyadicTransition.path bit-for-bit.
        states = np.array([[0.2], [-0.4], [0.7]])
        histories = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        word = (1, 0, 0, 1, 1, 0, 1, 0)
        batch_traj = EventRiskGuard._roll_word_batch(dyadic, states, histories, word)
        self.assertIsNotNone(batch_traj)
        for i in range(len(states)):
            ref = dyadic.path(states[i], histories[i], word)
            np.testing.assert_allclose(batch_traj[i], ref, atol=1e-12)

        # 2) Verify score_macro_frontier: doomed-with-escape > 0, survivable == 0, all-doomed abstains.
        shadow = SimpleNamespace(jumps=SimpleNamespace(model=dyadic))
        guard = EventRiskGuard(shadow, dyadic_preview=True, macro_len=4, macro_hops=2, max_primitives=1)
        guard.primitives = [(0, 0, 0, 0)]
        guard.has_verified_rules = lambda: True
        guard.score_batch = lambda b, a, act, prev: np.where(a[:, 0] <= -0.5, 1.0, 0.0)

        # Leaf 0 at -0.10 crashes under (0,0,0,0)*2 (-0.90 <= -0.5); Leaf 1 at +0.60 survives (-0.20 > -0.5).
        scores = guard.score_macro_frontier(
            np.array([[-0.10], [0.60]]),
            np.array([[0.0, 0.0], [1.0, 1.0]]),
            np.array([0.0, 0.0]),
        )
        self.assertAlmostEqual(float(scores[0]), guard.macro_penalty)
        self.assertEqual(float(scores[1]), 0.0)

        # If ALL leaves are doomed, guard must abstain (0.0 everywhere).
        all_doomed_scores = guard.score_macro_frontier(
            np.array([[-0.10], [-0.20]]),
            np.array([[0.0, 0.0], [0.0, 0.0]]),
            np.array([0.0, 0.0]),
        )
        np.testing.assert_array_equal(all_doomed_scores, np.zeros(2))

        # 3) Verify SequenceSearchPlanner uses macro frontier ONLY when authorized.
        class _World:
            history_dim = 2
            def predict_batch(self, s, a, h):
                return s + np.where(a[:, None] == 1, 0.1, -0.1)

        class _Value:
            # Slight preference for action 0 (lower x has higher value!)
            def decision_batch(self, s):
                return np.zeros(len(s)), -s[:, 0]

        planner = SequenceSearchPlanner(
            horizon=2, step_stride=1, beam_width=8, max_history=2,
            risk_weight=100.0, value_weight=1e-2, event_guard=guard,
        )
        # Start at x = 0.25: 2-step fine search reaches [0.05..0.45] (all safe in fine search).
        # Under (0,0,0,0)*2 (-0.80), leaf at 0.45 -> -0.35 (safe), leaf at 0.05 -> -0.75 (doomed!).
        # Unauthorized: value prefers lower x -> chooses action 0.
        st = State(np.array([0.25]), node_ids=np.array([0]), observed_mask=np.array([True]))
        p_off = planner.plan(st, _World(), _Value(), None, (0, 1), np.array([0.0, 0.0]))
        self.assertEqual(p_off.first_action, 0)
        self.assertFalse(guard.intervened)

        # Authorized: macro frontier penalizes action 0's doomed leaves -> chooses action 1!
        guard.trial_version = guard.version
        p_on = planner.plan(st, _World(), _Value(), None, (0, 1), np.array([0.0, 0.0]))
        self.assertEqual(p_on.first_action, 1)
        self.assertTrue(guard.intervened)

    def test_dyadic_stage_view_builds_passages_and_tracks_online_without_mutating_bridge(self) -> None:
        # 12 smooth episodes where episodes with x[0] > 0 hit a discontinuity (dyadic_break) at step 10.
        frames = []
        rng = np.random.default_rng(29)
        for ep in range(12):
            has_break = (ep % 2 == 0)
            x = np.array([1.0 if has_break else -1.0, 0.0])
            for step in range(16):
                a = int(rng.integers(0, 2))
                nxt = x + np.array([0.05 if a else -0.05, 0.02])
                if has_break and step == 10:
                    nxt = nxt + np.array([0.0, 1.0])
                done = step == 15
                frames.append(_frame(ep, step, x, nxt, a, done=done))
                x = nxt
        dyadic = DyadicTransition(horizons=(1, 2, 4, 8), history_size=2)
        dyadic.fit(SimpleNamespace(frames=[f for f in frames if f.episode % 2 == 1]))

        bridge = StageBridge(dyadic_view=True)
        self.assertIsNotNone(bridge.dyadic_view)
        rep = bridge.dyadic_view.fit(dyadic, frames, min_separation=0.1, min_support=2)
        self.assertTrue(rep["ready"])
        self.assertEqual(rep["n_breaks"], 6)
        self.assertEqual(rep["break_episodes"], 6)
        self.assertTrue(rep["admitted"])
        self.assertEqual(rep["transition_counts"]["start"]["dyadic_break"], 6)
        self.assertEqual(rep["transition_counts"]["start"]["done"], 6)
        self.assertEqual(rep["transition_counts"]["dyadic_break"]["done"], 6)
        # Feature col 0 cleanly separates start -> dyadic_break from start -> done!
        self.assertIsNotNone(rep["top_lift_factor"])
        self.assertEqual(rep["top_lift_factor"]["col"], 0)
        self.assertTrue(rep["top_lift_factor"]["above"])
        self.assertAlmostEqual(rep["top_lift_factor"]["gap"], 1.0)
        # Active StageBridge cuts/admitted must remain untouched.
        self.assertEqual(bridge.admitted, {})
        self.assertIn("dyadic_view", bridge.diagnostics())

        # Online tracking with empty & float histories + evaluation() cursor isolation.
        bridge.dyadic_view.begin_episode()
        hit0 = bridge.dyadic_view.observe_step(
            np.array([1.0, 0.0]), np.array([1.05, 0.02]), 1, np.zeros(0), False,
        )
        self.assertIsNone(hit0)
        hit1 = bridge.dyadic_view.observe_step(
            np.array([1.05, 0.02]), np.array([1.10, 1.04]), 1, np.array([1.0]), False,
        )
        self.assertEqual(hit1, "dyadic_break")
        self.assertEqual(bridge.dyadic_view._current_stage, "dyadic_break")
        with bridge.evaluation():
            self.assertEqual(bridge.dyadic_view._current_stage, "start")
        self.assertEqual(bridge.dyadic_view._current_stage, "dyadic_break")
        hit2 = bridge.dyadic_view.observe_step(
            np.array([1.10, 1.04]), np.array([0.0, 0.0]), 0, np.array([1.0, 1.0]), True,
        )
        self.assertEqual(hit2, "done")
        online = bridge.dyadic_view.report()["online"]
        self.assertEqual(online["breaks"], 1)
        self.assertEqual(online["transitions"]["start"]["dyadic_break"], 1)
        self.assertEqual(online["transitions"]["dyadic_break"]["done"], 1)

    def test_multihop_beam_switches_primitives_and_clean_map_excludes_breaks(self) -> None:
        # 1D corridor: x_{t+1} = x_t + (0.1 if a==1 else -0.1), safe ONLY in (-0.45, +0.45).
        # Starting at x=0.0 with 2 hops of 4 steps (= 8 steps total):
        #   - Repeating (0,0,0,0)*2 reaches -0.80 -> FAILS!
        #   - Repeating (1,1,1,1)*2 reaches +0.80 -> FAILS!
        #   - Switching (0,0,0,0) then (1,1,1,1) goes 0 -> -0.40 -> 0.0 -> SURVIVES!
        frames = []
        rng = np.random.default_rng(41)
        for ep in range(10):
            x = np.array([0.0, 0.0])
            for step in range(20):
                a = int(rng.integers(0, 2))
                nxt = x + np.array([0.1 if a else -0.1, -0.05])
                # Inject 2 rare cross-stage jumps on col 1 (like pipe switch!)
                if ep in (8, 9) and step == 10:
                    nxt = nxt + np.array([0.0, 0.8])
                frames.append(_frame(ep, step, x, nxt, a, done=step == 19))
                x = nxt
        tree = SimpleNamespace(frames=frames)
        dyadic = DyadicTransition(horizons=(1, 2, 4, 8), history_size=1)
        dyadic.fit(tree)

        shadow = SimpleNamespace(jumps=SimpleNamespace(model=dyadic))
        guard = EventRiskGuard(
            shadow, dyadic_preview=True, macro_len=4, macro_hops=2, max_primitives=2,
        )
        guard.refresh_primitives(frames)
        # Clean stage-internal map must exclude the 2 cross-stage jumps and recover exact -0.05 displacement!
        self.assertIsNotNone(guard._clean_model)
        self.assertAlmostEqual(float(guard._clean_model.bias[1]), -0.05, places=6)
        self.assertAlmostEqual(float(guard._clean_model.linear[1, 1]), 1.0, places=6)
        # Raw OLS map is distorted by the jump (linear/bias drift away from exact identity + -0.05).
        ols_err = abs(float(dyadic._maps[1].bias[1]) - (-0.05)) + abs(float(dyadic._maps[1].linear[1, 1]) - 1.0)
        self.assertGreater(ols_err, 1e-3)

        guard.primitives = [(0, 0, 0, 0), (1, 1, 1, 1)]
        guard.has_verified_rules = lambda: True
        guard.score_batch = lambda b, a, act, prev: np.where(np.abs(a[:, 0]) >= 0.45, 1.0, 0.0)

        # Leaf 0 at x=0.0 survives ONLY by switching (0,0,0,0) -> (1,1,1,1) (or vice versa);
        # Leaf 1 at x=0.40 is doomed on step 1 of (1,1,1,1) and hits -0.00 -> wait:
        # Leaf 1 at x=0.44: (1,1,1,1) dies at 0.54; (0,0,0,0) goes 0.34..0.04 (survives!).
        # Leaf 2 at x=0.46: already outside on first step -> doomed!
        # Use leaf 0 at x=0.0 (survives via switching!) and leaf 1 at x=0.44 with threshold 0.43 ->
        # at x=0.44, step 1 of (0,0,0,0) is 0.34 (ok!), while at x=0.55, step 1 of (0,0,0,0) is 0.45 (dead!).
        scores = guard.score_macro_frontier(
            np.array([[0.0, 0.0], [0.55, 0.0]]),
            np.array([[0.0], [0.0]]),
            np.array([0.0, 0.0]),
            first_action=np.array([0, 1]),
        )
        # Leaf 0 survived via multi-hop primitive switching (0.0); Leaf 1 doomed (macro_penalty)!
        self.assertEqual(float(scores[0]), 0.0)
        self.assertAlmostEqual(float(scores[1]), guard.macro_penalty)


if __name__ == "__main__":
    unittest.main()
