"""Unit tests for Stage 1 rule lifecycle improvements (scene retention + opportunity windows)."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from core.arch import build_search_system
from core.arch.event_rules import _Rule, _Test, _feature_names, _features
from core.arch.event_scenes import EventScenes
from core.arch.residual_search import ResidualRuleSearch
from core.arch.rule_quick_screen import band
from core.arch.transition_shadow import _Origin
from tests.test_world_rules import ProductWorld, system_for


def _feat(point):
    z = np.array(point, dtype=float)
    return _features(z, z, [0], [0])


class Stage1RuleLifecycleTests(unittest.TestCase):
    def test_event_scenes_carries_supported_structure_without_inheriting_votes(self) -> None:
        # Build a scene where abs(arrival.x1) > 0.5 explains unexpected terminals on both sides.
        rows = [
            (0.0, 0.8), (0.0, -0.8), (0.0, 0.0), (0.0, 0.1),
            (0.0, 0.9), (0.0, -0.9), (0.0, 0.2), (0.0, -0.2),
        ] * 4
        x = np.array([_feat(r) for r in rows])
        y = np.array([float(abs(r[1]) > 0.5) for r in rows])
        keys = [(i, 0) for i in range(len(x))]
        names = _feature_names(2)
        root = _Rule(0.3, _Test(0, 0.5, True), (0.1, 0.95), True)

        scenes = EventScenes(use_previous=False, limit=4, capacity=2)
        scenes.fit(1, 31, names, x, y, keys, root)
        s1 = scenes.scenes[False][-1]
        # Pin a symmetric rule and earn 'supported' status on 3 separate episodes.
        abs_col = list(s1.relations.names).index("abs(arrival.x1)")
        sym = s1.proposals[0]
        sym.tests = (_Test(abs_col, 0.5, True),)
        for ep in range(32, 35):
            pt = _feat((0.0, 0.8 if ep % 2 else -0.8))
            scenes.issue(_Origin(ep, 0, np.zeros(2), np.zeros(0), 0), pt, ())
            scenes.observe(SimpleNamespace(episode=ep, step=0, done=True), pt)
            scenes.close()
        self.assertEqual(sym.status(), "supported")

        # Next refit only sees negative-side events so discovery proposes one-sided arrival.x1 <= -0.5.
        rows2 = [(0.0, -0.8), (0.0, 0.0), (0.0, 0.1), (0.0, -0.1)] * 8
        x2 = np.array([_feat(r) for r in rows2])
        y2 = np.array([float(r[1] < -0.5) for r in rows2])
        keys2 = [(35 + i, 0) for i in range(len(x2))]
        scenes.fit(2, 66, names, x2, y2, keys2, root)
        s2 = scenes.scenes[False][-1]
        self.assertGreaterEqual(s2.discovery["carried"], 1)
        carried = [p for p in s2.proposals if p.history.get("carried_from") == 1]
        self.assertEqual(len(carried), 1)
        # Exact symmetric structure is carried into the competition pool with ZERO inherited votes.
        self.assertEqual(carried[0].status(), "pending")
        self.assertFalse(carried[0].votes)
        self.assertIn("abs(arrival.x1)", carried[0].report(s2.relations.names)["condition"])

    def test_quick_screen_band_averages_within_episode_before_voting(self) -> None:
        # 5 correlated positive frames in episode 1 (+0.1 each = +0.5 total, mean +0.1)
        # vs 1 negative frame in episode 2 (-0.2, mean -0.2).
        # Frame-level sum would be +0.3 (positive); episode-level equal vote is +0.1 - 0.2 = -0.1 (negative).
        outcomes = [(0.1, 0.1, True, 1)] * 5 + [(-0.2, -0.2, True, 2)]
        self.assertEqual(band(outcomes), "negative")
        # Legacy 3-tuples without episode IDs still use frame-level sum.
        legacy = [(0.1, 0.1, True)] * 5 + [(-0.2, -0.2, True)]
        self.assertEqual(band(legacy), "positive")

    def test_opportunity_windows_promote_sparse_guard_across_distinct_episodes(self) -> None:
        guard = ("select", ("le", "x0", 0.0), "x1", "baseline")
        learner = ResidualRuleSearch(
            window=8, interval=1000, context_selection=True,
            quick_screen=True, opportunity_windows=True,
        )
        rule = learner._compile(guard)
        learner.expressions[rule.rule_id] = guard
        rule.metadata["expression"] = "select(x0<=0, x1, baseline)"

        # 20 quiet frames (longer than 2*window=16!) — under fixed windows this would retire!
        for i in range(20):
            learner.predict((1.0, 5.0), 0.0, learn=True)
            learner.settle(0.0, episode=1)
        self.assertEqual(rule.status, "candidate")

        # Window 1 closes on real trigger in episode 1 (gain > 0).
        learner.predict((-1.0, 5.0), 0.0, learn=True)
        learner.settle(5.0, episode=1)
        self.assertEqual(rule.status, "candidate")

        # Another trigger in the SAME episode 1 must NOT close Window 2!
        learner.predict((-1.0, 5.0), 0.0, learn=True)
        learner.settle(5.0, episode=1)
        self.assertEqual(rule.status, "candidate")

        # 15 more quiet frames in episode 2 (0 false alarms) + trigger in episode 2 closes Window 2 -> PROMOTED!
        for _ in range(15):
            learner.predict((1.0, 5.0), 0.0, learn=True)
            learner.settle(0.0, episode=2)
        self.assertEqual(rule.status, "candidate")
        learner.predict((-1.0, 5.0), 0.0, learn=True)
        learner.settle(5.0, episode=2)
        self.assertEqual(rule.status, "active")

    def test_opportunity_windows_retire_over_wide_false_alarm_guard(self) -> None:
        wide_guard = ("select", ("le", "x0", 0.5), "x1", "baseline")
        learner = ResidualRuleSearch(
            window=8, interval=1000, context_selection=True,
            quick_screen=True, opportunity_windows=True,
        )
        rule = learner._compile(wide_guard)
        learner.expressions[rule.rule_id] = wide_guard
        rule.metadata["expression"] = "select(x0<=0.5, x1, baseline)"

        # Premature false alarm on ordinary frame (actual=0, predicts 5.0 -> huge negative gain).
        learner.predict((0.2, 5.0), 0.0, learn=True)
        learner.settle(0.0, episode=1)
        self.assertEqual(rule.status, "retired")

    def test_factory_opportunity_windows_requires_residual_rules_and_review(self) -> None:
        with self.assertRaisesRegex(ValueError, "world_rule_opportunity_windows requires residual_rules"):
            build_search_system(ProductWorld, world_rule_opportunity_windows=True)
        s = system_for(world_rule_quick_screen=True, world_rule_opportunity_windows=True)
        self.assertIsNotNone(s.world.rule_bank.control)
        self.assertTrue(all(m.opportunity_windows for m in s.world.rule_bank.learners))

    def test_world_rule_refit_carries_guarded_syntax_with_zero_credit_and_promotes_after_refit(self) -> None:
        from core.arch.rule_quick_screen import Ticket
        from core.arch.world_rules import WorldRuleBank

        bank = WorldRuleBank(1, review=True, quick_screen=True, opportunity_windows=True)
        m = bank.learners[0]
        # Construct a guarded conditional rule (if x0 <= -0.5 then +0.8 else baseline)
        # and park it in quick_screen.waiting with pre-refit evidence.
        term = ("select", ("le", "x0", -0.5), 0.8, "baseline")
        t = Ticket(term, 10, 0.5, "positive", outcomes=[(0.6, 0.6, True, 0)])
        m.quick_screen.waiting[term] = t
        old_rev = m.quick_screen.revision

        # Refit: must increment revision, carry pure syntax, and WIPE all pre-refit outcomes!
        bank.refit()
        self.assertEqual(m.quick_screen.revision, old_rev + 1)
        self.assertIn(term, m.quick_screen.waiting)
        carried = m.quick_screen.waiting[term]
        self.assertEqual(carried.outcomes, [])
        self.assertEqual(carried.past, "unavailable")
        self.assertEqual(m.quick_screen.stats["refit_carried"], 1)

        # Feed a real post-refit stream where the carried rule wakes on ep 1,
        # closes Window 1 on ep 2, and closes Window 2 on ep 3 -> promotes cleanly under new revision!
        for step in range(80):
            ep = step // 20 + 1
            rare = (step % 20 == 10)
            x0 = -0.8 if rare else 0.1
            y = 0.8 if rare else 0.0
            m.predict((x0, 0.0), 0.0, learn=True)
            m.settle(y, episode=ep)
        self.assertGreaterEqual(m.quick_screen.stats["wake"], 1)
        self.assertEqual(len(m.active()), 1)


if __name__ == "__main__":
    unittest.main()
