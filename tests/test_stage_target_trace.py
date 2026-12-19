"""Regression tests for the factual stage-target trace, no task-specific fixtures."""
from types import SimpleNamespace as NS
import unittest

from core.arch.conditional_transition import ConditionalTransition
from core.arch.stage_bridge import StageBridge
from probes.stage_target_trace import (brier, contrasts, inspect_passages, origin,
                                       randomized_starts, trace_routes)


def frame(ep, step, before, after, cut=None, done=False, action=0):
    return NS(episode=ep, step=step, before=[before], after=[after], action=action,
              cut=cut, done=done, reward=0. if done else 1., pain=float(done))


def demand(pre_exit=False):
    return NS(condition=None, factor_id=0, above=True, magnitude=False, threshold=1.,
              stage_signal="next", pre_exit=pre_exit)


class StageTargetTraceTests(unittest.TestCase):
    def setUp(self):
        self.bridge = StageBridge()
        self.bridge._obs_dim = self.bridge._ext_dim = self.bridge._condition_width = 1

    def test_last_pre_action_observation_and_censored_tail(self):
        rule = ConditionalTransition(0, True, False, .5, .8, .2, .1, 3)
        self.bridge._stage_edges = {"start": [NS(condition=rule, dst_stage="next")]}
        self.bridge.transition_counts = {"start": {"next": 3, "terminal": 1}}
        frames = [frame(3, 0, .1, .7), frame(3, 1, .7, .1, "next"),
                  frame(4, 0, .9, .1, done=True), frame(5, 0, .3, .9)]
        first, second = inspect_passages(self.bridge, frames, 0, 2)
        self.assertEqual(first["held"], [0, 1])
        self.assertEqual(first["prior"], .75)
        self.assertEqual(second["observed"], "terminal")
        self.assertEqual(second["held"], [1])

    def test_shared_column_is_not_confused_with_a_projection(self):
        self.bridge._condition_width = 2
        def rule(index):
            return ConditionalTransition(index, True, False, .5, .8, .2, .1, 3)
        self.assertEqual([origin(self.bridge, rule(i)) for i in range(3)],
                         ["raw", "projection", "shared"])
        self.assertAlmostEqual(brier({"a": .6, "b": .4}, "new"), 1.52)

    def test_random_start_does_not_select_survivors_or_cross_episode(self):
        frames = [frame(0, 0, 0., 1., done=True), frame(1, 0, 0., .9),
                  frame(1, 1, .9, .2), frame(2, 0, 0., 1., done=True)]
        item, = randomized_starts(self.bridge, frames, 0, {1}, {0: demand()}, 1,
                                  horizon=2, window=3)
        self.assertEqual((item["index"], item["net"], item["closure"]), (0, -1., 0.))

    def test_matching_boundary_cannot_satisfy_a_pre_exit_condition(self):
        rows = [frame(0, 0, 0., 1., "next"), frame(0, 1, 1., 2.)]
        for pre, expected in ((False, 1.), (True, 0.)):
            item, = randomized_starts(self.bridge, rows, 0, set(), {0: demand(pre)}, 1,
                                      horizon=2, window=2)
            self.assertEqual(item["closure"], expected)

    def test_match_action_prefix_before_the_decision_only(self):
        frames = [frame(e, s, 0., .2, action=a) for e, actions in enumerate(((1, 0), (1, 1), (0, 1)))
                  for s, a in enumerate(actions)]
        rows = [dict(key=(("x",), 6, .99), index=i, action=frames[i].action, after=[.2], fit=1,
                     predicted=frames[i].action, realized=.3, value=1., baseline=.8, residual=.2, net=1.)
                for i in (1, 3, 5)]
        route = dict(route=("x",), horizon=6, gamma=.99, episodes=0)
        result, = trace_routes([route], rows, frames)
        self.assertEqual(result["same_step"][0]["indices"], [1, 3, 5])
        self.assertEqual(result["same_prefix"][0]["indices"], [1, 3])
        self.assertEqual(result["pairs"], [])
        self.assertIn("key", rows[0])
        self.assertIn("after", rows[0])

    def test_single_episode_contrast_exposes_time_and_value_components(self):
        rows = [dict(action=a, predicted=p, realized=p, value=v, baseline=b, residual=v-b,
                     step=i, index=i, net=v) for i, (a, p, v, b) in enumerate(
                         [(0, .2, 5., 1.), (0, .4, 4., 1.), (1, .8, 3., 2.)])]
        pair, = contrasts(rows, lambda row: 0)
        self.assertEqual(pair["high"], [1])
        self.assertEqual(pair["step"], 1.5)
        self.assertEqual(pair["residual"], pair["value"] - pair["baseline"])
        self.assertEqual(pair["net"], -1.5)
