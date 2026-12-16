from dataclasses import replace
import pickle
import unittest

import numpy as np

from core.arch import (Signal, StageForecastConfig, StageRecallConfig, State, SystemConfig,
                       Transition, build_search_system)
from core.arch.conditional_transition import ConditionalTransition
from core.arch.experience_tree import ExperienceTree
from core.arch.stage_bridge import StageBridge
from core.arch.stage_forecast import StageForecasts, _margin, _targets, distances
from core.arch.stage_recall import StageRecall
from tests.test_stage_recall import Stream, commit, demand


def path(*steps):
    return tuple((a, np.array([x]), 0.) for a, x in steps)


class StageForecastTests(unittest.TestCase):
    def setUp(self):
        self.tree = ExperienceTree()
        self.bridge = StageBridge()
        self.bridge.demand = demand()
        self.tracker = StageForecasts(StageForecastConfig(horizons=(1, 2, 4)))

    def step(self, i, x, action, after, *, plan=(), cut=None, terminal=False, ep=0):
        self.tracker.path = plan
        self.tracker.issue(self.tree, self.bridge, ep, i, np.array([x]), action)
        commit(self.tree, ep, i, x, action, after, cut=cut, terminal=terminal)
        self.tracker.observe(self.tree, self.bridge)

    def test_replanning_only_cancels_open_loop_and_close_censors_missing(self):
        self.step(0, 0., 1, 1., plan=path((1, 1.), (1, 1.), (0, 0.), (0, 1.)))
        self.assertFalse(self.tracker.scores.get(("fixed", 2, "met")))
        self.step(1, 1., 0, 0., terminal=True)
        self.tracker.close()
        self.assertEqual(self.tracker.scores["fixed", 1, "met"]["base"], 0)
        self.assertEqual(self.tracker.scores["fixed", 2, "met"]["n"], 0)
        self.assertEqual(self.tracker.scores["policy", 2, "met"]["base"], 1.)
        self.assertEqual(self.tracker.counts["diverged"], 1)
        self.assertEqual(self.tracker.counts["censored"], 1)
        self.assertFalse(self.tracker.pending)

    def test_first_flip_hold_and_change_use_original_predicate_after_boundary(self):
        self.step(0, 0., 1, 1., plan=path((1, 0.), (0, 1.)), cut="edge")
        self.bridge.demand = replace(demand(), threshold=9.)
        self.step(1, 1., 0, 0., plan=path((0, 0.), (1, 0.)))
        scores = self.tracker.scores
        self.assertEqual(scores["fixed", 2, "flip"]["base"], 2.)
        self.assertEqual(scores["fixed", 2, "held"]["base"], 1.)
        self.assertEqual(scores["fixed", 2, "change"]["base"], 1.)
        self.assertEqual(scores["fixed", 1, "met"]["n"], 2)
        with self.assertRaises(ValueError):
            self.tracker.observe(self.tree, self.bridge)

    def test_unexecuted_plan_and_truncated_stage_never_earn_support(self):
        self.bridge.transition_counts = {"start": {"edge": 1, "other": 1}}
        self.step(0, 0., 1, 1., plan=path((0, 1.)))
        self.assertFalse(self.tracker.pending)
        self.assertIsNotNone(self.tracker.exit)
        self.tracker.close()
        self.assertEqual(self.tracker.counts["exit_censored"], 1)
        self.assertFalse(self.tracker.scores)

    def test_one_exit_distribution_per_closed_passage(self):
        self.bridge.transition_counts = {"start": {"edge": 1, "other": 1}}
        self.step(0, 0., 1, 1.)
        self.bridge.transition_counts["start"]["edge"] = 9
        self.step(1, 1., 0, 0., cut="edge")
        scores = self.tracker.scores["stage", 0, "exit"]
        self.assertEqual(scores["n"], 1)
        self.assertEqual(scores["base"], .5)

    def test_signed_margin_is_weakest_conjunct(self):
        condition = ConditionalTransition(0, False, True, 1., .8, .1, .1, 9,
                                          extra=((1, True, False, 3.),))
        d = replace(demand(), condition=condition)
        x = np.asarray([[-.5, 3.2], [-2., 8.]])
        np.testing.assert_allclose(_margin(self.bridge, d, x), [.2, -1.])
        self.assertEqual(_targets(-1., np.array([0., -.5, .1]))["held"], 0.)
        self.assertEqual(_targets(.5, np.array([.1, 0.]))["held"], 1.)

    def test_continuous_neighbor_only_uses_completed_history(self):
        self.tracker = StageForecasts(StageForecastConfig(horizons=(1, 2), radius=3.))
        self.step(0, 1., 0, .1)
        self.step(1, .1, 1, 1.)
        self.step(2, 1., 0, .11)
        self.step(3, .11, 1, 1., plan=path((1, .1), (0, 0.)))
        row = self.tracker.scores["fixed", 1, "met"]
        self.assertEqual(row["covered"], 1)
        self.assertEqual(row["gain"], 1)
        self.assertEqual(self.tracker.examples[-1]["sources"], (1,))
        self.assertEqual(row["adopted"], 0)
        self.assertFalse(self.tracker.evidence)
        self.step(4, 1., 0, .2, terminal=True)
        self.tracker.close()
        self.assertTrue(self.tracker.evidence)

    def test_nearest_first_hop_requires_later_verification(self):
        recall = StageRecall(StageRecallConfig(near_radius=1.), 1, self.bridge)
        for ep in range(4):
            t = ExperienceTree(frame_window=1)
            commit(t, ep, 0, .1, 1, .9)
            commit(t, ep, 1, .9, 0, .4)
            commit(t, ep, 2, .4, 1, .15)
            q = recall.prepare(t, ep, State([.15]), demand())
            pred = q.stage_states(np.zeros((1, 1)), [1])
            self.assertEqual(pred[0, 0], .9 if ep == 3 else 0.)
            q.begin(1, [.1])
            commit(t, ep, 3, .15, 1, .85)
            q.settle(t.frames[-1])
            self.assertTrue(q.audit["nearest"])
            self.assertEqual(q.audit["near_used"], ep == 3)
        recall.config = replace(recall.config, shadow_only=True)
        self.assertFalse(q.stage_states(np.zeros((1, 1)), [1]).any())

    def test_trust_is_frozen_until_independent_episode_closes(self):
        self.tracker = StageForecasts(StageForecastConfig(horizons=(1,), radius=3.))
        for ep in range(3):
            self.step(0, 1., 0, .1, ep=ep)
            self.step(1, .1, 1, 1., ep=ep)
            self.step(2, 1., 0, .11, ep=ep)
            self.step(3, .11, 1, 1., plan=path((1, .1)), terminal=True, ep=ep)
            self.assertEqual(self.tracker.scores["fixed", 1, "met"]["adopted"], int(ep == 2))
            self.tracker.close()
        self.assertEqual(self.tracker.scores["fixed", 1, "met"]["validated_gain"], 1.)

    def test_stage_retrieval_never_reads_an_open_or_other_episode_passage(self):
        self.bridge.transition_counts = {"start": {"edge": 1, "other": 1}}
        # An entry with the same source, schema and initial observation.
        self.tracker.issue(self.tree, self.bridge, 0, 0, np.array([0.]), 0)
        for ep, step in [(0, 0), (0, 1), (1, 0)]:
            if ep or step:
                self.tracker.issue(self.tree, self.bridge, ep, step, np.array([0.]), 0)
            self.tree.append(Transition(np.zeros(1), 0, np.zeros(1), Signal(done=bool(step)),
                                        ep, step), cut="start", schema=self.bridge.cut_schema())
            self.tracker.observe(self.tree, self.bridge)
            if step:
                self.tracker.close()
        self.assertEqual(len(self.tracker.exit_examples), 1)
        self.assertEqual(self.tracker.exit_examples[0]["sources"], (0,))
        self.assertEqual(self.tracker.exit_examples[0]["anchor"], (0, 1))

    def test_constant_features_conflicts_and_budgets(self):
        self.assertTrue(np.isinf(distances([[1., 1.], [1., 2.]], [2., 2.])).all())
        self.assertEqual(self.tracker._nearest(range(4), [0., .5, .9, .9]), ())
        for kw in (dict(horizons=()), dict(horizons=(2, 1)), dict(neighbors=0), dict(radius=np.nan)):
            with self.assertRaises(ValueError):
                StageForecastConfig(**kw)
        with self.assertRaises(ValueError):
            build_search_system(Stream, stage_forecasts=StageForecastConfig())

    def test_collect_with_existing_path_sink_and_frozen_evaluation(self):
        cfg = SystemConfig(max_episode_steps=3, horizon=2, stage_search=True)
        m = build_search_system(Stream, cfg, stage_forecasts=StageForecastConfig(),
                                node_circuit_gpu=False, step_stride=1)
        m.stage_bridge.plan_stage = lambda src: demand()
        # This fixture has no fitted ledger. Isolate the selected-path hook.
        m.stage_bridge.record_decision = lambda *args, **kw: None
        paths = []
        m.planner.selected_path_sink = paths.append
        m.behavior = m.policy
        m.collect_round(6)
        forecasts = m.planner.stage_forecasts
        self.assertEqual(len(paths), 6)
        self.assertEqual(forecasts.counts["issued"], 6)
        saved = pickle.dumps(forecasts)
        m.evaluate(2)
        self.assertEqual(saved, pickle.dumps(forecasts))
