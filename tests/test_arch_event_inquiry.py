"""Causal and control boundaries for competing event forecasts."""
import json
from types import SimpleNamespace
import unittest
import numpy as np

from core.arch import SystemConfig, WindowMemory, build_search_system
from core.arch.event_inquiry import EventInquiry, _Challenge, _contrasts, _probabilities
from core.arch.event_rules import _Rule, _Test, _Trial, _feature_names, _features
from core.arch.transition_shadow import _Origin
from core.arch.world import make_flappy_env


def fixture():
    x = np.array([[1., 1.], [1., 0.], [0., 1.], [0., 0.]] * 3)
    f = _features(x, x, np.zeros((12, 1)), np.zeros((12, 1)))
    y = np.array([1., 0., 0., 0.] * 3)
    outcomes = np.column_stack((y, y, 1.-y))
    addresses = [(i//4, i%4) for i in range(12)]
    rule = _Rule(.25, _Test(0, 2., True), (.25, 1.), False,
                 (_Test(0, .5, True), _Test(1, .5, True)), (0., 1.))
    return f, outcomes, addresses, rule


def inquiry():
    audit = EventInquiry(use_previous=True)
    audit.fit(1, 2, _feature_names(2), *fixture())
    return audit


def root(step=0):
    return _Origin(3, step, np.array([0., 0.]), np.zeros(0), 0)


def paths(risk=0.):
    return (((0, np.array([.1, .1]), 0.), (0, np.array([1., 1.]), 0.)),
            ((1, np.array([.1, .1]), risk), (0, np.array([1., 0.]), 0.)))


class InquiryTests(unittest.TestCase):
    def test_no_evidence_is_not_rejection_and_frames_do_not_count_as_episodes(self):
        comparison = _Challenge()
        for _ in range(10):
            comparison.score(.4, .3, False)
            comparison.close()
        self.assertEqual(comparison.status, "pending")
        for _ in range(50):
            comparison.score(.9, .1, False)
        comparison.close()
        self.assertFalse(comparison.completed)
        for _ in range(3):
            comparison.score(.9, .1, False)
            comparison.close()
        self.assertEqual(comparison.status, "preferred")
        for _ in range(4):
            comparison.score(.9, .1, True)
            comparison.close()
        self.assertEqual(comparison.status, "disfavored")

    def test_better_than_one_cut_does_not_prove_better_than_incumbent(self):
        view = inquiry()
        p = view.panels[-1]
        p.trials = [p.trials[0], _Trial(1, 2, p.trials[0].rule, status="verified")]
        p.contrasts = [(), p.contrasts[0]]
        view.issue(root(), fixture()[0][0], paths())
        self.assertEqual(view.counts["demand"], 0)
        self.assertEqual(view.counts["unconfirmed"], 1)
        view.close()
        for _ in range(4):
            p.challenges[1].score(.9, .1, False)
            p.challenges[1].close()
        view.issue(root(), fixture()[0][0], paths())
        self.assertEqual(view.counts["demand"], 1)

    def test_unpredictable_after_only_split_cannot_return_as_a_rival(self):
        f, y, addresses, rule = fixture()
        projected = np.zeros_like(f)
        view = EventInquiry(use_previous=True)
        view.fit(1, 2, _feature_names(2), f, y, addresses, rule, available=(f, projected))
        self.assertEqual(len(view.panels[-1].trials), 1)

    def test_value_only_filters_direction(self):
        f, y, addresses, rule = fixture()
        self.assertEqual(len(_contrasts(rule, f, y, addresses)), 2)
        y[:, 1:] = y[:, [2, 1]]
        self.assertFalse(_contrasts(rule, f, y, addresses))
        self.assertFalse(_contrasts(rule, f, fixture()[1], [(0, i) for i in range(12)]))
        self.assertTrue(np.array_equal(_probabilities(rule, f), [rule.read(row)[1] for row in f]))

    def test_demands_wait_for_verification_and_matched_first_action(self):
        view = inquiry()
        f = fixture()[0][0]
        view.issue(root(), f, paths())
        self.assertEqual(view.counts["demand"], 0)
        view.close()
        view.panels[-1].trials[0].status = "verified"
        view.issue(root(), f, paths()[::-1])
        self.assertEqual(view.counts["no_matched_plan"], 1)
        view.close()
        view.issue(root(), f, paths(risk=.1))
        self.assertEqual(view.counts["demand"], 0)
        view.close()
        view.issue(root(), f, paths())
        self.assertEqual(view.counts["demand"], 1)
        self.assertEqual(view.examples["demand"]["horizon"], 2)
        view.observe(SimpleNamespace(action=0, episode=3, step=0, done=False))
        view.observe(SimpleNamespace(action=1, episode=3, step=1, done=True))
        self.assertEqual(view.counts["demand_diverged"], 1)
        self.assertEqual(view.counts["demand_terminal"], 0)
        self.assertEqual([d["n"] for d in view.panels[0].scores], [1]*len(view.panels[0].trials))
        self.assertFalse(view.report()["control"])

    def test_disagreement_only_uses_factual_input(self):
        monitor = inquiry()
        panel = monitor.panels[-1]
        rule = panel.trials[0].rule
        wider = _Rule(.25, rule.root, rule.rates, False, rule.tests[:1], (0., .9))
        panel.trials = [panel.trials[0], _Trial(1, 2, wider)]
        panel.contrasts = [(), ()]
        panel.scores = panel.scores[:2]
        view = monitor.frozen()
        view.issue(root(), fixture()[0][1], paths())
        self.assertEqual(view.counts["test"], 1)
        view.observe(SimpleNamespace(action=0, episode=3, step=0, done=False))
        view.close()
        self.assertEqual(view.counts["test_censored"], 1)
        self.assertEqual(view.panels[-1].scores[1]["losses"], 1)
        self.assertFalse(monitor.panels[-1].scores[1])
        self.assertFalse(view.panels[-1].trials[1].counts)
        self.assertEqual(view.examples["current_correct"]["step"], 0)
        json.dumps(view.report(), allow_nan=False)

    def test_real_loop_keeps_frozen_scoring_separate(self):
        def rollout(enabled):
            cfg = SystemConfig(seed=32, steps_per_round=96, max_episode_steps=24, horizon=4)
            system = build_search_system(make_flappy_env(lag=2), cfg, memory=WindowMemory(6, 2),
                                         n_trees=2, step_stride=1, beam_width=4,
                                         node_circuit_gpu=False, event_inquiry_shadow=enabled)
            data = []
            for _ in range(2):
                system.begin_training_round()
                data.extend(system.collect_round())
                system.fit(data)
            before = system.transition_shadow.report() if enabled else None
            r = system.evaluate(3, seed_base=40600, details=True)
            if enabled:
                self.assertEqual(before, system.transition_shadow.report())
                s = r.pop("transition_shadow")["inquiry"]
                self.assertEqual(s["counts"]["issued"], sum(r["world_steps"]))
                self.assertEqual(s["panels"][-1]["rules"][0]["prospective"]["n"],
                                 sum(r["world_steps"]))
                json.dumps(s, allow_nan=False)
            return [(row.action, row.signal, tuple(row.obs)) for row in data], r
        self.assertEqual(rollout(False), rollout(True))
