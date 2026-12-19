import json
from types import SimpleNamespace
import unittest

import numpy as np

from core.arch.event_rules import _features, _feature_names, _Rule, _Test
from core.arch.event_scenes import EventScenes, _Proposal, _mates
from core.arch.transition_shadow import _Origin
from core.arch import SystemConfig, WindowMemory, build_search_system
from core.arch.world import make_flappy_env


def feature(point):
    z = np.array(point, dtype=float)
    return _features(z, z, [0], [0])


def training():
    # Each operand alone carries no information about the difference.
    rows = [(0, gate, a, b) for gate in (0, 1) for a in (0, 1) for b in (0, 1)]*4
    x = np.array([feature(r) for r in rows])
    y = np.array([float(gate and a != b) for _, gate, a, b in rows])
    keys = [(i, 0) for i in range(len(x))]
    root = _Rule(.3, _Test(0, .5, True), (.1, .95), True)
    return x, y, keys, root


def audit():
    view = EventScenes(use_previous=True)
    view.fit(1, 31, _feature_names(4), *training())
    return view


def commit(view, episode, x, done, actual=None):
    root = _Origin(episode, 0, np.zeros(4), np.zeros(0), 0)
    view.issue(root, x, ())
    view.observe(SimpleNamespace(episode=episode, step=0, done=done),
                 actual if actual is not None else x)
    view.close()


class SceneTests(unittest.TestCase):
    def test_learns_conditional_relation_with_anonymous_operands(self):
        view = audit()
        scene = view.scenes[False][-1]
        x, y, _, _ = training()
        best = scene.proposals[0]
        self.assertTrue(any(t.col >= x.shape[1] for t in best.tests))
        self.assertEqual([best.match(z) for z in scene.relations.transform(x)], list(y))
        self.assertFalse(view.scenes[True])
        self.assertGreater(scene.discovery["matched"], 0)

    def test_outside_terminal_cannot_discredit_old_condition(self):
        view = audit()
        for i in range(32, 36):
            commit(view, i, feature([0, 1, 0, 1]), True)
        original = view.report()["scope"]["versions"][0]["counts"]
        self.assertEqual(original["outside_terminal"], 4)
        self.assertEqual(original["counterexamples"], 0)
        self.assertEqual(view.scenes[False][-1].proposals[0].status(), "supported")
        commit(view, 36, feature([1, 1, 1, 1]), False)
        self.assertEqual(view.report()["scope"]["versions"][0]["counts"]["counterexamples"], 1)
        self.assertEqual(view.scenes[False][-1].proposals[0].votes["counter"], 0)

    def test_forecast_errors_missing_data_and_nontrigger_are_not_refutations(self):
        view = audit()
        point = feature([0, 1, 0, 1])
        other = feature([0, 0, 0, 1])
        commit(view, 32, point, False, actual=other)
        commit(view, 33, None, True, actual=point)
        commit(view, 34, feature([1, 1, 0, 1]), True, actual=point)
        commit(view, 35, other, True)
        p = view.scenes[False][-1].proposals[0]
        for k in ("feature_mismatch", "unknown", "scope_mismatch", "misses"):
            self.assertEqual(p.scores[k], 1)
        self.assertFalse(p.votes)
        self.assertEqual(p.status(), "pending")

    def test_counterexamples_require_separate_episodes_and_are_reversible(self):
        p = _Proposal((), {})
        for i in range(50):
            p.observe(True, True, False, (0, i), False)
        p.close()
        self.assertEqual(p.status(), "pending")
        p.observe(True, True, False, (1, 0), False)
        p.close()
        self.assertEqual(p.status(), "deprioritized")
        for i in range(2, 6):
            p.observe(True, True, True, (i, 0), False)
            p.close()
        self.assertEqual(p.status(), "supported")

    def test_only_one_settlement_per_episode_even_without_outer_monitor(self):
        view = audit()
        x = feature([0, 1, 1, 1])
        def root(ep, step):
            return _Origin(ep, step, np.zeros(4), np.zeros(0), 0)

        view.issue(root(32, 0), x, ())
        view.observe(SimpleNamespace(episode=32, step=0, done=False), x)
        with self.assertRaises(RuntimeError):
            view.issue(root(33, 0), x, ())
        with self.assertRaises(RuntimeError):
            view.fit(2, 32, _feature_names(4), *training())
        view.close()
        view.close()
        with self.assertRaises(ValueError):
            view.issue(root(32, 1), x, ())
        frozen = view.frozen()
        before = frozen.report()["scenes"][0]["competition"]
        commit(frozen, 0, x, True)
        after = frozen.report()["scenes"][0]["competition"]
        self.assertEqual(before["rivals"], after["rivals"])
        self.assertEqual(after["prospective"]["scored"], 1)
        self.assertEqual(view.report()["scenes"][0]["competition"]["prospective"]["scored"], 1)

    def test_mates_hold_actions_and_use_another_episode(self):
        x = np.array([feature([a, 0, 0, 0]) for a in (.1, .1, .1, .1, .2)])
        x[2, -2] = x[3, -1] = 1
        _, pairs = _mates(x, np.array([True, False, False, False, False]),
                          [(0, 0), (0, 1), (1, 0), (2, 0), (3, 0)], _Test(0, .5, True), 4)
        self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 4)])

    def test_query_holds_suffix_and_old_condition(self):
        v = audit()
        panel = v.scenes[False][-1]
        panel.proposals = [_Proposal((_Test(j, .5, True),), {}) for j in (2, 3)]
        start = _Origin(32, 0, np.zeros(4), np.zeros(0), 0)
        z = np.zeros(4)
        actual = ((0, z, 0.), (1, z, 0.))
        def query(action=1, risk=0., anchor=0):
            alt = ((1, z, 0.), (action, np.array([anchor, 0, 1, 0]), risk))
            v._query(start, (actual, alt))
        query(action=0)
        query(risk=.1)
        query(anchor=1)
        self.assertFalse(v.queries)
        query()
        self.assertEqual(v.examples["matched"]["alternative"], [1, 1])
        self.assertEqual(v.examples["matched"]["chosen"], [0, 1])
        self.assertEqual(v.examples["matched"]["open_rivals"], [1])
        self.assertFalse(panel.proposals[0].scores)

    def test_loop_read_only_snapshot_and_action_identity(self):
        def run(on):
            cfg = SystemConfig(seed=20, steps_per_round=96, max_episode_steps=40, horizon=4)
            system = build_search_system(make_flappy_env(lag=1), cfg, memory=WindowMemory(6, 2),
                                         event_rule_shadow=True, event_scene_shadow=on,
                                         n_trees=2, beam_width=4, node_circuit_gpu=False)
            data = []
            for _ in range(2):
                system.begin_training_round()
                data.extend(system.collect_round())
                system.fit(data)
            before = system.transition_shadow.report()
            r = system.evaluate(3, seed_base=20600, details=True)
            self.assertEqual(before, system.transition_shadow.report())
            if on:
                json.dumps(r["transition_shadow"]["scenes"], allow_nan=False)
                self.assertTrue(r["transition_shadow"]["scenes"]["scope"]["frozen"])
            return [(x.action, tuple(x.obs), x.signal) for x in data], r["world_net_returns"]
        self.assertEqual(run(False), run(True))
