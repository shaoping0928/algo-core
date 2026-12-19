"""Causal, reward-blind stage discovery from persistent combinations."""
from dataclasses import replace
import unittest

import numpy as np

from core.arch import (ExperienceTree, PointMassGoal, Signal, StageBridge,
                       SystemConfig, Transition, build_search_system)
from core.arch.concepts import ConceptGraph
from core.arch.predictive_stages import Split
from core.arch.stage_trends import TrendCursor, _Stream


def wave(first, count=8, *, clean=False):
    rows = []
    for ep in range(first, first+count):
        if clean:
            x = .5*np.sin(.16*np.arange(65)+ep*.45)[:, None]
        else:
            # The direction persists but individual increments can reverse.
            direction = np.where(((np.arange(64)+3*ep)//24) % 2, 1., -1.)
            jitter = np.random.RandomState(ep+1234).rand(64) < .2
            x = np.r_[0., np.cumsum(.04*direction*np.where(jitter, -1., 1.))][:, None]
        rows.extend(Transition(x[t], 0, x[t+1], Signal(done=t == 63), ep, t) for t in range(64))
    return rows


class StageTrendTests(unittest.TestCase):
    def test_confirm_switch_after_two_consecutive_observations_outside_band(self):
        split = Split(np.ones(1), 0., .1)
        state = TrendCursor()
        scores = (-1., .5, .05, .5, .8, .0, -.2, .2, -.1, -.2, -.4)
        self.assertEqual([state.observe(split, x) for x in scores], [0,0,0,0,1,1,1,1,1,1,0])

    def test_no_jump_needed_and_no_replayed_votes(self):
        b = StageBridge(event_horizons=(6, 16))
        b.fit(wave(0))
        t = b.event_memory.trends
        pending = t.pending[6]
        self.assertIsNone(b.event_memory.trial)
        self.assertFalse(t.forecast([0.]))
        b.fit(wave(8, 1))
        b.fit(wave(8, 1))
        self.assertIs(t.pending[6], pending)
        self.assertEqual(t.report[6]["review"]["episodes"], 1)
        self.assertFalse(t.live)
        b.fit(wave(9, 7))
        self.assertEqual(t.report[6]["review"]["episodes"], 8)
        self.assertEqual(t.report[6]["review"]["status"], "promoted")
        self.assertGreater(t.report[6]["review"]["gains"]["instantaneous"]["mean"], 0.)
        self.assertIs(t.live[6], pending)
        self.assertNotIn(16, t.live)
        self.assertEqual(t.report[16]["review"]["status"], "retained")

    def test_accurate_instantaneous_signal_does_not_earn_persistent_stage(self):
        b = StageBridge(event_horizons=(6,))
        b.fit(wave(0, clean=True))
        b.fit(wave(8, clean=True))
        t = b.event_memory.trends
        review = t.report[6]["review"]
        self.assertGreater(review["gains"]["single"]["mean"], 0.)
        self.assertLess(review["gains"]["instantaneous"]["mean"], 0.)
        self.assertEqual(review["status"], "retained")
        self.assertFalse(t.live)
        self.assertFalse(t.memories)

    def test_live_model_rechecked_on_new_evidence_without_a_challenger(self):
        b = StageBridge(event_horizons=(6,))
        b.fit(wave(0))
        b.fit(wave(8))
        t = b.event_memory.trends
        self.assertEqual(t.report[6]["recheck"], {})
        live = t.live[6]
        b.fit(wave(16, 1, clean=True))
        b.fit(wave(16, 1, clean=True))
        self.assertIs(t.live[6], live)
        self.assertEqual(t.report[6]["recheck"]["episodes"], 1)
        t.pending.clear()
        t.evidence.clear()
        b.fit(wave(17, 7, clean=True))
        check = t.report[6]["recheck"]
        self.assertEqual(check["episodes"], 8)
        self.assertEqual(check["status"], "withdrawn")
        self.assertEqual(check["worse_than"], ["instantaneous"])
        self.assertFalse(t.live)
        self.assertFalse(t.live_evidence)
        self.assertFalse(t.forecast([0.]))
        self.assertFalse(t.memories)

    def test_no_switch_does_not_disprove_an_existing_phase(self):
        b = StageBridge(event_horizons=(6,))
        b.fit(wave(0))
        b.fit(wave(8))
        t = b.event_memory.trends
        live = t.live[6]
        b.fit([replace(r, obs=np.zeros(1), next_obs=np.zeros(1)) for r in wave(16)])
        self.assertEqual(t.report[6]["recheck"]["status"], "no_switch_support")
        self.assertIs(t.live[6], live)

    def test_trajectory_memory_can_recall_original_observations(self):
        b = StageBridge(event_horizons=(6,))
        training = wave(0, 16)
        tree = ExperienceTree()
        for row in training:
            tree.append(row)
        b.fit(training[:512])
        b.fit(training)
        memory = b.event_memory.trends.memories[6]
        s = memory.segments[0]
        self.assertIn(s.key_signal, ("low", "high"))
        np.testing.assert_allclose(memory.recall(tree, 0, (0,)), np.stack([r.obs for r in training[:s.stop]]))
        self.assertTrue(all(f.cut is None for f in tree.frames))
        self.assertFalse(any(s.key_signal in ("low", "high") for s in b.memory.segments))

    def test_live_sides_equal_frozen_prefix_and_evaluation_restores_cursor(self):
        b = StageBridge(event_horizons=(6,))
        b.fit(wave(0))
        b.fit(wave(8))
        t = b.event_memory.trends
        model = t.live[6]
        rows = wave(16, 1)
        sides = model.path(_Stream.read({16: rows}))
        b.begin_episode()
        for r, expected in zip(rows, sides):
            side, change = t.forecast(r.obs)[6]
            self.assertEqual(side, expected)
            change[:] = 100.
            b.observe_step(r.obs, r.next_obs, r.signal, r.signal.done, action=0)
        self.assertLess(np.max(model.changes), 1.)
        saved = t.cursors
        with b.evaluation():
            b.begin_episode()
            self.assertIsNone(t.cursors[6].side)
            self.assertFalse(t.review({16: rows})[6]["confirmed"])
            heldout = {i: wave(i, 1) for i in range(16, 24)}
            self.assertTrue(t.review(heldout)[6]["confirmed"])
        self.assertIs(t.cursors, saved)

    def test_targets_exclude_terminal_resets_and_cross_episode_windows(self):
        rows = wave(0, 1)[:4]
        done = replace(rows[-1], next_obs=np.array([1000.]), signal=Signal(done=True))
        stream = _Stream.read({0: rows[:-1]+[done], 1: wave(1, 1)[:4]})
        indices, changes = stream.targets(3)
        self.assertEqual(list(indices), [0, 4, 5])
        self.assertTrue(np.all(np.abs(changes) < 1.))

    def test_external_review_honors_episode_fence_layout_and_minimum(self):
        b = StageBridge(min_support=7, event_horizons=(6,))
        b.fit(wave(0))
        b.fit(wave(8))
        t = b.event_memory.trends
        self.assertTrue(t.live)
        self.assertEqual(t.review({i: wave(i, 1) for i in range(16)}), {})
        self.assertEqual(t.review({16: wave(16, 2)}), {})
        duplicate = t.review({i: wave(16, 1) for i in range(16, 24)})[6]
        self.assertEqual(duplicate["episodes"], 1)
        self.assertFalse(t.review({i: wave(i, 1) for i in range(16, 19)})[6]["confirmed"])
        b.fit(wave(16, 1)[1:])
        self.assertFalse(b.event_memory.report["trends"])

    def test_snapshot_excludes_action_and_does_not_depend_on_valence(self):
        reports = []
        for flip in (False, True):
            b = StageBridge(event_horizons=(6,))
            graph = ConceptGraph()
            x, a = graph.add("input", value=0), graph.add("action", value=0)
            product = graph.add("mul", x, x)
            graph.roots = [a, product]
            b.fit([replace(r, signal=Signal(float(flip), float(not flip), r.signal.done))
                   for r in wave(0)], concepts=graph)
            candidate = b.event_memory.trends.pending[6]
            graph.roots.clear()
            self.assertEqual(candidate.graph.roots, [product])
            self.assertNotIn(a, candidate.graph.nodes)
            reports.append(candidate.describe())
        self.assertEqual(reports[0], reports[1])

    def test_linear_counter_is_excluded_even_inside_a_nested_expression(self):
        b = StageBridge(event_horizons=(6,))
        graph = ConceptGraph()
        x = graph.add("input", value=0)
        counter = graph.add("input", value=1)
        clean = graph.add("mul", x, x)
        mixed = graph.add("mul", x, graph.add("abs", counter))
        graph.roots = [mixed, clean]
        rows = [replace(r, obs=np.r_[r.obs, r.step], next_obs=np.r_[r.next_obs, r.step+1])
                for r in wave(0)]
        b.fit(rows, concepts=graph)
        t = b.event_memory.trends
        m = t.pending[6]
        self.assertEqual(t.report[6]["excluded_drift"], [1])
        self.assertEqual(m.graph.roots, [clean])
        self.assertNotIn(counter, m.graph.nodes)
        np.testing.assert_array_equal(m.split.axis[[1, 3, 5]], 0.)

    def test_factory_and_restart_without_tree(self):
        with self.assertRaises(ValueError):
            build_search_system(PointMassGoal, stage_event_horizons=(6,))
        for bad in ((0,), (1, 1), (True,), (6, 4)):
            with self.assertRaises(ValueError):
                StageBridge(event_horizons=bad)
        s = build_search_system(PointMassGoal, SystemConfig(experience_tree=False), stage_search=True,
                                stage_rule_memory=True, stage_partition_memory=True,
                                stage_event_horizons=(6,), node_circuit_gpu=False)
        for _ in range(2):
            s.reset_run_state()
            s.stage_bridge.fit(wave(0))
            self.assertEqual(s.stage_bridge.event_memory.last_episode, 7)
            self.assertTrue(s.stage_bridge.event_memory.trends.pending)
