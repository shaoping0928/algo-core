"""Two independent partitions of the same causal observation stream."""
from copy import deepcopy
from dataclasses import replace
import unittest

import numpy as np

from core.arch import Signal, StageBridge, Transition
from core.arch.stage_events import _batch, _scores, _sources


def path(episode, values=(0., .2, .4, 1.4, 1.2, 1., .8, .6, .4, .2, 0.), *, done=True):
    return [Transition(np.array([x]), 0, np.array([y]),
                       Signal(done=done and i == len(values)-2), episode, i)
            for i, (x, y) in enumerate(zip(values, values[1:]))]


def fitted(**kwargs):
    b = StageBridge(min_support=1, min_separation=.1, event_horizons=(1, 2, 16), **kwargs)
    b.fit([r for ep in range(5) for r in path(ep)])
    return b


class StageEventTests(unittest.TestCase):
    def test_both_views_coexist_without_changing_active_partition(self):
        b = fitted()
        control = StageBridge(min_support=1, min_separation=.1)
        control.fit([r for ep in range(5) for r in path(ep)])
        trial = b.event_memory.trial
        self.assertIsNone(control.event_memory)
        self.assertEqual(control.cut_schema(), b.cut_schema())
        self.assertEqual(control.transition_counts, b.transition_counts)
        self.assertEqual(set(trial.views), {"motion", "event"})
        self.assertEqual(_sources(trial.views["event"]), ["jump_0"])
        self.assertTrue(any(s.startswith("regime_") for s in _sources(trial.views["motion"])))
        for memory in trial.memories.values():
            self.assertIsNot(memory, b.memory)
            self.assertTrue(memory.segments)

    def test_unsorted_episodes_terminal_jump_and_censored_tail(self):
        event = path(7, [0., .2, .4, 1.4, .4])
        open_tail = path(8, [0., .2, .4, .3, .4], done=False)
        batch, _ = _batch(fitted().event_memory.views, {8: open_tail, 7: event})
        self.assertEqual(batch.episodes.tolist(), [7]*4 + [8]*4)
        # The crossing transition at step 2 still uses the entry source.
        self.assertEqual(batch.first.tolist(), [True]*3 + [False] + [True]*4)
        self.assertEqual(batch.targets(1).tolist(), [0, 0, 2, 1, 0, 0, 0, 0])
        self.assertEqual(batch.targets(2).tolist(), [0, 2, 2, 1, 0, 0, 0, -1])
        self.assertEqual(batch.targets(16).tolist(), [2, 2, 2, 1, -1, -1, -1, -1])
        for x in batch.columns.values():
            np.testing.assert_array_equal(x[:3], x[4:7])

    def test_review_frozen_model_on_new_contiguous_episodes_only(self):
        b = fitted()
        m = b.event_memory
        old = m.trial
        self.assertIsNone(old.review({i: path(i) for i in range(5)}))
        self.assertIsNone(m.report["review"])
        next_rows = path(5, np.linspace(0., .9, 11))
        expected = old.review({5: next_rows})
        self.assertEqual(expected["events"], 0)
        self.assertEqual(expected["horizons"][2]["positive_episodes"], 0)
        rows = path(4) + next_rows + path(6)[1:] + path(7)[:3] + path(7)[4:]
        b.fit(rows)
        self.assertEqual(m.report["review"], expected)
        report, trial = deepcopy(m.report), m.trial
        b.fit(rows)
        self.assertIs(m.trial, trial)
        self.assertEqual(m.report, report)

    def test_unlabeled_horizon_keeps_old_model_when_views_are_unchanged(self):
        b = fitted()
        m = b.event_memory
        previous = deepcopy(m.trial.training[16])
        prediction = m.forecast([0.])[16]
        b.fit(path(5, np.arange(9)*.05, done=False))
        review = m.report["review"]["horizons"][16]
        self.assertEqual((review["samples"], review["censored"]), (0, 8))
        self.assertEqual(m.trial.training[16], previous)
        for name, p in prediction.items():
            np.testing.assert_array_equal(m.forecast([0.])[16][name], p)

    def test_live_prefix_matches_replay_before_each_action(self):
        b = fitted(min_cut_gap=2)
        m = b.event_memory
        rows = path(9, [0., .2, .4, 1.4, .2, .0, 1., 1.2, 1., .2, .0])
        batch, _ = _batch(m.views, {9: rows})
        expected = _scores(m.trial.models[2], batch.columns)
        b.begin_episode()
        for i, r in enumerate(rows):
            actual = m.forecast(r.obs)[2]
            for name, view in m.views.items():
                live = m.cursors[name].columns(r.obs[None], _sources(view))[0]
                np.testing.assert_allclose(live, batch.columns[name][i])
            for name, scores in expected.items():
                np.testing.assert_allclose(actual[name], scores[i])
            b.observe_step(r.obs, r.next_obs, r.signal, r.signal.done, action=r.action)

    def test_two_clock_episodes_retire_a_view_that_used_this_coordinate(self):
        b = fitted()
        m = b.event_memory
        b.fit(path(5, np.arange(9)*.05, done=False))
        self.assertIsNotNone(m.trial)
        b.fit([r for ep in (5, 6) for r in path(ep, np.arange(9)*.05, done=False)])
        self.assertIsNone(m.trial)
        self.assertFalse(m.forecast([0.]))
        self.assertIsNone(m.report["review"])
        self.assertEqual(m.last_episode, 6)

    def test_feedback_values_do_not_change_event_forecasts(self):
        reports = []
        for sign in (0., 1.):
            b = StageBridge(min_support=1, min_separation=.1, event_horizons=(2,))
            for first in (0, 5):
                b.fit([replace(r, signal=Signal(sign, 1.-sign, r.signal.done))
                       for ep in range(first, first+5) for r in path(ep)])
            reports.append(b.event_memory.report)
        self.assertEqual(reports[0], reports[1])

    def test_evaluation_uses_a_private_cursor_and_cannot_refit(self):
        b = fitted()
        m = b.event_memory
        b.begin_episode()
        for r in path(7)[:3]:
            b.observe_step(r.obs, r.next_obs, r.signal, False, action=r.action)
        self.assertEqual(m.cursors["event"].source, "jump_0")
        saved = m.cursors
        with b.evaluation():
            b.begin_episode()
            self.assertEqual(m.cursors["event"].source, "start")
            with self.assertRaises(RuntimeError):
                b.fit(path(8))
        self.assertIs(m.cursors, saved)
        self.assertEqual(m.cursors["event"].source, "jump_0")
