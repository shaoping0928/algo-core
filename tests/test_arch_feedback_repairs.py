"""Regression checks on real frame addresses, arrival feedback and stage evidence."""
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import (PointMassGoal, Signal, StageBridge, State, SystemConfig, Transition,
                       WindowMemory, build_search_system)
from core.arch.loop import FailurePreservingReplay
from core.arch.stage_outcomes import OutcomeModel, executed
from core.arch.targets import TargetBuilder
from core.arch.types import StateTransition
from tests.test_arch_stage_trends import wave


def system(tree=False, **kwargs):
    cfg = SystemConfig(experience_tree=tree, max_episode_steps=8, horizon=2)
    return build_search_system(PointMassGoal, cfg, memory=WindowMemory(1, 3),
                               node_circuit_gpu=False, n_trees=2, **kwargs)


class ReplayTests(unittest.TestCase):
    def test_replay_overlap_and_terminal_pain(self):
        rows = [Transition(np.array([i+1.]), 0, np.array([i+2.]),
                           Signal(pain=1., done=i == 5), 0, i) for i in range(6)]
        replay = FailurePreservingReplay(7, failure_fraction=.3, tail_steps=2)
        replay.update(rows[:5])
        self.assertFalse(replay._fail_episodes)
        out = replay.update(rows[3:][::-1])
        self.assertEqual([r.step for r in out], list(range(6)))
        self.assertEqual([r.step for r in replay._fail_episodes[0]], [4, 5])
        encoded = system().encode_transitions(out[::-1])
        np.testing.assert_array_equal(encoded[0].state.as_array(), [1., 1., 0., 0.])
        gap = system().encode_transitions([rows[0], rows[3]])[-1].state
        self.assertTrue(gap.info["history_truncated"])
        np.testing.assert_array_equal(gap.as_array(), [4., 4., 0., 0.])

    def test_head_gap_and_episode_change_replay_the_real_history(self):
        for tree in (True, False):
            s = system(tree)
            rows = s.collect_round(16)
            reference = s.encode_transitions(rows)
            picked = [2, 3, 6, 9, 13]
            actual = s.encode_transitions([rows[i] for i in reversed(picked)])
            for i, row in zip(picked, actual, strict=True):
                self.assertNotIn("history_truncated", row.state.info)
                for key in ("state", "next_state"):
                    np.testing.assert_array_equal(getattr(row, key).as_array(),
                                                  getattr(reference[i], key).as_array())

    def test_censored_targets_do_not_join_or_double_count(self):
        rows = [StateTransition(State([i]), 0, State([i+1]), Signal(r, 1., done), 0, i)
                for i, r, done in [(0, 1, False), (1, 2, False), (4, 60, True)]]
        targets = TargetBuilder(value_gamma=.5).build(rows[::-1])
        np.testing.assert_array_equal(targets.has_next, [True, False, False])
        np.testing.assert_array_equal(targets.values, [2, 2, 60])
        report = targets.bootstrap_open_mc(.5, {1: 8.})
        self.assertEqual(report["frozen"], 1)
        np.testing.assert_array_equal(targets.values, [5, 8, 60])

    def test_replay_does_not_update_fast_heads(self):
        s = system(True, fast_value=True, fast_risk=True, pain_horizon=1, value_gamma=.37)
        rows = s.collect_round(18)
        self.assertEqual(s.value.fast_gamma, .37)
        self.assertEqual(s.value.fast_steps, 15)
        self.assertEqual(s.value.fast_risk_steps, 18)
        s.fit(rows)
        s.fit(rows)
        self.assertEqual(s.value.field.mc_tails["frozen"], 3)
        s.evaluate(1)
        self.assertEqual((s.value.fast_steps, s.value.fast_risk_steps), (15, 18))
        s.reset_run_state()
        self.assertEqual((s.value.fast_steps, s.value.fast_risk_steps), (0, 0))

    def test_circuit_restarts_at_recorded_state_on_a_clipped_head(self):
        s = build_search_system(PointMassGoal, circuit_memory=True, node_circuit_gpu=False)
        rows = s.collect_round(8)
        clipped = s.encode_transitions(rows[3:5])[0]
        full = s.encode_transitions(rows)[3]
        np.testing.assert_array_equal(clipped.state.as_array(), full.state.as_array())
        np.testing.assert_array_equal(clipped.next_state.as_array(), full.next_state.as_array())

    def test_arrival_once_delayed_value_and_horizon_pain(self):
        bank = system(fast_value=True, fast_risk=True, pain_horizon=2).value
        step = bank.arrival_feedback()
        with patch.object(type(bank), "_update_td", return_value=0.) as td, \
                patch.object(type(bank), "_update_risk", return_value=0.) as risk:
            signals = (Signal(1., .8), Signal(2., .2), Signal(3., .5, True))
            for i, signal in enumerate(signals):
                step.observe(State(np.full(4, i+1.)), signal)
                if i == 0:
                    self.assertFalse(td.called or risk.called)
            self.assertEqual([c.args[2] for c in td.call_args_list], list(signals))
            self.assertEqual([c.args[1] for c in risk.call_args_list], [.8, .5, .5])
            self.assertIsNotNone(td.call_args_list[0].args[1])
            self.assertIsNone(td.call_args_list[-1].args[1])

    def test_exploration_reaches_inner_planner_and_restores(self):
        s = system(curiosity_weight=.4)
        s.config.stage_wiring = True
        s.config.curiosity_decay = .5
        s.begin_training_round()
        s.fit(s.collect_round(24))
        s.begin_training_round()
        planner = s._search_planner()
        self.assertIsNot(s.planner, planner)
        planner.exploring = True
        with s.evaluation_mode():
            self.assertFalse(planner.exploring)
            self.assertEqual(planner.curiosity_weight, 0.)
        self.assertTrue(planner.exploring)
        self.assertEqual(planner.curiosity_weight, .2)
        s.collect_round(4)
        self.assertTrue(planner.exploring)


class OutcomeTests(unittest.TestCase):
    def test_forecasts_use_only_issued_actions_and_censor_unknown(self):
        training = wave(0, 2)
        model = OutcomeModel.fit({0: training[:64], 1: training[64:]}, 3, None, 2)
        before = model.preview(None, (0, 1))
        self.assertEqual(before["by_action"][1], before["base"])
        rows = wave(2, 1)
        for row in rows:
            row.info["stage_outcomes"] = executed({"outcomes": {3: before}}, row.action)
        result = model.review({2: rows})
        self.assertEqual(result["counts"]["terminal"], 3)
        self.assertEqual(result["counts"]["survived"], 61)
        self.assertEqual(model.review({2: rows[:5]})["counts"]["censored"], 2)
        rows[0].action = 1
        with self.assertRaises(ValueError):
            model.review({2: rows})

    def test_live_trend_prediction_matches_replayed_prefix(self):
        b = StageBridge(event_horizons=(6,))
        b.fit(wave(0))
        b.fit(wave(8))
        m = b.event_memory
        rows = wave(16, 1)
        b.begin_episode()
        for row in rows:
            root = m.preview(row.obs, (0, 1))
            self.assertIsNotNone(root["outcomes"][6]["delta"])
            row.info["stage_outcomes"] = executed(root, 0)
            b.observe_step(row.obs, row.next_obs, row.signal, row.signal.done, action=0)
        b.fit(rows)
        review = m.report["outcome_review"][6]
        self.assertEqual(review["version"], (15, 7))
        self.assertGreater(review["counts"]["changed"], 0)
        self.assertEqual(review["counts"]["terminal"], 6)
        b.fit(rows)
        self.assertIs(review, m.report["outcome_review"][6])

    def test_tree_auto_enabled_and_eval_has_no_votes(self):
        s = system(stage_search=True, stage_event_horizons=(3,))
        rows = s.collect_round(24)
        s.fit(rows)
        fresh = s.collect_round(8)
        record = s.experience_tree.frames[-1].stage_outcomes
        self.assertEqual(record[0]["action"], fresh[-1].action)
        self.assertIsNot(record, fresh[-1].info["stage_outcomes"])
        s.fit(rows+fresh)
        m = s.stage_bridge.event_memory
        before = m.report["outcome_review"][3]
        self.assertEqual(before["counts"]["censored"], 2)
        s.evaluate(1)
        self.assertEqual(len(s.experience_tree.frames), 32)
        self.assertIs(before, m.report["outcome_review"][3])
