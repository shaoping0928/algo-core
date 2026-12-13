import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core.arch import ExperienceTree, Signal, Transition
from core.arch.passage_feedback import _completed, _observe_episode
from core.arch.sequence_planner import ActionContrast
from tests.test_arch_action_contrast import make_bridge


def append(tree, episode, step, reward, cut=None, done=False, evidence=None, schema="v1"):
    row = Transition(np.zeros(1), 1, np.ones(1), Signal(dopamine=reward, done=done),
                     episode=episode, step=step)
    return tree.append(row, cut=cut, schema=schema, settlement=evidence,
                       demand=evidence["target"] if evidence else None,
                       factor=evidence["factor"] if evidence else None)


def matched():
    return dict(source="start", target="x", factor=0, above=True, magnitude=False,
                threshold=.5, projection=None, schema="v1", witness_step=0, action=1,
                observed_step=0, applied=True, reason="commit",
                contrast=dict(status="matched", step=0, controls=[1], action=1, elapsed=1,
                              supported_onset=1, alternatives=[0], resolved_at_hit=True))


class PassageFeedbackTests(unittest.TestCase):
    def test_one_vote_per_finished_episode_and_no_same_episode_leakage(self):
        table = {}
        for outcome in (3., 6., 9.):
            _observe_episode(table, "route", 5, outcome)
            self.assertEqual(_completed(table["route"], 5), (0, 0.))
        self.assertEqual(_completed(table["route"], 6), (1, 6.))
        _observe_episode(table, "route", 6, 10.)
        self.assertEqual(_completed(table["route"], 6), (1, 6.))
        self.assertEqual(_completed(table["route"], 7), (2, 8.))

    def test_no_second_vote_for_base_and_current_chain_weights(self):
        tree = ExperienceTree(1)
        for ep in range(3):
            append(tree, ep, 0, 0., "x")
            append(tree, ep, 1, 1., "y")
            links = tree.passages[-1].feedback
            if ep == 2:
                self.assertEqual(links[0]["episodes"], 1)
                self.assertEqual(links[0]["calibrated"], 0.)
                # Base 3, prior episode outcome 6, earlier weight 1/3,
                # one completed vote shrunk by 1/(1+2).
                self.assertAlmostEqual(links[1]["calibrated"], 1/3)
            append(tree, ep, 2, ep * 6., done=True)
        self.assertAlmostEqual(links[1]["calibrated"], 1/3)

    def test_delayed_error_is_shared_once_and_reused_only_after_maturity(self):
        tree = ExperienceTree(horizon=2)
        for ep in (0, 1, 2):
            append(tree, ep, 0, 0, "x", evidence=matched())
            append(tree, ep, 1, 0, "y")
            target = tree.passages[-1]
            if ep == 0:
                self.assertIsNone(target.feedback)
            if ep == 1:
                self.assertEqual([l["support"] for l in target.feedback], [0, 0])
            if ep == 2:
                self.assertEqual([l["support"] for l in target.feedback], [1, 1])
                self.assertAlmostEqual(sum(l["prior"] for l in target.feedback), 6.)
            append(tree, ep, 2, 0)
            if ep:
                self.assertNotIn("share", target.feedback[0])
            append(tree, ep, 3, 6 if ep == 1 else 0, done=True)
            if ep:
                local, earlier = target.feedback
                self.assertEqual(earlier["frame"], ep * 4)
                self.assertIsNone(local["frame"])
                self.assertEqual(local["share"] + earlier["share"], 6 if ep == 1 else -3)
                self.assertEqual(local["share"], earlier["share"] * 2)
        count = sum(s["count"] for s in tree.continuation_credit.values())
        tree.learn_details()
        self.assertEqual(sum(s["count"] for s in tree.continuation_credit.values()), count)

    def test_truncation_missing_onset_and_changed_action(self):
        tree = ExperienceTree(2)
        for ep in range(4):
            event = matched()
            if ep == 1:
                event["contrast"].pop("supported_onset")
            if ep == 2:
                event["contrast"]["controls"] = [0]
            append(tree, ep, 0, 1, "x", evidence=event)
            if ep == 3:
                tree.truncate()
                self.assertNotIn("share", tree.passages[-1].feedback[0])
            else:
                if ep:
                    self.assertIsNone(tree.passages[-1].feedback[0]["frame"])
                append(tree, ep, 1, 1, done=True)
        self.assertEqual(sum(s["count"] for s in tree.continuation_credit.values()), 2)
        append(tree, 4, 0, 1, "x", schema="v2")
        self.assertIsNone(tree.passages[-1].feedback)

    def test_resume_pending_window_and_no_duplicate_settlement(self):
        tree = ExperienceTree(2)
        append(tree, 0, 0, 1, "x")
        append(tree, 0, 1, 1, done=True)
        append(tree, 1, 0, 1, "x", evidence=matched())
        append(tree, 1, 1, 2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.json"
            tree.save(path)
            tree = ExperienceTree.load(path)
            append(tree, 1, 2, 3, done=True)
            tree.save(path)
            before = tree.conditional_tails.copy()
            tree = ExperienceTree.load(path)
            tree.learn_details()
            self.assertEqual(tree.conditional_tails, before)
            self.assertEqual(list(tree.continuation_credit.values()), [dict(count=1, mean=4.)])

    def test_prediction_noise_delays_supported_onset(self):
        bridge = make_bridge()
        forecast = ActionContrast((1, 0), 1, (0,), ((.02, .01), (1., 1.)))
        bridge.record_decision(np.zeros(1), 1, {1: np.ones(1)}, {1: 2}, forecast)
        bridge.observe_step(np.zeros(1), np.zeros(1), Signal(), False, action=1)
        bridge.observe_step(np.zeros(1), np.ones(1), Signal(), False, action=0)
        contrast = bridge.last_settlement["contrast"]
        self.assertEqual(contrast["first_difference"], 1)
        self.assertEqual(contrast["supported_onset"], 2)
        self.assertTrue(contrast["resolved_at_hit"])
