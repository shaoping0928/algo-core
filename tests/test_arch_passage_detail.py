"""Check temporal isolation of stage detail forecasts and their credit."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from core.arch import ExperienceTree, Signal, Transition
from probes.architecture_experience_review import detail_review, trial_review


def crossing(tree, episode, x, y, schema="v1"):
    tree.append(Transition(np.zeros(2), 0, np.array([x, y]), Signal(), episode, 0),
                cut="exit", schema=schema)


def finish(tree, episode, x, y, reward, schema="v1"):
    tree.append(Transition(np.array([x, y]), 0, np.zeros(2),
                           Signal(dopamine=reward, done=True), episode, 1), schema=schema)


def history():
    tree = ExperienceTree(3)
    for i, (x, y) in enumerate(((1, 1), (-1, -1), (1, -1), (-1, 1))):
        crossing(tree, i, x, y)
        finish(tree, i, x, y, 4. if x == y else 0.)
    return tree


class PassageDetailTests(unittest.TestCase):
    def test_side_credit_is_known_before_outcome_and_gate_is_shadow_only(self):
        tree = history()
        for ep, y in enumerate((1, -1, 1), 4):
            crossing(tree, ep, 1, y)
            finish(tree, ep, 1, y, 4. if y == 1 else 0.)
        crossing(tree, 7, 1, -1)
        p = tree.passages[-1]
        snap = copy.deepcopy(p.growth)
        self.assertEqual(snap["support"], 1)
        self.assertAlmostEqual(snap["prior_mae"], 4/3)
        self.assertEqual(snap["gated"], p.expected_tail)
        self.assertNotEqual(snap["prediction"], p.expected_tail)
        finish(tree, 7, 1, -1, 0.)
        self.assertEqual(snap, p.growth)
        crossing(tree, 8, 1, -1)
        self.assertEqual(tree.passages[-1].growth["support"], 2)
        self.assertTrue(tree.passages[-1].growth["gate_pass"])

    def test_new_schema_inherits_only_the_operands_and_operator(self):
        tree = history()
        for ep, y in enumerate((1, -1, 1), 4):
            crossing(tree, ep, 1, y)
            finish(tree, ep, 1, y, 4. if y == 1 else 0.)
        old = tree.growth[0]
        leader = old["rules"][0]
        for ep, (x, y) in enumerate(((1, 1), (-1, -1), (1, -1), (-1, 1)), 7):
            crossing(tree, ep, x, y, "v2")
            self.assertIsNone(tree.passages[-1].growth)
            finish(tree, ep, x, y, 100. if x != y else 0., "v2")
        self.assertFalse(old["rules"])
        self.assertGreater(old["retired"], 0)
        new = next(r for r in tree.growth[-1]["rules"] if r["inherited"])
        self.assertEqual((new["op"], new["cols"]), (leader["op"], leader["cols"]))
        self.assertEqual(new["parent"], 50.)
        self.assertEqual(new["support"], [0, 0])
        self.assertFalse(new["kept"])
        self.assertEqual(new["score"], 0.)

    def test_growth_keeps_distinct_partitions_then_forgets_after_reversal(self):
        tree = history()
        for ep in range(4, 7):
            y = 1 if ep % 2 == 0 else -1
            crossing(tree, ep, 1, y)
            self.assertIsNone(tree.passages[-1].growth)
            finish(tree, ep, 1, y, 4. if y == 1 else 0.)
        route = tree.growth[0]
        self.assertEqual(sum(r["kept"] for r in route["rules"]), 1)
        self.assertGreater(route["born"], len(route["rules"]))
        for ep in (7, 8):
            crossing(tree, ep, 1, 1)
            if ep == 7:
                self.assertGreater(tree.passages[-1].growth["prediction"], 2.)
            finish(tree, ep, 1, 1, 0.)
        self.assertFalse(any(r["born"] == 3 for r in route["rules"]))

    def test_growth_checkpoint_backfill_and_censoring(self):
        tree = history()
        before = copy.deepcopy(tree.growth)
        crossing(tree, 4, 1, 1)
        tree.truncate()
        self.assertEqual(tree.growth, before)
        for ep in range(5, 15):
            y = 1 if ep % 2 == 0 else -1
            crossing(tree, ep, 1, y)
            finish(tree, ep, 1, y, 4. if y == 1 else 0.)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot"
            tree.save(path)
            restored = ExperienceTree.load(path)
        restored.learn_details()
        self.assertEqual(restored.growth, tree.growth)
        restored.growth.clear()
        restored.progress.pop("_growth_v3")
        for p in restored.passages:
            p.growth = None
        restored.learn_details()
        self.assertEqual(restored.growth, tree.growth)
        self.assertEqual(restored.passages, tree.passages)
        self.assertLessEqual(len(tree.growth[0]["rules"]), 28)

    def test_followup_uses_original_partition_and_future_episodes_only(self):
        tree = history()
        for ep in range(4, 11):
            y = 1 if ep % 2 == 0 else -1
            crossing(tree, ep, 1, y)
            finish(tree, ep, 1, y, 4. if y == 1 else 0.)
        check = trial_review(tree)["checks"][0]
        self.assertTrue(check["both_sides"])
        self.assertEqual([r["episode"] for r in check["follow"]], [7, 8, 9])
        self.assertEqual([r["prediction"] for r in check["follow"]], [4/3, 8/3, 4/3])

    def test_frozen_trial_survives_checkpoint_and_expires_after_three_votes(self):
        tree = history()
        rule = copy.deepcopy(tree.trials[0]["pair"])
        crossing(tree, 4, 1, 1)
        first = tree.passages[-1].trial
        self.assertAlmostEqual(first["pair"], 8 / 3)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tree.json"
            tree.save(path)
            tree = ExperienceTree.load(path)
        finish(tree, 4, 1, 1, -100.)
        crossing(tree, 5, 1, 1)
        self.assertEqual(tree.passages[-1].trial, first)
        tree.truncate()
        crossing(tree, 6, 1, 1, "new")
        self.assertIsNone(tree.passages[-1].trial)
        finish(tree, 6, 1, 1, 2., "new")
        for ep in (7, 8):
            crossing(tree, ep, 1, -1)
            self.assertAlmostEqual(tree.passages[-1].trial["pair"], 4 / 3)
            finish(tree, ep, 1, -1, 0.)
        tree.learn_details()
        self.assertEqual(tree.trials[0]["pair"], rule)
        votes = tree.trials[0]["votes"]
        self.assertEqual([v["episode"] for v in votes], [4, 7, 8])
        self.assertLess(votes[0]["gains"]["pair"], 0.)
        self.assertGreater(votes[1]["gains"]["pair"], 0.)
        self.assertNotEqual(tree.trial_routes["v1"]["start"]["exit"]["active"], 0)

    def test_trial_backfill_and_multiple_crossings_per_vote(self):
        tree = ExperienceTree(1)
        for ep in range(6):
            for i in range(4):
                tree.append(Transition(np.array([ep]), 0, np.array([ep]),
                                       Signal(dopamine=float(ep), done=i == 3), ep, i),
                            cut="a" if i < 3 else None)
        old = copy.deepcopy(tree)
        old.trial_routes.clear()
        old.trials.clear()
        old.progress.pop("_trial_v1")
        for p in old.passages:
            p.trial = None
        old.learn_details()
        self.assertEqual(old.trials, tree.trials)
        self.assertEqual(old.passages, tree.passages)
        trial = next(t for t in tree.trials if t["source"] == "a")
        self.assertEqual([v["count"] for v in trial["votes"]], [2, 2, 2])
        self.assertEqual(trial["through"], 1)

    def test_interaction_forecast_frozen_then_credited_once(self):
        tree = history()
        crossing(tree, 4, 1, 1)
        p = tree.passages[-1]
        frozen = copy.deepcopy(p.detail)
        self.assertEqual(p.expected_tail, 2.)
        self.assertIsNone(p.detail["single"])
        self.assertGreater(p.detail["pair"]["prediction"], p.expected_tail)
        self.assertFalse(tree.detail_credit)
        finish(tree, 4, 1, 1, 0.)
        self.assertEqual(frozen, p.detail)
        stat = tree.detail_credit["v1"]["start"]["exit"][p.detail["pair"]["feature"]]
        self.assertLess(stat["mean_gain"], 0.)
        self.assertEqual(tree.learn_details(), 0)
        self.assertEqual(stat["count"], 1)

    def test_schema_and_truncation(self):
        tree = history()
        crossing(tree, 4, 1, -1)
        tree.truncate()
        self.assertFalse(tree.detail_credit)
        crossing(tree, 5, 1, 1, "new")
        self.assertEqual(tree.passages[-1].detail["support"], 0)
        self.assertIsNone(tree.passages[-1].detail["pair"])

    def test_overlapping_tails_and_backfill_respect_maturity(self):
        tree = history()
        for i in range(5):
            tree.append(Transition(np.array([i, i]), 0, np.array([i+1, i+1]),
                                   Signal(dopamine=1.), 4, i), cut="exit", schema="v1")
        self.assertEqual([p.detail["support"] for p in tree.passages[-5:]], [4, 0, 0, 0, 1])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tree.json"
            tree.save(path)
            restored = ExperienceTree.load(path)
        for t in (tree, restored):
            t.append(Transition(np.array([5, 5]), 0, np.array([6, 6]),
                                Signal(done=True), 4, 5), schema="v1")
        self.assertEqual(vars(tree), vars(restored))
        # Recompute diagnostics as for a pre-feature checkpoint.
        restored.progress.pop("_detail_v1")
        restored.detail_routes.clear()
        restored.detail_credit.clear()
        for p in restored.passages:
            p.detail = None
        self.assertEqual(detail_review(restored), detail_review(tree))
        self.assertEqual(restored.detail_credit, tree.detail_credit)
        self.assertEqual(restored.passages, tree.passages)
