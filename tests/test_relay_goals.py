import pickle
from random import Random
import unittest

from core.arch import RelayControlConfig
from probes.relay_goal_probe import controller, example, mount


def episode(model, position=2, seed=2, scenario="near"):
    rng = Random(seed)
    question, actual, rows = example(rng, rng.sample(range(6), 6), position, scenario, False)
    mount(model, rows)
    model.forecast([question], learn=True)
    return model.observe_result([question], actual).proposed


class MultiGoalTests(unittest.TestCase):
    def test_late_destination_can_drive_its_own_frontier(self):
        self.assertFalse(episode(controller("first", 128)))
        paths = []
        for pos in (0, 2):
            model = controller("progress", 128)
            new = episode(model, position=pos)
            self.assertTrue(new)
            paths.append(set(new))
            policy = model.rules.relay_policy
            self.assertEqual(policy.control.trace[-1]["resolved_pair"], (0, pos + 1))
            self.assertFalse(model.rules.concepts.roots)
            self.assertFalse(policy.credit)
        self.assertEqual(*paths)

    def test_shared_work_has_one_budget_and_one_feedback_sample_per_batch(self):
        for mode in ("fixed", "progress", "rotate"):
            model = controller(mode, 119)
            episode(model, scenario="far", seed=17)
            policy = model.rules.relay_policy
            control = policy.control
            batches = [s for s in control.trace if "action" in s]
            roots = [key for s in batches for key in s["roots"]]
            self.assertEqual(len(roots), len(set(roots)))
            self.assertEqual(len(roots), policy.evaluations)
            self.assertEqual(119 - control.trace[-1]["remaining"], len(roots))
            self.assertLessEqual(policy.evaluations, 119)
            self.assertEqual(control.searches, 1)
            self.assertEqual(sum(v.count for v in control.effects.values()), len(batches))
            self.assertEqual(len(control.trace[-1]["goals"]), 3)
            self.assertTrue(all(len(s["distances"]) == 3 for s in batches))
            if mode == "rotate":
                self.assertGreater(len({s["goal"] for s in batches if s["goal"]}), 1)

    def test_read_only_and_late_evidence(self):
        model = controller("progress", 128)
        rng = Random(2)
        q, actual, rows = example(rng, rng.sample(range(6), 6), 2, "near", False)
        mount(model, rows[:3])
        model.forecast([q], learn=True)
        model.focus(model.group([model.tree.focus_id, model.remember_leaf(rows[3])]))
        self.assertFalse(model.observe_result([q], actual).proposed)
        self.assertEqual(len(model.rules.relay_policy.control.trace[-1]["goals"]), 2)
        before = pickle.dumps(model.rules)
        model.forecast([q])
        self.assertEqual(before, pickle.dumps(model.rules))

    def test_plain_routes_and_single_pair_do_not_need_competition(self):
        model = controller("progress", 128)
        mount(model, [(1, 2), (2, 3)])
        model.forecast([1], learn=True)
        path, = model.observe_result([1], 3).proposed
        self.assertIsNone(path.link)
        self.assertEqual(model.rules.relay_policy.evaluations, 0)
        for options in (dict(goal_limit=0), dict(goal_limit=True), dict(goal_order="unknown")):
            with self.assertRaises(ValueError):
                RelayControlConfig(**options)
