import pickle
from dataclasses import replace
import unittest

from core.arch import RelayControlConfig
from core.arch.feature_relay import _complement
from probes.relay_operand_probe import cases, replay
from probes.relay_goal_probe import controller, mount


class OperandTests(unittest.TestCase):
    def test_inverse_keys_cover_signs_and_zero_products(self):
        items = [dict(root=k, op="sub", score=1, parents=[k, k+1]) for k in (0, 2)]
        for a, b, operator in (
            ((10, 3), (2, 9), "add"), ((10, 3), (9, 2), "sub"),
            ((10, 3), (9, 30), "mul"), ((0, 3), (9, 0), "mul"),
            ((-7, 0), (0, 11), "mul"),
        ):
            for order in (items, items[::-1]):
                found = _complement(order, {0: a, 2: b}, (0, 1))
                self.assertEqual(found[0], operator)
        items[1]["parents"] = items[0]["parents"][::-1]
        self.assertIsNone(_complement(items, {0: (4, 2), 2: (-4, -2)}, (0, 1)))
        with self.assertRaises(ValueError):
            RelayControlConfig(pairing="unknown")

    def test_retain_and_execute_are_different_stages(self):
        baseline = replay(602)
        retained = replay(602, "retain")
        scheduled = replay(602, "schedule")
        for step in baseline["steps"]:
            self.assertGreater(step["viable"], 0)
            self.assertEqual(step["stage"], "pruned")
        for step in retained["steps"]:
            self.assertEqual(step["stage"], "not_scheduled")
        self.assertEqual(scheduled["first"], 1)
        self.assertEqual(scheduled["scores"]["correct"], 32)
        self.assertEqual([bool(s["verified"]) for s in scheduled["steps"][:3]],
                         [False, False, True])

    def test_proposal_stays_in_budget_and_has_no_factual_credit(self):
        training, _ = cases(602)
        for budget in (72, 73, 128):
            model = controller("progress", budget)
            policy = model.rules.relay_policy
            policy.control.config = replace(policy.control.config, pairing="schedule")
            q, y, rows = training[0]
            mount(model, rows)
            model.forecast([q], learn=True)
            added = model.observe_result([q], y).proposed
            self.assertEqual(bool(added), budget > 72)
            self.assertEqual(policy.evaluations, min(73, budget))
            self.assertTrue(all(len(s["chosen"]) <= 6 for s in policy.trace))
            self.assertFalse(policy.credit)
            self.assertFalse(model.rules.concepts.roots)
            self.assertTrue(all(s.hits == 0 for s in model.rules.evidence.values()))
            saved = pickle.dumps(model.rules)
            self.assertIsNone(model.predict([q]))
            self.assertEqual(saved, pickle.dumps(model.rules))
