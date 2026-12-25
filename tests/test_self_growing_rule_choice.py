"""A single executable rule can revise the order and length of an allocation."""
import unittest

from core.self_growing.operators import ExprNode
from core.self_growing.rule_choice import Offer, Rule, choose, initial_policy


def var(name):
    return ExprNode("var", name)


OLD = Offer(var("a"), .5, 2, .3)
NEW = Offer(var("b"), .25, 0, 0.)
LOSS = Offer(var("c"), -.5, 1, -.4)


class RuleChoiceTests(unittest.TestCase):
    def test_seed_rescores_each_remaining_offer_and_charges_stop(self):
        offers = (OLD, NEW, LOSS)
        steps = choose(Rule(initial_policy()), offers, error=.75, reviewing=False, budget=5)
        self.assertEqual([s.offer for s in steps], [NEW, OLD, None])
        self.assertEqual([s.score for s in steps], [1.25, .5, 0.])
        self.assertEqual([s.options for s in steps], [4, 3, 2])
        self.assertEqual([s.work for s in steps], [12, 9, 6])
        self.assertEqual([s.nodes["work"] for s in steps], [0., 12., 21.])
        self.assertEqual([s.nodes["remaining"] for s in steps], [5., 4., 3.])
        self.assertEqual([s.nodes["selected"] for s in steps], [0., 1., 2.])
        self.assertEqual([s.nodes["stop"] for s in steps], [0., 0., 1.])
        self.assertEqual(steps[1].nodes["last"], OLD.last)
        self.assertEqual(steps[-1].nodes["error"], .75)

    def test_previous_gain_can_change_the_next_decision(self):
        # Identical second offer. Only the first selected gain changes.
        high = ExprNode("call", "gt", (var("previous"), ExprNode("const", .4)))
        policy = Rule(ExprNode("call", "select", (high, var("stop"), var("gain"))))
        for gain, expected in ((.5, None), (.3, NEW)):
            first = Offer(var("a"), gain, 2, .1)
            a, b = choose(policy, (first, NEW), error=0., reviewing=False, budget=2)
            self.assertIs(a.offer, first)
            self.assertEqual(b.nodes["previous"], gain)
            self.assertIs(b.offer, expected)

    def test_review_is_an_operand_of_the_same_rule(self):
        policy = Rule(ExprNode("call", "select", (var("self"), var("stop"), var("gain"))))
        for reviewing, expected in ((False, OLD), (True, None)):
            step, = choose(policy, (OLD,), error=1., reviewing=reviewing, budget=1)
            self.assertIs(step.offer, expected)
            self.assertEqual(step.nodes["self"], float(reviewing))
            self.assertEqual(step.work, 2 * policy.body.size())

    def test_invalid_scores_abstain_even_against_negative_valid_scores(self):
        policy = Rule(ExprNode("call", "div", (var("gain"), var("attempts"))))
        first, stop = choose(policy, (NEW, LOSS), error=0., reviewing=False, budget=3)
        self.assertIs(first.offer, LOSS)
        self.assertEqual(first.score, -.5)
        self.assertIsNone(stop.offer)
        self.assertIsNone(stop.score)
        self.assertEqual(stop.nodes["stop"], 1.)
        self.assertEqual(first.work + stop.work, 5 * policy.body.size())

    def test_ties_preserve_input_order_and_never_exceed_budget_or_exhaustion(self):
        policy = Rule(ExprNode("const", 0.))
        offers = (LOSS, NEW, OLD)
        for budget in (0, 1, 2, 8):
            steps = choose(policy, offers, error=0., reviewing=True, budget=budget)
            self.assertEqual(tuple(s.offer for s in steps), offers[:budget])
        self.assertEqual(choose(policy, (), error=0., reviewing=True, budget=3), ())
