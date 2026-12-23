"""A joint decision never serves as a label or as a vote's own output."""
import pickle
import unittest

from core.arch import AdaptiveProposalConfig, ResidualRuleSearch, TransitionOperatorConfig
from core.arch.property_memory import PropertyMemory


def add(model, term, credit, status="active"):
    rule = model._compile(term)
    model.expressions[rule.rule_id] = term
    rule.status = status
    model.recent[rule.rule_id].append(credit)
    return rule.rule_id


def model_with_two(*, left=1., right=1., **options):
    m = ResidualRuleSearch(weighted_predictions=True, window=8, interval=64, **options)
    a = add(m, ("copy", "x0"), left)
    b = add(m, ("copy", "x1"), right)
    return m, a, b


class WeightedPredictions(unittest.TestCase):
    def test_independent_gains_and_challenger_compares_against_issued_decision(self):
        m, a, b = model_with_two(left=3.)
        c = add(m, ("copy", "x2"), 100., "candidate")
        trace = {}
        self.assertAlmostEqual(m.predict((1., 5., 2.), 0., learn=True, trace=trace), 2.)
        self.assertIsNone(trace["winner"])
        self.assertIsNone(trace["expression"])
        self.assertEqual([v["weight"] for v in trace["votes"]], [.75, .25])
        trace["votes"][0].update(weight=0., prediction=2000.)
        self.assertAlmostEqual(m.settle(2.), 0.)
        fact = m.history[-1]
        self.assertAlmostEqual(fact.demand.prediction, 2.)
        self.assertEqual(fact.forecasts[a].prediction, 1.)
        self.assertEqual(fact.forecasts[a].weight, .75)
        self.assertEqual(fact.forecasts[b].loss, 9.)
        self.assertEqual(fact.forecasts[c].weight, 0.)
        self.assertAlmostEqual(m.increment[c][-1][0], 0.)
        for rid, own_gain in ((a, 3.), (b, -5.), (c, 4.)):
            self.assertEqual(fact.forecasts[rid].gain, own_gain)
            ev = m.library.evidence_for(rid)
            self.assertEqual((ev.tries, ev.gain_sum), (1, own_gain))
        with self.assertRaises(RuntimeError):
            m.settle(2.)

    def test_only_matching_paths_are_redundant_and_every_rule_keeps_learning(self):
        m, a, b = model_with_two()
        c = add(m, ("copy", "x2"), 1.)
        for _ in range(m.window):
            m.predict((1., 1., 2.), 0., learn=True)
            m.settle(1.5)
        trace = {}
        self.assertEqual(m.predict((1., 1., 2.), 0., learn=True, trace=trace), 1.5)
        self.assertEqual([v["rule_id"] for v in trace["votes"]], [a, c])
        m.settle(1.5)
        self.assertEqual(m.history[-1].forecasts[b].weight, 0.)
        self.assertEqual(m.library.evidence_for(b).tries, 9)
        m.predict((1., 2., 2.), 0., trace=trace)
        self.assertEqual(len(trace["votes"]), 3)

    def test_individual_losses_reweight_even_when_background_is_very_bad(self):
        for scale in (1e-3, 1., 1000.):
            m, a, b = model_with_two()
            for _ in range(m.window):
                m.predict((scale, 2 * scale), -100 * scale, learn=True)
                m.settle(scale)
            trace = {}
            self.assertLess(m.predict((scale, 2 * scale), -100 * scale, trace=trace), 1.06 * scale)
            votes = {v["rule_id"]: v["weight"] for v in trace["votes"]}
            self.assertGreater(votes[a], .94)
            self.assertGreater(votes[b], 0.)
            self.assertAlmostEqual(sum(votes.values()), 1.)

    def test_independent_symbolic_votes_and_tie_order(self):
        m, a, _ = model_with_two(left=3., right=2.)
        add(m, ("copy", "x2"), 2.)
        self.assertEqual(m.predict(("A", "B", "B"), "X"), "B")
        self.assertIs(m.predict((True, 1, 0), "X"), True)
        m.recent[a].clear()
        m.recent[a].append(4.)
        self.assertEqual(m.predict(("A", "B", "B"), "X"), "A")

    def test_unresolved_or_nonpositive_members_abstain(self):
        m, a, b = model_with_two(left=0., right=-1.)
        c = add(m, ("div", "x0", "x1"), 2.)
        trace = {}
        self.assertEqual(m.predict((1., 0.), 7., trace=trace), 7.)
        self.assertEqual(trace["votes"], ())
        self.assertEqual(m.predict((1., 2.), 7., trace=trace), .5)
        self.assertEqual(trace["winner"], c)
        self.assertEqual(len(trace["votes"]), 1)

    def test_operator_usage_is_a_window_of_facts_per_contributor(self):
        cfg = TransitionOperatorConfig(window=4, min_uses=4)
        m, a, b = model_with_two(operator_config=cfg)
        for _ in range(6):
            m.predict((1., 2.), 0., learn=True)
            m.settle(2.)
        operators = {o.source[0]: o for o in m.operator_bank.operators()}
        self.assertEqual(set(operators), {a, b})
        self.assertEqual(m.operator_bank.stats["uses"], 12)
        self.assertEqual(m.operator_bank.stats["promoted"], 2)
        self.assertEqual((operators[a].uses, operators[b].uses), (4, 4))
        self.assertEqual((operators[a].mean_gain, operators[b].mean_gain), (3., 4.))

    def test_divergent_properties_are_attributed_to_the_issued_group(self):
        m, a, b = model_with_two()
        properties = PropertyMemory(1)
        for rid in (a, b):
            m.library.get_rule(rid).metadata["property"] = dict(born=1)
        m.predict((1., 2.), 0., learn=True)
        properties.observe(m, 2.)
        event = properties.events[-1]
        self.assertIsNone(event["winner"])
        self.assertEqual(event["contributors"], ((a, 1, .5), (b, 1, .5)))
        m.settle(2.)

    def test_same_members_can_defer_without_giving_a_single_rule_joint_credit(self):
        m, a, b = model_with_two(proposal_config=AdaptiveProposalConfig(regional=True))
        m.interval = m.window
        for i in range(m.window):
            m.predict((1., 1.02), 0., learn=True)
            m.settle(1. + .02 * (i % 2))
        self.assertEqual(m.history[-1].issued_by, (0, ((a, 1), (b, 1))))
        self.assertTrue(m.defer_proposals())
        self.assertIsNone(m.regional_plan)
        m.library.retire(a)
        self.assertFalse(m.defer_proposals())

    def test_frozen_predictions_pending_restore_and_failed_feedback(self):
        m, a, b = model_with_two()
        original = pickle.dumps(m)
        self.assertEqual(m.predict((2., 4.), 0.), 3.)
        self.assertEqual(pickle.dumps(m), original)
        m.predict((2., 4.), 0., learn=True)
        before = pickle.dumps(m)
        with self.assertRaises(ValueError):
            m.settle(float("inf"))
        self.assertEqual(pickle.dumps(m), before)
        restored = pickle.loads(before)
        restored.settle(3.)
        self.assertEqual(restored.history[-1].forecasts[a].weight, .5)
        self.assertEqual(restored.history[-1].forecasts[b].gain, 8.)
        del restored.weighted_predictions
        self.assertFalse(pickle.loads(pickle.dumps(restored)).weighted_predictions)
        with self.assertRaises(ValueError):
            ResidualRuleSearch(weighted_predictions="yes")
