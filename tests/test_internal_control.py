import pickle
import unittest
from dataclasses import replace
from unittest.mock import patch

from core.arch import (DiscoveryConfig, EdgeBank, InternalControlConfig, PointerPath,
                       PointerSearchConfig, ReferenceRuleController)
from core.arch.internal_control import InternalControl
from core.arch.internal_ledger import InternalLedger
from tests.test_pointer_search import controller, load, teach


def discovery(**kwargs):
    return DiscoveryConfig(control=InternalControlConfig(**kwargs))


class InternalControlTests(unittest.TestCase):
    def test_optional_and_bounded(self):
        self.assertIsNone(controller(discovery=DiscoveryConfig()).rules.internal_control)
        with self.assertRaises(TypeError):
            DiscoveryConfig(control=True)
        for kw in (dict(budget=-1), dict(budget=True), dict(cost=float("nan")), dict(separate_read_value=1),
                   dict(exploration=-1), dict(delayed=0), dict(log_capacity=0)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                InternalControlConfig(**kw)

    def test_skip_does_not_read_or_train_on_empty_memory(self):
        for opts in (dict(budget=0), dict(cost=1.)):
            m = controller(discovery=discovery(**opts), relay_width=2)
            load(m, ("a", "z"))
            with patch.object(m.tree, "focused_record", side_effect=AssertionError):
                self.assertFalse(teach(m, ["a"], "z", "bad"))
            self.assertEqual([e.action for e in m.rules.internal_control.last], ["stop"])
            self.assertFalse(m.rules.discovery_state.history)
            self.assertFalse(m.rules.evidence)

    def test_one_stop_is_final_even_after_the_fact(self):
        m = controller(discovery=discovery(budget=1))
        load(m, ("a", "z"))
        m.rules.bind_discovery_associations(EdgeBank(), {"a": 1})
        self.assertFalse(teach(m, ["a"], "z"))
        steps = m.rules.internal_control.last
        self.assertEqual([e.action for e in steps], ["recall", "stop"])
        self.assertEqual(steps[-1].reason, "budget")

    def test_overflow_costs_actual_scanned_tokens_and_cannot_derive(self):
        m = controller(max_tokens=2, discovery=replace(discovery(cost=.001), operators=("add",)))
        load(m, (1, 2, 3))
        self.assertFalse(teach(m, [1, 4], 6))
        event, = m.rules.internal_control.last
        self.assertEqual((event.action, event.work), ("recall", 3))
        self.assertGreater(event.cost, .001)
        self.assertFalse(m.rules.discovery_state.history)

    def test_delayed_signed_gain_conserved_after_log_eviction(self):
        for delayed in (True, False):
            m = controller(min_confirmations=1, discovery=discovery(log_capacity=2, delayed=delayed))
            for step, actual in enumerate((7, 7, 7, 0), 1):
                load(m, (step, 7))
                teach(m, [step], actual, 0)
                control = m.rules.internal_control
                expected = (0, 0, 1, -1)[step-1]
                self.assertAlmostEqual(sum(e.gain for e in control.last + control.credits), expected)
                self.assertAlmostEqual(sum(s.gain for s in control.effects.values()), control.stats["gain"])
                if step <= 2 or not delayed:
                    self.assertFalse(control.credits)
                else:
                    self.assertEqual([(r.step, r.action) for r in control.credits],
                                     [(1, "recall"), (1, "search"), (2, "validate")])
                    self.assertTrue(all(r.gain == expected / 4 for r in control.credits))
                    self.assertEqual(control.ledger.kernel.feedback[-1].metadata["kind"], "delayed")
                if not delayed:
                    self.assertFalse(control.sources)

    def test_full_prediction_gain_and_credit_use_distinct_accounts(self):
        for separate in (False, True):
            m = controller(min_confirmations=1, discovery=discovery(separate_read_value=separate))
            for key in range(3):
                load(m, (key, 7))
                teach(m, [key], 7, 0)
            policy = m.rules.internal_control
            self.assertEqual(policy.last[0].prediction_gain, 1)
            self.assertEqual(policy.last[0].gain, .25)
            ready = policy.effects["recall", (0, 1)]
            exploring = policy.effects["recall", (0, 0)]
            self.assertEqual((ready.prediction_gain, ready.gain), (1, .25))
            self.assertEqual((exploring.prediction_gain, exploring.gain), (0, .25))
            expected, _ = policy.estimate("recall", (0, 1), learning=True)
            self.assertEqual(expected, 1 if separate else .25)
            self.assertEqual(sum(s.gain for s in policy.effects.values()), 1)
            self.assertEqual(sum(s.prediction_gain for s in policy.effects.values()), 1)
            factual = [f for f in policy.ledger.kernel.feedback
                       if f.metadata.get("prediction_gain") == 1]
            self.assertEqual(len(factual), 1)
            self.assertEqual(factual[0].gain, .25)

    def test_group_credit_for_jointly_discovered_substitutes(self):
        m = controller(max_hops=1, min_confirmations=1, discovery=discovery())
        for _ in range(3):
            load(m, ("a", "z"), ("b", "z"))
            teach(m, ["a", "b"], "z", "wrong")
        self.assertEqual(len(m.rules.evidence), 2)
        self.assertEqual([r.action for r in m.rules.internal_control.credits],
                         ["recall", "search", "validate"])

    def test_independent_substitute_does_not_pay_the_winner(self):
        m = controller(max_hops=1, min_confirmations=1, discovery=discovery())
        for anchor in ("a", "a", "b", "b"):
            load(m, (anchor, "z"))
            teach(m, ["a", "b"], "z", "wrong")
        load(m, ("a", "z"), ("b", "z"))
        teach(m, ["a", "b"], "z", "wrong")
        self.assertEqual(m.rules.internal_control.last[0].gain, 1)
        self.assertFalse(m.rules.internal_control.credits)

    def test_reserve_milestones_and_frozen_previews(self):
        cfg = replace(discovery(), reserve=1, probes=1)
        m = ReferenceRuleController(max_rules=1, path_search=PointerSearchConfig(
            max_hops=1, min_confirmations=1, discovery=cfg))
        load(m, ("a", "z"), ("b", "z"))
        teach(m, ["a", "b"], "z", "wrong")
        waiting, = m.rules.discovery_state.waiting
        for _ in range(2):
            load(m, (["a", "b"][waiting.query_offset], "x"))
            teach(m, ["a", "b"], "x", "wrong")
        control = m.rules.internal_control
        self.assertEqual([r.action for r in control.credits], ["recall", "search", "keep", "probe"])
        self.assertLessEqual(len(control.sources), 2)
        old = pickle.dumps(m.rules)
        self.assertEqual(m.forecast(["a", "b"], baseline="wrong").value, "x")
        self.assertEqual(old, pickle.dumps(m.rules))
        self.assertTrue(all(x.view.plan is None for x in m.rules.discovery_state.history))

    def test_cancel_and_retry_do_not_learn_twice(self):
        m = controller(discovery=discovery())
        load(m, ("a", "z"))
        m.forecast(["a"], learn=True)
        load(m, ("a", "z"))
        self.assertEqual(m.rules.internal_control.clock, 0)
        m.forecast(["a"], learn=True)
        state = pickle.dumps(m.rules.internal_control)
        plan = pickle.dumps(m.rules.pending[0].plan)
        with patch.object(InternalLedger, "append", side_effect=ValueError):
            with self.assertRaises(ValueError):
                m.observe_result(["a"], "z")
        self.assertEqual(state, pickle.dumps(m.rules.internal_control))
        self.assertEqual(plan, pickle.dumps(m.rules.pending[0].plan))
        self.assertFalse(m.rules.evidence)
        m.observe_result(["a"], "z")
        self.assertEqual(m.rules.internal_control.clock, 1)
        self.assertEqual(m.rules.internal_control.stats["search"], 1)

    def test_previously_untried_authority_uses_real_validation(self):
        cfg = replace(discovery(), operators=("add", "mul"))
        m = controller(max_hops=1, evaluation="incremental", discovery=cfg)
        for i in range(7):
            a, b = "a" + str(i), "b" + str(i)
            x, y, z = 5+i, 17+3*i, 2+i
            load(m, (a, x), (b, y))
            if i in (3, 6):
                expected = y + z if i == 3 else x * (y + z)
                self.assertEqual(m.forecast([a, b, z], baseline=-1).value, expected)
            if i < 6:
                teach(m, [a, b, z], y + z if i < 3 else x * (y + z), -1)
        self.assertEqual(m.rules.internal_control.stats["gain"], 0)
        self.assertEqual(m.rules.internal_control.stats["derive"], 6)

    def test_association_does_not_earn_credit_on_presence_alone(self):
        m = controller(min_confirmations=1, max_hops=1, discovery=discovery())
        bank = EdgeBank()
        bank.observe_association(1, 2)
        m.rules.bind_discovery_associations(bank, {"a": 1, "z": 2})
        for _ in range(3):
            load(m, ("a", "z"))
            teach(m, ["a"], "z")
        self.assertEqual(m.rules.internal_control.stats["associate"], 3)
        self.assertNotIn("associate", [r.action for r in m.rules.internal_control.credits])

    def test_association_that_changes_first_cut_can_earn_delayed_credit(self):
        m = controller(min_confirmations=1, max_hops=1, beam=1, balanced_frontier=True,
                       discovery=discovery())
        bank = EdgeBank()
        bank.observe_association(0, 2)
        m.rules.bind_discovery_associations(bank, {"a": 0, "b": 1, "detail": 2})
        for _ in range(3):
            load(m, ("a", "z", "detail"), ("b", "wrong"))
            teach(m, ["a", "b"], "z", "bad")
        refs = m.rules.internal_control.credits
        self.assertEqual([(r.step, r.action) for r in refs if r.action == "associate"],
                         [(1, "associate")])

    def test_extension_competes_with_literal_search(self):
        m = controller(discovery=discovery(), max_hops=2, min_confirmations=1,
                       balanced_frontier=True, beam=1)
        for _ in range(2):
            load(m, ("a", "b"))
            teach(m, ["a", "unused"], "b")
        load(m, ("a", "b"), ("b", "c"), ("other", "noise"))
        child, = teach(m, ["a", "other"], "c")
        self.assertEqual(child, PointerPath(-2, (1, 1)))
        self.assertEqual(m.rules.internal_control.sources[child][-1].action, "extend")

    def test_same_context_can_choose_differently_after_feedback(self):
        policy = InternalControl(InternalControlConfig())
        first = policy.plan(True)
        self.assertEqual(first.choose(policy, ("recall",), (0, 1)), "recall")
        first.finish(1, 10)
        updated = policy.settle(first, -1, (), {})
        second = updated.plan(True)
        self.assertIsNone(second.choose(updated, ("recall",), (0, 1)))
        self.assertEqual(second.events[-1].reason, "yield")
        self.assertIsNone(second.choose(updated, ("search",), (1, 0, 0)))
        self.assertEqual(len(second.events), 1)
