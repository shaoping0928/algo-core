from copy import deepcopy
import pickle
from random import Random
import unittest

from core.arch import (EdgeBank, FeaturePoint, PointerSearchConfig,
                       ReferenceRuleController, RelayControlConfig)
from probes.feature_relay_probe import example, train
from probes.pointer_search_probe import mount
from core.arch.relay_control import _Innovation


def controller(*, width=5, terms=400, depth=2, **kwargs):
    return ReferenceRuleController(path_search=PointerSearchConfig(
        relay_width=width, relay_depth=depth, relay_beam=8, relay_terms=terms,
        relay_control=RelayControlConfig(**kwargs)))


class RelayControlTests(unittest.TestCase):
    def setUp(self):
        rng = Random(201)
        perm = rng.sample(range(5), 5)
        self.cases = [example(rng, perm, False) for _ in range(8)]

    def test_internal_effects_do_not_confirm_rules(self):
        model = controller()
        policy = model.rules.relay_policy
        control = policy.control
        train(model, self.cases[:1])
        self.assertTrue(control.effects)
        self.assertEqual(sum(s.count for s in control.effects.values()),
                         sum("action" in step for step in control.trace))
        self.assertTrue(all(s.searches == 1 for s in control.effects.values()))
        self.assertEqual(sum(s.get("terms", 0) for s in control.trace), policy.evaluations)
        self.assertFalse(model.rules.concepts.roots)
        self.assertFalse(policy.credit)
        train(model, self.cases[1:6])
        case = self.cases[6]
        mount(model, case.rows, case.order)
        before = pickle.dumps(model.rules)
        self.assertEqual(model.predict([case.query]), case.answer)
        self.assertEqual(before, pickle.dumps(model.rules))

    def test_only_snapshot_edges_and_no_outcome_writes(self):
        bank = EdgeBank()
        model = controller()
        model.rules.bind_associations(bank, (7, 8, 9, 10, 11))
        case = self.cases[0]
        mount(model, case.rows, case.order)
        model.forecast([case.query], learn=True)
        bank.observe_association(7, 8)
        saved = pickle.dumps(bank)
        model.observe_result([case.query], case.answer)
        control = model.rules.relay_policy.control
        self.assertFalse(any(s["action"][-1] == "associated" for s in control.trace if "action" in s))
        train(model, self.cases[1:2])
        self.assertEqual(control.trace[0]["action"][-1], "associated")
        self.assertEqual(saved, pickle.dumps(bank))

    def test_cost_stop_exploration_and_fixed_control(self):
        model = controller(depth=1, cost=10, explore_every=2)
        control = model.rules.relay_policy.control
        train(model, self.cases[:1])
        self.assertEqual(control.trace[-1]["stop"], "cost")
        self.assertFalse(control.effects)
        train(model, self.cases[1:2])
        self.assertTrue(control.effects)
        fixed = controller(learn=False, terms=3)
        train(fixed, self.cases[:1])
        self.assertEqual(fixed.rules.relay_policy.evaluations, 3)
        self.assertFalse(fixed.rules.relay_policy.control.effects)
        self.assertEqual(fixed.rules.relay_policy.control.trace[-1]["stop"], "budget")

    def test_sparse_association_survives_generic_candidate_cap(self):
        bank = EdgeBank()
        bank.observe_association(10, 11)
        model = controller(width=12, depth=1, terms=4)
        model.rules.bind_associations(bank, range(12))
        a = FeaturePoint((*range(10), 9, 2))
        b = FeaturePoint((*range(20, 30), 16, 9))
        c = FeaturePoint((*range(40, 50), 7, 4))
        mount(model, [(0, a), (b, 1), (c, 2)], range(3))
        model.forecast([0], learn=True)
        self.assertTrue(model.observe_result([0], 1).proposed)
        self.assertLessEqual(model.rules.relay_policy.evaluations, 4)

    def test_innovation_uses_prior_searches_and_bounded_history(self):
        monitor = _Innovation()
        batch = dict(action=(0, False, "sub", "pair"),
                     expected=(0., 0., 0.), observed=(0., 0., False))
        for _ in range(10):
            self.assertIsNone(monitor.observe([batch] * 10, None))
        for _ in range(30):
            self.assertEqual(monitor.observe([batch], None)["score"], 0)
        changed = monitor.observe([{**batch, "observed": (1., 0., False)}], None)
        self.assertEqual(changed["key"][-1], "gap")
        self.assertEqual(changed["reference"], 0.)
        self.assertGreater(changed["score"], 4.)
        self.assertEqual(len(monitor.history[changed["key"]]), 32)

    def test_recovery_does_not_validate_or_extend_the_budget(self):
        # A prohibitive price makes the cost decision deterministic.
        model = controller(cost=10., explore_every=100, recover=True, terms=160)
        control = model.rules.relay_policy.control
        for _ in range(24):
            control.innovation.observe([dict(action=(0, False, "sub", "pair"),
                                             expected=(0., 0.), observed=(0., 0.))], .1)
        train(model, self.cases[:1])
        self.assertTrue(control.trace[-1]["reopened"])
        self.assertLessEqual(model.rules.relay_policy.evaluations, 160)
        self.assertFalse(model.rules.concepts.roots)
        self.assertFalse(model.rules.relay_policy.credit)
        saved = pickle.dumps(model.rules)
        model.predict([self.cases[0].query])
        self.assertEqual(saved, pickle.dumps(model.rules))
        self.assertIsNone(controller(learn=False, recover=True).rules.relay_policy.control.innovation)

    def test_diverse_probe_only_spends_remaining_budget_after_stop(self):
        for limit in (53, 400):
            base = controller(cost=10., terms=limit)
            model = controller(cost=10., terms=limit, probe_terms=8)
            train(base, self.cases[:1])
            train(model, self.cases[:1])
            policy = model.rules.relay_policy
            trace = policy.control.trace
            extra = [s for s in trace if s.get("action", (None,))[-1] == "diverse"]
            self.assertEqual(len(extra), 1)
            self.assertEqual(extra[0]["terms"], min(8, limit - base.rules.relay_policy.evaluations))
            self.assertLessEqual(policy.evaluations, limit)
            self.assertFalse(model.rules.concepts.roots)
            self.assertFalse(policy.credit)
        with self.assertRaises(ValueError):
            RelayControlConfig(batch=4, probe_terms=5)

    def test_feature_equality_does_not_resolve_duplicate_paths(self):
        a, b, c = (FeaturePoint(x) for x in ((10, 7), (6, 3), (8, 1)))
        model = controller(width=2, depth=1)
        mount(model, [(0, a), (b, 1), (b, 2), (c, 3)], range(4))
        model.forecast([0], learn=True)
        self.assertFalse(model.observe_result([0], 1).proposed)
        trace = model.rules.relay_policy.control.trace
        self.assertTrue(any(s["observed"][2] for s in trace if "observed" in s))
        self.assertNotEqual(trace[-1]["stop"], "resolved")

    def test_invalid_or_aborted_feedback_cannot_change_effects(self):
        model = controller()
        train(model, self.cases[:1])
        control = model.rules.relay_policy.control
        before = deepcopy(control.effects)
        case = self.cases[1]
        mount(model, case.rows, case.order)
        model.forecast([case.query], learn=True)
        with self.assertRaises(ValueError):
            model.observe_result([-1], 42)
        model.begin_episode()
        self.assertEqual(before, control.effects)
        with self.assertRaises(ValueError):
            model.rules.bind_associations(EdgeBank(), (1, 1, 2, 3, 4))
        with self.assertRaises(ValueError):
            PointerSearchConfig(relay_control=RelayControlConfig())
