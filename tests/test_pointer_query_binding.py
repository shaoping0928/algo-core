import pickle
import unittest

from core.arch import DiscoveryConfig, InternalControlConfig, PointerPath, PointerSearchConfig
from core.arch.derived_pointer import PointerFormula, derive
from core.arch.rule_demand import DiscoveryDemand
from probes.pointer_branch_growth import _issue, _samples
from tests.test_pointer_search import controller, load, teach


def snapshot(context, *rows, **options):
    model = controller(query_binding="record_order", **options)
    load(model, *rows)
    model.forecast(context, learn=True)
    return model.rules.pending[0]


class QueryBindingTests(unittest.TestCase):
    def test_guard_and_evidence_use_the_same_alignment(self):
        rows = (("a", "p", 6), ("a", "q", 9))
        path = PointerPath(-2, (2,), ((0, -1, 1),), query_roles="kk")
        for ctx in (("a", "p"), ("a", "noise", "p"), ("a", "p", "noise")):
            view = snapshot(ctx, *rows)
            trial = view.resolve(path)
            self.assertEqual(trial.value, 6)
            self.assertTrue(view.context_matches(trial))
            self.assertEqual(view.terminal_pool(trial), (1, 2))
        self.assertIsNone(snapshot(("a", "q", "p"), *rows).resolve(path))
        self.assertIsNone(snapshot(("a", "noise", "p"), *rows, max_tokens=3).resolve(path))

    def test_types_and_multiplicity_are_preserved(self):
        path = PointerPath(-1, (1,), query_roles="k")
        view = snapshot((1, True), (1, 5))
        self.assertEqual(view.resolve(path).value, 5)
        self.assertIsNone(snapshot((1, 1), (1, 5)).resolve(path))
        self.assertIsNone(snapshot((True, 1), (True, 2), (1, 5)).resolve(path))
        self.assertEqual(view.resolve(PointerPath(-2, (1,))).value, 5)
        self.assertIsNone(view.resolve(PointerPath(-1, (1,))))

    def test_unlinked_scalar_and_record_anchors_move_together(self):
        model = controller(query_binding="record_order", max_hops=1,
                           discovery=DiscoveryConfig(operators=("add",)))
        for i in range(3):
            load(model, (str(i), 40 + i))
            teach(model, (str(i), i + 3), 43 + 2 * i)
        load(model, ("a", 31))
        before = pickle.dumps(model.rules)
        for ctx in (("a", 11), ("a", 11, "extra"), ("a", "extra", 11), ("a", True, 11)):
            self.assertEqual(model.forecast(ctx).value, 42)
        self.assertIsNone(model.forecast(("a", 11, 7)).path)
        self.assertEqual(before, pickle.dumps(model.rules))

    def test_scalar_collisions_do_not_split_rule_identity(self):
        for scalar, other, role in ((True, False, "kb"), (7, 8, "kn")):
            views = [snapshot(("a", scalar), ("a", x)) for x in (scalar, other)]
            rules = []
            for view in views:
                edge, = view.edges("a", 1, set())
                rules.append(next(view.generalize(-2, (edge,), 0)))
            self.assertEqual(rules[0].query_roles, role)
            self.assertEqual(rules[0], rules[1])
            self.assertEqual(snapshot(("a", "noise", scalar), ("a", scalar)).resolve(rules[0]).value,
                             scalar)

    def test_new_literal_rebases_into_the_borrowed_frame(self):
        view = snapshot(("a", 11, "extra"), ("a", 31))
        old = PointerPath(-2, (1,), query_roles="kn")
        demand = DiscoveryDemand("value", None, 42, 1.)
        rule, = derive(view, demand, [view.resolve(old)], (), ("add",), 64, 2)
        self.assertEqual(rule.formula, PointerFormula("add", -1))
        self.assertEqual(view.resolve(rule).value, 42)
        self.assertEqual(snapshot(("b", 5), ("b", 12)).resolve(rule).value, 17)

    def test_separate_demonstrations_do_not_collapse_or_lose_sources(self):
        cfg = DiscoveryConfig(operators=("add", "mul"), depth=3, combinations=2048,
                              recursive_subgoals=True, branch_composition=True,
                              control=InternalControlConfig())
        model = controller(query_binding="record_order", max_hops=1,
                           evaluation="incremental", discovery=cfg)
        for step, (rows, ctx, actual) in enumerate(_samples(7, "two_demo", 10), 1):
            if step == 10:
                ctx = (*ctx, "extra")
            result = _issue(model, rows, ctx, learn=True)
            if step == 7:
                self.assertCountEqual([t.value for t in model.rules.pending[0].known], [1627, 556])
            model.observe_result(ctx, actual, prediction=result.value, rule=result.path)
        self.assertEqual(result.value, actual)
        self.assertEqual({c.step for c in model.rules.internal_control.credits
                          if c.action == "derive"}, {1, 4, 7})

    def test_settlement_still_checks_the_full_raw_forecast(self):
        model = controller(query_binding="record_order")
        load(model, ("a", 2))
        model.forecast(("a", "extra"), learn=True)
        view = model.rules.pending[0]
        model.focus(model.remember_leaf(("extra", 5)))
        self.assertEqual(view.resolve(PointerPath(-1, (1,), query_roles="k")).value, 2)
        with self.assertRaises(ValueError):
            model.observe_result(("a", "changed"), 2)
        model.observe_result(("a", "extra"), 2)

    def test_invalid_configuration_and_inconsistent_anchors_are_rejected(self):
        with self.assertRaises(ValueError):
            PointerSearchConfig(query_binding="unknown")
        for roles in (False, "other", "k"):
            with self.assertRaises(ValueError):
                PointerPath(-2, (1,), query_roles=roles)
        child = PointerPath(-2, (1,), formula=PointerFormula("add", -1), query_roles="kn")
        with self.assertRaises(ValueError):
            PointerPath(-2, (1,), formula=PointerFormula("mul", -1, primary=child), query_roles="kk")
