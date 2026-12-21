from dataclasses import replace
from itertools import repeat
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.arch import residual_search
from core.arch.derived_pointer import (
    PointerFormula, apply_formula, derive, formula_depth, formula_window,
)
from core.arch.feature_relay import ConceptLink
from core.arch.pointer_search import PointerPath, PointerPrediction, PointerSearchConfig
from core.arch.reference_memory import ReferenceRuleController
from core.arch.rule_budget import MAX_RULE_STEPS
from core.arch.rule_demand import DiscoveryDemand
from core.arch.rule_discovery import DiscoveryConfig


def snapshot(context, *records):
    ctrl = ReferenceRuleController(path_search=PointerSearchConfig())
    leaves = [ctrl.remember_leaf(row) for row in records]
    ctrl.focus(ctrl.group(leaves))
    ctrl.forecast(context, learn=True)
    return ctrl.rules.pending[0]


def proposals(view, target, primary, op, *, verified=(), budget=16, depth=2):
    demand = DiscoveryDemand("value", None, target, 1.)
    return list(derive(view, demand, (primary,), verified, (op,), budget, depth))


class DerivedPointerTests(unittest.TestCase):
    def test_missing_target_produces_only_relative_syntax_and_transfers(self):
        view = snapshot(("k", 5), ("k", 7))
        anchor = PointerPath(-2, (1,))
        self.assertNotIn(12, view.index)
        rule, = proposals(view, 12, view.resolve(anchor), "add")
        self.assertEqual(rule, replace(anchor, formula=PointerFormula("add", -1)))
        self.assertEqual(view.resolve(rule).value, 12)
        other = snapshot(("j", 17), ("j", 20))
        self.assertEqual(other.resolve(rule).value, 37)
        self.assertIsNone(snapshot(("j", None), ("j", 20)).resolve(rule))

    def test_inverse_direction_and_exact_forward_replay(self):
        for op, left, right, target, reverse in (
            ("add", .1, .2, .1 + .2, False),
            ("sub", 9, 4, 5, False), ("sub", 4, 9, 5, True),
            ("mul", -3, 5, -15, False), ("mul", 0, 5, 0, False),
            ("div", 12, 3, 4, False), ("div", 3, 12, 4, True),
            ("xor", True, True, False, False), ("or", False, True, True, False),
            ("and", False, True, False, False),
        ):
            with self.subTest(op=op, reverse=reverse):
                view = snapshot(("x", right), ("x", left))
                trial = view.resolve(PointerPath(-2, (1,)))
                rule, = proposals(view, target, trial, op)
                self.assertEqual(rule.formula, PointerFormula(op, -1, reverse))
                self.assertEqual(view.resolve(rule).value, target)
        view = snapshot(("x", .2), ("x", .1))
        self.assertFalse(proposals(view, .3, view.resolve(PointerPath(-2, (1,))), "add"))

    def test_reuse_verified_path_over_query_alias_and_limit_recursion(self):
        view = snapshot(("a", "b", 4), ("a", 11), ("b", 7))
        main = view.resolve(PointerPath(-3, (1,)))
        child = PointerPath(-2, (1,), formula=PointerFormula("add", -1))
        verified = (view.resolve(child),)
        self.assertFalse(proposals(view, 121, main, "mul", verified=verified, depth=1))
        rule, = proposals(view, 121, main, "mul", verified=verified)
        self.assertEqual(rule.formula.operand, child)
        self.assertEqual(formula_depth(rule.formula), 2)
        other = snapshot(("c", "d", 6), ("c", 3), ("d", 2))
        self.assertEqual(other.resolve(rule).value, 24)
        self.assertIsNone(snapshot(("c", "d", 6), ("c", 3)).resolve(rule))
        alias = snapshot(("c", "d", 2), ("c", 3), ("d", 2))
        simple = alias.resolve(PointerPath(-2, (1,)))
        rules = proposals(alias, 5, alias.resolve(main.path), "add", verified=(simple,))
        self.assertEqual([r.formula.operand for r in rules], [simple.path, -1])

    def test_no_secondary_concept_borrow_and_no_duplicate_commutative_rule(self):
        linked = PointerPath(-1, (1, 1), link=ConceptLink(1, "root", 1))
        with self.assertRaises(ValueError):
            PointerFormula("sub", linked)
        view = SimpleNamespace(context=("a", "b"))
        first = PointerPrediction(9, PointerPath(-1, (1,)))
        second = PointerPrediction(3, PointerPath(-2, (1,)))
        relay = PointerPrediction(3, linked)
        self.assertFalse(proposals(view, 12, first, "add", verified=(relay,)))
        rule, = proposals(view, 12, relay, "add", verified=(first,))
        self.assertEqual(rule.link, linked.link)
        both = (first, second)
        rule, = derive(view, DiscoveryDemand("y", None, 12, 1.), both, both, ("add",), 8, 1)
        self.assertEqual(rule.formula.operand, second.path)

    def test_no_unbounded_operand_scan_or_degenerate_inverse(self):
        view = SimpleNamespace(context=(4,) * 200)
        demand = DiscoveryDemand("y", None, 0, 1.)
        trial = PointerPrediction(0, PointerPath(-1, (1,)))
        with patch.object(residual_search, "_apply", wraps=residual_search._apply) as apply:
            rules = list(derive(view, demand, repeat(trial), (), ("mul",), 3, 1))
            self.assertEqual(len(rules), 3)
            self.assertEqual(apply.call_count, 3)
        self.assertFalse(proposals(view, 0, trial, "mul", budget=0))
        self.assertFalse(list(derive(view, demand, repeat(trial), (), (), 16, 1)))

    def test_nested_window_and_depth_limit(self):
        child = PointerPath(-4, (1,), ((0, -9, 2),), formula=PointerFormula("sub", -6))
        formula = PointerFormula("add", child)
        self.assertEqual(formula_window(formula), 9)
        self.assertEqual(formula_window(None), 0)
        for _ in range(MAX_RULE_STEPS - 2):
            formula = PointerFormula("sub", replace(child, formula=formula))
        with self.assertRaises(ValueError):
            PointerFormula("add", replace(child, formula=formula))

    def test_invalid_syntax_nonfinite_mixed_types_and_missing_operands(self):
        for operators in (("copy",), ("add", "add"), ("xor", None), ["add"]):
            with self.assertRaises(ValueError):
                DiscoveryConfig(operators=operators)
        for args in (("add", 0), ("or", True), ("add", -1.0), ("sub", -1, 1), ("?", -1)):
            with self.assertRaises(ValueError):
                PointerFormula(*args)
        for op, x, y in (
            ("xor", 1, True), ("and", False, 1), ("add", 2, False), ("add", None, 1),
            ("mul", 3, float("nan")), ("add", float("inf"), 3), ("div", 3, 0),
            ("mul", 1e300, 1e300), ("add", 10**500, 1),
        ):
            with self.subTest(op=op, left=x, right=y):
                self.assertIsNone(apply_formula(PointerFormula(op, -1), x, SimpleNamespace(context=(y,))))
        self.assertIsNone(apply_formula(PointerFormula("mul", -2), 2, SimpleNamespace(context=(1,))))
        view = snapshot(("k", 3), ("k", 5))
        for target in (None, float("nan"), float("inf"), False, "8"):
            self.assertFalse(proposals(view, target, view.resolve(PointerPath(-2, (1,))), "add"))
