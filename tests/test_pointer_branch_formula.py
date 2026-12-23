from collections import Counter
from dataclasses import replace
import unittest

from core.arch.derived_pointer import (
    PointerFormula, derive, formula_depth, formula_steps, formula_window, nested_operands,
)
from core.arch.internal_control import InternalControl, InternalControlConfig, Source
from core.arch.pointer_search import PointerPath
from core.arch.rule_budget import MAX_RULE_STEPS
from core.arch.rule_demand import DiscoveryDemand
from core.arch.rule_discovery import DiscoveryConfig
from tests.test_derived_pointer import snapshot


def combine(a, op, b):
    return replace(a, formula=PointerFormula(op, b, primary=a if a.formula else None))


A, B, C, D = (PointerPath(i, (1,)) for i in (-4, -3, -2, -1))
LEFT, RIGHT = combine(A, "add", B), combine(C, "add", D)
ROOT = combine(LEFT, "mul", RIGHT)


def four(*values):
    return snapshot(tuple("abcd"), *zip("abcd", values))


class PointerBranchFormulaTests(unittest.TestCase):
    def test_replay_and_capture_are_bound_to_the_current_reads(self):
        view = four(2, 3, 5, 7)
        view.prepare_operands([ROOT])
        trial = view.resolve(ROOT)
        self.assertEqual(trial.value, 60)
        fresh = dict(view._collecting)
        self.assertEqual(fresh[LEFT].value, 5)
        self.assertEqual(fresh[RIGHT].value, 12)
        self.assertEqual(view.terminal_pool(trial), (1, 4))
        self.assertEqual(view._collecting, fresh)
        self.assertEqual(four(11, 13, 17, 19).resolve(ROOT).value, 864)
        self.assertIsNone(four(2, 3, 5).resolve(ROOT))
        self.assertIsNone(four(2, None, 5, 7).resolve(ROOT))
        self.assertIsNone(four(2, 3, float("inf"), 7).resolve(ROOT))

    def test_terminal_comparisons_substitute_all_aliases_of_the_same_slot(self):
        view = four(10, 7, 4, 6)
        # The same physical slot is read twice. (a+b)-(a+c) cannot
        # earn evidence from which a was selected.
        path = combine(LEFT, "sub", combine(A, "add", C))
        trial = view.resolve(path)
        self.assertEqual(trial.value, 3)
        self.assertEqual(view.terminal_pool(trial), (4, 4))

    def test_both_subtrees_obey_window_anchor_and_expanded_step_limits(self):
        self.assertEqual((formula_depth(ROOT.formula), formula_steps(ROOT.formula)), (2, 3))
        self.assertEqual(tuple(nested_operands(ROOT)), (LEFT, B, RIGHT, D))
        guarded = replace(B, guards=((0, -13, 2),))
        self.assertEqual(formula_window(combine(combine(A, "add", guarded), "mul", RIGHT).formula), 13)
        self.assertEqual(formula_window(combine(LEFT, "mul", combine(C, "add", -14)).formula), 14)
        with self.assertRaises(ValueError):
            replace(ROOT, query_offset=-3)
        with self.assertRaises(TypeError):
            DiscoveryConfig(branch_composition=1)
        bigger = combine(ROOT, "add", ROOT)
        self.assertLess(formula_depth(bigger.formula) + 1, MAX_RULE_STEPS)
        with self.assertRaises(ValueError):
            combine(bigger, "add", LEFT)

    def test_verified_pairs_join_in_both_orders_without_recursive_search(self):
        for left, right, values, op, answer in (
            (LEFT, RIGHT, (2, 3, 5, 7), "sub", -7),
            (LEFT, RIGHT, (2, 3, 5, 7), "sub", 7),
            (LEFT, RIGHT, (1, 2, 5, 7), "div", 4),
            (LEFT, RIGHT, (1, 2, 5, 7), "div", .25),
            (combine(A, "or", B), combine(C, "and", D), (False, True, True, False), "xor", True),
        ):
            view = four(*values)
            demand = DiscoveryDemand("value", None, answer, 1.)
            paths = []
            for pair in ((left, right), (right, left)):
                stats = Counter()
                verified = [view.resolve(p) for p in pair]
                path, = derive(view, demand, (), verified, (op,), 4, 2,
                               branch_composition=True, stats=stats)
                self.assertEqual(stats["branch_reused"], 1)
                self.assertLessEqual(stats["derive_work"], 4)
                self.assertEqual(view.resolve(path).value, answer)
                paths.append(path)
            self.assertEqual(paths[0], paths[1])

    def test_reusing_one_subtree_does_not_reward_the_other(self):
        control = InternalControl(InternalControlConfig())
        lineage = tuple((p, (Source(i, 0, "derive", ()),))
                        for i, p in enumerate(nested_operands(ROOT), 1))
        control.lineage[ROOT] = lineage
        control.sources[LEFT] = (Source(99, 0, "derive", ()),)
        self.assertEqual(control.operand_lineage(LEFT, ROOT), lineage[:2])
        self.assertEqual(control.operand_lineage(RIGHT, ROOT), lineage[2:])
        new = combine(LEFT, "mul", combine(C, "sub", D))
        now = (Source(100, 0, "derive", ()),)
        bound = control.bind_operands(new, now, {new.formula.operand, D}, (), {LEFT: ROOT})
        self.assertEqual(bound[:2], lineage[:2])
        self.assertEqual(bound[2:], ((new.formula.operand, now), (D, now)))
