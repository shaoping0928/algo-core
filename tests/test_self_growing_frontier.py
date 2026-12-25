"""Expression proposals are independent of the task and its outcomes."""
import unittest

from core.self_growing.frontier import frontier
from core.self_growing.operators import ExprNode, default_atomic_seed


NAMES = ("alpha", "beta", "gamma")
A, B, C = (ExprNode("var", name) for name in NAMES)
ZERO = ExprNode("const", 0.)


def call(op, *args):
    return ExprNode("call", op, args)


class FrontierTests(unittest.TestCase):
    def test_small_layout_covers_atomic_seed_and_deduplicates_commuting_calls(self):
        atoms = default_atomic_seed()
        for names in (NAMES[:2], NAMES):
            nodes = tuple(ExprNode("var", name) for name in names)
            parent = call("mul", nodes[1], nodes[0])
            terms = frontier(names, parent, limit=96)
            self.assertEqual(terms, frontier(names, parent, limit=96))
            keys = {t.canonical_key() for t in terms}
            self.assertEqual(len(keys), len(terms))
            self.assertNotIn(parent.canonical_key(), keys)
            keys.add(parent.canonical_key())
            for x in nodes:
                self.assertIn(x, terms)
                for op in atoms.values():
                    if op.arity == 1:
                        self.assertIn(call(op.name, x), terms)
                    if op.arity == 2:
                        for y in nodes:
                            if y != x:
                                self.assertIn(call(op.name, x, y).canonical_key(), keys)
            self.assertTrue(any(t.value == "select" for t in terms))

    def test_reuses_subtrees_and_edits_one_occurrence_without_mutating_parent(self):
        product = call("mul", A, B)
        parent = call("add", product, C)
        terms = frontier(NAMES, parent, limit=96)
        self.assertIn(call("add", product, C), frontier(NAMES, product, limit=96))
        self.assertIn(call("sq", parent), terms)
        self.assertIn(call("sq", product), terms)
        self.assertIn(call("sub", product, C), terms)
        self.assertIn(call("add", call("add", A, B), C), terms)
        self.assertIs(parent.args[0], product)
        self.assertEqual(parent, call("add", call("mul", A, B), C))

    def test_select_is_an_executable_guard_with_distinct_branches(self):
        terms = frontier(NAMES, ZERO, limit=96)
        branch = call("select", call("gt", A, ZERO), B, C)
        self.assertIn(branch, terms)
        self.assertEqual(branch.eval_dict(dict(alpha=1, beta=10, gamma=20)), 10.)
        self.assertEqual(branch.eval_dict(dict(alpha=-1, beta=10, gamma=20)), 20.)
        self.assertTrue(all(t.args[1] != t.args[2] for t in terms if t.value == "select"))

    def test_one_trial_rotates_families_and_reaches_nonadjacent_operands(self):
        fields = tuple(f"n{i}" for i in range(5))
        terms = {frontier(fields, ZERO, limit=1, turn=i)[0].canonical_key()
                 for i in range(5 * 4 * 8 * 2)}
        for name in fields:
            x = ExprNode("var", name)
            self.assertIn(x.canonical_key(), terms)
            self.assertIn(call("sq", x).canonical_key(), terms)
            for other in fields:
                if name != other:
                    self.assertIn(call("sub", x, ExprNode("var", other)).canonical_key(), terms)
        self.assertTrue(any(k[:2] == ("call", "select") for k in terms))

    def test_width_turn_and_tree_size_are_bounded(self):
        fields = tuple(f"field{i}" for i in range(2000))
        for limit in (0, 1, 7, 96):
            terms = frontier(fields, ZERO, turn=10**18, limit=limit)
            self.assertEqual(len(terms), limit)
        parent = call("add", call("mul", A, B), C)
        for size in range(1, 8):
            terms = frontier(NAMES, parent, limit=150, max_size=size, turn=47)
            self.assertTrue(terms)
            self.assertTrue(all(t.size() <= size for t in terms))

    def test_visibility_is_respected_even_if_parent_loses_an_operand(self):
        parent = call("add", call("mul", A, B), C)
        visible = NAMES[:2]
        for term in frontier(visible, parent, limit=150):
            self.assertTrue(set(term.referenced_vars()) <= set(visible))
        self.assertEqual(frontier((), ZERO, limit=4), (ExprNode("const", 1.),))
        self.assertNotIn(A, frontier((NAMES[0],), A, limit=32))

    def test_invalid_layout_and_budgets_are_rejected(self):
        for fields in (("x", "x"), ("",), ("x", None), "x"):
            with self.assertRaises(ValueError):
                frontier(fields, A, limit=8)
        for updates in (dict(limit=-1), dict(limit=True), dict(turn=-1), dict(max_size=0)):
            with self.assertRaises(ValueError):
                frontier(NAMES, A, **{**dict(limit=4), **updates})
