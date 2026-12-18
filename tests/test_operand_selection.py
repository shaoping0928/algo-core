import unittest
from itertools import combinations

from core.arch.operand_selection import select_operands


class OperandSelectionTests(unittest.TestCase):
    def test_lower_ranked_pairs_get_a_joint_trial(self):
        ranked = [f"x{i}" for i in range(8)]
        visits = [select_operands(ranked, 6, t) for t in range(3)]
        self.assertEqual(visits[0], ranked[:6])
        for visit in visits:
            self.assertEqual(visit[:2], ranked[:2])
            self.assertEqual(len(visit), 6)
        seen = {pair for visit in visits for pair in combinations(visit, 2)}
        self.assertEqual(seen, set(combinations(ranked, 2)))

    def test_protected_priorities_and_single_free_slot(self):
        a, b = ("copy", "x0"), ("mul", "x1", "x2")
        ranked = ["x1", "x2", "x3", a, b]
        protected = ["missing", b, b, a]
        self.assertEqual(select_operands(ranked, 1, 5, protected=protected), [b])
        for turn in range(3):
            self.assertEqual(select_operands(ranked, 3, turn, protected=protected),
                             [ranked[turn], a, b])
        self.assertEqual(select_operands(ranked, 1, 0), ["x1"])
        self.assertEqual(select_operands(ranked, 1, 4), [b])

    def test_fixed_budget_and_pair_coverage_with_short_final_blocks(self):
        parent = ("add", "x0", "x1")
        for n in range(3, 14):
            ranked = list(range(n)) + [parent]
            expected = set(combinations(ranked, 2))
            for width in range(3, len(ranked)):
                seen = set()
                for turn in range(n * (n - 1) // 2):
                    keys = select_operands(ranked, width, turn, protected=[parent])
                    self.assertEqual(len(set(keys)), width)
                    self.assertEqual(keys, [k for k in ranked if k in keys])
                    self.assertIn(parent, keys)
                    if turn == 0:
                        self.assertEqual(keys, ranked[:width-1] + [parent])
                    seen.update(combinations(keys, 2))
                self.assertEqual(seen, expected)

    def test_no_rotation_when_all_distinct_inputs_fit(self):
        self.assertEqual(select_operands([], 2, 0), [])
        self.assertEqual(select_operands(["x", "x", "y"], 2, 7), ["x", "y"])

    def test_invalid_budgets(self):
        for width, turn in ((0, 0), (1, -1), (1.5, 0), (1, False)):
            with self.assertRaises(ValueError):
                select_operands(["x"], width, turn)
