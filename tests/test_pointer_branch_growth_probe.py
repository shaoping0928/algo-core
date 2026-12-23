import unittest

from probes.pointer_branch_growth import reuse_after_parent_loss, run
from probes.pointer_subgoal_transfer import OPS, run as transfer


class PointerBranchGrowthProbeTests(unittest.TestCase):
    def test_two_additions_are_available_before_the_first_product_label(self):
        off, on = [run(7, "two_demo", flag, train=12, held=8) for flag in (False, True)]
        for row in (off, on):
            self.assertEqual(row["totals"]["compound_steps"], 6)
            self.assertEqual(row["step7"]["target"], 1627 * 556)
            self.assertCountEqual(row["step7"]["pre_feedback_verified"], [1627, 556])
        self.assertEqual(off["totals"]["proposals"], 0)
        self.assertEqual(off["frozen"]["normal"]["abstain"], 8)
        self.assertTrue(on["step7"]["proposals"])
        self.assertEqual(on["first"], dict(proposed=7, verified=9, admitted=9, correct_use=10))
        self.assertEqual(on["frozen"]["normal"]["correct"], 8)
        self.assertEqual(on["totals"]["proposals"], 1)
        credits = on["first_use"]["credits"]
        self.assertEqual({c["step"] for c in credits}, {1, 3, 4, 6, 7, 9})
        self.assertEqual(len({(c["step"], c["index"]) for c in credits}), len(credits))
        self.assertLessEqual(sum(c["gain"] for c in credits), 1)

    def test_exhaustion_rotates_search_without_splitting_the_cap(self):
        for case, depth, budget in (("product", 2, 64), ("chain", 3, 128), ("two_demo", 2, 64)):
            row = run(7, case, True, depth=depth, budget=budget, train=12, held=8)
            self.assertEqual(row["frozen"]["normal"]["correct"], 8)
            self.assertLessEqual(row["totals"]["peak_work"], budget)
            if case == "two_demo":
                self.assertEqual(row["first"]["proposed"], 7)
                self.assertEqual(row["discovery"]["branch_reused"], 1)

    def test_complex_coincidences_do_not_displace_direct_explanations(self):
        rows = [transfer(27, True, ("and", "or", "xor"), capacity=32,
                         branch_composition=flag) for flag in (False, True)]
        self.assertEqual([r["held"]["correct"] for r in rows], [128, 128])

    def test_one_coincidental_match_does_not_reset_operator_coverage(self):
        # Equivalent real expressions can disagree after floating-point
        # rounding. Continue looking for a rule that replays exactly.
        row = transfer(7, True, OPS, "div", "div", branch_composition=True)
        self.assertEqual(row["held"]["correct"], 128)

    def test_partial_transfer_preserves_the_childs_original_source(self):
        off, on = [reuse_after_parent_loss(7, h)["trace"] for h in (0, 8)]
        self.assertEqual(on[4]["stored"], 2)
        self.assertEqual(on[5]["verified_reads"], 0)
        self.assertEqual(off[5]["proposed"], on[5]["proposed"])
        self.assertEqual((off[5]["fresh"], on[5]["fresh"]), (1, 0))
        self.assertTrue(off[8]["correct"] and on[8]["correct"])
        self.assertEqual(off[8]["origins"], [6])
        self.assertCountEqual(on[8]["origins"], [2, 6])

    def test_growth_without_demos_and_chain_retention_on_new_keys(self):
        for task in ("chain", "product"):
            with self.subTest(task=task):
                before, after = [run(17, task, flag, train=12, held=8) for flag in (False, True)]
                self.assertEqual(before["step7"]["values"], after["step7"]["values"])
                self.assertEqual(before["step7"]["target"], after["step7"]["target"])
                self.assertEqual(before["frozen"]["normal"]["correct"], 8 if task == "chain" else 0)
                self.assertEqual(after["frozen"]["normal"]["correct"], 8)
                self.assertEqual(after["frozen"]["reverse_records"]["correct"], 8)
                first = after["first"]
                self.assertLess(first["proposed"], first["verified"])
                self.assertLessEqual(first["verified"], first["admitted"])
                self.assertLess(first["admitted"], first["correct_use"])
                self.assertLessEqual(after["totals"]["peak_work"], after["budget"])

    def test_shallow_or_exhausted_search_cannot_join_the_branches(self):
        for opts in (dict(depth=1), dict(budget=1)):
            with self.subTest(opts=opts):
                row = run(27, "product", True, train=9, held=8, **opts)
                self.assertLessEqual(row["totals"]["peak_work"], row["budget"])
                self.assertGreater(row["totals"]["work"], 0)
                self.assertIsNone(row["first"]["proposed"])
                self.assertEqual(row["frozen"]["normal"], dict(correct=0, wrong=0, abstain=8))
