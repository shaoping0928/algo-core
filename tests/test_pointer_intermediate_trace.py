import unittest

from core.arch import derived_pointer as dp, pointer_search as ps
from probes.pointer_intermediate_trace import run


class IntermediateTraceTests(unittest.TestCase):
    def test_missing_operand_precedes_proposal_and_pruning(self):
        original = ps.derive, dp._operands, dp._needs, dp._compute
        result = run(7, 1, "none", train=8, held=5)
        self.assertTrue(result["reference_checked"])
        self.assertEqual((ps.derive, dp._operands, dp._needs, dp._compute), original)
        step = result["steps"][0]
        self.assertEqual(step["actions"], ["recall", "derive"])
        self.assertCountEqual([t["value"] for t in step["reads"]], [365, 6235])
        self.assertEqual(step["choices"], [{"key": -1, "value": 55}])
        multiply, = [r for r in step["lookups"] if r["op"] == "mul" and r["primary"] == 365]
        self.assertEqual(multiply["need"], [6290])
        self.assertEqual(multiply["checks"], [[365, 55, 20075]])
        self.assertEqual(multiply["outcome"], "mismatch")
        totals = result["totals"]
        self.assertEqual(totals["requested_but_missing"], 8)
        self.assertEqual(totals["lookups"], totals["no_check"] + totals["mismatch"])
        for key in ("generated", "proposed", "pruned", "trials", "votes"):
            self.assertEqual(totals[key], 0)
        self.assertEqual(result["frozen"]["normal"]["abstain"], 5)

    def test_correct_and_wrong_demos_on_the_same_facts(self):
        good, bad = [run(7, 1, arm, train=8, held=5) for arm in ("demo", "wrong_demo")]
        a, b = good["steps"][3], bad["steps"][3]
        self.assertEqual(a["actual"], b["actual"])
        self.assertEqual([c["value"] for c in a["choices"]], [9188, 32])
        self.assertEqual([c["value"] for c in b["choices"]], [9124, 32])
        self.assertEqual(good["first"], dict(proposed=4, first_hit=5, verified=6,
                                             admitted=6, correct_use=7))
        self.assertIsNone(bad["first"]["proposed"])
        self.assertEqual(bad["frozen"]["normal"]["abstain"], 5)

    def test_budget_and_raw_reads_are_insufficient(self):
        for arm in ("budget_x4", "raw", "one_layer_depth1"):
            with self.subTest(arm=arm):
                result = run(17, -1, arm, train=8, held=4)
                self.assertEqual(result["totals"]["requested_but_missing"], 8)
                self.assertEqual(result["totals"]["proposed"], 0)
                if arm == "one_layer_depth1":
                    self.assertEqual(result["totals"]["extra_too_deep"], 8 * 12)

    def test_same_shadow_choices_for_opposite_targets_and_later_validation(self):
        add, sub = [run(27, sign, "one_layer", train=8, held=8) for sign in (1, -1)]
        self.assertNotEqual(add["steps"][0]["actual"], sub["steps"][0]["actual"])
        for a, b in zip(add["steps"][:3], sub["steps"][:3]):
            self.assertEqual(a["choices"], b["choices"])
            self.assertEqual(a["extra_attempts"], 12)
        for result in (add, sub):
            self.assertEqual(result["first"], dict(proposed=1, first_hit=2, verified=3,
                                                   admitted=3, correct_use=4))
            self.assertEqual([s["parent_hits"] for s in result["steps"][:3]], [0, 1, 2])
            self.assertFalse(any(s["child_proposed"] or s["child_verified"] for s in result["steps"]))
            self.assertEqual(result["totals"]["extra_attempts"], 36)
            self.assertEqual(result["frozen"]["normal"]["correct"], 8)
            self.assertEqual(result["frozen"]["reverse_records"]["correct"], 8)
            self.assertEqual(result["frozen"]["extra_query"]["abstain"], 8)
