import unittest

from probes.macro_quality_probe import run


class MacroQualityProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run()

    def test_self_supervised_invariants(self):
        invariants = self.result["invariants"]
        self.assertTrue(invariants["passed"])
        self.assertTrue(invariants["discovery_no_credit"])
        self.assertTrue(invariants["settle_credits_macro_and_children"])
        self.assertTrue(invariants["frozen_predict_does_not_mutate"])
        self.assertEqual(invariants["frozen_values"], [12] * 5)
        self.assertEqual(invariants["prediction"]["status"], "active")

    def test_profile_gating_ablation(self):
        ablation = self.result["ablation"]
        self.assertEqual(ablation["status"], "active")
        self.assertEqual(ablation["matching_profile_accuracy"], 1.0)
        self.assertEqual(ablation["mismatched_profile_accuracy"], 0.0)
        self.assertEqual(ablation["mismatched_profile_hits"], 0)

    def test_deterministic_multisize_sweep(self):
        sweep = self.result["sweep"]
        self.assertEqual(len(sweep["runs"]), 4)
        self.assertTrue(sweep["deterministic"])
        self.assertTrue(sweep["all_active"])
        self.assertTrue(sweep["all_perfect"])
        self.assertTrue(sweep["all_single_step_zero"])
        for item in sweep["runs"]:
            self.assertEqual(item["proposal_count"], 1)
            self.assertEqual(item["macro_accuracy"], 1.0)
            self.assertEqual(item["evidence_hits"], item["config"][1])

    def test_negative_transfer_and_recovery(self):
        transfer = self.result["negative_transfer"]
        self.assertEqual(transfer["pre"]["context_a_accuracy"], 1.0)
        self.assertEqual(transfer["pre"]["context_b_accuracy"], 0.0)
        online = transfer["online"]
        self.assertFalse(online[0]["correct"])
        self.assertEqual(online[0]["rule"], "rule_a")
        self.assertTrue(online[1]["correct"])
        self.assertEqual(online[1]["rule"], "rule_b")
        self.assertEqual(transfer["first_correct_episode"], 1)
        self.assertEqual(transfer["post"]["context_a_accuracy"], 1.0)
        self.assertEqual(transfer["post"]["context_b_accuracy"], 1.0)
        self.assertEqual(transfer["rule_a_status"], "active")
        self.assertEqual(transfer["rule_b_status"], "active")


if __name__ == "__main__":
    unittest.main()
