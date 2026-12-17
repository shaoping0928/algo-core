import unittest

from probes.macro_structured_text_stress import run


class MacroStructuredTextStressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run(seed=7)

    def test_baselines_and_credit_ablation(self):
        audit = self.result["baseline_credit"]
        self.assertEqual(audit["macro_status"], "active")
        self.assertEqual(
            audit["evidence_after_training"],
            {"macro": [2, 2], "link": [2, 2], "target": [2, 2]},
        )
        self.assertEqual(audit["macro_accuracy"], 1.0)
        self.assertEqual(audit["fixed_two_step_accuracy"], 1.0)
        self.assertEqual(audit["link_only_accuracy"], 0.0)
        self.assertEqual(audit["direct_target_accuracy"], 0.0)
        self.assertEqual(audit["broken_substitution_failures"], 4)
        self.assertEqual(audit["broken_substitution_wrong_adoptions"], 0)
        self.assertTrue(audit["frozen_evidence_unchanged"])
        self.assertTrue(all(item["correct"] for item in audit["online"]))

    def test_failure_audit_falls_back_safely(self):
        audit = self.result["failure_audit"]
        self.assertEqual(audit["valid_accuracy"], 1.0)
        self.assertEqual(audit["wrong_adoptions"], 0)
        self.assertEqual(audit["execution_failures"], 4)
        self.assertEqual(audit["applicability_failures"], 0)
        for case in audit["failures"].values():
            self.assertTrue(case["fallback"])
            self.assertEqual(case["prediction_reason"], "execution_failed")
            self.assertEqual(case["macro_reason"], case["expected_reason"])

    def test_specialize_and_substitute_field_variants(self):
        evolution = self.result["field_variant_evolution"]
        self.assertEqual(
            evolution["proposal_operators"],
            ["chain", "specialize", "substitute", "substitute"],
        )
        self.assertEqual(evolution["proposal_count"], 4)
        self.assertEqual(evolution["base_status"], "active")
        self.assertTrue(all(item["correct"] for item in evolution["std_online"]))
        self.assertTrue(all(item["correct"] for item in evolution["alt_online"]))
        self.assertEqual(evolution["evolved_version"], 3)
        self.assertEqual(evolution["evolved_status"], "active")
        for version in evolution["blocked_versions"]:
            self.assertEqual(version["status"], "candidate")
            self.assertEqual(version["hits"], 0)
            self.assertEqual(version["execution_failures"], 2)
        self.assertEqual(evolution["frozen_std_hits"], 4)
        self.assertEqual(evolution["frozen_alt_hits"], 4)
        self.assertTrue(evolution["frozen_evidence_unchanged"])
        self.assertTrue(evolution["guard_mismatch_fallback"])

    def test_noisy_retrieval_gates_or_follows_cue(self):
        retrieval = self.result["noisy_retrieval"]
        self.assertEqual(retrieval["min_confidence"], 0.2)
        rows = {item["noise"]: item for item in retrieval["levels"]}
        self.assertEqual(rows[0.0]["accuracy"], 1.0)
        self.assertEqual(rows[0.25]["accuracy"], 1.0)
        for noise in (0.4, 0.45, 0.55, 0.6):
            self.assertEqual(rows[noise]["hits"], 0)
            self.assertEqual(rows[noise]["abstentions"], 4)
            self.assertEqual(rows[noise]["wrong"], 0)
            self.assertEqual(rows[noise]["reasons"], {"low_evidence": 4})
        self.assertEqual(rows[0.5]["hits"], 0)
        self.assertEqual(rows[0.5]["abstentions"], 4)
        self.assertEqual(rows[0.5]["wrong"], 0)
        self.assertEqual(rows[0.5]["reasons"], {"conflict": 4})
        self.assertEqual(rows[0.75]["wrong"], 4)
        self.assertEqual(rows[1.0]["wrong"], 4)


if __name__ == "__main__":
    unittest.main()
