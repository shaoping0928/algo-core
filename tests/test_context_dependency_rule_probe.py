import unittest

from probes.context_dependency_rule_probe import run


class ContextDependencyRuleProbeTests(unittest.TestCase):
    def test_recursive_two_hop_rule_content_and_transfer(self):
        result = run()
        rule = result["rule_content"]
        self.assertEqual(rule["rule_id"], "two_hop_fact")
        self.assertEqual(rule["status"], "active")
        self.assertEqual(rule["slots"][0]["name"], "subject")
        self.assertEqual(
            rule["steps"][0]["rule_id"], "lookup_fact",
        )
        self.assertEqual(
            rule["steps"][0]["outputs"], {"value": "s1.value"},
        )
        self.assertEqual(
            rule["steps"][1]["inputs"], {"subject": "s1.value"},
        )
        self.assertEqual(
            rule["steps"][1]["outputs"], {"value": "value"},
        )
        self.assertEqual(rule["metadata"]["operator"], "chain")
        self.assertFalse(rule["condition"])
        self.assertEqual(result["proposal"]["count"], 1)
        self.assertEqual(result["status_after_training"], "active")
        frozen = result["frozen"]
        self.assertEqual(frozen["hits"], 6)
        self.assertEqual(frozen["total"], 6)
        self.assertEqual(frozen["accuracy"], 1.0)
        self.assertEqual(frozen["one_hop_hits"], 0)
        self.assertTrue(frozen["evidence_unchanged"])
        first = frozen["rows"][0]
        self.assertEqual(
            [step["step_id"] for step in first["trace"]], ["s1", "s2"],
        )
        self.assertEqual(
            first["trace"][0]["outputs"], {"s1.value": "x100"},
        )
        self.assertEqual(
            first["trace"][1]["outputs"], {"value": "v100"},
        )

    def test_ambiguous_and_missing_context_fail_safely(self):
        result = run()
        failures = result["failures"]
        ambiguous = failures["ambiguous"]
        self.assertEqual(ambiguous["prediction"], "fallback")
        self.assertEqual(ambiguous["reason"], "execution_failed")
        self.assertEqual(ambiguous["macro_reason"], "ambiguous_fact")
        self.assertEqual(ambiguous["failed_step"], "s1")
        self.assertEqual(ambiguous["logged"], "ambiguous_fact")
        missing = failures["missing_second_hop"]
        self.assertEqual(missing["prediction"], "fallback")
        self.assertEqual(missing["reason"], "execution_failed")
        self.assertEqual(missing["macro_reason"], "missing_fact")
        self.assertEqual(missing["failed_step"], "s2")
        self.assertEqual(missing["logged"], "missing_fact")
        self.assertEqual(result["evidence"]["macro"]["tries"], 2)
        self.assertEqual(result["evidence"]["macro"]["hits"], 2)
        self.assertEqual(result["evidence"]["atomic"]["hits"], 2)


if __name__ == "__main__":
    unittest.main()
