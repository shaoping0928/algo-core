import unittest

from probes.macro_rule_probe import run


class MacroRuleProbeTests(unittest.TestCase):
    def test_two_step_macro_is_recalled_executed_and_credited(self):
        result = run(count=4, train=2, tests=8)
        self.assertEqual(result["macro_status"], "active")
        self.assertEqual(result["frozen"]["macro_hits"], 8)
        self.assertEqual(result["frozen"]["macro_accuracy"], 1.0)
        self.assertEqual(result["frozen"]["single_step_hits"], 0)
        self.assertEqual(result["evidence"]["macro"]["hits"], 2)
        self.assertEqual(result["evidence"]["lookup_r1"]["hits"], 2)
        self.assertEqual(result["evidence"]["lookup_r2"]["hits"], 2)
        self.assertEqual(result["macro_profile_contexts"], 1)


if __name__ == "__main__":
    unittest.main()
