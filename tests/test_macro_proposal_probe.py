import unittest

from probes.macro_proposal_probe import run


class MacroProposalProbeTests(unittest.TestCase):
    def test_proposed_chain_promotes_and_generalizes_frozen(self):
        result = run(count=4, train=2, tests=8)
        proposal = result["proposal"]
        self.assertEqual(proposal["count"], 1)
        self.assertEqual(proposal["operators"], ["chain"])
        self.assertEqual(proposal["status_initial"], "candidate")
        self.assertEqual(proposal["rule_id"], "compose_relations")
        self.assertEqual(proposal["slots"], [{"name": "key", "kind": "ref"}])
        self.assertEqual(proposal["outputs"], ["value"])
        self.assertEqual(
            proposal["steps"][0]["outputs"], {"value": "s1.value"},
        )
        self.assertEqual(
            proposal["steps"][1]["inputs"], {"key": "s1.value"},
        )
        self.assertEqual(result["macro_status"], "active")
        self.assertEqual(result["frozen"]["macro_hits"], 8)
        self.assertEqual(result["frozen"]["macro_accuracy"], 1.0)
        self.assertEqual(result["frozen"]["single_step_hits"], 0)
        self.assertEqual(result["evidence"]["macro"]["hits"], 2)
        self.assertEqual(result["evidence"]["lookup_r1"]["hits"], 2)
        self.assertEqual(result["evidence"]["lookup_r2"]["hits"], 2)


if __name__ == "__main__":
    unittest.main()
