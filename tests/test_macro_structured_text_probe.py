import unittest

from core.arch import Binding, RuleBinding
from probes.macro_structured_text_probe import (
    clean_token,
    read_field,
    render_record,
    run,
    scan_field,
)
from probes.text_scenario_suite import SCENARIOS


class StructuredTextScannerTests(unittest.TestCase):
    def test_field_scanner_reads_all_surface_formats(self):
        for name in SCENARIOS:
            tokens = render_record(
                name, "rec-1", "rec-2", "value-7", ["noise", "field"],
            )
            self.assertEqual(read_field(tokens, "link"), "rec-2")
            self.assertEqual(read_field(tokens, "target"), "value-7")
            self.assertIsNone(read_field(tokens, "missing"))
        self.assertEqual(clean_token('"rec-2",'), "rec-2")
        self.assertIsNone(read_field(("link", ",", "rec-2"), "link"))

    def test_ambiguous_duplicate_fields_are_rejected(self):
        tokens = ("record", "r0", ":", "link", "=", "r1", ";",
                  "link", "=", "r2", ";")
        self.assertIsNone(read_field(tokens, "link"))
        self.assertEqual(scan_field(tokens, "link"), (None, "ambiguous_field"))
        same = ("link", "=", "r1", ";", "link", "=", "r1", ";")
        self.assertEqual(scan_field(same, "link"), ("r1", "ok"))
        self.assertEqual(
            scan_field(("target", "=", "v1"), "link"),
            (None, "field_not_found"),
        )

    def test_binding_exports_do_not_collide(self):
        binding = RuleBinding({"record_id": "r0"})
        self.assertEqual(binding.get("record_id"), "r0")
        self.assertEqual(Binding.__module__, "core.arch.self_observation")


class MacroStructuredTextProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run(seeds=(7, 17))

    def test_cross_format_proposal_and_frozen_accuracy(self):
        summary = self.result["summary"]
        self.assertTrue(summary["all_active"])
        self.assertTrue(summary["all_frozen_evidence_unchanged"])
        self.assertEqual(summary["frozen_total"], 32)
        self.assertEqual(summary["frozen_hits"], 32)
        self.assertEqual(summary["frozen_accuracy"], 1.0)
        for name in SCENARIOS:
            row = summary["by_scenario"][name]
            self.assertEqual(row["total"], 4)
            self.assertEqual(row["hits"], 4)
            self.assertEqual(row["accuracy"], 1.0)
        self.assertEqual(
            set(summary["unseen_formats"]),
            {"procedural_en", "sql_queries", "zh_notes", "formula_traces"},
        )

    def test_single_step_baselines_and_online_promotion(self):
        for record in self.result["records"]:
            proposal = record["proposal"]
            self.assertEqual(proposal["count"], 1)
            self.assertEqual(proposal["operator"], "chain")
            self.assertEqual(proposal["rule_id"], "resolve_linked_field")
            self.assertEqual(proposal["status_initial"], "candidate")
            self.assertEqual(proposal["slots"], ["record_id"])
            self.assertEqual(proposal["outputs"], ["answer"])
            self.assertEqual(
                proposal["steps"][0]["outputs"], {"link": "s1.link"},
            )
            self.assertEqual(
                proposal["steps"][1]["inputs"], {"record_id": "s1.link"},
            )
            self.assertEqual(record["macro_status"], "active")
            self.assertTrue(record["frozen_evidence_unchanged"])
            frozen = record["frozen"]
            self.assertEqual(frozen["accuracy"], 1.0)
            self.assertEqual(frozen["single_link_hits"], 0)
            self.assertEqual(frozen["direct_target_hits"], 0)
            self.assertEqual(frozen["baseline_accuracy"], 0.0)
            self.assertEqual(record["evidence"]["macro"]["hits"], 8)
            self.assertEqual(record["evidence"]["macro"]["tries"], 8)
            self.assertEqual(record["evidence"]["lookup_link"]["hits"], 8)
            self.assertEqual(record["evidence"]["lookup_target"]["hits"], 8)
            statuses = [item["status_before"] for item in record["online"]]
            self.assertEqual(statuses[:2], ["candidate", "candidate"])
            self.assertTrue(all(item["correct"] for item in record["online"]))
            self.assertTrue(all(item["reason"] == "selected"
                                for item in record["online"]))


if __name__ == "__main__":
    unittest.main()
