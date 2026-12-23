"""Diagnostic records preserve the difference between reading, voting and settling."""
import unittest
from itertools import islice

from probes.memory_decision_audit import _pointer_run, host_example, pointer_comparison, transition_example
from probes.pointer_retention_probe import _issue, controller, stream


class MemoryDecisionAuditTests(unittest.TestCase):
    def test_shadow_uses_only_already_issued_reads_and_preserves_live_decisions(self):
        audited = _pointer_run("and_inner", 11802)["steps"]
        plain = controller("and_inner")
        for row, (records, context, target) in zip(
                audited, islice(stream("and_inner", 11802), 64), strict=True):
            issued = _issue(plain, records, context, learn=True)
            self.assertEqual(issued.value, row["issued"])
            self.assertEqual(issued.reason, row["reason"])
            plain.observe_result(context, target)
            self.assertEqual(row["before_answer"] + row["after_answer"],
                             [e.action for e in plain.rules.internal_control.last])
        self.assertEqual(audited[8]["shadow"]["votes"], 5)
        self.assertTrue(audited[8]["shadow"]["conflict"])
        self.assertEqual(audited[8]["shadow"]["paired"], -1)
        self.assertNotEqual(audited[8]["shadow"]["arbitrated"], audited[8]["issued"])

    def test_trials_are_independent_of_the_final_vote(self):
        row = pointer_comparison("parity", 12019)
        step = row["steps"][5]
        self.assertEqual(step["before_answer"], ["recall", "validate"])
        self.assertEqual(step["after_answer"], ["search", "derive", "keep"])
        paths = {p["path"]: p for p in step["paths"]}
        self.assertEqual(len(paths), 8)
        self.assertEqual({k for k, p in paths.items() if p["verified"]}, {"y", "y∧x"})
        self.assertEqual([k for k, p in paths.items() if p["voted"]], ["y"])
        self.assertEqual(paths["x"]["after"], [3, 2])
        self.assertEqual(paths["y"]["after"], [3, 2])
        self.assertNotEqual(step["issued"], step["actual"])
        self.assertEqual(step["immediate_credit"], 0)

    def test_ledger_and_candidate_history_have_different_effects(self):
        row = pointer_comparison("binding", 11200)
        short = row["controls"]["short_log"]
        self.assertEqual((short["ledger"], short["changed_steps"], short["changed_frozen"]), (1, [], 0))
        self.assertEqual(row["controls"]["no_history"]["changed_steps"], [2, 3])
        step = row["steps"][3]
        self.assertEqual([c["step"] for c in step["delayed"]], [1, 1, 3])
        self.assertEqual(step["immediate_credit"] + sum(c["gain"] for c in step["delayed"]), 1.)

    def test_successor_feedback_uses_predictions_issued_before_the_label(self):
        *_, prior, after = transition_example()
        self.assertEqual(prior["records"], 2)
        self.assertLess(prior["readout_gate"], 1e-6)
        self.assertGreater(prior["probabilities"][1], prior["probabilities"][0])
        self.assertAlmostEqual(prior["combined"], sum(
            w * p for w, p in zip(prior["weights"], prior["probabilities"], strict=True)))
        self.assertEqual(after["observed"], 1)
        self.assertGreater(after["weights"][2], prior["weights"][2])

    def test_environment_step_and_internal_operation_are_separate(self):
        host = host_example()
        self.assertGreater(host["frames"], host["settled"])
        self.assertGreater(host["operations"], host["settled"])
        event = next(e for e in host["events"] if e["decision"])
        self.assertEqual((event["frame"], event["clock"]), (6, 4))
        self.assertIn("internal.keep", event["operations"])
        self.assertEqual(event["decision"], "swap")
        self.assertFalse(event["frame_has_decision"])
