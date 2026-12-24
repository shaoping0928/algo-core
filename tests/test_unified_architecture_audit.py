"""Boundary checks for the implementation audit, with no training changes."""
import json
import unittest

import numpy as np

from probes import unified_architecture_audit as audit


class ArchitectureAuditTests(unittest.TestCase):
    def test_host_keeps_facts_but_does_not_relearn_stale_inputs(self):
        report = audit.host_trace()
        json.dumps(report, allow_nan=False)
        n = report["frames"]
        self.assertEqual(report["restored"], {"same_json": n, "same_coordinate_0": n})
        for counts in report["reports"].values():
            self.assertGreater(counts["runtime"], 0)
            self.assertEqual(counts["runtime"], counts["replay"])
            self.assertEqual(counts["saved_frame_field"], 0)
        decisions = report["new_decisions"]
        self.assertEqual(report["age_zero"], decisions)
        self.assertGreater(sum(report["visible_on_successor"].values()), sum(decisions.values()))
        self.assertGreater(decisions["skip"], 0)
        self.assertEqual(report["transition_updates"], decisions["keep"] + decisions["swap"])
        self.assertEqual(report["stage_monitor"]["queries"], report["control_steps"])

    def test_second_window_changes_permission_without_changing_evaluation_worlds(self):
        passed, rejected = (audit.control_trace(reverse=r) for r in (False, True))
        self.assertEqual(passed["before"], rejected["before"])
        self.assertTrue(passed["approved"])
        self.assertNotEqual(passed["before"], passed["after"])
        self.assertFalse(rejected["approved"])
        self.assertEqual(rejected["before"], rejected["after"])
        self.assertIsNone(passed["approved_after_collection"])

    def test_single_cut_uses_issued_operation_values(self):
        a = np.array([[0, 0, .1, .1, 0, .8, .95], [0, 0, .2, .2, 0, .8, .75]])
        self.assertEqual(audit._fit_cut(a, 2), (.1, 2, 1))
        self.assertEqual(audit._fit_cut(a, 0)[1], 2)

    def test_changing_evaluation_streams_cannot_move_decision_boundaries(self):
        reports = [audit.motion_trace((7, 10107, k, 10000+k), n=48) for k in (81, 91)]
        for report in reports:
            json.dumps(report, allow_nan=False)
            self.assertEqual(report["development"], (7, 10107))
        left, right = reports
        self.assertEqual(left["fixed"], right["fixed"])
        self.assertEqual(left["common_key"], right["common_key"])
        for name in left["cuts"]:
            for key in ("cut", "below_or_equal", "above"):
                self.assertEqual(left["cuts"][name][key], right["cuts"][name][key])
