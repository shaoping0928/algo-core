"""Check the isolation and denominators of the architecture audit."""
import unittest

from probes.decision_sharing_audit import host_trace, run, study_trace


class DecisionSharingAuditTests(unittest.TestCase):
    def test_same_first_read_can_require_opposite_continuations(self):
        for opposite in (False, True):
            result = run(7, opposite)
            original = result["original"]["counts"]
            swapped = result["swapped"]["counts"]
            self.assertEqual(original["same_second_input"], 128)
            self.assertEqual(original["opposite_choices"], 128 if opposite else 0)
            self.assertEqual(original["both_routed"], 128)
            self.assertEqual(swapped["both_routed"], 0 if opposite else 128)
            self.assertEqual(swapped["operations"], original["operations"])
            self.assertEqual(original["resolved_reads"], 384)
            self.assertEqual(original["unique_reads"], 256 if opposite else 192)
            a = result["original"]["examples"]["1.5"]
            b = result["swapped"]["examples"]["1.5"]
            self.assertEqual(a["actual"], b["actual"])
            self.assertEqual(a["prediction"] != b["prediction"], opposite)

    def test_preissued_forecasts_stay_separate_from_study_credit(self):
        stream = study_trace("reversal")
        self.assertEqual(stream["events"], [(18, "validating"), (34, "supported"),
                                            (82, "rejected"), (98, "validating"), (114, "supported")])
        self.assertEqual((stream["gain"], stream["delayed"]), (0., 0))
        for name, n, hits in (("18.supported.initial", 30, 30),
                              ("18.supported.after_flip", 18, 0),
                              ("98.supported.after_flip", 14, 14)):
            group = stream["phases"][name]
            self.assertEqual((group["facts"], group["answered"], group["correct"]), (n, n, hits))
            self.assertEqual(group["official_abstentions"], n)
            self.assertEqual((group["parent_0"], group["parent_1"]), (n//2, n//2))
        self.assertFalse(study_trace("masked")["events"])

    def test_host_preserves_formal_frames_and_keeps_shadow_details_in_replay(self):
        result = host_trace()
        counts = result["counts"]
        for key in ("same_frame", "same_action", "same_decision"):
            self.assertEqual(counts[key], counts["frames"])
        for key in ("stage_recall_audit", "internal_decision", "node_reasoning"):
            self.assertGreater(counts[key], 0)
            self.assertEqual(counts[key], counts[key + "_replay"])
            self.assertEqual(counts[key + "_frame"], 0)
        example = result["examples"][0]
        self.assertEqual(example["actual"], example["shadow"]["prediction"][0])
        self.assertEqual(example["residual"], example["actual"] - example["official"])
        self.assertNotEqual(example["residual"], 0.)
