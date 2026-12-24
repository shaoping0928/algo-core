"""Regression cases for attention opportunities, trials, validation and use."""
import json
import unittest

from probes.attention_audit import addition, motion, slots


class AttentionAuditTests(unittest.TestCase):
    def test_learned_policy_can_use_a_channel_that_separates_identical_visible_inputs(self):
        scores = motion(seed=10108, test=4)
        self.assertEqual(scores["shadow"], 8)
        self.assertEqual(scores["active"], 16)
        self.assertEqual(scores["selected_change"], 16)
        self.assertEqual(scores["no_conditions"], 8)

    def test_same_slots_available_but_query_can_be_untried(self):
        learned = slots(101, test=8)
        missed = slots(30122, test=8)
        json.dumps([learned, missed], allow_nan=False)
        for result in (learned, missed):
            a, b = result["queries"]
            self.assertEqual(a["offered"][0] + b["offered"][0], result["train"])
            for q in (a, b):
                self.assertEqual(q["offered"][0], q["offered"][1])
                self.assertLessEqual(sum(q["reads"]), q["offered"][0])
            self.assertEqual(a["no_conditions"] + b["no_conditions"], 8)
        self.assertEqual(sum(q["correct"] for q in learned["queries"]), 16)
        self.assertGreater(sum(q["policy_used_q"] for q in learned["queries"]), 0)
        a, b = missed["queries"]
        self.assertEqual((a["reads"][1], b["reads"][1]), (3, 0))
        self.assertEqual((b["target"], b["correct"], b["stopped"]), (1, 0, 8))

    def test_coadmission_precedes_first_trial_and_first_execution(self):
        result = addition()
        json.dumps(result, allow_nan=False)
        first, second, repeated = result["studies"]
        self.assertTrue(first["together"])
        self.assertEqual((first["adds"], first["possible_pairs"]), (9, 300))
        self.assertFalse(first["tried"])
        self.assertEqual(first["status"], "rejected")
        self.assertLess(first["gain"], 0)
        self.assertTrue(second["tried"] and second["installed"])
        self.assertEqual(second["status"], "accepted")
        self.assertGreater(second["gain"], 0)
        self.assertEqual(repeated["status"], "accepted")
        self.assertFalse(repeated["installed"])
        use = result["first_use"]
        self.assertEqual((first["index"], second["index"], use["index"]), (7, 20, 22))
        self.assertCountEqual(use["reads"], ("x0", "x1"))
        self.assertEqual((use["values"], use["target"], use["final_output"]), ([52, 34], 86, 86))
        outside = result["first_outside_native"]
        self.assertFalse(set(outside["native"]).intersection(outside["reads"]))
        self.assertEqual(outside["target"], outside["final_output"])
        self.assertEqual(sum(result["native_overlap"]), 24)

    def test_no_direct_pair_trials_does_not_preclude_other_winners(self):
        result = addition(48, train=24)
        self.assertTrue(result["studies"])
        self.assertTrue(all(s["together"] and not s["adds"] for s in result["studies"]))
        self.assertTrue(any(s["installed"] for s in result["studies"]))
        self.assertIsNone(result["first_use"])
        self.assertEqual(result["correct"], 0)
