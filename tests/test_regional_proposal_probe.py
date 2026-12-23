"""Single-target input slices under the same proposal and trial budgets."""
import json
import unittest

from probes.regional_proposal_probe import EARLY, MIXED, SEARCH, WARMUP, run_arm, stream, summarize


class RegionalProposalProbeTests(unittest.TestCase):
    def test_hidden_control_replaces_only_the_visible_sign(self):
        visible = stream(2201, "minority")
        hidden = stream(2201, "hidden")
        self.assertEqual(len(visible[0]), WARMUP)
        self.assertEqual(len(visible[1]), MIXED)
        for rows, masked in zip(visible, hidden):
            for (x, y, weak), (z, u, flag) in zip(rows, masked):
                self.assertEqual(len(x), 3)
                self.assertEqual((x[:2], abs(x[2]), y, weak), (z[:2], abs(z[2]), u, flag))
                self.assertEqual(x[2] < 0, weak)
            self.assertTrue(any((z[2] < 0) != b for z, _, b in masked))
        for start in range(0, MIXED, 16):
            self.assertEqual(sum(row[2] for row in visible[1][start:start+16]), 4)

    def test_local_trial_can_fix_the_masked_slice_without_changing_the_other(self):
        rows = stream(2201, "minority")
        old, new = (run_arm(rows, enabled) for enabled in (False, True))
        self.assertEqual(old["before"], new["before"])
        self.assertEqual(old["original_mixed"], new["original_mixed"])
        self.assertLess(new["original_mixed"]["all"]["loss_ratio"], .1)
        self.assertGreater(new["original_mixed"]["B"]["loss_ratio"], .1)
        self.assertGreater(new["counts"]["regional_validated"], 0)
        self.assertGreater(new["counts"]["regional_covered"], 0)
        self.assertLess(new["early"]["B"]["mse"], old["early"]["B"]["mse"])
        self.assertEqual(new["final"]["A"]["preserved"], 1.)
        self.assertEqual(new["final"]["A"]["mse"], old["before"]["A"]["mse"])
        self.assertEqual(new["timeline"][2]["step"], EARLY)
        self.assertTrue(all(len(t["births"]) <= SEARCH["trials"] for t in new["timeline"]))
        self.assertEqual(new["counts"]["regional_proposed"], sum(len(t["regions"]) for t in new["timeline"]))
        summary = summarize([new])
        self.assertEqual(summary["final"]["A_unchanged_runs"], 1)
        json.dumps((new, summary), allow_nan=False)

    def test_removed_sign_does_not_trigger_a_spurious_repair(self):
        trial = run_arm(stream(2201, "hidden"), True)
        self.assertEqual(trial["counts"]["regional_proposed"], 0)
        self.assertGreater(trial["final"]["B"]["loss_ratio"], .1)
