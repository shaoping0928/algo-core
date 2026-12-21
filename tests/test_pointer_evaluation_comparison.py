import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probes import pointer_evaluation_comparison as probe


class PointerEvaluationComparisonTests(unittest.TestCase):
    @staticmethod
    def _write_splits(tmp, train, dev):
        for split, docs in (("train", train), ("dev", dev)):
            path = Path(tmp) / f"crosswoz_{split}.jsonl"
            path.write_text("".join(json.dumps({"text": t}) + "\n" for t in docs), encoding="utf-8")

    def test_difference_is_paired_by_dialogue_before_bootstrap(self):
        def arm(rows):
            baseline_hits = 3
            stats = {
                "positions": 12, "baseline_hits": baseline_hits,
                "final_hits": baseline_hits + sum(d for _, d in rows),
                "positions_net_by_dialogue": rows,
            }
            return dict.fromkeys(("all", "rare", "common"), stats)

        old = arm([(4, 2), (8, -1)])
        new = arm([(4, 3), (8, 1)])
        diff = probe.paired_delta(new, old)["all"]
        self.assertEqual(diff["net"], 3)
        self.assertEqual(diff["top1_delta_pp"], 25.)
        self.assertEqual(diff["top1_delta_ci95_pp"], [25., 25.])
        with self.assertRaisesRegex(ValueError, "Unaligned"):
            probe.paired_delta(arm([(8, 1), (4, 3)]), old)

    def test_same_slices_and_budget_for_all_three_policies(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(probe.bridge, "DLG_DIR", Path(tmp)):
            train = ["aY"] * 2500 + ["unused"] + ["aX\naX"] * 40
            dev = ["unused", "bY\nbY", "cY\ncY"]
            self._write_splits(tmp, train, dev)
            out = Path(tmp) / "comparison.json"
            with patch.object(probe.bridge, "run_arm", wraps=probe.bridge.run_arm) as run, patch("builtins.print"):
                probe.main(["--train-start", "2501", "--dev-start", "1", "--dev-count", "2", "--output", str(out)])
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["train_slice"], [2501, 2541])
            self.assertEqual(report["dev_slice"], [1, 3])
            self.assertEqual(list(report["arms"]), ["individual", "incremental", "conditional"])
            self.assertEqual(run.call_count, 3)
            for call in run.call_args_list:
                name, cfg, tr, ev, pred, rank = call.args
                self.assertEqual(cfg.evaluation, name)
                self.assertEqual(call.kwargs["max_rules"], 48)
                self.assertEqual(tr, train[2501:])
                self.assertEqual(ev, dev[1:])
                self.assertIs(pred, run.call_args_list[0].args[4])
                self.assertEqual(set(rank), {"a", "Y"})
            self.assertIsNone(report["vs_individual"]["incremental"]["rare"]["top1_delta_pp"])

    def test_fixed_pool_fits_once_and_only_changes_review(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(probe.bridge, "DLG_DIR", Path(tmp)):
            self._write_splits(tmp, ["aY"] * 2500 + ["aX\naX"] * 40, ["bZ\nbZ", "cZ\ncZ"])
            out = Path(tmp) / "comparison.json"
            with (patch.object(probe.bridge, "fit_arm", wraps=probe.bridge.fit_arm) as fit,
                  patch.object(probe.bridge, "evaluate_arm", wraps=probe.bridge.evaluate_arm) as replay,
                  patch("builtins.print")):
                probe.main(["--fixed", "--dev-count", "2", "--output", str(out)])
            fit.assert_called_once()
            self.assertEqual(fit.call_args.args[0].evaluation, "conditional")
            self.assertEqual(replay.call_count, 4)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["fixed_pool"])
            arms = report["arms"]
            self.assertEqual(list(arms), ["individual", "paired", "incremental", "conditional"])
            original = replay.call_args_list[0].args[1].rules.evidence
            for call in replay.call_args_list:
                mode, ctrl = call.args[:2]
                self.assertEqual(ctrl.rules.config.evaluation, mode)
                self.assertEqual(ctrl.rules.evidence, original)
                self.assertEqual(arms[mode]["verified_count"], 1)
                self.assertEqual(arms[mode]["admitted_rule_count"], 1)
                self.assertEqual(arms[mode]["usage_admitted_count"], int(mode != "individual"))
                self.assertEqual(arms[mode]["all"]["net"], 2)
            self.assertEqual(report["vs_paired"]["conditional"]["all"]["net"], 0)

    def test_reject_overlap_with_ngram_fit(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            probe.main(["--train-start", "2499"])
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            probe.main(["--eval-split", "train", "--dev-start", "2539"])

    def test_same_pool_can_have_different_knowledge_eligibility(self):
        cfg = replace(probe.bridge.arm_configs()["all_on"], evaluation="conditional")
        # The first failure proposes a rule. Later successes all match the baseline.
        train = ["aX\naX"] + ["aY\naY"] * 8
        pred, rank = probe.bridge.build_ngram_baseline(["aY"])
        ctrl, conflicts = probe.bridge.fit_arm(cfg, train, pred)
        for mode, count in (("conditional", 1), ("individual", 0)):
            ctrl.rules.config = replace(cfg, evaluation=mode)
            report = probe.bridge.evaluate_arm(mode, ctrl, conflicts, ["aZ\naZ"], pred, rank)
            self.assertEqual(report["candidates"], 1)
            self.assertEqual(report["verified_count"], count)
            self.assertEqual(report["admitted_rule_count"], 0)
