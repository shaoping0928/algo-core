"""Tiny fixtures only. The comparison never reads a real split in these tests."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probes import pointer_birth_comparison as probe


class PointerBirthComparisonTests(unittest.TestCase):
    def test_optional_ablations_keep_identical_search_and_evaluation(self):
        configs = probe.arm_configs(ablate=True)
        for name, disabled in (("search_history", "reserve"), ("search_reserve", "history")):
            full = configs["discovery"]
            option = replace(full.discovery, **{disabled: 0})
            self.assertEqual(configs[name], replace(full, discovery=option))

    def test_first_proposal_gets_no_trial_or_verification(self):
        cfg = replace(probe.bridge.arm_configs()["all_on"], evaluation="incremental")
        _, first = probe.fit_with_births(cfg, ["aX\naX"], lambda _: "Y")
        self.assertEqual((first["unique_entered"], first["trials"], first["unique_verified"]), (1, 0, 0))
        _, train = probe.fit_with_births(cfg, ["aX\naX", "aX\naZ"], lambda _: "Y")
        self.assertEqual((train["errors"], train["visible_errors"]), (2, 1))
        self.assertEqual((train["proposed_steps"], train["unique_entered"]), (1, 1))
        self.assertEqual((train["trials"], train["unique_trialled"]), (1, 1))
        self.assertEqual(train["unique_verified"], 0)

    def test_reentry_from_archive_is_not_a_new_identity(self):
        cfg = replace(probe.bridge.arm_configs()["all_on"], evaluation="incremental")
        with patch.object(probe, "MAX_RULES", 1):
            _, train = probe.fit_with_births(cfg, ["aX\naX", "a?X\naX", "aX\naX"], lambda _: "Y")
        self.assertEqual((train["entries"], train["unique_entered"], train["reentries"]), (3, 2, 1))

    def test_reserve_trial_is_neither_a_resident_nor_another_proposal(self):
        cfg = probe.arm_configs()["discovery"]
        docs = ["aX\naX"] * 6 + ["Wb\nbW"] * 2
        with patch.object(probe, "MAX_RULES", 1):
            _, train = probe.fit_with_births(cfg, docs, lambda _: "N")
        self.assertEqual((train["proposals"], train["unique_entered"]), (2, 1))
        self.assertEqual((train["unique_trialled"], train["unique_reserve_only_trialled"]), (2, 1))
        self.assertEqual(train["reserve_trials"], train["discovery_stats"]["reserve_trials"])

    def test_real_training_order_and_frozen_replay_match_bridge(self):
        cfg = replace(probe.bridge.arm_configs()["all_on"], evaluation="incremental")
        args = ("incremental", cfg, ["aX\naX"] * 10, ["bX\nbX", "cX\ncY"], lambda _: "Y", {})
        arm = probe.run_arm(*args)
        original = probe.bridge.run_arm(*args)
        for key, value in original.items():
            if key != "elapsed_sec":
                self.assertEqual(arm[key], value)
        rule, = arm["train"]["admitted_paths"]
        self.assertEqual((rule["entered"], rule["trialled"], rule["verified"]), (1, 2, 5))
        self.assertEqual((arm["all"]["rescued"], arm["all"]["harmed"]), (1, 1))

    def test_dev_only_and_matched_budgets(self):
        train = ["aY"] * 2500 + ["unused"] + ["aX\naX"] * 40
        dev = ["unused", "bX\nbX", "cX\ncX"]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "births.json"
            with (patch.object(probe, "_read", side_effect=lambda split, a, b:
                               {"train": train, "dev": dev}[split][a:b]),
                  patch("builtins.print")):
                probe.main(["--train-start", "2501", "--dev-start", "1",
                            "--dev-count", "2", "--output", str(out)])
            report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["train_slice"], [2501, 2541])
        self.assertEqual(report["dev_slice"], [1, 3])
        arms = report["arms"]
        self.assertEqual(set(arms), {"incremental", "search_only", "discovery"})
        for arm in arms.values():
            self.assertEqual(arm["train"]["positions"], 40)
            self.assertEqual(arm["all"]["positions"], 2)
            self.assertEqual(arm["config"]["evaluation"], "incremental")
            self.assertEqual(arm["train"]["admitted_rule_count"], arm["admitted_rule_count"])
            self.assertEqual(arm["config"] | {"discovery": None}, arms["incremental"]["config"])
        for key in ("history", "reserve"):
            self.assertEqual(arms["search_only"]["config"]["discovery"][key], 0)
        self.assertEqual(report["discovery_vs_search_only"]["all"]["positions"], 2)
