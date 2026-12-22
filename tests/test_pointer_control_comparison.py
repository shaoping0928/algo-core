"""Causal fixtures for the operation-policy probe. No external data needed."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probes import pointer_control_comparison as probe


class PointerControlComparisonTests(unittest.TestCase):
    def test_veto_attribution_excludes_budget_and_read_feedback(self):
        from core.arch.internal_control import InternalControlConfig

        policy = probe.InternalControl(InternalControlConfig())
        plan = policy.plan(True)
        plan.choose(policy, ("recall",), (0, 1))
        plan.finish(1, 1)
        plan.choose(policy, ("search",), (1, 1, 0))
        plan.finish(1, 1)
        origin = plan.origin("search")
        policy = policy.settle(plan, 0, (), {})
        plan = policy.plan(True)
        plan.choose(policy, ("recall",), (0, 1))
        plan.finish(1, 1)
        policy = policy.settle(plan, -1, (origin,), {})
        plan = policy.plan(True)
        self.assertIsNone(plan.choose(policy, ("search",), origin.context))
        veto = probe._credit_veto(policy, plan.events)
        self.assertLess(veto["score"], 0)
        self.assertGreater(veto["without_credit"], 0)
        self.assertIsNone(probe._credit_veto(policy, [replace(plan.events[-1], reason="budget")]))
        plan = policy.plan(True)
        self.assertIsNone(plan.choose(policy, ("recall",), (0, 1)))
        self.assertIsNone(probe._credit_veto(policy, plan.events))

    def test_zero_budget_skips_actual_memory_reads(self):
        cfg = probe.arm_configs()["control"]
        disabled = replace(cfg.discovery.control, budget=0)
        cfg = replace(cfg, discovery=replace(cfg.discovery, control=disabled))
        arm = probe.run_arm("zero", cfg, ["aX\naX"] * 2, ["bX\nbX"], lambda _: "N", {})
        self.assertEqual(arm["train"]["internal_stats"]["stop_budget"], 2)
        for reads in (arm["train"], arm["dev_reads"]):
            self.assertEqual((reads["focus_reads"], reads["attempts"]), (0, 0))

    def test_forecast_counts_exclude_discovery_and_holdout_updates(self):
        cfg = probe.birth.arm_configs()["discovery"]
        args = ("discovery", cfg, ["aX\naX"] * 6 + ["Wb\nbW"] * 2,
                ["bX\nbX", "cX\ncY"], lambda _: "N", {})
        original = probe.ps._Snapshot.resolve
        with patch.object(probe, "MAX_RULES", 1), patch.object(probe, "TRACE_STEPS", (1, 6)):
            arm = probe.run_arm(*args)
        self.assertIs(probe.ps._Snapshot.resolve, original)
        train = arm["train"]
        self.assertEqual((train["focus_reads"], train["resident_attempts"],
                          train["reserve_attempts"], train["reserve_trials"]), (8, 7, 1, 1))
        self.assertGreater(train["discovery_stats"]["screen_checks"], 0)
        self.assertEqual(arm["trace"][1]["issued"]["reads"]["attempts"], 0)
        self.assertEqual(arm["trace"][6]["gain"], 1)
        self.assertEqual(arm["dev_reads"]["focus_reads"], 2)
        self.assertEqual(arm["dev_reads"]["reserve_attempts"], 0)

        def mutate(_name, ctrl, *_):
            ctrl.rules.discovery_state.stats["unexpected"] += 1
            return {}

        with patch.object(probe.birth.bridge, "evaluate_arm", side_effect=mutate):
            with self.assertRaisesRegex(RuntimeError, "Frozen evaluation changed"):
                probe.run_arm(*args)

    def _run_cli(self, *options):
        docs = {"train": ["aYY"] * 2500 + ["aX\naX"] * 40, "dev": ["bX\nbX", "cX\ncY"]}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "report.json"
            with (patch.object(probe, "_read", side_effect=lambda split, a, b: docs[split][a:b]),
                  patch.object(probe, "TRACE_STEPS", (1, 6)), patch("builtins.print")):
                probe.main(["--steps", "8", "--dev-count", "2", "--output", str(out), *options])
            report = json.loads(out.read_text(encoding="utf-8"))
        return docs, report

    def test_fixed_only_overrides_operation_estimates(self):
        original = probe.InternalControl.estimate
        _, report = self._run_cli("--fixed")
        self.assertIs(probe.InternalControl.estimate, original)
        arms = report["arms"]
        fixed = arms["fixed"]
        self.assertEqual(fixed["config"], arms["immediate"]["config"])
        self.assertTrue(fixed["frozen"])
        self.assertEqual(fixed["dev_reads"]["focus_reads"], 2)
        self.assertEqual(fixed["train"]["internal_stats"].get("stop_yield", 0), 0)
        event = fixed["trace"]["1"]["issued"]["events"][0]
        self.assertEqual(event["scores"], [["recall", 1.0], ["stop", 0.0]])
        self.assertNotEqual(arms["immediate"]["trace"]["1"]["issued"]["events"][0], event)
        self.assertEqual(report["control_vs_fixed"], probe.paired_delta(arms["control"], fixed))

    def test_separate_read_value_is_opt_in_and_keeps_the_full_observation(self):
        _, report = self._run_cli("--separate")
        arms = report["arms"]
        for name in ("separate", "control"):
            arm = arms[name]
            self.assertEqual(arm["config"]["discovery"]["control"]["separate_read_value"],
                             name == "separate")
            train = arm["train"]
            self.assertEqual(sum(r["prediction_gain"] for r in train["read_outcomes"]), train["net"])
        self.assertEqual(report["separate_vs_control"],
                         probe.paired_delta(arms["separate"], arms["control"]))

    def test_matched_cli_and_unsettled_replays(self):
        docs, report = self._run_cli()
        arms = report["arms"]
        self.assertEqual(set(arms), {"discovery", "immediate", "control"})
        self.assertEqual(report["control_vs_immediate"]["all"]["positions"], 2)
        self.assertEqual((arms["discovery"]["all"]["rescued"], arms["discovery"]["all"]["harmed"]),
                         (1, 1))
        for name, arm in arms.items():
            self.assertTrue(arm["frozen"])
            self.assertEqual(arm["train"]["positions"], 8)
            if name == "discovery":
                continue
            self.assertEqual(arm["config"]["discovery"]["control"]["delayed"], name == "control")
            self.assertTrue(arm["trace"]["1"]["issued"]["events"])
            self.assertEqual(arm["train"]["internal_stats"]["gain"], arm["train"]["net"])
            self.assertEqual(arm["train"]["internal_stats"]["recall"], arm["train"]["focus_reads"])
            self.assertEqual(arm["trace"]["1"]["cold_policy"], arm["trace"]["1"]["issued"])
            self.assertIn("updated_policy", arm["trace"]["6"])
            pred, rank = probe.birth.bridge.build_ngram_baseline(docs["train"][:2500])
            plain = probe.run_arm(name, probe.arm_configs()[name], docs["train"][2500:],
                                  docs["dev"], pred, rank, steps=8)
            train = json.loads(json.dumps(plain["train"]))
            self.assertEqual(train | {"elapsed_sec": 0}, arm["train"] | {"elapsed_sec": 0})
            self.assertEqual(plain["all"], arm["all"])
