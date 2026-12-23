import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probes import pointer_reflection as probe


class PointerReflectionProbeTests(unittest.TestCase):
    def test_shared_prefix_and_observable_inputs(self):
        rows = {s: list(probe._samples(s, 64, 7)) for s in probe.STREAMS}
        ref = rows["returning"]
        for stream in rows.values():
            self.assertEqual(stream[:6], ref[:6])
        self.assertEqual([t for _, _, t in ref[:6]], [501, 502, 503, 504, -1, -1])
        for old, fixed, switched, noise in zip(*(rows[s][6:] for s in probe.STREAMS)):
            self.assertEqual(old[:2], fixed[:2])
            self.assertEqual(old[:2], noise[:2])
            self.assertIn(noise[2], (old[2], fixed[2]))
            self.assertEqual(switched[0][0][:2], old[0][0])
            self.assertEqual(switched[2], switched[0][0][2])
            self.assertNotEqual(switched[2], old[2])

    def test_original_validation_is_separate_from_a_changed_answer(self):
        old = probe.run("returning", False)["summary"]
        self.assertEqual((old["first_recall"], old["first_validation_trial"],
                          old["first_validation_hit"], old["first_correction"]), (15, 23, 23, 24))
        self.assertEqual((old["steps"], old["correct"]), (58, 41))
        fixed = probe.run("constant_target", False)["summary"]
        self.assertIsNotNone(fixed["first_validate_action"])
        self.assertIsNone(fixed["first_validation_hit"])
        self.assertIsNone(fixed["first_correction"])
        self.assertEqual(fixed["first_correct"], 7)
        switched = probe.run("switched", False)["summary"]
        self.assertLess(switched["first_validation_trial"], switched["first_validation_hit"])
        self.assertLess(switched["first_proposal"], switched["first_validation_hit"])

    def test_arms_are_isolated_and_share_one_per_fact_operation_limit(self):
        with patch.object(probe, "_issue", wraps=probe._issue) as issue:
            arms = [probe.run("noise", enabled, steps=17, budget=2) for enabled in (False, True)]
        models = [call.args[0] for call in issue.call_args_list]
        self.assertEqual(len(models), 34)
        self.assertIsNot(models[0], models[17])
        self.assertEqual([e["target"] for e in arms[0]["events"]],
                         [e["target"] for e in arms[1]["events"]])
        for arm in arms:
            for event in arm["events"]:
                actions = event["forecast"] + event["review"]
                self.assertEqual(event["operations"], sum(e["action"] != "stop" for e in actions))
                self.assertLessEqual(event["operations"], 2)
                if arm["reflection"]:
                    self.assertEqual(event["fact"]["loss"], int(not event["correct"]))
                    self.assertEqual(event["fact"]["forecast_events"], len(event["forecast"]))
            self.assertEqual(arm["summary"]["operations"],
                             sum(e["operations"] for e in arm["events"][6:]))
        stopped = probe.run("returning", True, steps=9, budget=0)
        self.assertEqual(stopped["summary"]["operations"], 0)
        self.assertEqual(stopped["summary"]["skipped"], 3)
        self.assertIsNone(stopped["summary"]["first_validation_trial"])

    def test_noise_mean_includes_first_trace_once(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "report.json"
            with patch("builtins.print"), patch.object(probe, "run", wraps=probe.run) as run:
                probe.main(["--output", str(out), "--steps", "12", "--seed", "17", "--noise-seeds", "3"])
            self.assertEqual(run.call_count, 12)
            report = json.loads(out.read_text(encoding="utf-8"))
        summary = report["noise_summary"]
        pairs = summary["pairs"]
        self.assertEqual([r["seed"] for r in pairs], [17, 18, 19])
        for arm in probe.POLICIES:
            self.assertEqual(pairs[0][arm]["correct"], report["noise"][arm]["summary"]["correct"])
        for measure in ("accuracy", "operations"):
            delta = sum(p["reflection"][measure] - p["original"][measure] for p in pairs) / len(pairs)
            self.assertAlmostEqual(summary["mean_per_stream"]["delta"][measure], delta)
