import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.arch.pointer_search import PointerSearchConfig
from probes import mechanism_diag_l1_binding as binding
from probes import pointer_search_crosswoz_bridge as bridge


class PointerBridgeDiagnosticsTests(unittest.TestCase):
    def test_queries_share_the_full_visible_prefix_and_exclude_the_answer(self):
        for level in "abcd":
            args = (level, binding.SEEN_E, binding.SEEN_V, 5, 1)
            stream, positions, single = binding.build(*args)
            self.assertEqual(single, binding.build_with_intro(*args))
            for p, (records, ctx, answer) in zip(positions, single, strict=True):
                self.assertEqual(ctx, tuple(stream[p + 1 - len(ctx):p + 1]))
                self.assertEqual(answer, stream[p + 1])
                self.assertEqual(ctx[-1], binding.ids["="])
                if level == "c":
                    intro, entity, end, query, attr, _ = ctx
                    self.assertEqual((intro, end, query), tuple(binding.ids[t] for t in ("intro", ";", "?")))
                    matches = [rec[3] for rec in records if rec[:2] == [entity, attr]]
                    self.assertEqual(matches, [answer])
                else:
                    self.assertEqual(ctx[0], binding.ids["?"])

    def test_fires_changes_and_gains_are_distinct(self):
        # In order: rescued, agreed, harmed, both wrong, baseline fallback.
        report = bridge.run_arm(
            "metrics", PointerSearchConfig(max_hops=1), ["aX\naX"] * 3,
            ["aX\naX", "bY\nbY", "cX\ncY", "dZ\ndW", "e\nfY"],
            lambda ctx: "Y", {"Y": 0, "X": 150},
        )
        st = report["all"]
        self.assertEqual((st["positions"], st["baseline_hits"], st["final_hits"]), (5, 3, 3))
        self.assertEqual((st["fires"], st["changes"], st["rescued"], st["harmed"]), (4, 3, 1, 1))
        self.assertEqual(st["net"], 0)
        self.assertEqual(report["rare"]["positions"], 2)
        self.assertEqual(report["rare"]["net"], 1)
        self.assertEqual(report["common"]["net"], -1)
        self.assertEqual(st["positions_net_by_dialogue"], [[1, d] for d in (1, 0, -1, 0, 0)])
        self.assertEqual(sum(v["net_when_selected"] for v in report["verified_rules"]), st["net"])

    def test_paired_interval_uses_dialogues_not_independent_positions(self):
        self.assertIsNone(bridge.paired_interval([(0, 0), (4, 1)]))
        self.assertEqual(bridge.paired_interval([(4, 1), (8, 2)]), [25., 25.])
        self.assertEqual(bridge.paired_interval([(100, 100), (100, -100)]), [-100., 100.])

    def test_arbitration_requires_a_real_disagreement(self):
        # The one- and two-step paths disagree in the first case and agree in the second.
        for enabled in (False, True):
            cfg = PointerSearchConfig(max_hops=1, reliability_arbitration=enabled)
            report = bridge.run_arm(
                "votes", cfg, ["aX\naX"] * 8 + ["aBX\naX"] * 3,
                ["aBX\naX", "aXX\naX"], lambda ctx: "Z", {},
            )
            st = report["all"]
            self.assertEqual(st["conflicts"], 1)
            self.assertEqual(st["arbitrations"], int(enabled))
            self.assertEqual(st["arbitrated"], int(enabled))
            self.assertEqual(st["final_hits"], 1 + int(enabled))

    def test_single_arm_reads_only_requested_dev_slice(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bridge, "DLG_DIR", Path(tmp)):
            for split, docs in (("train", ["X"]), ("dev", ["A\nBY", "B\nCX", "C\nDY"])):
                path = Path(tmp) / f"crosswoz_{split}.jsonl"
                path.write_text("".join(json.dumps({"text": t}) + "\n" for t in docs), encoding="utf-8")
            output = Path(tmp) / "slice.json"
            with patch("builtins.print"):
                bridge.main(["--arm", "all_on", "--dev-start", "1", "--dev-count", "1", "--output", str(output)])
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(list(report), ["all_on"])
            self.assertEqual(report["all_on"]["dev_slice"], [1, 2])
            self.assertEqual(report["all_on"]["all"]["baseline_hits"], 1)
            self.assertEqual(report["all_on"]["eval_positions"], 1)
