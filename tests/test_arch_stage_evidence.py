import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from core.arch import ExperienceTree, Signal, StageBridge
from core.arch.stage_bridge import StageMacroEdge
from core.arch.types import Transition


def bridge_with_evidence():
    b = StageBridge(min_cut_gap=1, return_horizon=2)
    b._obs_dim = b._ext_dim = 2
    b._medians = np.array([.5, .5])
    b.admitted = {"jump_0": 1.}
    b._jump_thresholds = np.array([.5, .5])
    b._stage_edges["start"] = [
        StageMacroEdge("start", "jump_0", 0, .5, True, 4., .5, 5)]
    for _ in range(3):
        b.begin_episode()
        b.record_decision(np.zeros(2), 1, {1: np.ones(2)})
        b.observe_step(np.zeros(2), np.ones(2), Signal(dopamine=1), False, action=1)
    b.begin_episode()
    return b


class EvidenceTests(unittest.TestCase):
    def test_route_isolation_and_reuse(self):
        b = bridge_with_evidence()
        d = b.demand
        original = b.return_key()
        self.assertEqual(b.factor_evidence(d).support, 3)
        self.assertGreater(b._credit_weight(d), 0)
        self.assertIn(original, b.passage_credit)
        b._jump_thresholds[1] = .9  # Not an admitted cut.
        self.assertEqual(b.return_key(), original)
        for altered in (replace(d, threshold=.6), replace(d, above=False),
                        replace(d, magnitude=True)):
            self.assertIsNone(b.factor_evidence(altered))
            self.assertEqual(b._credit_weight(altered), 0)
        b._current_stage = "other"
        self.assertIsNone(b.factor_evidence(replace(d, source_stage="other")))
        b.begin_episode()
        b.admitted["jump_1"] = 1.
        self.assertEqual(b._credit_weight(d), 0)
        self.assertNotIn(b.return_key(), b.passage_credit)
        b.split_credit = True
        self.assertEqual(b._credit_weight(d), 0)
        del b.admitted["jump_1"]
        self.assertGreater(b._credit_weight(d), 0)

    def test_projection_depends_only_on_used_column(self):
        b = bridge_with_evidence()
        b._lead_proj = np.eye(2)
        d = replace(b.demand, factor_id=2)
        original = b.return_key(d)
        b._lead_proj[0, 1] += .25
        self.assertEqual(b.return_key(d), original)
        b._lead_proj[1, 0] += .25
        self.assertNotEqual(b.return_key(d), original)

    def test_reject_changed_plan_before_settlement(self):
        b = bridge_with_evidence()
        b.record_decision(np.zeros(2), 1, {1: np.ones(2)})
        b.demand = replace(b.demand, threshold=.6)
        with self.assertRaises(ValueError):
            b.observe_step(np.zeros(2), np.ones(2), Signal(), False, action=1)
        self.assertEqual(b.settlements, 3)

    def test_evaluation_and_checkpoint_preserve_witness(self):
        b = bridge_with_evidence()
        b.record_decision(np.zeros(2), 1, {1: np.ones(2)})
        b.observe_step(np.zeros(2), np.array([.2, 0.]), Signal(), False, action=1)
        with b.evaluation():
            b.begin_episode()
            b.observe_step(np.zeros(2), np.ones(2), Signal(), False)
            self.assertIsNone(b.last_settlement)
        b.observe_step(np.array([.2, 0.]), np.ones(2), Signal(), False, action=0)
        saved = b.last_settlement
        self.assertEqual((saved["witness_step"], saved["observed_step"], saved["action"]), (0, 1, 1))
        tree = ExperienceTree()
        kwargs = dict(schema=b.cut_schema(), demand="jump_0", factor=0)
        tree.append(Transition(np.zeros(2), 1, np.array([.2, 0.]), Signal(), episode=0, step=0), **kwargs)
        row = Transition(np.array([.2, 0.]), 0, np.ones(2), Signal(), episode=0, step=1)
        with self.assertRaises(ValueError):
            tree.append(row, cut="jump_0", settlement=dict(saved, action=0), **kwargs)
        tree.append(row, cut="jump_0", settlement=saved, **kwargs)
        self.assertFalse(tree.append(row, cut="jump_0", settlement=saved, **kwargs))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.json"
            tree.save(path)
            self.assertEqual(ExperienceTree.load(path).passages[0].settlement, saved)
            data = json.loads(path.read_text())
            del data["passages"][0]["settlement"]
            path.write_text(json.dumps(data))
            self.assertIsNone(ExperienceTree.load(path).passages[0].settlement)

