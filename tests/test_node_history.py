"""Forecast history is a derived index. Only the committed frame owns the evidence."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import ExperienceTree
from core.arch.frame_store import FrameStore
from core.arch.types import Signal, Transition


def row(step, after=(1., 2., 3.), *, episode=0, done=False, **feedback):
    return Transition(np.zeros(len(after)), 0, np.array(after), Signal(done=done),
                      episode=episode, step=step, info={"rule_feedback": feedback})


class NodeHistoryTests(unittest.TestCase):
    def test_research_spans_keep_correct_controls_and_skip_unissued_frames(self):
        tree = ExperienceTree(frame_window=1)
        history = tree.enable_node_history([8, 8, 9], capacity=8)
        for step, value in enumerate((2., 1., None, 1., 0., 1.)):
            tree.append(row(step), prediction=None if value is None else [value, 2., 3.])
        with patch.object(FrameStore, "__getitem__", side_effect=AssertionError("read a frame")):
            self.assertEqual(history.research_window(0, 2, 8), (5, 4, 3, 1, 0))
            self.assertEqual(history.research_window(0, 2, 3), (5, 4, 3))
            self.assertEqual(history.research_window(1, 2, 8), ())
        tree.append(row(6), prediction=[1., 2., 3.])
        self.assertEqual(history.research_window(0, 2, 8), ())

    def test_default_off_and_late_binding_of_cold_frames(self):
        tree = ExperienceTree(frame_window=1)
        tree.append(row(0), prediction=[1., 3., 2.])
        tree.append(row(1))
        self.assertIsNone(tree.node_history)
        with self.assertRaises(RuntimeError):
            tree.node_evidence(0, 0)
        layout = np.array([41, 42, 41])
        history = tree.enable_node_history(layout)
        layout[:] = 7
        self.assertEqual(history.node_ids, (41, 42, 41))
        self.assertEqual(history.addresses(41, sign=0), (0,))
        self.assertIsNone(tree.node_evidence(1, 1))
        self.assertEqual(tree.node_evidence(0, 1).residual, -1.)
        self.assertEqual(history.addresses(41, coord=1), ())
        self.assertEqual(history.addresses(7), ())

    def test_signs_merge_repeated_ids_before_limiting_without_cold_reads(self):
        tree = ExperienceTree(frame_window=1)
        history = tree.enable_node_history([8, 8, 9], capacity=3)
        tree.append(row(0, done=True), prediction=[4., 4., 4.])
        tree.append(row(0, episode=2), prediction=[1., 0., 0.])
        tree.append(row(1, episode=2), prediction=[0., 3., 0.])
        self.assertFalse(tree.append(row(1, episode=2), prediction=[8., 8., 8.]))
        tree.append(row(2, episode=2))
        tree.append(row(3, episode=2), prediction=[0., 0., 3.])
        with patch.object(FrameStore, "__getitem__", side_effect=AssertionError("read a frame")):
            self.assertEqual(history.addresses(8), (4, 2, 1))
            self.assertEqual(history.addresses(8, sign=1, limit=2), (4, 2))
            self.assertEqual(history.addresses(8, sign=1, before=4), (2, 1))
            self.assertEqual(history.addresses(8, sign=1, coord=1), (4, 1))
            self.assertEqual(history.addresses(8, sign=-1), (2,))
            self.assertEqual(history.addresses(8, sign=0), (1,))
            self.assertEqual(history.addresses(9, sign=0), (4,))
            self.assertEqual(history.addresses(8, before=1), ())
            self.assertEqual(history.addresses(8, limit=0), ())
        # Address eviction never removes the underlying fact.
        self.assertEqual(tree.node_evidence(0, 0).residual, -3.)

    def test_roles_use_actual_issued_forecast_and_frozen_rule_identity(self):
        tree = ExperienceTree(frame_window=1)
        tree.enable_node_history([41, 41, 42])
        selected = {
            0: dict(rule_id="a", version=1, applied=True, prediction=1.),
            1: dict(rule_id="b", version=2, applied=False, prediction=2.),
            2: dict(rule_id="old", version=3),
        }
        tree.append(row(0, selected=selected), prediction=[1., 5., 0.])
        selected[1]["rule_id"] = "changed"
        tree.append(row(1))
        self.assertEqual(tree.node_evidence(0, 0).applied_rules, (("a", 1),))
        evidence = tree.node_evidence(0, 1)
        self.assertEqual((evidence.index, evidence.coord, evidence.node_id), (0, 1, 41))
        self.assertEqual((evidence.predicted, evidence.actual, evidence.residual), (5., 2., -3.))
        self.assertEqual(evidence.applied_rules, ())
        self.assertEqual(evidence.shadow_rules, (("b", 2),))
        self.assertEqual(tree.node_evidence(0, 2).unknown_rules, (("old", 3),))
        with self.assertRaises(FrozenInstanceError):
            evidence.residual = 0.

    def test_checkpoint_rebuilds_only_addresses_and_keeps_ensemble_distinct(self):
        tree = ExperienceTree(frame_window=1)
        tree.enable_node_history([1, 1, 2], capacity=2)
        votes = [dict(rule_id="a", version=3), dict(rule_id="b", version=2)]
        tree.append(row(0, ensembles={1: dict(applied=False, votes=votes)}),
                    prediction=[0., 3., 3.])
        votes.clear()
        tree.append(row(1), prediction=[0., 1., 5.])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tree.json"
            tree.save(path)
            state = json.loads(path.read_text(encoding="utf8"))
            self.assertEqual(state["node_history"], {"node_ids": [1, 1, 2], "capacity": 2})
            restored = ExperienceTree.load(path)
            del state["node_history"]
            path.write_text(json.dumps(state), encoding="utf8")
            legacy = ExperienceTree.load(path)
        self.assertIsNone(legacy.node_history)
        legacy.enable_node_history([1, 1, 2], capacity=2)
        for clone in (deepcopy(tree), restored, legacy):
            self.assertEqual(clone.node_history.addresses(1, coord=1, sign=-1), (0,))
            self.assertEqual(clone.node_evidence(0, 1).shadow_rules, (("a", 3), ("b", 2)))
            self.assertEqual(clone.rule_frames(1, "a", 3), ())
            self.assertEqual(clone.recent_rule_uses(), [])
            clone.append(row(2), prediction=[2., 2., 2.])
            self.assertEqual(clone.node_history.addresses(1), (2, 1))
        self.assertEqual(tree.node_history.addresses(1), (1, 0))

    def test_validation_precedes_mutation_and_bad_ids_do_not_rebind(self):
        tree = ExperienceTree(frame_window=1)
        for ids in ([], [True], [0.1], [-1]):
            with self.assertRaises(ValueError):
                tree.enable_node_history(ids)
        with self.assertRaises(ValueError):
            tree.enable_node_history([2], capacity=0)
        history = tree.enable_node_history([1, 1, 2])
        for bad_row, predicted in ((row(0, [1]), [1.]), (row(0), [0., np.nan, 0.]),
                                   (row(0, [1., np.inf, 3.]), None)):
            with self.assertRaises(ValueError):
                tree.append(bad_row, prediction=predicted)
            self.assertFalse(tree.frames or tree.episodes or tree.passages or history.addresses(1))
        tree.append(row(0), prediction=[1., 1., 1.])
        with self.assertRaises(ValueError):
            tree.enable_node_history([1, 2, 3])
        for kwargs in (dict(sign=2), dict(sign=True), dict(before=1.2), dict(limit=-1)):
            with self.assertRaises(ValueError):
                history.addresses(1, **kwargs)
        for i, c in ((-1, 1), (1, 1), (0, -1), (0, 3)):
            with self.assertRaises(IndexError):
                tree.node_evidence(i, c)
        self.assertIs(tree.node_history, history)
        self.assertEqual(history.addresses(1), (0,))
