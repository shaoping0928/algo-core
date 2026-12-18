from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import ExperienceTree
from core.arch.frame_store import FrameStore
from core.arch.types import Signal, Transition


def row(step, selected, episode=0, done=False):
    obs = np.array([float(step), 0.])
    return Transition(obs, 0, obs + 1, Signal(done=done), episode=episode, step=step,
                      info={"rule_feedback": {"selected": selected}})


def rule(version=1, **extra):
    return dict(rule_id="learned_1", version=version, term=["add", "x0", "x1"], **extra)


class RuleHistoryIndexTests(unittest.TestCase):
    def test_later_selection_cannot_reorder_ties_before_cutoff(self):
        tree = ExperienceTree()
        tree.append(row(0, {0: rule(), 1: rule()}))
        prefix = tree.recent_rule_uses(limit=1)
        tree.append(row(1, {0: rule()}))
        self.assertEqual(tree.recent_rule_uses(before=1, limit=1), prefix)

    def test_roles_coordinate_version_and_absolute_cutoff(self):
        tree = ExperienceTree(frame_window=1)
        original = row(0, {0: rule(), 1: rule()}, done=True)
        tree.append(original)
        self.assertFalse(tree.append(original))
        original.info["rule_feedback"]["selected"][0]["term"].clear()
        source = ("learned_1", 1)
        tree.append(row(0, {0: rule(2, specialization=dict(source=source)),
                            1: rule(2, recall=dict(source=list(source), source_target=0))},
                        episode=1))
        tree.append(row(1, {1: rule(3, recall=dict(source=source))}, episode=1))
        tree.append(row(2, {0: rule(applied=False)}, episode=1))
        self.assertEqual(tree.rule_frames(0, *source), (3, 0))
        self.assertEqual(tree.rule_frames(0, *source, before=3), (0,))
        self.assertEqual(tree.rule_frames(0, *source, limit=1), (3,))
        self.assertEqual(tree.rule_frames(0, *source, as_source=True), (1,))
        self.assertEqual(tree.rule_frames(1, *source, as_source=True), (2,))
        self.assertEqual(tree.rule_frames(0, "learned_1", 2), (1,))
        self.assertEqual(tree.rule_frames(0, "learned_1", 3), ())
        self.assertEqual(tree.rule_frames(1, *source, before=0), ())
        self.assertEqual(tree.rule_frames(0, *source, limit=0), ())
        self.assertEqual(tree.recent_rule_uses(before=0), [])
        self.assertEqual(tree.recent_rule_uses(limit=0), [])
        self.assertEqual(tree.frames[0].rule_uses[0]["term"], rule()["term"])
        matches = tree.recent_rule_uses()
        self.assertEqual([i for i, _ in matches], [3, 2, 1, 1, 0])
        self.assertEqual(matches[-1][1]["coord"], 1)
        matches[0][1]["term"].clear()
        self.assertEqual(tree.frames[3].rule_uses[0]["term"], rule()["term"])
        self.assertEqual([i for i, _ in tree.recent_rule_uses(before=3, limit=2)], [2, 1])
        donor = ("learned_1", 2)
        tree.append(row(3, {1: rule(4, recall=dict(source=donor, source_target=0))}, episode=1))
        self.assertEqual(tree.rule_frames(0, *donor, as_source=True), (4,))
        self.assertEqual(tree.rule_frames(1, *donor, as_source=True), ())

    def test_queries_do_not_scan_archived_frames(self):
        tree = ExperienceTree(frame_window=1)
        for i in range(68):
            tree.append(row(i, {0: rule(1 if i % 2 else 2)}))
        reads = []
        get = FrameStore.__getitem__

        def counted(frames, index):
            reads.append(index)
            return get(frames, index)

        with patch.object(FrameStore, "__getitem__", counted):
            self.assertEqual(tree.rule_frames(0, "learned_1", 1), tuple(range(67, 3, -2)))
            self.assertEqual(reads, [])
            self.assertEqual([i for i, _ in tree.recent_rule_uses(before=33)], [32, 31])
            self.assertEqual(reads, [32, 31])

    def test_exclude_published_versions_before_limit_and_cold_reads(self):
        tree = ExperienceTree(frame_window=1)
        for i in range(50):
            tree.append(row(i, {0: rule(i + 1)}))
        tree.append(row(50, {1: rule(50)}))
        published = {(0, "learned_1", v) for v in range(3, 51)}
        with patch.object(FrameStore, "__getitem__", autospec=True,
                          side_effect=FrameStore.__getitem__) as read:
            matches = tree.recent_rule_uses(limit=2, exclude=published)
            self.assertEqual([i for i, _ in matches], [50, 1])
            self.assertEqual([call.args[1] for call in read.call_args_list], [50, 1])
            read.reset_mock()
            matches = tree.recent_rule_uses(before=50, limit=1, exclude=iter(published))
            self.assertEqual([i for i, _ in matches], [1])
            read.assert_called_once_with(tree.frames, 1)
            read.reset_mock()
            published.update({(0, "learned_1", 1), (0, "learned_1", 2), (1, "learned_1", 50)})
            self.assertEqual(tree.recent_rule_uses(exclude=published), [])
            read.assert_not_called()

    def test_issue_bound_precedes_deduplication_and_limit(self):
        tree = ExperienceTree(frame_window=1)
        tree.append(row(0, {0: rule(issued_step=6)}))
        tree.append(row(1, {0: rule(issued_step=8), 1: rule(issued_step=8)}))
        tree.append(row(2, {0: rule(issued_step=10)}))
        tree.append(row(3, {0: rule(2, issued_step=11)}))
        tree.append(row(4, {0: rule(3), 1: rule()}))
        with patch.object(FrameStore, "__getitem__", autospec=True,
                          side_effect=FrameStore.__getitem__) as read:
            matches = tree.recent_rule_uses(issued_before=10, limit=2)
            self.assertEqual([(i, use["coord"]) for i, use in matches], [(1, 1), (1, 0)])
            read.assert_called_once_with(tree.frames, 1)
        matches = tree.recent_rule_uses(before=1, issued_before=10, limit=1)
        self.assertEqual([i for i, _ in matches], [0])
        self.assertEqual(tree.recent_rule_uses(issued_before=6), [])
        self.assertEqual(tree.recent_rule_uses(limit=1)[0][0], 4)

    def test_mixed_checkpoint_legacy_hits_and_detached_restoration(self):
        tree = ExperienceTree(frame_window=1)
        tree.append(row(0, {}))
        legacy = dict(rule_id="learned_1", version=1)
        tree.append(row(1, {0: legacy, 1: rule()}))
        tree.append(row(2, {0: rule(), 1: legacy}))
        tree.append(row(3, {0: legacy, 1: rule(2, specialization=dict(source=["learned_1", 1]))}))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "tree.json"
            tree.save(path)
            state = json.loads(path.read_text(encoding="utf8"))
            self.assertNotIn("_rule_index", state)
            del state["frames"][0]["rule_uses"]
            path.write_text(json.dumps(state), encoding="utf8")
            restored = ExperienceTree.load(path)
        for clone in (restored, deepcopy(tree)):
            self.assertEqual(clone.rule_frames(0, "learned_1", 1), (3, 2, 1))
            self.assertEqual(clone.rule_frames(1, "learned_1", 1, as_source=True), (3,))
            self.assertEqual([i for i, _ in clone.recent_rule_uses()], [3, 2, 1])
            clone.append(row(4, {0: rule()}))
            self.assertEqual([i for i, _ in clone.recent_rule_uses()], [4, 3, 1])
            self.assertEqual([i for i, _ in clone.recent_rule_uses(before=4)], [3, 2, 1])
        self.assertEqual(tree.rule_frames(0, "learned_1", 1), (3, 2, 1))
