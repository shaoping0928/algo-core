"""Re-segmented passages must resolve to their own past, across schema changes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from core.arch import Signal, StageBridge, Transition
from core.arch.concepts import ConceptGraph
from core.arch.experience_tree import ExperienceTree
from core.arch.stage_memory import build_passage_memory
from probes.check_stage_concepts import score_view


def rebuild(bridge, grouped):
    ids = tuple(range(bridge._obs_dim))
    traj = bridge._gated_trajectories(bridge._build_trajectories(grouped, ids))
    return build_passage_memory(traj, bridge.admitted, ids)


class StageRecallTests(unittest.TestCase):
    def setUp(self):
        self.tree = ExperienceTree()
        self.bridge = StageBridge(min_cut_gap=2)
        self.bridge._obs_dim = self.bridge._ext_dim = 2
        self.bridge._jump_thresholds = np.array([1.5, 1e6])
        self.bridge.admitted = {"jump_0": 1., "done": 1.}
        for ep in (4, 9):
            obs = [np.array([5. * (i > 4), i]) for i in range(8)]
            self.rows = []
            for i in range(7):
                row = Transition(obs[i], 0, obs[i+1], Signal(done=i == 6), ep, i)
                self.tree.append(row, cut="old" if i == 2 else None, schema="old")
                self.rows.append(row)

    def test_new_boundary_across_recorded_cut_and_truncated_start(self):
        memory = rebuild(self.bridge, {9: self.rows[1:]})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "memory.json"
            self.tree.save(path)
            tree = ExperienceTree.load(path)
        self.assertEqual(memory.frame_indices(tree, 0), range(8, 12))
        self.assertEqual(memory.frame_indices(tree, 1), range(12, 14))
        data = memory.recall(tree, 0, (1, 0))
        np.testing.assert_array_equal(data, [[1, 0], [2, 0], [3, 0], [4, 0]])
        data[0, 0] = -1
        self.assertEqual(tree.frames[8].before[1], 1)
        self.assertEqual(tree.concept_input(7, True)[2:], [0., 0.])
        self.assertEqual(tree.concept_input(12, True)[2:], [0., 4.])
        for col in (-1, 2):
            with self.assertRaises(ValueError):
                memory.recall(tree, 0, (col,))

    def test_no_inferred_positions_for_missing_data(self):
        memory = rebuild(self.bridge, {9: self.rows[1:3] + self.rows[4:]})
        with self.assertRaises(ValueError):
            memory.frame_indices(self.tree, 0)
        with self.assertRaises(KeyError):
            self.tree.frame_range(5, 0, 1)
        for bounds in ((-1, 2), (2, 2), (0, 8)):
            with self.assertRaises(ValueError):
                self.tree.frame_range(4, *bounds)

    def test_history_only_signal_wins_without_action_or_reward(self):
        tree = ExperienceTree()
        b = StageBridge()
        b._obs_dim = b._ext_dim = b._condition_width = 3
        b._jump_thresholds = np.array([10., 2., 2.])
        b.admitted = {"jump_1": 1., "jump_2": 1., "done": 1.}
        grouped = {}
        for ep in range(40):
            a, c = ep % 2, ep // 2 % 2
            after = [c, 5. * (a != c), 5. * (a == c)]
            obs = np.array([[a, 0, 0], [c, 0, 0], after, after])
            grouped[ep] = []
            for i in range(3):
                row = Transition(obs[i], 0, obs[i+1], Signal(done=i == 2), ep, i)
                tree.append(row)
                grouped[ep].append(row)
        b.memory = rebuild(b, grouped)
        graph = ConceptGraph()
        half = graph.add("const", value=.5)
        x, y = (graph.add("gt", graph.add("input", value=i), half) for i in (0, 3))
        graph.roots = [graph.add("xor", x, y)]
        indices = [b.memory.frame_indices(tree, i)[-1] for i in range(len(b.memory.segments))]
        report = score_view(b, tree, indices, [], graph, set(), {}, True)
        selected = [r for r in report["trials"] if r["kind"] == "joint" and r["lag"]]
        self.assertEqual({r["target"] for r in selected}, {"jump_1", "jump_2"})
        self.assertFalse(b.exit_conditions)
