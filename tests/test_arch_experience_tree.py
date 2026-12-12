import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from core.arch import ExperienceTree, PointMass, SystemConfig, build_search_system
from core.arch.types import Signal, Transition


def row(step, reward=1., done=False, episode=0):
    return Transition(np.array([float(step)]), step % 2, np.array([float(step + 1)]),
                      Signal(dopamine=reward, done=done), episode=episode, step=step)


class ExperienceTreeTests(unittest.TestCase):
    def test_incremental_summary_and_crossing_ownership(self):
        tree = ExperienceTree(2)
        tree.append(row(0), prediction=[2.])
        self.assertEqual(tree.frames[0].error, 1.)
        tree.append(row(1, 5.), cut="a")
        self.assertEqual(tree.passages[0].tail_steps, 0)
        tree.append(row(2, 3.), cut="b")
        tree.append(row(3, -2., True))
        left, middle, right = tree.passages
        self.assertEqual((left.first, left.stop, left.net), (0, 2, 6.))
        self.assertEqual(left.mean, [.5])
        self.assertEqual(left.motion, [1.])
        self.assertEqual((left.tail_net, middle.tail_net), (1., -2.))
        self.assertEqual(tree.outcomes[""]["start"]["a"], [1, 1.])
        self.assertEqual(right.source, "b")
        parent = tree.episodes[0]
        self.assertEqual((parent.first, parent.stop, parent.count), (0, 3, 4))
        self.assertEqual(parent.mean, [1.5])
        self.assertEqual(tree.action_deltas["0"], [2, [1.]])
        self.assertEqual(tree.transitions[""]["b"]["terminal"], 1)
        tree.append(row(0, episode=1), cut="a")
        self.assertEqual(tree.passages[-1].forecast, "a")
        self.assertEqual(tree.passages[-1].expected_tail, 1.)
        tree.truncate()
        self.assertEqual(tree.passages[-1].tail_end, "truncated")
        self.assertEqual(tree.outcomes[""]["start"]["a"], [1, 1.])

    def test_censoring_and_schema(self):
        tree = ExperienceTree()
        tree.append(row(0), cut="target", schema="v1")
        tree.append(row(1), schema="v1")
        tree.truncate()
        self.assertEqual(tree.passages[1].end, "truncated")
        self.assertFalse(tree.outcomes)
        self.assertNotIn("target", tree.transitions["v1"])
        tree.append(row(0, episode=1), cut="other", schema="v2")
        self.assertIsNone(tree.passages[-1].forecast)
        with self.assertRaises(ValueError):
            tree.append(row(1, episode=1), schema="v3")
        self.assertEqual(len(tree.frames), 3)

    def test_checkpoint_resumes_pending_tail_and_independent_cursors(self):
        tree = ExperienceTree(2)
        tree.append(row(0), cut="x")
        tree.append(row(1))
        seen = []

        def visit(i, item):
            if i == 1:
                raise RuntimeError("retry")
            seen.append(i)

        with self.assertRaises(RuntimeError):
            tree.consume("a", "frame", visit)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tree.json"
            tree.save(path)
            tree = ExperienceTree.load(path)
        self.assertFalse(tree.append(row(1)))
        with self.assertRaises(ValueError):
            tree.append(row(3))
        self.assertEqual(tree.consume("a", "boundary", lambda *_: None), 1)
        self.assertEqual(tree.consume("a", "passage", visit), 0)
        tree.append(row(2, 3.))
        self.assertEqual(tree.outcomes[""]["start"]["x"], [1, 4.])
        self.assertEqual(tree.consume("a", "frame", lambda i, _: seen.append(i)), 2)
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(tree.consume("a", "frame", visit), 0)
        self.assertEqual(tree.consume("b", "frame", lambda *_: None), 3)
        self.assertEqual(tree.consume("a", "passage", visit), 1)

    def test_system_commits_once_and_eval_replay_are_read_only(self):
        config = SystemConfig(experience_tree=True, max_episode_steps=8, horizon=2)
        system = build_search_system(PointMass, config, stage_search=True,
                                     node_circuit_gpu=False, beam_width=4)
        tree = system.experience_tree
        rows = system.collect_round(16)
        self.assertEqual(len(tree.frames), 16)
        self.assertTrue(all(f.prediction is None for f in tree.frames))
        system.fit(rows)
        more = system.collect_round(5)
        self.assertEqual(len(tree.frames), 21)
        for frame, transition in zip(tree.frames[16:], more):
            self.assertIsNotNone(frame.prediction)
            self.assertAlmostEqual(frame.error, transition.prediction_error)
        snapshot = copy.deepcopy(vars(tree))
        system.encode_transitions(rows + more)
        system.fit(rows + more)
        system.evaluate(1)
        self.assertEqual(vars(tree), snapshot)
        system.reset_run_state()
        system.collect_round(2)
        self.assertEqual(len(tree.frames), 23)
        self.assertEqual(tree.episodes[-1].episode, 3)
        self.assertIsNone(build_search_system(PointMass, node_circuit_gpu=False).experience_tree)
