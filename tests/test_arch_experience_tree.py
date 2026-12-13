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
    def test_multi_lag_concepts_cross_archive_and_passages_but_not_episodes(self):
        tree = ExperienceTree(frame_window=1)
        for i in range(5):
            tree.append(row(i, done=i == 4), cut="event" if i == 3 else None)
        tree.append(row(0, episode=1))
        tree.append(row(1, episode=1))
        self.assertEqual(tree.concept_input(4, 3), [4., 3., 2., 1.])
        self.assertEqual(tree.concept_input(4, True), [4., 3.])
        self.assertEqual(tree.concept_input(5, 3), [0.] * 4)
        self.assertEqual(tree.concept_input(6, 3), [1., 0., 0., 0.])
        with self.assertRaises(ValueError):
            tree.concept_input(5, -1)

    def test_archive_keeps_absolute_indices_pending_credit_and_checkpoint(self):
        tree = ExperienceTree(3, frame_window=2)
        for i in range(6):
            tree.append(row(i), cut="event" if i == 4 else None)
        self.assertEqual(len(tree.frames.hot), 2)
        self.assertEqual(tree.frame_range(0, 1, 5), range(1, 5))
        self.assertEqual([f.step for f in tree.frames[1:6:2]], [1, 3, 5])
        self.assertEqual(tree.frames[-6].step, 0)
        with self.assertRaises(IndexError):
            tree.frames[-7]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tree.json"
            tree.save(path)
            restored = ExperienceTree.load(path)
        self.assertEqual(list(tree.frames), list(restored.frames))
        restored.append(row(6, done=True))
        self.assertEqual(restored.passages[0].tail_net, 2.)
        self.assertEqual(len(restored.frames.hot), 2)
        self.assertEqual(len(tree.frames), 6)

    def test_replay_reads_committed_frames_and_keeps_whole_episodes(self):
        tree = ExperienceTree(frame_window=1)
        replay = tree.replay_window(3)
        batch = [row(i, done=i == 3) for i in range(4)]
        for t in batch:
            t.info["circuit_values"] = np.array([1.])
            tree.append(t)
        replay.extend(batch)
        self.assertEqual(len(replay), 4)
        other = replay[0]
        other.info["circuit_values"][0] = 8.
        other.obs[:] = 8.
        self.assertEqual(replay[0].info["circuit_values"][0], 1.)
        self.assertEqual(replay[0].obs[0], 0.)
        with self.assertRaises(ValueError):
            replay.extend(batch)
        final = row(0, episode=1, done=True)
        tree.append(final)
        replay.extend([final])
        self.assertEqual((replay.start, len(replay), replay[-1].episode), (4, 1, 1))
        self.assertEqual(tree.frames[0].episode, 0)

    def test_real_run_with_frame_window_matches_list_replay(self):
        def run(window):
            cfg = SystemConfig(rounds=3, steps_per_round=20, max_episode_steps=10,
                               replay_size=30, experience_tree=True, experience_frame_window=window,
                               horizon=2, convergence_validation_worlds=1)
            s = build_search_system(PointMass, cfg, stage_search=True, beam_width=4,
                                    node_circuit_gpu=False)
            metrics = s.run()
            return [r["training_rows"] for r in metrics], list(s.experience_tree.frames)
        self.assertEqual(run(0), run(3))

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
