import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core.arch.edges import EdgeBank
from core.arch.experience_tree import ExperienceTree
from core.arch.stage_bridge import StageBridge
from core.arch.types import Signal, Transition


class RoleSeparationTests(unittest.TestCase):
    def test_motion_and_exit_counts_include_unsafe_passages(self):
        def fit(pain, reward):
            bridge = StageBridge(min_separation=.01)
            bridge.fit([
                Transition(np.array([np.sin(i * .4)]), 0, np.array([np.sin((i + 1) * .4)]),
                           Signal(done=i == 39, pain=pain, dopamine=reward), ep, i)
                for ep in range(12) for i in range(40)
            ])
            return bridge

        neutral = fit(0., 0.)
        self.assertIn("regime_enter", neutral.admitted)
        self.assertAlmostEqual(neutral.exit_distribution("regime_exit")["done"], 1 / 3)
        for other in (fit(1., 0.), fit(0., 1.)):
            self.assertEqual(neutral.cut_schema(), other.cut_schema())
            self.assertEqual(neutral.transition_counts, other.transition_counts)
            self.assertEqual(neutral.admitted, other.admitted)

    def test_combinations_forecast_before_next_passage_without_reward(self):
        def run(reward):
            tree = ExperienceTree(duration_probe=True)
            for ep in range(32):
                x, y = ep % 2, (ep // 2) % 2
                obs = np.array([x, y], dtype=float)
                tree.append(Transition(obs, 0, obs, Signal(dopamine=reward), ep, 0), cut="a")
                forecast = tree.passages[-1].duration_forecast
                duration = 1 + 2 * (x ^ y)
                if ep >= 24:
                    self.assertNotIn("observed", forecast)
                    self.assertEqual(forecast["operator"], "xor")
                    self.assertEqual(forecast["prediction"], duration)
                for i in range(1, duration + 1):
                    tree.append(Transition(obs, 0, obs, Signal(done=i == duration), ep, i))
                if ep >= 24:
                    self.assertEqual(forecast["error"], 0.)
            return [p.duration_forecast for p in tree.passages]

        self.assertEqual(run(0.), run(1.))

    def test_feedback_cannot_displace_observed_edges(self):
        edges = EdgeBank(max_edges=2)
        edges.observe_association(0, 1)
        edges.observe_association(-1, 1, amount=100)
        edges.observe_association(1, 2)
        edges.observe_association(-2, 0)
        self.assertEqual({(e.source, e.target) for e in edges.edges.values()}, {(0, 1), (1, 2)})

    def test_single_stream_holdout_leaves_truncated_successor_unscored(self):
        tree = ExperienceTree(duration_probe=True)
        step = 0
        for n in range(22):
            obs = np.array([float(n % 2)])
            tree.append(Transition(obs, 0, obs, Signal(), 0, step), cut="a")
            step += 1
            if n == 21:
                break
            for i in range(1 + n % 2):
                tree.append(Transition(obs, 0, obs, Signal(), 0, step),
                            cut="b" if i == n % 2 else None)
                step += 1
        forecast = tree.passages[-1].duration_forecast
        self.assertEqual(forecast["prediction"], 2.)
        tree.append(Transition(obs, 0, obs, Signal(), 0, step))
        tree.truncate()
        self.assertNotIn("observed", forecast)

    def test_recut_history_is_local_to_duration_and_deduplicated(self):
        tree = ExperienceTree(duration_probe=True)
        rows = []
        for ep in range(20):
            # Same physical jump, different pre-jump state and successor length.
            x = float(ep % 2)
            for i in range(4 + 2 * (ep % 2)):
                row = Transition(np.array([x + (i >= 2)]), 0,
                                 np.array([x + (i >= 1)]),
                                 Signal(done=i == 3 + 2 * (ep % 2)), ep, i)
                rows.append(row)
                tree.append(row, schema="original")
        bridge = StageBridge(min_separation=.01)
        bridge.fit(rows)
        schema = bridge.cut_schema()
        self.assertIn("jump_0", bridge.admitted)
        for _ in range(2):
            tree.index_duration_spans(schema, bridge.memory.segments, rows)
        self.assertEqual(set(tree.transitions), {"original"})
        self.assertFalse(tree.outcomes)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            tree.save(path)
            tree = ExperienceTree.load(path)
        for ep, key in ((20, "other"), (21, schema)):
            for step in range(2):
                tree.append(Transition(np.ones(1), 0, np.array([1. + step]), Signal(), ep, step),
                            schema=key, cut="jump_0" if step else None)
            passage = tree.passages[-1]
            self.assertIsNone(passage.expected_tail)
            if key == "other":
                self.assertIsNone(passage.duration_forecast)
            else:
                self.assertEqual(passage.duration_forecast["replayed"], 20)
                self.assertEqual(passage.duration_forecast["prediction"], 4.)
            tree.truncate()
        tree.index_duration_spans(schema, bridge.memory.segments, rows[1:])
        self.assertEqual(len(tree.duration_spans["start"]["jump_0"]), 19)
