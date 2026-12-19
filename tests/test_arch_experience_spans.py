from copy import deepcopy
import json
import unittest

import numpy as np

from core.arch.experience_spans import ExperienceSpans
from core.arch.experience_tree import ExperienceTree
from core.arch.types import Signal, Transition


def add(tree, spans, step, *, episode=0, action=None, base=0, done=False, cut=None,
        pain=0., version=1):
    x = np.array([base + step, 5.], dtype=float)
    y = x + [1., 0.] if not done else np.zeros_like(x)
    row = Transition(x, action if action is not None else step % 3, y,
                     Signal(pain=pain, done=done), episode=episode, step=step)
    if tree.append(row, cut=cut) and spans is not None:
        spans.observe(tree, version)


class ExperienceSpansTests(unittest.TestCase):
    def test_parent_points_to_real_children_and_distinguishes_outcomes(self):
        tree = ExperienceTree()
        spans = ExperienceSpans(8)
        for t in range(8):
            add(tree, spans, t, cut={1: "change", 4: "another", 7: "done"}.get(t),
                pain=.3 if t in (0, 6) else 0., done=t == 7)
        root = spans.get(tree, 0, 8)
        self.assertEqual(root.children, ((0, 4), (4, 4)))
        self.assertEqual(root.first_event, (1, "change"))
        self.assertEqual(root.first_pain, 0)
        self.assertEqual(root.terminal, 7)
        self.assertIsNone(root.exit)
        a, b = (spans.get(tree, *key) for key in root.children)
        self.assertEqual(a.exit, b.entry)
        self.assertEqual(a.exit, (4., 5.))
        self.assertIsNone(a.terminal)
        self.assertEqual(b.first_event, (4, "another"))
        self.assertIsNone(spans.get(tree, 7, 1).first_event)
        self.assertEqual(spans.actions(tree, 0, 8), tuple(t % 3 for t in range(8)))
        self.assertEqual([n["live"] for n in spans.report()["levels"].values()], [8, 4, 2, 1])
        json.dumps(spans.report(), allow_nan=False)

    def test_truncation_terminal_alignment_and_duplicate_notification(self):
        tree = ExperienceTree()
        spans = ExperienceSpans()
        add(tree, spans, 0)
        tree.truncate()
        for t in range(4):
            add(tree, spans, t, episode=5, done=t == 3)
        add(tree, spans, 0, episode=8)
        self.assertIsNone(spans.get(tree, 0, 2))
        self.assertIsNone(spans.get(tree, 4, 2))
        self.assertEqual(spans.actions(tree, 1, 4), (0, 1, 2, 0))
        before = spans.report()
        spans.observe(tree, 7)
        self.assertEqual(spans.report(), before)
        self.assertEqual(spans.get(tree, 5, 1).version, 1)

    def test_missing_commit_incompatible_version_and_observation_discontinuity(self):
        tree = ExperienceTree()
        spans = ExperienceSpans()
        for t in range(12):
            add(tree, None if t == 1 else spans, t,
                version=1 if t < 6 else 2, base=0 if t < 9 else 7)
        for i, h in ((0, 2), (0, 4), (4, 4), (8, 2)):
            self.assertIsNone(spans.get(tree, i, h))
        self.assertEqual(spans.get(tree, 2, 2).version, 1)
        self.assertEqual(spans.get(tree, 6, 2).version, 2)
        self.assertEqual(spans.get(tree, 10, 2).version, 2)

    def test_expiry_removes_parent_and_archived_actions(self):
        for frame_window, capacity in ((0, 4), (4, 32)):
            tree = ExperienceTree(frame_window=frame_window)
            spans = ExperienceSpans(capacity=capacity)
            for t in range(4):
                add(tree, spans, t)
            self.assertEqual(spans.actions(tree, 0, 4), (0, 1, 2, 0))
            add(tree, None, 4)
            self.assertIsNone(spans.actions(tree, 0, 4))
            self.assertIsNone(spans.suggest(tree, [0., 5.], 0, 4))
            spans.observe(tree, 1)
            self.assertEqual(spans.get(tree, 2, 2).entry, (2., 5.))
            for t in range(5, 100):
                add(tree, spans, t)
            self.assertEqual(spans.actions(tree, 96, 4), (0, 1, 2, 0))
            levels = spans.report()["levels"]
            self.assertEqual(sum(n["live"] for n in levels.values()), 7)
            self.assertEqual(levels["4"]["built"], 25)

    def test_suggestions_are_read_only_and_do_not_select_for_survival(self):
        tree = ExperienceTree()
        spans = ExperienceSpans()
        for episode, (start, first, second) in enumerate(((3, 1, 6), (0, 1, 7), (2, 0, 8))):
            add(tree, spans, 0, episode=episode, action=first, base=start)
            add(tree, spans, 1, episode=episode, action=second, base=start,
                done=episode == 0, pain=float(episode == 0))
            tree.truncate()
        prefix = deepcopy(tree)
        before = spans.report()
        self.assertEqual(spans.suggest(tree, [3., 5.], 1, 2), (1, 6))
        self.assertEqual(spans.suggest(tree, [0., 5.], 1, 2), (1, 7))
        self.assertEqual(spans.suggest(tree, [3., 5.], 0, 2), (0, 8))
        self.assertIsNone(spans.suggest(tree, [0., 5.], 2, 2))
        self.assertIsNone(spans.suggest(tree, [0., 5.], 1, 4))
        self.assertIsNone(spans.suggest(tree, [np.nan, 5.], 1, 2))
        self.assertEqual(spans.report(), before)
        self.assertEqual(tree.frames, prefix.frames)
        self.assertEqual(deepcopy(spans).suggest(prefix, [3., 5.], 1, 2), (1, 6))
        add(tree, spans, 0, episode=3)
        self.assertIsNone(spans.suggest(prefix, [3., 5.], 1, 2))

    def test_configuration_and_search_budget(self):
        for key in ("max_span", "capacity", "candidates"):
            with self.assertRaises(ValueError):
                ExperienceSpans(**{key: 0})
        spans = ExperienceSpans(max_span=3, candidates=1)
        tree = ExperienceTree()
        for t, action in enumerate((0, 1, 0, 2, 1, 3)):
            add(tree, spans, t, action=action)
        self.assertIsNone(spans.get(tree, 0, 4))
        self.assertEqual(spans.suggest(tree, [0., 5.], 0, 2), (0, 2))
