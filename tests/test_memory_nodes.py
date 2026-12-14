"""Tests for first-class memory nodes and retrieval."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from core.arch.experience_tree import Frame, Passage, Summary
from core.arch.memory_nodes import MemoryGraph, from_experience_tree


class MemoryGraphTests(unittest.TestCase):
    def test_add_query_and_tree_links(self) -> None:
        graph = MemoryGraph()
        parent = graph.add("passage", [1.0, 0.0], {"target": "done"})
        child_a = graph.add(
            "frame", [1.0, 0.0], {"action": 0}, parent=parent.id,
        )
        child_b = graph.add(
            "frame", [0.0, 1.0], {"action": 1}, parent=parent.id,
        )
        self.assertEqual(parent.children, [child_a.id, child_b.id])
        self.assertEqual(graph.ancestors(child_a.id)[0].id, parent.id)
        self.assertEqual(
            {node.id for node in graph.descendants(parent.id)},
            {child_a.id, child_b.id},
        )
        result = graph.query([0.9, 0.1], k=1, kind="frame")
        self.assertEqual(result[0][0].id, child_a.id)

    def test_query_filters_kind_and_exclude(self) -> None:
        graph = MemoryGraph()
        graph.add("frame", [1.0, 0.0])
        graph.add("passage", [1.0, 0.0])
        self.assertEqual(
            graph.query([1.0, 0.0], k=2, kind="passage")[0][0].kind,
            "passage",
        )
        node = graph.add("frame", [1.0, 0.0])
        result = graph.query([1.0, 0.0], k=5, exclude=[node.id])
        self.assertNotIn(node.id, [item[0].id for item in result])

    def test_zero_key_is_safe(self) -> None:
        graph = MemoryGraph()
        graph.add("frame", [0.0, 0.0])
        self.assertEqual(graph.query([0.0, 0.0], k=1)[0][1], 0.0)
        self.assertEqual(graph.query([], k=1), [])

    def test_from_experience_tree_keeps_all_levels(self) -> None:
        frame_a = Frame(
            episode=0, step=0, action=0, before=[0.0, 0.0],
            after=[1.0, 0.0], reward=1.0, pain=0.0,
            prediction=None, error=None, local_action=None,
            demand=None, factor=None, cut="done", done=True,
        )
        frame_b = Frame(
            episode=0, step=1, action=1, before=[1.0, 0.0],
            after=[1.0, 1.0], reward=1.0, pain=0.0,
            prediction=None, error=None, local_action=None,
            demand=None, factor=None, cut="done", done=True,
        )
        passage = Passage(
            episode=0, first=0, stop=2, count=2,
            mean=[0.5, 0.0], motion=[0.5, 0.5], net=2.0,
            source="start", target="done", end="terminal",
        )
        episode = Summary(
            episode=0, first=0, stop=1, count=2,
            mean=[0.5, 0.0], motion=[0.5, 0.5], net=2.0,
            end="terminal",
        )
        tree = SimpleNamespace(
            frames=[frame_a, frame_b], passages=[passage], episodes=[episode],
        )
        graph = from_experience_tree(tree)
        self.assertEqual(graph.summary()["kinds"], {
            "episode": 1, "passage": 1, "frame": 2,
        })
        episode_node = graph.query([0.5, 0.0], k=1, kind="episode")[0][0]
        passage_node = graph.query([0.5, 0.0], k=1, kind="passage")[0][0]
        frame_node = graph.query([0.0, 0.0], k=1, kind="frame")[0][0]
        self.assertEqual(passage_node.parent, episode_node.id)
        self.assertEqual(frame_node.parent, passage_node.id)
        self.assertEqual(
            graph.get(frame_node.id).value["action"], 0,
        )


if __name__ == "__main__":
    unittest.main()
