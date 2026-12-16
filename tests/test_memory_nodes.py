"""Tests for first-class memory nodes and retrieval."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from core.arch.experience_tree import ExperienceTree, Frame, Passage, Summary
from core.arch.types import Signal, Transition
from core.arch.memory_nodes import (
    MemoryContext,
    MemoryGraph,
    MemoryKeys,
    MemoryNode,
    MemoryStats,
    from_experience_tree,
)


def sample_tree():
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
    return SimpleNamespace(
        frames=[frame_a, frame_b], passages=[passage], episodes=[episode],
    )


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

    def test_from_key_preserves_legacy_shape(self) -> None:
        node = MemoryNode.from_key(
            0, "frame", [1.0, 0.0], {"action": 0},
        )
        np.testing.assert_allclose(node.key, [1.0, 0.0])
        self.assertEqual(node.value["action"], 0)

    def test_zero_key_is_safe(self) -> None:
        graph = MemoryGraph()
        graph.add("frame", [0.0, 0.0])
        self.assertEqual(graph.query([0.0, 0.0], k=1)[0][1], 0.0)
        self.assertEqual(graph.query([], k=1), [])

    def test_multiple_key_spaces_are_independent(self) -> None:
        graph = MemoryGraph()
        first = graph.add(
            "frame", [1.0, 0.0],
            keys=MemoryKeys(content=[0.0, 1.0]),
        )
        second = graph.add(
            "frame", [0.0, 1.0],
            keys=MemoryKeys(content=[1.0, 0.0]),
        )
        hidden = graph.query([0.0, 1.0], space="hidden", k=1, kind="frame")
        content = graph.query([0.0, 1.0], space="content", k=1, kind="frame")
        self.assertEqual(hidden[0][0].id, second.id)
        self.assertEqual(content[0][0].id, first.id)
        self.assertTrue(np.allclose(first.key, [1.0, 0.0]))
        self.assertEqual(set(first.keys.spaces()), {"hidden", "content"})

    def test_content_only_key_is_queryable(self) -> None:
        graph = MemoryGraph()
        node = graph.add("scene", keys=MemoryKeys(content=[1.0, 0.0]))
        self.assertEqual(node.dim, 2)
        result = graph.query([1.0, 0.0], space="content", k=1)
        self.assertEqual(result[0][0].id, node.id)

    def test_extra_key_space_is_queryable(self) -> None:
        graph = MemoryGraph()
        node = graph.add(
            "preference", keys=MemoryKeys(extra={"focus": [0.0, 1.0, 0.0]}),
        )
        result = graph.query([0.0, 1.0, 0.0], space="focus", k=1)
        self.assertEqual(result[0][0].id, node.id)
        self.assertEqual(node.key.tolist(), [0.0, 1.0, 0.0])

    def test_context_temporal_and_support_filters(self) -> None:
        graph = MemoryGraph()
        old = graph.add(
            "frame", [1.0, 0.0],
            context=MemoryContext(
                episode=0, step=5, schema="dialogue",
            ),
            stats=MemoryStats(count=3, support=3.0),
        )
        new = graph.add(
            "frame", [1.0, 0.0],
            context=MemoryContext(
                episode=1, step=0, schema="dialogue",
            ),
            stats=MemoryStats(count=1, support=1.0),
        )
        other = graph.add(
            "frame", [1.0, 0.0],
            context=MemoryContext(
                episode=0, step=6, schema="other",
            ),
            stats=MemoryStats(count=1, support=1.0),
        )
        before = graph.query([1.0, 0.0], k=10, before=(0, 6))
        self.assertEqual([node.id for node, _ in before], [old.id])
        dialogue = graph.query(
            [1.0, 0.0], k=10, context={"schema": "dialogue"},
        )
        self.assertEqual(
            {node.id for node, _ in dialogue}, {old.id, new.id},
        )
        supported = graph.query([1.0, 0.0], k=10, min_support=2.0)
        self.assertEqual([node.id for node, _ in supported], [old.id])
        self.assertNotIn(other.id, [node.id for node, _ in before])

    def test_query_tree_uses_parent_prior(self) -> None:
        graph = MemoryGraph()
        root_a = graph.add("passage", [1.0, 0.0])
        leaf_a = graph.add(
            "frame", [0.9, 0.1], parent=root_a.id,
        )
        root_b = graph.add("passage", [0.0, 1.0])
        leaf_b = graph.add(
            "frame", [1.0, 0.0], parent=root_b.id,
        )
        flat = graph.query([1.0, 0.0], k=1, kind="frame")
        self.assertEqual(flat[0][0].id, leaf_b.id)
        tree = graph.query_tree(
            [1.0, 0.0], coarse_k=2, leaf_k=1, kind="frame",
            parent_prior=0.25,
        )
        self.assertEqual(tree[0][0].id, leaf_a.id)
        without_prior = graph.query_tree(
            [1.0, 0.0], coarse_k=2, leaf_k=1, kind="frame",
            parent_prior=0.0,
        )
        self.assertEqual(without_prior[0][0].id, leaf_b.id)

    def test_query_tree_respects_filters_and_falls_back(self) -> None:
        graph = MemoryGraph()
        context = MemoryContext(episode=0, step=0, schema="x")
        root = graph.add("passage", [1.0, 0.0], context=context)
        # A flat fallback would also return this eligible leaf. Only the
        # coarse search can exclude it by selecting the better parent.
        other = graph.add("passage", [0.0, 1.0], context=context)
        graph.add("frame", [1.0, 0.0], parent=other.id, context=context)
        graph.add("frame", [1.0, 0.0], parent=root.id,
                  context=MemoryContext(episode=0, step=1, schema="y"))
        allowed = graph.add(
            "frame", [1.0, 0.0], parent=root.id,
            context=MemoryContext(episode=0, step=1, schema="x"),
        )
        excluded = graph.add(
            "frame", [1.0, 0.0], parent=root.id,
            context=MemoryContext(episode=0, step=2, schema="x"),
        )
        result = graph.query_tree(
            [1.0, 0.0], coarse_k=1, leaf_k=4,
            context={"schema": "x"}, before=(0, 2),
        )
        self.assertEqual([node.id for node, _ in result], [allowed.id])
        self.assertNotIn(excluded.id, [node.id for node, _ in result])

        fallback_root = graph.add("passage", [0.0, 1.0])
        fallback = graph.add(
            "frame", keys=MemoryKeys(content=[1.0, 0.0]),
            parent=fallback_root.id,
        )
        content_result = graph.query_tree(
            [1.0, 0.0], space="content", kind="frame",
            coarse_k=4, leaf_k=1,
        )
        self.assertEqual([node.id for node, _ in content_result], [fallback.id])

    def test_query_tree_leaf_filters_do_not_filter_parent_prior(self) -> None:
        graph = MemoryGraph()
        early = graph.add(
            "passage", [0.2, 1.0],
            context=MemoryContext(episode=0, step=0, schema="x"),
        )
        graph.add(
            "frame", [0.1, 1.0], parent=early.id,
            context=MemoryContext(episode=0, step=1, schema="x"),
        )
        late = graph.add(
            "passage", [1.0, 0.0],
            context=MemoryContext(episode=0, step=5, schema="x"),
        )
        visible = graph.add(
            "frame", [1.0, 0.0], parent=late.id,
            context=MemoryContext(episode=0, step=1, schema="x"),
        )
        # The open passage ends at step 5, but this frame is already visible
        # before (0, 3). Parent scoring must not apply the leaf time filter.
        graph.add(
            "frame", [1.0, 0.0], parent=late.id,
            context=MemoryContext(episode=0, step=4, schema="x"),
        )
        result = graph.query_tree(
            [1.0, 0.0], coarse_k=1, leaf_k=4, kind="frame",
            context={"schema": "x"}, before=(0, 3),
        )
        self.assertEqual([node.id for node, _ in result], [visible.id])

    def test_attach_builds_compression_tree_and_checks_cycles(self) -> None:
        graph = MemoryGraph()
        leaf_a = graph.add("leaf", [1.0, 0.0])
        leaf_b = graph.add("leaf", [0.0, 1.0])
        leaf_c = graph.add("leaf", [1.0, 1.0])
        group = graph.add("summary", [0.5, 0.5])
        root = graph.add("summary", [0.5, 0.5])
        graph.attach(group.id, [leaf_a.id, leaf_b.id])
        self.assertEqual(group.children, [leaf_a.id, leaf_b.id])
        self.assertEqual((leaf_a.parent, leaf_b.parent), (group.id, group.id))
        graph.attach(root.id, [group.id, leaf_c.id])
        self.assertEqual(root.children, [group.id, leaf_c.id])
        self.assertEqual(group.parent, root.id)

        other = graph.add("summary", [0.0, 0.0])
        graph.attach(other.id, [leaf_a.id])
        self.assertEqual(leaf_a.parent, other.id)
        self.assertNotIn(leaf_a.id, group.children)
        self.assertEqual(other.children, [leaf_a.id])

        with self.assertRaises(ValueError):
            graph.attach(group.id, [root.id])
        with self.assertRaises(ValueError):
            graph.attach(leaf_c.id, [leaf_c.id])
        with self.assertRaises(IndexError):
            graph.attach(999, [])
        with self.assertRaises(IndexError):
            graph.attach(group.id, [-1])
        leaf_b.active = False
        with self.assertRaises(ValueError):
            graph.attach(other.id, [leaf_b.id])

    def test_from_experience_tree_keeps_all_levels(self) -> None:
        tree = sample_tree()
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
        self.assertAlmostEqual(
            graph.get(frame_node.id).value["net"], 1.0,
        )
        self.assertEqual(frame_node.context.episode, 0)
        self.assertEqual(frame_node.context.step, 0)
        self.assertEqual(frame_node.context.passage, 0)
        self.assertEqual(frame_node.context.schema, "")
        self.assertEqual(frame_node.context.action, 0)
        self.assertEqual(frame_node.stats.count, 1)
        self.assertEqual(frame_node.stats.support, 1.0)
        self.assertEqual(passage_node.context.level, 1)
        self.assertEqual(passage_node.context.step, 1)
        self.assertEqual(passage_node.context.source, "start")
        self.assertEqual(passage_node.context.target, "done")
        self.assertEqual(passage_node.stats.count, 2)
        self.assertEqual(episode_node.context.level, 2)
        self.assertEqual(episode_node.context.step, 1)

    def test_boundaries_use_local_last_step_and_only_boundary_data(self):
        tree = ExperienceTree(horizon=4, frame_window=1)
        for ep in (5, 9):
            for step in range(5):
                tree.append(Transition(
                    np.ones(1), 0, np.ones(1),
                    Signal(dopamine=1, done=step == 4), episode=ep, step=step,
                ), cut="next" if step == 0 else None)

        tree.passages[0].duration_forecast = {"observed": 4}
        tree.passages[0].transfer_forecast = {"observed": "terminal"}

        def key_at_boundary(kind, record):
            if kind == "passage":
                self.assertIsNone(record.tail_end)
                self.assertEqual((record.tail_steps, record.tail_net), (0, 0.0))
                self.assertIsNone(record.feedback)
                self.assertIsNone(record.duration_forecast)
                self.assertIsNone(record.transfer_forecast)
                return MemoryKeys(content=[record.count])

        graph = from_experience_tree(tree, frame_limit=1, key_builder=key_at_boundary)
        self.assertEqual(graph.summary()["kinds"]["frame"], 1)
        for ep in (5, 9):
            def visible(step, kind="passage"):
                return [node for node, _ in graph.query(
                    [1.0], kind=kind, context={"episode": ep}, before=(ep, step),
                )]
            self.assertEqual(visible(0), [])
            first, = visible(1)
            self.assertEqual(first.context.step, 0)
            self.assertNotIn("tail_end", first.value)
            self.assertEqual(len(visible(4)), 1)
            self.assertEqual(len(visible(5)), 2)
            self.assertEqual(visible(4, "episode"), [])
            self.assertEqual(len(visible(5, "episode")), 1)
        self.assertEqual(tree.passages[0].tail_end, "terminal")
        self.assertEqual(tree.passages[0].tail_net, 4.0)

    def test_negative_frame_limit_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            from_experience_tree(sample_tree(), frame_limit=-1)

    def test_key_builder_adds_content_space(self) -> None:
        def builder(kind, record):
            if kind == "frame":
                return {"content": [1.0, 0.0]}
            return None

        graph = from_experience_tree(sample_tree(), key_builder=builder)
        frame_node = graph.query([0.0, 0.0], k=1, kind="frame")[0][0]
        self.assertIsNotNone(frame_node.keys.get("content"))
        result = graph.query(
            [1.0, 0.0], space="content", k=1, kind="frame",
        )
        self.assertEqual(result[0][0].id, frame_node.id)
        self.assertEqual(graph.summary()["spaces"]["content"], 2)


if __name__ == "__main__":
    unittest.main()
