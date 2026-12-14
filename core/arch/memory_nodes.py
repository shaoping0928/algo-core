"""First-class memory nodes over the experience tree.

The experience tree is a compression/index structure.  Its frames, passages and
episodes must remain addressable nodes, not only offline summaries.  This
module gives those records stable ids, keys, parent/child links and a simple
nearest-key retrieval interface.

It is deliberately side-effect free with respect to the tree: building a graph
does not modify experience, and retrieval does not update weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import numpy as np


@dataclass
class MemoryNode:
    """One addressable memory record.

    ``key`` is the retrieval key (for example a state/hidden vector or a
    context signature); ``value`` is the payload returned to a reader.
    ``parent``/``children`` keep the compression tree navigable in both
    directions while the leaf remains addressable.
    """

    id: int
    kind: str
    key: np.ndarray
    value: Dict[str, Any] = field(default_factory=dict)
    parent: Optional[int] = None
    children: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    active: bool = True

    def __post_init__(self) -> None:
        self.id = int(self.id)
        self.kind = str(self.kind)
        self.key = np.asarray(self.key, dtype=float).reshape(-1)
        self.value = dict(self.value)
        self.metadata = dict(self.metadata)
        self.children = [int(child) for child in self.children]
        if self.parent is not None:
            self.parent = int(self.parent)

    @property
    def dim(self) -> int:
        return int(self.key.size)


class MemoryGraph:
    """A flat node registry with a compression-tree view.

    Nodes are stored in insertion order and never re-indexed.  A parent node is
    only an index over children; both remain queryable.
    """

    def __init__(self) -> None:
        self.nodes: List[MemoryNode] = []

    def __len__(self) -> int:
        return len(self.nodes)

    def add(
        self,
        kind: str,
        key,
        value: Optional[Dict[str, Any]] = None,
        *,
        parent: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryNode:
        node = MemoryNode(
            id=len(self.nodes),
            kind=str(kind),
            key=np.asarray(key, dtype=float),
            value={} if value is None else dict(value),
            parent=parent,
            metadata={} if metadata is None else dict(metadata),
        )
        if parent is not None:
            if not 0 <= int(parent) < len(self.nodes):
                raise IndexError(parent)
            self.nodes[int(parent)].children.append(node.id)
            node.parent = int(parent)
        self.nodes.append(node)
        return node

    def get(self, node_id: int) -> MemoryNode:
        return self.nodes[int(node_id)]

    def ancestors(self, node_id: int) -> List[MemoryNode]:
        result = []
        parent = self.nodes[int(node_id)].parent
        while parent is not None:
            node = self.nodes[parent]
            result.append(node)
            parent = node.parent
        return result

    def descendants(self, node_id: int) -> List[MemoryNode]:
        result = []
        stack = list(self.nodes[int(node_id)].children)
        while stack:
            child = stack.pop()
            node = self.nodes[child]
            result.append(node)
            stack.extend(node.children)
        return result

    @staticmethod
    def _normalize(key: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(key))
        if norm <= 1e-12:
            return np.zeros_like(key, dtype=float)
        return key / norm

    def query(
        self,
        key,
        *,
        k: int = 5,
        kind: Optional[str] = None,
        exclude: Iterable[int] = (),
    ) -> List[tuple[MemoryNode, float]]:
        """Return up to ``k`` active nodes by cosine similarity to ``key``."""
        query = self._normalize(
            np.asarray(key, dtype=float).reshape(-1),
        )
        if query.size == 0:
            return []
        banned = {int(item) for item in exclude}
        scored = []
        for node in self.nodes:
            if not node.active or node.id in banned:
                continue
            if kind is not None and node.kind != kind:
                continue
            if node.dim != query.size:
                continue
            score = float(query @ self._normalize(node.key))
            scored.append((node, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:max(int(k), 0)]

    def nearest(self, key, **kwargs) -> Optional[MemoryNode]:
        result = self.query(key, k=1, **kwargs)
        return result[0][0] if result else None

    def summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for node in self.nodes:
            counts[node.kind] = counts.get(node.kind, 0) + 1
        return {
            "nodes": len(self.nodes),
            "active": sum(int(node.active) for node in self.nodes),
            "kinds": counts,
            "roots": sum(int(node.parent is None) for node in self.nodes),
        }


def from_experience_tree(
    tree,
    *,
    include_episodes: bool = True,
    include_passages: bool = True,
    include_frames: bool = True,
    frame_limit: Optional[int] = None,
) -> MemoryGraph:
    """Build a memory graph view over an ``ExperienceTree``.

    ``key`` for a frame is its pre-transition state.  Passage and episode keys
    use their recorded mean state.  Parent links follow episode -> passage ->
    frame, but all three levels remain independently queryable.
    """
    graph = MemoryGraph()
    episode_nodes: Dict[int, int] = {}
    passage_nodes: Dict[int, int] = {}

    if include_episodes:
        for episode in tree.episodes:
            key = getattr(episode, "mean", None)
            if key is None:
                continue
            node = graph.add(
                "episode",
                key,
                {
                    "episode": int(episode.episode),
                    "count": int(episode.count),
                    "net": float(episode.net),
                    "end": episode.end,
                },
                metadata={"episode": int(episode.episode)},
            )
            episode_nodes[int(episode.episode)] = node.id

    if include_passages:
        for index, passage in enumerate(tree.passages):
            key = getattr(passage, "mean", None)
            if key is None:
                continue
            parent = episode_nodes.get(int(passage.episode))
            node = graph.add(
                "passage",
                key,
                {
                    "episode": int(passage.episode),
                    "source": passage.source,
                    "target": passage.target,
                    "end": passage.end,
                    "tail_end": passage.tail_end,
                    "count": int(passage.count),
                    "net": float(passage.net),
                },
                parent=parent,
                metadata={"passage": int(index)},
            )
            passage_nodes[int(index)] = node.id

    if include_frames:
        frame_indices = range(len(tree.frames))
        if frame_limit is not None:
            frame_indices = range(max(len(tree.frames) - int(frame_limit), 0),
                                  len(tree.frames))
        passage_for_frame = {}
        if include_passages:
            for index, passage in enumerate(tree.passages):
                passage_for_frame.update({
                    frame: index for frame in range(
                        int(passage.first), int(passage.stop),
                    )
                })
        for frame_index in frame_indices:
            frame = tree.frames[frame_index]
            parent_index = passage_for_frame.get(frame_index)
            parent = passage_nodes.get(parent_index) if parent_index is not None else None
            graph.add(
                "frame",
                frame.before,
                {
                    "episode": int(frame.episode),
                    "step": int(frame.step),
                    "action": int(frame.action),
                    "after": list(frame.after),
                    "reward": float(frame.reward),
                    "pain": float(frame.pain),
                    "error": frame.error,
                    "done": bool(frame.done),
                },
                parent=parent,
                metadata={"frame": int(frame_index)},
            )

    return graph
