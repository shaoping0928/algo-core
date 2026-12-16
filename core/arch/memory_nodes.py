"""First-class memory nodes over the experience tree.

The experience tree is a compression/index structure.  Its frames, passages and
episodes must remain addressable nodes, not only offline summaries.  This
module gives those records stable ids, keys, parent/child links and a simple
nearest-key retrieval interface.

A node is a record, not a state coordinate.  It carries several independent
retrieval keys (hidden/content/entity/context), a structured scope, the payload
it remembers, and support/recency statistics.  Keys are never concatenated:
they have different geometry and different reliability, so retrieval selects a
space explicitly.

It is deliberately side-effect free with respect to the tree: building a graph
does not modify experience, and retrieval does not update weights.
"""
from __future__ import annotations

from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np


KEY_SPACES = ("hidden", "content", "entity", "context")


@dataclass
class MemoryKeys:
    """Named retrieval addresses for one memory record.

    ``hidden`` is the state/transition vector.  ``content`` and ``entity`` are
    optional signatures supplied by a caller (the core does not know how to
    build tokens, entities or scenes).  ``context`` is an optional scope
    signature.  ``extra`` leaves room for new spaces without changing the
    record layout.
    """

    hidden: Optional[np.ndarray] = None
    content: Optional[np.ndarray] = None
    entity: Optional[np.ndarray] = None
    context: Optional[np.ndarray] = None
    extra: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in KEY_SPACES:
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, self._vector(value))
        self.extra = {
            str(name): self._vector(value)
            for name, value in dict(self.extra).items()
            if value is not None
        }

    @staticmethod
    def _vector(value) -> np.ndarray:
        return np.asarray(value, dtype=float).reshape(-1)

    def get(self, space: str) -> Optional[np.ndarray]:
        """Return the key for ``space``, or ``None`` when it is absent."""
        name = str(space)
        if name in KEY_SPACES:
            value = getattr(self, name)
        else:
            value = self.extra.get(name)
        if value is None or np.asarray(value).size == 0:
            return None
        return value

    def spaces(self) -> Tuple[str, ...]:
        """Return every non-empty key space in a stable order."""
        core = tuple(
            name for name in KEY_SPACES if self.get(name) is not None
        )
        extra = tuple(
            name for name in self.extra
            if name not in KEY_SPACES and self.get(name) is not None
        )
        return core + extra

    def primary(self) -> np.ndarray:
        """Return the first non-empty key (hidden, content, entity, ...)."""
        for name in self.spaces():
            value = self.get(name)
            if value is not None:
                return value
        return np.zeros(0, dtype=float)

    def copy(self) -> "MemoryKeys":
        """Return an independent copy so graph insertion never mutates input."""
        return MemoryKeys(
            hidden=None if self.hidden is None else self.hidden.copy(),
            content=None if self.content is None else self.content.copy(),
            entity=None if self.entity is None else self.entity.copy(),
            context=None if self.context is None else self.context.copy(),
            extra={
                name: value.copy() for name, value in self.extra.items()
            },
        )


@dataclass
class NodeContext:
    """References from a memory record back to state/input nodes.

    These ids belong to the state-node namespace, not to memory-node ids.  A
    memory record can therefore carry a snapshot of the nodes that were active
    without becoming a slice of ``phi`` itself.
    """

    state_nodes: Tuple[int, ...] = ()
    input_nodes: Tuple[int, ...] = ()
    node_values: Dict[int, float] = field(default_factory=dict)
    # Explicitly published observation components (node, local offset, value).
    # Never infer these from arbitrary payloads, reward or hindsight metadata.
    observed: Tuple[Tuple[int, int, float], ...] = ()

    def __post_init__(self) -> None:
        self.state_nodes = tuple(
            int(item) for item in (self.state_nodes or ())
        )
        self.input_nodes = tuple(
            int(item) for item in (self.input_nodes or ())
        )
        self.node_values = {
            int(key): float(value)
            for key, value in dict(self.node_values or {}).items()
        }
        self.observed = tuple((int(n), int(i), float(x)) for n, i, x in self.observed)


@dataclass
class MemoryContext:
    """Structured scope of a memory record.

    Context is a filter/prior, not a retrieval key by default.  ``level`` is
    the compression depth (0 frame, 1 passage, 2 episode).  ``step`` is the
    last observed transition within the episode, zero-based. A record with
    ``step == current_step`` is not visible to an online reader.
    """

    level: int = 0
    episode: Optional[int] = None
    step: Optional[int] = None
    passage: Optional[int] = None
    schema: Optional[str] = None
    source: Optional[str] = None
    target: Optional[str] = None
    action: Optional[int] = None
    demand: Optional[str] = None
    factor: Optional[int] = None
    nodes: NodeContext = field(default_factory=NodeContext)

    def __post_init__(self) -> None:
        self.level = int(self.level)
        for name in ("episode", "step", "passage", "action", "factor"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, int(value))
        for name in ("schema", "source", "target", "demand"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, str(value))
        if self.nodes is None:
            self.nodes = NodeContext()
        elif isinstance(self.nodes, MappingABC):
            self.nodes = NodeContext(**dict(self.nodes))


def matches_context(
    context: MemoryContext, filters: Mapping[str, Any],
) -> bool:
    """Exact-match a memory context against a filter mapping."""
    for name, expected in filters.items():
        if getattr(context, str(name), None) != expected:
            return False
    return True


def is_before(context: MemoryContext, before) -> bool:
    """Return whether a record is strictly older than ``(episode, step)``."""
    episode, step = int(before[0]), int(before[1])
    if context.episode is None:
        return False
    if context.episode != episode:
        return context.episode < episode
    if context.step is None:
        return False
    return int(context.step) < step


@dataclass
class MemoryStats:
    """Support/recency/uncertainty of one memory record."""

    count: int = 0
    support: float = 0.0
    recency: float = 0.0
    uncertainty: float = 0.0
    last_seen: int = -1
    protected: bool = False

    def __post_init__(self) -> None:
        self.count = int(self.count)
        self.support = float(self.support)
        self.recency = float(self.recency)
        self.uncertainty = float(self.uncertainty)
        self.last_seen = int(self.last_seen)
        self.protected = bool(self.protected)


@dataclass
class MemoryNode:
    """One addressable memory record.

    ``keys`` holds named retrieval addresses; ``key`` is the primary address
    kept for backward compatibility.  ``value`` is the payload returned to a
    reader.  ``context`` says where/when the record happened, ``stats`` says
    how much to trust it, and ``parent``/``children`` keep the compression tree
    navigable in both directions while the leaf remains addressable.
    """

    id: int
    kind: str
    keys: MemoryKeys = field(default_factory=MemoryKeys)
    value: Dict[str, Any] = field(default_factory=dict)
    parent: Optional[int] = None
    children: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    active: bool = True
    context: MemoryContext = field(default_factory=MemoryContext)
    stats: MemoryStats = field(default_factory=MemoryStats)
    links: List[Tuple[str, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.id = int(self.id)
        self.kind = str(self.kind)
        self.value = dict(self.value)
        self.metadata = dict(self.metadata)
        self.children = [int(child) for child in self.children]
        if self.parent is not None:
            self.parent = int(self.parent)
        self.links = [
            (str(kind), int(target)) for kind, target in self.links
        ]

        if self.keys is None:
            self.keys = MemoryKeys()
        elif isinstance(self.keys, MappingABC):
            self.keys = MemoryKeys(**dict(self.keys))
        elif not isinstance(self.keys, MemoryKeys):
            raise TypeError("keys must be MemoryKeys or a mapping")

        if isinstance(self.context, MappingABC):
            self.context = MemoryContext(**dict(self.context))
        elif not isinstance(self.context, MemoryContext):
            raise TypeError("context must be MemoryContext or a mapping")

        if isinstance(self.stats, MappingABC):
            self.stats = MemoryStats(**dict(self.stats))
        elif not isinstance(self.stats, MemoryStats):
            raise TypeError("stats must be MemoryStats or a mapping")

    @classmethod
    def from_key(
        cls,
        id: int,
        kind: str,
        key,
        value: Optional[Dict[str, Any]] = None,
        *,
        parent: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
        context: Optional[MemoryContext] = None,
        stats: Optional[MemoryStats] = None,
        links: Optional[Iterable[Tuple[str, int]]] = None,
        active: bool = True,
    ) -> "MemoryNode":
        """Build a node from the pre-multi-key ``key`` constructor shape."""
        return cls(
            id=id,
            kind=kind,
            keys=MemoryKeys(hidden=key),
            value={} if value is None else value,
            parent=parent,
            metadata={} if metadata is None else metadata,
            context=MemoryContext() if context is None else context,
            stats=MemoryStats() if stats is None else stats,
            links=[] if links is None else list(links),
            active=bool(active),
        )

    @property
    def key(self) -> np.ndarray:
        """Primary retrieval address, kept as a read-only compatibility view."""
        return self.keys.primary()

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
        key=None,
        value: Optional[Dict[str, Any]] = None,
        *,
        parent: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
        keys: Optional[MemoryKeys] = None,
        context: Optional[MemoryContext] = None,
        stats: Optional[MemoryStats] = None,
        links: Optional[Iterable[Tuple[str, int]]] = None,
    ) -> MemoryNode:
        if keys is None:
            keys = MemoryKeys()
        elif isinstance(keys, MappingABC):
            keys = MemoryKeys(**dict(keys))
        elif isinstance(keys, MemoryKeys):
            keys = keys.copy()
        else:
            raise TypeError("keys must be MemoryKeys or a mapping")
        if key is not None and keys.get("hidden") is None:
            keys.hidden = np.asarray(key, dtype=float).reshape(-1)
        node = MemoryNode(
            id=len(self.nodes),
            kind=str(kind),
            keys=keys,
            value={} if value is None else dict(value),
            parent=parent,
            metadata={} if metadata is None else dict(metadata),
            context=MemoryContext() if context is None else context,
            stats=(
                MemoryStats(count=1, support=1.0)
                if stats is None else stats
            ),
            links=[] if links is None else list(links),
        )
        if parent is not None:
            if not 0 <= int(parent) < len(self.nodes):
                raise IndexError(parent)
            self.nodes[int(parent)].children.append(node.id)
            node.parent = int(parent)
        self.nodes.append(node)
        return node

    def attach(self, parent_id: int, children: Iterable[int]) -> MemoryNode:
        """Attach existing active nodes under one compression-tree parent."""
        parent_id = int(parent_id)
        if not 0 <= parent_id < len(self.nodes):
            raise IndexError(parent_id)
        parent = self.nodes[parent_id]
        if not parent.active:
            raise ValueError("parent node is inactive")
        child_nodes = []
        for child in children:
            child_id = int(child)
            if not 0 <= child_id < len(self.nodes):
                raise IndexError(child_id)
            node = self.nodes[child_id]
            if node.id == parent.id:
                raise ValueError("a node cannot be its own child")
            if not node.active:
                raise ValueError("child node is inactive")
            if any(
                item.id == parent.id for item in self.descendants(node.id)
            ):
                raise ValueError("attach would create a cycle")
            child_nodes.append(node)
        for child in child_nodes:
            if child.parent is not None and child.parent != parent.id:
                old_parent = self.get(child.parent)
                old_parent.children = [
                    item for item in old_parent.children if item != child.id
                ]
            if child.id not in parent.children:
                parent.children.append(child.id)
            child.parent = parent.id
        return parent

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

    @staticmethod
    def _matches_context(
        context: MemoryContext, filters: Mapping[str, Any],
    ) -> bool:
        return matches_context(context, filters)

    @staticmethod
    def _before(context: MemoryContext, before) -> bool:
        return is_before(context, before)

    def _rank(
        self,
        query: np.ndarray,
        *,
        space: str,
        k: int,
        kind: Optional[str] = None,
        level: Optional[int] = None,
        context: Optional[Mapping[str, Any]] = None,
        before: Optional[Tuple[int, int]] = None,
        min_support: float = 0.0,
        exclude: Iterable[int] = (),
        candidates: Optional[Iterable[int]] = None,
    ) -> List[Tuple[MemoryNode, float]]:
        banned = {int(item) for item in exclude}
        candidate_ids = (
            None if candidates is None
            else {int(item) for item in candidates}
        )
        filters = dict(context or {})
        scored = []
        for node in self.nodes:
            if not node.active or node.id in banned:
                continue
            if candidate_ids is not None and node.id not in candidate_ids:
                continue
            if kind is not None and node.kind != kind:
                continue
            if level is not None and node.context.level != int(level):
                continue
            if node.stats.support < float(min_support):
                continue
            if filters and not self._matches_context(node.context, filters):
                continue
            if before is not None and not self._before(node.context, before):
                continue
            candidate = node.keys.get(space)
            if candidate is None or candidate.size != query.size:
                continue
            score = float(query @ self._normalize(candidate))
            scored.append((node, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:max(int(k), 0)]

    def query(
        self,
        key,
        *,
        space: str = "hidden",
        k: int = 5,
        kind: Optional[str] = None,
        level: Optional[int] = None,
        context: Optional[Mapping[str, Any]] = None,
        before: Optional[Tuple[int, int]] = None,
        min_support: float = 0.0,
        exclude: Iterable[int] = (),
    ) -> List[Tuple[MemoryNode, float]]:
        """Return up to ``k`` active nodes by cosine similarity in ``space``.

        ``space`` selects one of the node's independent keys.  ``context``
        filters exact context fields, ``before`` keeps only records strictly
        older than ``(episode, step)``, and ``min_support`` hides low-support
        records.  The default ``space='hidden'`` preserves the original
        single-key behavior.
        """
        if key is None:
            return []
        query = self._normalize(
            np.asarray(key, dtype=float).reshape(-1),
        )
        if query.size == 0:
            return []
        return self._rank(
            query, space=space, k=k, kind=kind, level=level,
            context=context, before=before, min_support=min_support,
            exclude=exclude,
        )

    def query_tree(
        self,
        key,
        *,
        space: str = "hidden",
        coarse_k: int = 8,
        leaf_k: int = 5,
        kind: Optional[str] = "frame",
        level: Optional[int] = None,
        context: Optional[Mapping[str, Any]] = None,
        before: Optional[Tuple[int, int]] = None,
        min_support: float = 0.0,
        exclude: Iterable[int] = (),
        parent_prior: float = 0.25,
    ) -> List[Tuple[MemoryNode, float]]:
        """Retrieve coarse parents, then rerank their descendants.

        The parent score is only a prior.  Every descendant is re-scored with
        the same query and the leaf payload remains the returned record.  Leaf
        filters (``context``, ``before``, ``min_support``, ``exclude``) are
        applied only after reranking: a parent scope can cover a later
        boundary than its children, so filtering parents by them would hide
        valid earlier leaves.  When no parent has a key in ``space`` this
        falls back to a flat query.
        """
        if key is None:
            return []
        query = self._normalize(
            np.asarray(key, dtype=float).reshape(-1),
        )
        if query.size == 0:
            return []
        parent_ids = [
            node.id for node in self.nodes if node.children
        ]
        if not parent_ids:
            return self.query(
                key, space=space, k=leaf_k, kind=kind, level=level,
                context=context, before=before, min_support=min_support,
                exclude=exclude,
            )
        coarse = self._rank(
            query, space=space, k=coarse_k, kind=None, level=None,
            context=None, before=None, min_support=0.0,
            exclude=(), candidates=parent_ids,
        )
        parents = [
            (node, score) for node, score in coarse if node.children
        ]
        if not parents:
            return self.query(
                key, space=space, k=leaf_k, kind=kind, level=level,
                context=context, before=before, min_support=min_support,
                exclude=exclude,
            )
        candidate_scores: Dict[int, float] = {}
        for parent, score in parents:
            for child in self.descendants(parent.id):
                candidate_scores[child.id] = max(
                    candidate_scores.get(child.id, -np.inf), float(score),
                )
        scored = self._rank(
            query, space=space, k=10 ** 9, kind=kind, level=level,
            context=context, before=before, min_support=min_support,
            exclude=exclude, candidates=candidate_scores.keys(),
        )
        result = [
            (node, score + float(parent_prior) * candidate_scores[node.id])
            for node, score in scored
        ]
        result.sort(key=lambda item: item[1], reverse=True)
        return result[:max(int(leaf_k), 0)]

    def nearest(self, key, **kwargs) -> Optional[MemoryNode]:
        result = self.query(key, k=1, **kwargs)
        return result[0][0] if result else None

    def summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        spaces: Dict[str, int] = {}
        levels: Dict[int, int] = {}
        for node in self.nodes:
            counts[node.kind] = counts.get(node.kind, 0) + 1
            levels[node.context.level] = levels.get(node.context.level, 0) + 1
            for space in node.keys.spaces():
                spaces[space] = spaces.get(space, 0) + 1
        return {
            "nodes": len(self.nodes),
            "active": sum(int(node.active) for node in self.nodes),
            "kinds": counts,
            "levels": levels,
            "spaces": spaces,
            "roots": sum(int(node.parent is None) for node in self.nodes),
        }


def from_experience_tree(
    tree,
    *,
    include_episodes: bool = True,
    include_passages: bool = True,
    include_frames: bool = True,
    frame_limit: Optional[int] = None,
    key_builder=None,
) -> MemoryGraph:
    """Build a memory graph view over an ``ExperienceTree``.

    ``key`` for a frame is its pre-transition state.  Passage and episode keys
    use their recorded mean state.  Parent links follow episode -> passage ->
    frame, but all three levels remain independently queryable. Passage
    snapshots exclude continuation outcomes learned after the boundary.

    ``key_builder`` is an optional caller-supplied function
    ``(kind, record) -> MemoryKeys | mapping | None``.  It is how a text or
    dialogue adapter adds content/entity keys without teaching the core any
    task vocabulary.
    """
    if frame_limit is not None and int(frame_limit) < 0:
        raise ValueError("frame_limit must be non-negative")
    graph = MemoryGraph()
    episode_nodes: Dict[int, int] = {}
    passage_nodes: Dict[int, int] = {}

    def build_keys(kind: str, record):
        if key_builder is None:
            return None
        built = key_builder(kind, record)
        if built is None:
            return None
        if isinstance(built, MemoryKeys):
            return built
        return MemoryKeys(**dict(built))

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
                keys=build_keys("episode", episode),
                context=MemoryContext(
                    level=2,
                    episode=int(episode.episode),
                    step=int(episode.count) - 1,
                ),
                stats=MemoryStats(
                    count=int(episode.count),
                    support=float(episode.count),
                    recency=float(episode.count),
                    last_seen=int(episode.count),
                ),
            )
            episode_nodes[int(episode.episode)] = node.id

    passage_for_frame: Dict[int, int] = {}
    first_frame = 0 if frame_limit is None else max(0, len(tree.frames) - int(frame_limit))
    if include_frames:
        for index, passage in enumerate(tree.passages):
            for frame_index in range(max(first_frame, int(passage.first)), int(passage.stop)):
                passage_for_frame[frame_index] = index

    if include_passages:
        episode_origins = {}
        for index, passage in enumerate(tree.passages):
            origin = episode_origins.setdefault(passage.episode, int(passage.first))
            key = getattr(passage, "mean", None)
            if key is None:
                continue
            parent = episode_nodes.get(int(passage.episode))
            # stop is global and exclusive. Avoid reloading archived frames.
            last_step = int(passage.stop) - origin - 1
            # Don't give adapters the future outcome through the key either.
            boundary = replace(
                passage, tail_end=None, tail_net=0.0, tail_steps=0,
                feedback=None,  # links acquire residual shares at settlement
                duration_forecast=None, transfer_forecast=None,  # next-passage outcomes
            ) if key_builder is not None else passage
            node = graph.add(
                "passage",
                key,
                {
                    "episode": int(passage.episode),
                    "source": passage.source,
                    "target": passage.target,
                    "end": passage.end,
                    "count": int(passage.count),
                    "net": float(passage.net),
                },
                parent=parent,
                metadata={"passage": int(index)},
                keys=build_keys("passage", boundary),
                context=MemoryContext(
                    level=1,
                    episode=int(passage.episode),
                    step=last_step,
                    passage=int(index),
                    schema=passage.schema,
                    source=passage.source,
                    target=passage.target,
                ),
                stats=MemoryStats(
                    count=int(passage.count),
                    support=float(passage.count),
                    recency=float(passage.stop),
                    last_seen=int(passage.stop),
                ),
            )
            passage_nodes[int(index)] = node.id

    if include_frames:
        for frame_index in range(first_frame, len(tree.frames)):
            frame = tree.frames[frame_index]
            parent_index = passage_for_frame.get(frame_index)
            parent = passage_nodes.get(parent_index) if parent_index is not None else None
            passage = (
                tree.passages[parent_index]
                if parent_index is not None else None
            )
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
                    "net": float(frame.reward) - float(frame.pain),
                    "error": frame.error,
                    "done": bool(frame.done),
                },
                parent=parent,
                metadata={"frame": int(frame_index)},
                keys=build_keys("frame", frame),
                context=MemoryContext(
                    level=0,
                    episode=int(frame.episode),
                    step=int(frame.step),
                    passage=parent_index,
                    schema=None if passage is None else passage.schema,
                    action=int(frame.action),
                    demand=frame.demand,
                    factor=frame.factor,
                ),
                stats=MemoryStats(
                    count=1,
                    support=1.0,
                    recency=float(frame_index),
                    uncertainty=(
                        0.0 if frame.error is None else float(frame.error)
                    ),
                    last_seen=int(frame_index),
                ),
            )

    return graph
