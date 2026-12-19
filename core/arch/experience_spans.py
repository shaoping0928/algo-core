"""Bounded dyadic views of committed frames, independent of stage boundaries.

Only observe() changes the index. A key is (absolute first frame, length).
Child keys follow from interval arithmetic. Actions are recovered from the
tree; a candidate never imports an old prediction, reward or control credit.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from itertools import islice

import numpy as np


@dataclass(frozen=True, slots=True)
class ExperienceSpan:
    first: int
    stop: int
    episode: int
    step: int
    version: int
    first_action: int
    entry: tuple[float, ...]
    # A terminal observation may already be the environment's reset state.
    exit: tuple[float, ...] | None
    first_event: tuple[int, str] | None
    first_pain: int | None
    terminal: int | None

    @property
    def children(self):
        half = (self.stop - self.first) // 2
        return ((self.first, half), (self.first + half, half)) if half else ()

    def joined(self, other):
        length = self.stop - self.first
        if (self.stop != other.first or self.episode != other.episode
                or self.version != other.version or self.terminal is not None
                or length != other.stop - other.first or self.step + length != other.step
                or self.exit != other.entry):
            return None
        return ExperienceSpan(
            self.first, other.stop, self.episode, self.step, self.version,
            self.first_action, self.entry, other.exit, self.first_event or other.first_event,
            self.first_pain if self.first_pain is not None else other.first_pain,
            other.terminal,
        )


class ExperienceSpans:
    """Index episode-aligned powers of two in the most recent capacity frames.

    Terminal spans may propose actions on equal terms with all other spans.
    Terminal endpoints cannot seed a continuation. Nonterminal cuts belong
    to the interval that observed them and do not interrupt physical time.
    """

    def __init__(self, max_span=32, *, capacity=4096, candidates=64):
        if any(type(n) is not int or n < 1 for n in (max_span, capacity, candidates)):
            raise ValueError("positive integer span, capacity and candidate budget required")
        self.max_span = max_span
        self.capacity = capacity
        self.candidates = candidates
        self._levels = {1 << k: OrderedDict() for k in range(min(max_span, capacity).bit_length())}
        self._actions = {}
        self._counts = Counter()
        self._stop = 0

    def _floor(self, tree):
        # Archived frames remain in the fact log but are outside this view.
        limit = min(tree.frame_window or self.capacity, self.capacity)
        return max(0, len(tree.frames) - limit)

    def _expire(self, floor):
        for h, level in self._levels.items():
            while level and next(iter(level)) < floor:
                _, old = level.popitem(last=False)
                key = h, old.first_action
                starts = self._actions[key]
                starts.popleft()
                if not starts:
                    del self._actions[key]

    def observe(self, tree, version):
        """Index just the last commit. Missing observations break all joins over the gap."""
        stop = len(tree.frames)
        if stop == self._stop:
            return
        if stop < self._stop:
            raise ValueError("experience stream moved backwards")
        self._expire(self._floor(tree))
        f = tree.frames[-1]
        i = stop - 1
        node = ExperienceSpan(
            i, stop, f.episode, f.step, int(version), f.action, tuple(f.before),
            None if f.done else tuple(f.after),
            (i, f.cut) if f.cut is not None and not f.done else None,
            i if f.pain != 0 else None, i if f.done else None,
        )
        h = 1
        while node is not None:
            self._levels[h][node.first] = node
            self._actions.setdefault((h, node.first_action), deque()).append(node.first)
            self._counts[h] += 1
            if 2*h not in self._levels or (f.step + 1) % (2*h):
                break
            left = self._levels[h].get(node.first - h)
            node = None if left is None else left.joined(node)
            h *= 2
        self._stop = stop

    def get(self, tree, first, horizon):
        """Resolve a child or root key only while its entire interval is live."""
        if first < self._floor(tree) or len(tree.frames) < self._stop:
            return None
        return self._levels.get(horizon, {}).get(first)

    def actions(self, tree, first, horizon):
        span = self.get(tree, first, horizon)
        if span is None:
            return None
        result = []
        for i in range(first, span.stop):
            f = tree.frames[i]
            leaf = self._levels[1][i]
            if (f.episode != span.episode or f.step != span.step + i - first
                    or f.done != (span.terminal == i) or f.action != leaf.first_action
                    or tuple(f.before) != leaf.entry or (not f.done and tuple(f.after) != leaf.exit)):
                return None
            result.append(f.action)
        return tuple(result)

    def suggest(self, tree, before, action, horizon):
        """Nearest entry among recent same-first-action spans. Ties prefer the newest.

        Reusing an action word across model versions is allowed. No score or
        endpoint from the historical model accompanies it.
        """
        starts = self._actions.get((horizon, int(action)))
        if not starts or len(tree.frames) < self._stop:
            return None
        floor = self._floor(tree)
        level = self._levels[horizon]
        nodes = [level[i] for i in islice(reversed(starts), self.candidates) if i >= floor]
        if not nodes:
            return None
        query = np.asarray(before, dtype=float).reshape(-1)
        entries = np.asarray([n.entry for n in nodes], dtype=float)
        if entries.shape[1] != query.size or not np.isfinite(query).all():
            return None
        scale = np.ptp(entries, axis=0)
        distance = ((entries - query) / np.where(scale > 0, scale, 1.)) ** 2
        chosen = nodes[int(np.argmin(distance.sum(axis=1)))]
        return self.actions(tree, chosen.first, horizon)

    def report(self):
        return dict(stop=self._stop, capacity=self.capacity, candidates=self.candidates,
                    levels={str(h): dict(built=self._counts[h], live=len(level),
                                         with_event=sum(n.first_event is not None for n in level.values()),
                                         terminal=sum(n.terminal is not None for n in level.values()))
                            for h, level in self._levels.items()})
