"""Bounded structural observations and retention of useful relay operands."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from hashlib import blake2b

import numpy as np

from .internal_control import Source


@dataclass
class _Relation:
    cost: int
    last: int
    recent: deque
    hits: int = 0
    opportunities: int = 0
    pair: tuple = ()
    promoted: bool = False
    reuse: deque = field(default_factory=deque)
    origin: Source | None = None

    @property
    def balance(self):
        return sum(outcome for _, outcome in self.reuse)

    @property
    def support(self):
        return 2 * self.hits - self.opportunities


class StructuralMemory:
    """Remember useful operands separately from their originating paths.

    A structural trial asks whether an accessible point has exactly one
    distinct partner under this expression, in the presence of alternatives.
    The discovery observation cannot confirm its own hypothesis.
    """

    def __init__(self, width, minimum, capacity, reuse_window=0, search="standard"):
        self.width = width
        self.minimum = minimum
        self.capacity = capacity
        self.reuse_window = reuse_window
        self.search = search
        self.candidates = {}
        self.roots = ()
        self.step = 0

    @staticmethod
    def partner(column, anchors, fingerprints):
        if len(column) < 3 or not np.isfinite(column).all():
            return ()
        # Do not pick an arbitrary explanation if several sources match.
        pair = ()
        for i in anchors:
            indices = np.flatnonzero(column == column[i])
            if len(indices) > 2:
                return ()
            if len(indices) == 2:
                found = tuple(sorted(fingerprints[j] for j in indices))
                if pair and found != pair:
                    return ()
                pair = found
        return pair

    def inspect(self, index, anchors):
        """Pure observation of previously registered revisions."""
        index.internal_roots = self.roots
        if self.search in ("recall", "explore"):
            # Only freeze eligibility here. The join targets do not exist
            # until after the factual forecast has been settled.
            index.archive = tuple(k for k, s in self.candidates.items()
                                  if s.promoted and k not in index.graph.roots)
            if self.search == "explore":
                # Reserve a single trial for a concept more than halfway
                # to promotion, measured before observing this snapshot.
                index.reserve = tuple(k for k, s in self.candidates.items()
                                      if not s.promoted and 2 * s.support > self.minimum
                                      and k not in index.graph.roots)
        if not anchors or len(index.rows) < 3:
            return
        index.anchors = anchors
        # Stable across process restarts and insensitive to row order or
        # signed zero. Python's numeric hash aliases -1 and -2, for example.
        index.fingerprints = tuple(blake2b(row.tobytes(), digest_size=16).digest()
                                   for row in (index.x + 0.).astype("<f8", copy=False))
        index.structural_trials = {
            root: self.partner(index.values[root], anchors, index.fingerprints)
            for root in self.candidates
        }

    def settle(self, index, contributors=(), correct=False, published=(), *, origin=None):
        if not index.anchors and not self.reuse_window:
            return
        self.step += 1
        if self.reuse_window:
            # Only retention is affected. Neither promotion nor path
            # confirmation may use downstream outcomes as structural facts.
            for root, stat in self.candidates.items():
                while stat.reuse and stat.reuse[0][0] <= self.step - self.reuse_window:
                    stat.reuse.popleft()
                if stat.promoted and root in contributors:
                    stat.reuse.append((self.step, 1 if correct else -1))
        if index.anchors:
            self._observe(index, origin)
        rotate = (self.search in ("rotate", "recall", "explore") and index.session.columns
                  and not index.session.solved)
        self._select(published, index.private_seeds if rotate else ())

    def _observe(self, index, origin):
        context = blake2b(b"".join(sorted(index.fingerprints)), digest_size=16).digest()
        for root, pair in index.structural_trials.items():
            stat = self.candidates[root]
            signature = pair or (context,)
            if signature in stat.recent:
                continue
            stat.recent.append(signature)
            stat.opportunities += 1
            if pair:
                stat.last = self.step
                stat.pair = pair
                stat.hits += 1
                # Demand repeatable structure before promotion. Once learned,
                # a change of context can make an operand useful precisely
                # because it no longer resolves the entire relation by itself.
                if stat.support >= self.minimum:
                    stat.promoted = True

        # Retain incidental discoveries from the same bounded search,
        # including expressions that never produced a pointer proposal.
        graph = index.graph
        for root, column in index.session.columns.items():
            if root in self.candidates or not graph.nodes[root]["children"]:
                continue
            pair = self.partner(column, index.anchors, index.fingerprints)
            if pair:
                cost = len(graph.snapshot([root])["nodes"])
                recent = deque([pair], maxlen=self.minimum + 1)
                # A seed was already available when this search began.
                source = None if root in graph.roots or root in index.private_seeds else origin
                self.candidates[root] = _Relation(cost, self.step, recent, pair=pair, origin=source)

    def _select(self, published=(), tried=()):
        def priority(root):
            stat = self.candidates[root]
            return (stat.promoted, stat.balance, stat.last if stat.promoted else stat.support,
                    stat.last, -stat.cost)

        ordered = sorted(self.candidates, key=priority, reverse=True)
        if self.search != "standard" and len(ordered) > self.capacity:
            # One representative per distinct observation pair before
            # retaining alternate explanations for already covered pairs.
            representatives = {}
            for key in ordered:
                representatives.setdefault(self.candidates[key].pair, key)
            keep = set(representatives.values())
            ordered = [k for k in ordered if k in keep] + [k for k in ordered if k not in keep]
        # Reserve room for at least one challenger when established
        # concepts (including aliases) would otherwise occupy every slot.
        if (len(ordered) > self.capacity > 1
                and all(self.candidates[k].promoted for k in ordered[:self.capacity])):
            newcomer = next((k for k in ordered if not self.candidates[k].promoted), None)
            if newcomer:
                ordered[self.capacity - 1] = newcomer
        self.candidates = {k: self.candidates[k] for k in ordered[:self.capacity]}
        # Prefer a compact representative per observed pair so algebraic
        # aliases cannot use every available operand slot.
        selected = {}
        for root, stat in self.candidates.items():
            # Public operands are already supplied by the prediction DAG.
            if stat.promoted and root not in published:
                selected.setdefault(stat.pair, root)
        options = list(selected.values())
        if tried and len(options) > self.width:
            # After an unsuccessful search let other representatives try
            # next. No additional expressions are evaluated in this step.
            tried_pairs = {self.candidates[k].pair for k in tried if k in self.candidates}
            options.sort(key=lambda k: (-self.candidates[k].balance,
                                        self.candidates[k].pair in tried_pairs))
        self.roots = tuple(options[:self.width])
