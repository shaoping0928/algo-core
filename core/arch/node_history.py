"""Bounded address index for forecasts already committed to an ExperienceTree."""
from collections import deque
from dataclasses import dataclass
from heapq import merge
from itertools import groupby, islice
from math import isfinite
from numbers import Integral


@dataclass(frozen=True, slots=True)
class NodeEvidence:
    """The residual belongs to the deployed forecast, even during shadow trials."""
    node_id: int
    coord: int
    predicted: float
    actual: float
    residual: float
    index: int
    applied_rules: tuple[tuple[str, int], ...]
    shadow_rules: tuple[tuple[str, int], ...]
    unknown_rules: tuple[tuple[str, int], ...]


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


class NodeHistory:
    """The last capacity predicted frames, indexed by coordinate and residual sign.

    Every forecast covers the entire observation layout. Entries without a
    forecast consume no space. A node can own several coordinates, including
    coordinates with opposite residuals on the very same frame.
    """

    def __init__(self, node_ids, capacity):
        ids = tuple(node_ids)
        if not ids or not all(_integer(n) and n >= 0 for n in ids):
            raise ValueError("expected non-negative integer observation node IDs")
        if not _integer(capacity) or capacity < 1:
            raise ValueError("node history capacity must be a positive integer")
        self.node_ids = tuple(map(int, ids))
        self.capacity = int(capacity)
        self._coords = {}
        for i, node in enumerate(self.node_ids):
            self._coords.setdefault(node, []).append(i)
        self._recent = deque()
        self._signed = [{s: deque() for s in (-1, 0, 1)} for _ in ids]

    def validate(self, frame):
        if len(frame.after) != len(self.node_ids) or len(frame.before) != len(self.node_ids):
            raise ValueError("observation width disagrees with node history layout")
        if not all(map(isfinite, frame.before)) or not all(map(isfinite, frame.after)):
            raise ValueError("non-finite node observation")
        if frame.prediction is not None and (
                len(frame.prediction) != len(self.node_ids) or not all(map(isfinite, frame.prediction))
                or frame.error is None or not isfinite(frame.error)):
            raise ValueError("invalid or non-finite node forecast")

    def add(self, index, frame):
        if frame.prediction is None:
            return
        if len(self._recent) == self.capacity:
            oldest = self._recent.popleft()
            for groups in self._signed:
                for postings in groups.values():
                    if postings and postings[0] == oldest:
                        postings.popleft()
                        break
        self._recent.append(index)
        for groups, actual, predicted in zip(self._signed, frame.after, frame.prediction):
            groups[(actual > predicted) - (actual < predicted)].append(index)

    def addresses(self, node_id, *, coord=None, sign=None, before=None, limit=32):
        """Newest matching frame addresses, at most once each, strictly before the cutoff."""
        if not _integer(node_id) or (coord is not None and not _integer(coord)):
            raise ValueError("expected integer node and coordinate")
        if sign is not None and (not _integer(sign) or sign not in (-1, 0, 1)):
            raise ValueError("expected residual sign -1, 0, 1 or None")
        if not _integer(limit) or limit < 0 or (before is not None and not _integer(before)):
            raise ValueError("expected an integer cutoff and non-negative limit")
        coords = self._coords.get(node_id)
        if not coords or (coord is not None and coord not in coords):
            return ()
        if sign is None:
            indices = reversed(self._recent)
        else:
            selected = coords if coord is None else (coord,)
            ordered = merge(*(reversed(self._signed[i][sign]) for i in selected), reverse=True)
            indices = (i for i, _ in groupby(ordered))
        return tuple(islice((i for i in indices if before is None or i < before), min(int(limit), self.capacity)))

    def research_window(self, coord, window, capacity):
        """Include controls back to the last `window` nonzero residuals.

        For a sparse coordinate the interval widens until the history limit.
        Only a discrepancy in the latest window can open a new investigation.
        """
        if not _integer(coord) or not 0 <= coord < len(self.node_ids):
            raise IndexError(coord)
        if not _integer(window) or not _integer(capacity) or not 1 <= window <= capacity:
            raise ValueError("expected a positive window within the research budget")
        if len(self._recent) < window:
            return ()
        groups = self._signed[coord]
        misses = tuple(islice(merge(reversed(groups[1]), reversed(groups[-1]), reverse=True),
                              int(window)))
        if not misses or misses[0] < self._recent[-window]:
            return ()
        oldest = misses[-1] if len(misses) == window else None
        result = []
        for index in islice(reversed(self._recent), min(int(capacity), self.capacity)):
            result.append(index)
            if index == oldest:
                break
        return tuple(result)

    def evidence(self, index, coord, frame):
        if not _integer(coord) or not 0 <= coord < len(self.node_ids):
            raise IndexError(coord)
        if frame.prediction is None:
            return None
        predicted = frame.prediction[coord]
        actual = frame.after[coord]
        applied, shadow, unknown = [], [], []
        for use in frame.rule_uses or ():
            if use.get("coord") != coord:
                continue
            flag = use.get("applied")
            dest = applied if flag is True else shadow if flag is False else unknown
            for rule in use.get("votes", (use,)):
                if isinstance(rule.get("rule_id"), str) and _integer(rule.get("version")):
                    dest.append((rule["rule_id"], rule["version"]))
        return NodeEvidence(self.node_ids[coord], coord, predicted, actual, actual - predicted,
                            index, tuple(applied), tuple(shadow), tuple(unknown))
