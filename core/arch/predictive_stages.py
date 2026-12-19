"""Observation-only nested stage partitions, independent of actions and value."""
from dataclasses import dataclass

import numpy as np

from .experience_tree import Summary


@dataclass(frozen=True)
class Split:
    axis: np.ndarray
    threshold: float
    band: float


def _fit_map(x, y, penalty):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    z = (x-center) / scale
    gram = z.T @ z
    gram.flat[::len(gram)+1] += penalty * len(x)
    weights = np.linalg.solve(gram, z.T @ (y-y.mean(axis=0)))
    return weights / scale[:, None]


def prediction_plane(x, weights, min_count, hysteresis):
    """Separate the largest variation in predicted outcomes, or abstain."""
    estimates = x @ weights
    estimates -= estimates.mean(axis=0)
    axis = weights @ np.linalg.eigh(estimates.T @ estimates)[1][:, -1]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    score = x @ axis
    spread = float(score.std())
    threshold = float(np.median(score))
    right = score > threshold
    if spread < 1e-10 or min(right.sum(), (~right).sum()) < min_count:
        return None
    return Split(axis, threshold, hysteresis*spread), right


@dataclass(frozen=True)
class PredictiveStages:
    """Learn fixed split planes from paired observations and realized futures.

    Parent splits separate estimates of distant observations. Within each
    parent, child splits separate estimates of nearer observations. Each
    path is a stable integer within a frozen partition. The optional previous
    leaf belongs to the caller, so branches never share a mutable cursor.
    """
    splits: dict[int, Split | None]
    parent_depth: int
    depth: int
    width: int

    @classmethod
    def fit(cls, observations, near, far, *, parent_depth=3, child_depth=3,
            penalty=.1, hysteresis=.25, min_count=16):
        x, near, far = (np.asarray(a, dtype=float) for a in (observations, near, far))
        if any(a.ndim != 2 or len(a) != len(x) or not a.size or not np.isfinite(a).all()
               for a in (x, near, far)):
            raise ValueError("need finite aligned observation and future matrices")
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 1
               for v in (parent_depth, child_depth, min_count)):
            raise ValueError("depths and minimum count must be positive integers")
        if (not np.isfinite(penalty) or penalty <= 0 or not np.isfinite(hysteresis)
                or hysteresis < 0):
            raise ValueError("invalid stage partition settings")
        distant = _fit_map(x, far, penalty)
        local = _fit_map(x, near, penalty)
        splits = {}
        depth = parent_depth + child_depth

        def grow(ids, key, level):
            if level == depth or len(ids) < 2*min_count:
                return
            w = distant if level < parent_depth else local
            plane = prediction_plane(x[ids], w, min_count, hysteresis)
            if plane is None:
                # Constant distant outcomes need just one parent. Still allow
                # its nearer outcomes to distinguish children.
                if level < parent_depth:
                    splits[key] = None
                    grow(ids, 2*key, level+1)
                return
            splits[key], right = plane
            grow(ids[~right], 2*key, level+1)
            grow(ids[right], 2*key+1, level+1)

        grow(np.arange(len(x)), 1, 0)
        return cls(splits, parent_depth, depth, x.shape[1])

    def route(self, observation, previous=None):
        """Return (parent, leaf). Hold a side inside its band only on the same path."""
        x = np.asarray(observation)
        if x.shape != (self.width,) or not np.isfinite(x).all():
            raise ValueError("invalid observation")
        key = 1
        for level in range(self.depth):
            if key not in self.splits:
                key <<= self.depth-level
                break
            split = self.splits[key]
            if split is None:
                key *= 2
                continue
            delta = x @ split.axis - split.threshold
            right = delta > 0
            if previous is not None and abs(delta) <= split.band:
                old = int(previous) >> (self.depth-level-1)
                if old >> 1 == key:
                    right = old & 1
            key = 2*key + int(right)
        return key >> (self.depth-self.parent_depth), key


@dataclass(slots=True)
class StageSummary(Summary):
    identity: int = 0


class StageHistory:
    """One real stream. Frames belong to leaves and whole leaves to parents.

    Both summaries weight individual observations, so unequal child lengths
    do not distort the parent. A read returns copies of the current prefix.
    """

    def __init__(self):
        self.leaves = []
        self.parents = []
        self.path = None
        self.previous = None
        self.steps = 0

    def observe(self, path, observation):
        x = np.asarray(observation, dtype=float)
        if (x.ndim != 1 or not x.size or not np.isfinite(x).all()
                or (self.previous is not None and self.previous.shape != x.shape)):
            raise ValueError("invalid observation")
        parent, leaf = path
        path = (parent, leaf)
        if self.path is None or path[0] != self.path[0]:
            if self.parents:
                self.parents[-1].end = "cut"
            self.parents.append(StageSummary(0, len(self.leaves), len(self.leaves), identity=parent))
        if self.path != path:
            if self.leaves:
                self.leaves[-1].end = "cut"
            self.leaves.append(StageSummary(0, self.steps, self.steps, identity=leaf))
            self.parents[-1].stop += 1
        movement = np.zeros_like(x) if self.previous is None else np.abs(x-self.previous)
        self.steps += 1
        self.leaves[-1].stop = self.steps
        self.path = path
        self.previous = x.copy()
        for summary in (self.leaves[-1], self.parents[-1]):
            summary.update(x, movement, 0.)
        return np.asarray([s.mean for s in (self.leaves[-1], self.parents[-1])])
