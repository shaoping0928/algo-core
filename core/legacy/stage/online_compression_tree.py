"""Causal span summaries and a transition forecast over a growing memory tree."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SummaryNode:
    start: int
    end: int
    mean: np.ndarray
    children: tuple = ()


class OnlineCompressionTree:
    """A frontier of adjacent binary merges. Forks share completed nodes."""

    def __init__(self, width, span, detail_levels):
        self.span = span
        self.detail_levels = detail_levels
        self.steps = 0
        self.roots = []
        self.active = np.zeros(width, dtype=np.float32)
        self.total = np.zeros_like(self.active)
        self.latest_leaf = self.active.copy()
        self.latest_parent = self.active.copy()
        self.direction = self.active.copy()

    def copy(self):
        child = OnlineCompressionTree(len(self.active), self.span, self.detail_levels)
        child.steps = self.steps
        child.roots = self.roots.copy()
        child.active = self.active.copy()
        child.total = self.total.copy()
        child.latest_leaf = self.latest_leaf
        child.latest_parent = self.latest_parent
        child.direction = self.direction
        return child

    def observe(self, feature):
        self.active += feature
        self.steps += 1
        if self.steps % self.span:
            return False
        self.total += self.active
        self.latest_leaf = self.active / self.span
        self.active.fill(0)
        node = SummaryNode(self.steps - self.span, self.steps, self.latest_leaf)
        level = 0
        while level < len(self.roots) and self.roots[level] is not None:
            previous = self.roots[level]
            self.roots[level] = None
            children = (previous, node) if level < self.detail_levels else ()
            node = SummaryNode(previous.start, node.end, (previous.mean + node.mean) * 0.5, children)
            level += 1
            if level == 2:
                self.latest_parent = node.mean
        if level == len(self.roots):
            self.roots.append(node)
        else:
            self.roots[level] = node
        return True

    def summary(self):
        return np.concatenate((self.total / max(self.steps, 1), self.latest_leaf, self.latest_parent))


class HierarchicalObservationForecast:
    """Predict the mean of the next two spans from completed history."""

    def __init__(self, observations, span=32, detail_levels=5):
        self.observations = np.asarray(observations, dtype=np.float32).copy()
        if self.observations.ndim != 2 or not len(self.observations) or span < 1 or detail_levels < 0:
            raise ValueError("Expected an observation table, positive span and nonnegative depth")
        self.span = span
        self.detail_levels = detail_levels
        self.width = self.observations.shape[1]
        self.weights = None

    def start(self):
        return OnlineCompressionTree(self.width, self.span, self.detail_levels)

    def observe(self, tree, observation):
        if tree.observe(self.observations[observation]):
            tree.direction = tree.summary() @ self.weights

    def _summaries(self, streams):
        """Batch equivalent of the tree's summary at every closed boundary."""
        n = streams.shape[1] // self.span
        closed = np.zeros((len(streams), n, self.width), dtype=np.float32)
        for offset in range(self.span):
            closed += self.observations[streams[:, offset:n * self.span:self.span]]
        closed /= self.span
        total = np.cumsum(closed, axis=1) / np.arange(1, n + 1, dtype=np.float32)[None, :, None]
        parent = np.zeros_like(closed)
        groups = n // 4
        if groups:
            coarse = closed[:, :groups * 4].reshape(len(streams), groups, 4, self.width).mean(axis=2)
            parent[:, 3:] = coarse[:, np.arange(4, n + 1) // 4 - 1]
        return np.concatenate((total, closed, parent), axis=2), closed

    def fit(self, streams):
        summary, closed = self._summaries(streams)
        if closed.shape[1] < 3:
            raise ValueError("Forecast fitting requires at least three completed spans")
        x = summary[:, :-2].reshape(-1, self.width * 3).astype(np.float64)
        y = ((closed[:, 1:-1] + closed[:, 2:]) * 0.5).reshape(-1, self.width)
        penalty = 1e-3 * len(x)
        self.weights = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y).astype(np.float32)

    def block_directions(self, streams):
        summary, _ = self._summaries(streams)
        first = np.zeros((len(streams), 1, self.width), dtype=np.float32)
        return np.concatenate((first, summary @ self.weights), axis=1)

    def forecast_errors(self, streams):
        summary, closed = self._summaries(streams)
        target = (closed[:, 1:-1] + closed[:, 2:]) * 0.5
        before = summary[:, :-2]
        return {
            "overall": float(np.mean((before[..., :self.width] - target) ** 2)),
            "latest_leaf": float(np.mean((closed[:, :-2] - target) ** 2)),
            "forecast": float(np.mean((before @ self.weights - target) ** 2)),
        }
