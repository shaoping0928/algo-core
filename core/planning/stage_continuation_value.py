"""Estimate finite-horizon continuation value from realized stage transitions."""

import numpy as np


class StageContinuationValue:
    """Predict future native feedback along the behavior represented by the data.

    Counts cover observed transition intervals. A terminal destination has zero
    continuation. Censored intervals are excluded by the caller.
    """

    def fit(self, parent, counts, reward_sum, *, steps=4, shrinkage=128.0, terminal=None):
        self.parent = np.asarray(parent, dtype=np.int64)
        counts = np.asarray(counts, dtype=np.float64)
        reward_sum = np.asarray(reward_sum, dtype=np.float64)
        size = len(self.parent)
        if counts.shape != (size, size) or reward_sum.shape != (size,):
            raise ValueError("counts must be square on leaf states with one reward total per leaf")
        if (not np.isfinite(counts).all() or not np.isfinite(reward_sum).all()
                or np.any(counts < 0) or not np.isfinite(shrinkage) or shrinkage <= 0 or steps < 1):
            raise ValueError("expected finite counts, rewards and positive steps and shrinkage")
        if terminal is not None and not 0 <= terminal < size:
            raise ValueError("terminal must index an existing leaf")
        self.support = counts.sum(axis=1)
        n = float(self.support.sum())
        if n == 0:
            raise ValueError("no observed transitions")
        self.baseline = float(reward_sum.sum() / n)
        overall_prob = counts.sum(axis=0) / n
        group = np.eye(int(self.parent.max()) + 1)[self.parent]
        group_counts = group.T @ counts
        group_support = group_counts.sum(axis=1, keepdims=True)
        group_prob = (group_counts + shrinkage * overall_prob) / (group_support + shrinkage)
        group_reward = (group.T @ reward_sum + shrinkage * self.baseline) / (group_support[:, 0] + shrinkage)
        p = (counts + shrinkage * group_prob[self.parent]) / (self.support[:, None] + shrinkage)
        reward = (reward_sum + shrinkage * group_reward[self.parent]) / (self.support + shrinkage)
        if terminal is not None:
            p[terminal] = 0.0
            reward[terminal] = 0.0
        self.interval_value = reward
        self.steps = int(steps)
        value = np.zeros_like(reward)
        for _ in range(self.steps):
            value = reward + p @ value
        self.value = value / self.steps
        return self

    def centered(self, leaf_ids):
        mean = float(self.support @ self.value / self.support.sum())
        return self.value[np.asarray(leaf_ids, dtype=np.int64)] - mean
