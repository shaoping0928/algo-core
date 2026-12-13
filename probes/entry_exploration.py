"""Counterfactual-free training control matched only on per-round action counts."""
from copy import deepcopy

import numpy as np


class MatchedRandom:
    def __init__(self, system, reference, replicate=0):
        self.system = system
        self.rng = np.random.default_rng([system.config.seed, 7721, replicate])
        self.budgets = []
        start = 0
        for block in reference["rounds"]:
            actions = block["actions"]
            self.budgets.append(sum(actions[c["index"]-start] == c["after"] for c in block["changes"]))
            start += len(actions)
        self.positions = set()
        self.changes = []

    def schedule(self, index):
        count = self.budgets[index]
        if not count:
            return
        behavior = self.system.behavior
        policy = getattr(behavior, "inner", behavior)
        # Sample uniformly among planner steps, keeping epsilon behavior and
        # its random number stream exactly intact. No world data are read.
        rng = deepcopy(policy.rng)
        start = len(self.system.experience_tree.frames)
        available = []
        for i in range(self.system.config.steps_per_round):
            if rng.rand() < policy.epsilon:
                rng.randint(len(policy.action_space))
            else:
                available.append(start + i)
        self.positions = set(self.rng.choice(available, count, replace=False).tolist())

    def __call__(self, rank, actions, best):
        index = len(self.system.experience_tree.frames)
        if index not in self.positions:
            return best
        self.positions.remove(index)
        alternative = self.rng.choice(np.unique(actions[actions != actions[best]]))
        choices = np.flatnonzero(actions == alternative)
        target = int(choices[np.argmin(rank[choices])])
        self.changes.append(dict(index=index, before=int(actions[best]), after=int(alternative),
                                 cost_gap=float(rank[target] - rank[best])))
        return target

    def finish(self):
        if self.positions:
            raise ValueError("exploration budget did not match actual planning steps")
        changes, self.changes = self.changes, []
        return dict(stats={}, rules=[], changes=changes)
