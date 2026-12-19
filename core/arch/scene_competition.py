"""Prospective comparisons to a fixed discovery leader within one scene.

One real outcome is shared by all forecasts at its address. Historical fit
quality and proposed experiments are never votes. A win for coverage does
not constitute a counterexample to the narrower implication.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import combinations


@dataclass
class _Contest:
    since: int
    episodes: Counter = field(default_factory=Counter)
    frames: Counter = field(default_factory=Counter)
    examples: dict = field(default_factory=dict)
    pending: Counter = field(default_factory=Counter)

    def observe(self, leader, rival, outcome, key):
        if leader:
            self.pending["left_hit" if outcome else "left_alarm"] += 1
        if rival:
            self.pending["hit" if outcome else "alarm"] += 1
        if leader == rival:
            return
        result = "win" if rival == outcome else "loss"
        self.pending[result] += 1
        self.examples.setdefault(result, dict(address=key, unexpected=outcome,
                                              leader=bool(leader), rival=bool(rival)))

    def close(self):
        if not self.pending:
            return
        self.frames.update(self.pending)
        for pos, neg, tie in (("win", "loss", "draw"), ("hit", "alarm", "mixed"),
                              ("left_hit", "left_alarm", "left_mixed")):
            a, b = self.pending[pos], self.pending[neg]
            if a or b:
                self.episodes[pos if a > b else neg if b > a else tie] += 1
        self.pending.clear()

    def flipped(self):
        """The same pair can reappear in reversed order after a refit."""
        swap = {"win": "loss", "hit": "left_hit", "alarm": "left_alarm", "mixed": "left_mixed"}
        swap.update({v: k for k, v in swap.items()})

        def invert(counts):
            return Counter({swap.get(k, k): v for k, v in counts.items()})

        examples = {swap[k]: dict(row, leader=row["rival"], rival=row["leader"])
                    for k, row in self.examples.items()}
        return _Contest(self.since, invert(self.episodes), invert(self.frames), examples)

    def winner(self):
        # Require independent wins, fewer errors overall, and positive
        # evidence for the rival itself. Mere silence cannot take first place.
        margin = self.episodes["win"] - self.episodes["loss"]
        errors_saved = self.frames["win"] - self.frames["loss"]
        if margin >= 2 and errors_saved > 0 and self.episodes["hit"] - self.episodes["alarm"] >= 2:
            return 1
        if (margin <= -2 and errors_saved < 0
                and self.episodes["left_hit"] - self.episodes["left_alarm"] >= 2):
            return -1
        return 0

    def report(self):
        return dict(since=self.since, episodes=dict(self.episodes), frames=dict(self.frames),
                    examples=dict(self.examples), winner=self.winner())


class SceneCompetition:
    """A challenger beating the same weak leader has not beaten its peers."""

    def __init__(self, version, proposals, names, previous):
        # Relation columns can move on refit. Use the expression and exact
        # threshold, independent of conjunction order or printed precision.
        self.keys = [tuple(sorted((names[t.col], t.threshold, t.above) for t in p.tests))
                     for p in proposals]
        self.pairs = {}
        history = {}
        self.selected = 0
        for old in previous:
            if old.keys[0] == self.keys[0] and old.keys[old.selected] in self.keys:
                self.selected = self.keys.index(old.keys[old.selected])
            for (i, j), contest in old.pairs.items():
                pair = old.keys[i], old.keys[j]
                history[frozenset(pair)] = pair, contest
        for i, j in combinations(range(len(self.keys)), 2):
            # Snapshot the latest identical pair. Never sum overlapping versions.
            pair = self.keys[i], self.keys[j]
            last = history.get(frozenset(pair))
            if last:
                order, source = last
                contest = deepcopy(source) if order == pair else source.flipped()
            else:
                contest = _Contest(version)
            self.pairs[i, j] = contest
        self.close()
        self.scores = Counter()

    def observe(self, forecasts, observed, unexpected, key, frozen):
        choice = forecasts[self.selected]
        if choice is None:
            self.scores["unknown"] += 1
            return
        self.scores["scored"] += 1
        if choice:
            self.scores["hits" if unexpected else "false_alarms"] += 1
        elif unexpected:
            self.scores["misses"] += 1
        if choice != forecasts[0]:
            self.scores["saved" if choice == unexpected else "added"] += 1
        if frozen or not any(forecasts):
            return
        for (i, j), contest in self.pairs.items():
            if forecasts[i] == observed[i] and forecasts[j] == observed[j]:
                contest.observe(forecasts[i], forecasts[j], unexpected, key)

    def close(self):
        for contest in self.pairs.values():
            contest.close()
        self.eligible = [j for j in range(1, len(self.keys)) if self.pairs[0, j].winner() == 1]
        # Preserve the incumbent if challengers are tied, incomparable or
        # cyclic. Never infer a direct win from different totals against 0.
        if self.selected not in self.eligible:
            self.selected = self.eligible[0] if self.eligible else 0
        self.unresolved = False
        for i in self.eligible:
            if all(self.pairs[min(i, j), max(i, j)].winner() == (1 if i > j else -1)
                   for j in self.eligible if j != i):
                self.selected = i
                return
        self.unresolved = bool(self.eligible)

    def report(self):
        return dict(selected=self.selected, prospective=dict(self.scores), eligible=self.eligible.copy(),
                    unresolved=self.unresolved,
                    rivals=[dict(index=j, **c.report()) for (i, j), c in self.pairs.items() if not i],
                    direct=[dict(left=i, right=j, **self.pairs[i, j].report())
                            for i, j in combinations(self.eligible, 2)])
