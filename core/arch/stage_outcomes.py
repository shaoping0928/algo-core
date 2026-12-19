"""Forecast a future phase and termination before committing a root action.

Only the executed forecast gets a factual label. None of these observations
confers control credit, even if the forecast wins on held-out episodes.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .stage_trends import TrendCursor, _inputs


def _labels(rows, horizon, model):
    """A terminal within h settles immediately. An open short tail is unknown."""
    n = len(rows)
    side = np.zeros(n+1, dtype=int)
    if model is not None:
        # For an open window the final successor is a real observation too.
        x = np.stack([r.obs for r in rows] + ([] if rows[-1].signal.done else [rows[-1].next_obs]))
        prior = np.concatenate((x[:1], x[:-1]))
        cursor = TrendCursor()
        for i, score in enumerate(_inputs(x, prior, model.graph) @ model.split.axis):
            side[i] = cursor.observe(model.split, score)
    for i, row in enumerate(rows):
        if rows[-1].signal.done and i+horizon >= n:
            outcome = 2
        elif i+horizon <= n:
            outcome = int(side[i] != side[i+horizon])
        else:
            outcome = None
        yield row, int(side[i]), outcome


def _estimate(counts, fallback, minimum):
    support = int(counts.sum())
    if not support:
        return fallback
    return tuple(float(x) for x in (counts + minimum*np.asarray(fallback))/(support+minimum))


@dataclass
class OutcomeModel:
    horizon: int
    through: int
    partition: object
    prior: tuple
    source: dict
    actions: dict

    @classmethod
    def fit(cls, episodes, horizon, partition, minimum):
        counts = {}
        for rows in episodes.values():
            for row, side, outcome in _labels(rows, horizon, partition):
                if outcome is not None:
                    key = side, int(row.action)
                    if key not in counts:
                        counts[key] = np.zeros(3)
                    counts[key][outcome] += 1
        if not counts:
            return None
        total = sum(counts.values())
        prior = tuple(float(x) for x in total/total.sum())
        source = {}
        for s in {k[0] for k in counts}:
            marginal = sum(v for (side, _), v in counts.items() if side == s)
            source[s] = _estimate(marginal, prior, minimum)
        actions = {k: _estimate(v, source[k[0]], minimum) for k, v in counts.items()}
        return cls(horizon, max(episodes), partition, prior, source, actions)

    @property
    def version(self):
        return (self.through, self.partition.fitted if self.partition is not None else None)

    def preview(self, trend, actions):
        side, displacement = trend if trend is not None else (0, None)
        base = self.source.get(side, self.prior)
        return dict(version=self.version, side=side, base=base,
                    delta=None if displacement is None else tuple(map(float, displacement)),
                    by_action={a: self.actions.get((side, a), base) for a in actions})

    def review(self, fresh):
        """Pair Brier losses within episode, using the exact issued forecasts."""
        counts = Counter()
        votes = []
        for episode, rows in fresh.items():
            if episode <= self.through:
                continue
            paired = []
            for row, side, label in _labels(rows, self.horizon, self.partition):
                records = getattr(row, "info", {}).get("stage_outcomes", ())
                item = next((r for r in records if r["h"] == self.horizon), None)
                if not item or tuple(item["version"]) != self.version:
                    continue
                if item["action"] != row.action or item["side"] != side:
                    raise ValueError("stage forecast belongs to another action or prefix")
                if label is None:
                    counts["censored"] += 1
                    continue
                name = ("same", "changed", "terminal")[label]
                # Without a verified partition only survival is observable.
                counts["survived" if label == 0 and self.partition is None else name] += 1
                counts["supported"] += int((side, row.action) in self.actions)
                target = np.eye(3)[label]
                prior, base, action = np.square(
                    np.asarray([self.prior, item["base"], item["prediction"]])-target)
                paired.append(((prior-base).sum(), (base-action).sum(), (base-action)[2]))
            if paired:
                votes.append(np.mean(paired, axis=0))
        result = dict(version=self.version, episodes=len(votes), counts=dict(counts))
        if votes:
            for name, gain in zip(("source", "action", "action_terminal"), np.asarray(votes).T):
                se = float(gain.std(ddof=1)/np.sqrt(len(votes))) if len(votes) > 1 else None
                result[name] = dict(mean=float(gain.mean()), stderr=se)
        return result


def executed(preview, action):
    """Small, JSON-compatible witness for the chosen action only."""
    return [dict(h=h, version=list(item["version"]), side=item["side"], action=int(action),
                 base=list(item["base"]), prediction=list(item["by_action"][action]))
            for h, item in preview["outcomes"].items()]
