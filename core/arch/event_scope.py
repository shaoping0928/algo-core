"""Prospective audit of one-sided termination hypotheses.

The high-rate side of a fitted root predicts termination only there. A terminal
outside that side is a coverage gap. Forecasting the wrong side is a separate
error, regardless of the observed outcome.
"""
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

from .event_rules import _Rule, _Test


def high_guard(rule: _Rule) -> _Test | None:
    """Orient a root towards its higher done rate, ignoring the refinement."""
    if rule.root is None or len(rule.rates) != 2 or not np.isfinite(rule.root.threshold):
        return None
    side = int(np.argmax(rule.rates))
    if not .5 <= rule.rates[side] <= 1.:
        return None
    return replace(rule.root, above=bool(rule.root.above == side))


_METRICS = ("n", "no_forecast", "predicted", "predicted_terminal", "predicted_continued",
            "actual", "confirmed", "counterexamples", "outside_terminal",
            "predicted_only", "actual_only")


@dataclass
class _Version:
    version: int
    through: int
    guard: _Test
    side: bool
    rate: float
    counts: Counter = field(default_factory=Counter, init=False)
    episodes: Counter = field(default_factory=Counter, init=False)
    last_episode: dict = field(default_factory=dict, init=False)
    examples: dict = field(default_factory=dict, init=False)

    def score(self, address, forecast, observed, done):
        prediction, predicted = forecast
        value, actual = observed
        events = ["n"]
        if predicted is None:
            events.append("no_forecast")
        else:
            if predicted:
                events.append("predicted")
                events.append("predicted_terminal" if done else "predicted_continued")
            if predicted != actual:
                events.append("predicted_only" if predicted else "actual_only")
        if actual:
            events.extend(("actual", "confirmed" if done else "counterexamples"))
        elif done:
            events.append("outside_terminal")

        episode, step = address
        for key in events:
            self.counts[key] += 1
            # Committed addresses are ordered, so one cursor per metric suffices.
            if self.last_episode.get(key) != episode:
                self.episodes[key] += 1
                self.last_episode[key] = episode
            if key not in self.examples and key not in ("n", "predicted", "actual"):
                self.examples[key] = dict(episode=episode, step=step, done=done,
                                          predicted=predicted, actual=actual,
                                          predicted_value=prediction, actual_value=value)

    def report(self, names):
        return dict(version=self.version, through=self.through,
                    condition=self.guard.describe(names), source=names[self.guard.col],
                    threshold=float(self.guard.threshold), above=self.guard.above,
                    side=self.side, rate=self.rate,
                    counts={k: self.counts[k] for k in _METRICS},
                    episodes={k: self.episodes[k] for k in _METRICS},
                    examples={k: dict(row) for k, row in self.examples.items()})


class EventScope:
    """Pin the first eligible cut and keep up to capacity later versions.

    Count factual coverage on all committed frames, including missing
    forecasts. Only a paired forecast can incur a directional mismatch.
    """

    def __init__(self, *, capacity=4):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("positive recent scope capacity required")
        self.capacity = capacity
        self._versions = []
        self._expired = 0
        self._names = ()
        self._through = -1
        self._last = self._pending = None
        self._frozen = False

    def fit(self, version, through, names, rule):
        if self._frozen or self._pending is not None:
            raise RuntimeError("cannot fit a frozen or unsettled scope")
        names = tuple(names)
        if self._names and names != self._names:
            raise ValueError("event scope features changed")
        if through < self._through or (self._versions and version <= self._versions[-1].version):
            return False
        self._names = names
        self._through = int(through)
        guard = high_guard(rule)
        if guard is None:
            return False
        side = bool(guard.above == rule.root.above)
        if len(self._versions) > self.capacity:
            self._versions.pop(1)
            self._expired += 1
        self._versions.append(_Version(int(version), self._through, guard, side,
                                       float(rule.rates[side])))
        return True

    def frozen(self):
        view = EventScope(capacity=self.capacity)
        view._frozen = True
        view._names = self._names
        # replace copies only the fitted fields. Evaluation starts a new stream.
        view._versions = [replace(v) for v in self._versions]
        return view

    def _read(self, x):
        if not self._versions:
            return ()
        x = np.asarray(x, dtype=float)
        if x.shape != (len(self._names),) or not np.isfinite(x).all():
            raise ValueError("invalid event scope features")
        return [(float(x[v.guard.col]), bool(v.guard.match(x))) for v in self._versions]

    def issue(self, episode, step, x):
        if self._pending is not None:
            raise RuntimeError("unsettled scope forecast")
        address = int(episode), int(step)
        if episode <= self._through or (self._last is not None and address <= self._last):
            raise ValueError("historical or duplicate scope address")
        forecasts = self._read(x) if x is not None else [(None, None)] * len(self._versions)
        self._pending = address, forecasts

    def observe(self, frame, actual):
        address = int(frame.episode), int(frame.step)
        if self._last is not None and address <= self._last:
            return False
        if self._pending is None:
            raise RuntimeError("missing scope forecast")
        key, forecasts = self._pending
        self._pending = None
        if key != address or frame.done not in (False, True):
            raise ValueError("invalid scope observation")
        observed = self._read(actual)
        for version, forecast, row in zip(self._versions, forecasts, observed):
            version.score(address, forecast, row, bool(frame.done))
        self._last = address
        return True

    def cancel(self):
        self._pending = None

    def report(self):
        return dict(control=False, frozen=self._frozen, expired=self._expired,
                    versions=[v.report(self._names) for v in self._versions])
