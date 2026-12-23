"""Learn when to revise a binary decision using paired, delayed outcomes.

The initial policy remains callable on every input. A discovered expression
can keep its answer or select either of the two measured alternatives. The
same inputs cannot both discover and validate an expression on one trial.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from math import fsum, isfinite

from .rule_selection import propose_selection


@dataclass(frozen=True)
class Decision:
    revision: int
    names: tuple
    readings: tuple
    initial: bool
    suggested: bool
    rule: str | tuple | None
    trial: bool | None


@dataclass(frozen=True)
class _Version:
    expression: str | tuple
    born: int
    gains: tuple = ()
    increments: tuple = ()

    def predict(self, context, initial):
        term = self.expression
        if isinstance(term, tuple):
            _, predicate, left, right = term
            if isinstance(predicate, str):
                match = context[predicate]
            else:
                op, a, b = predicate
                x = context[a]
                y = context[b] if isinstance(b, str) else b
                match = x <= y if op == "le" else x == y
            term = left if match else right
        return initial if term == "baseline" else term == "accept"


class DecisionImprover:
    """One active alternative and one frozen challenger on a named node layout.

    Positive paired gain favors accepting the proposal, independently of the
    initial decision and of which branch was physically executed. No object
    handles are retained. Each update returns a new checkpoint.
    """

    def __init__(self, names, *, window=8, capacity=128):
        self.names = tuple(names)
        if (not self.names or any(not isinstance(n, str) or not n for n in self.names)
                or len(set(self.names)) != len(self.names)
                or set(self.names).intersection(("baseline", "accept", "decline"))
                or type(window) is not int or type(capacity) is not int or not 1 <= window <= capacity):
            raise ValueError("invalid decision layout or evidence budget")
        self.window, self.capacity = window, capacity
        self.count = 0
        self.active = self.candidate = None
        self.history = self.events = ()

    def decide(self, readings, initial):
        values = tuple(map(float, readings))
        if (len(values) != len(self.names) or not all(map(isfinite, values))
                or type(initial) is not bool):
            raise ValueError("expected finite decision inputs and a Boolean choice")
        context = dict(zip(self.names, values))
        active, trial = self.active, self.candidate
        return Decision(self.count, self.names, values, initial,
                        active.predict(context, initial) if active else initial,
                        active.expression if active else None,
                        trial.predict(context, initial) if trial else None)

    def _discover(self):
        readings, initial, gains = zip(*self.history)
        columns = dict(zip(self.names, zip(*readings)))
        alternatives = {name: [(int(answer) - int(b)) * g for b, g in zip(initial, gains)]
                        for name, answer in (("accept", True), ("decline", False))}
        # Reuse the same single-node cuts and node-to-node predicates as
        # residual rule discovery. Neither node names nor cuts are prescribed.
        expression = propose_selection(columns, alternatives, width=len(alternatives),
                                       minimum=max(1, self.window // 2), incumbent=0.,
                                       prefer_baseline=True)
        if expression is None:
            expression = max(alternatives, key=lambda k: fsum(alternatives[k]))
            if fsum(alternatives[expression]) <= 0:
                return
        if self.active is not None and expression == self.active.expression:
            return
        self.candidate = _Version(expression, self.count)
        self._event("proposed", self.candidate)

    def _event(self, action, version):
        event = dict(step=self.count, action=action, rule=version.expression,
                     born=version.born, gain=fsum(version.gains), increment=fsum(version.increments))
        if version.increments:
            event["blocks"] = tuple((fsum(version.gains[i:i+self.window]),
                                     fsum(version.increments[i:i+self.window]))
                                    for i in (0, self.window))
        self.events = (*self.events, event)[-self.capacity:]

    def updated(self, decision, gain):
        """Score both issued answers against the original on the same facts."""
        gain = float(gain)
        if (not isfinite(gain) or decision.revision != self.count
                or decision != self.decide(decision.readings, decision.initial)):
            raise ValueError("invalid or stale decision feedback")
        result = copy(self)
        result.count += 1
        sample = (decision.readings, decision.initial, gain)
        result.history = (*self.history, sample)[-self.capacity:]
        width = 2 * self.window
        used = (decision.suggested - decision.initial) * gain
        if self.active:
            gains = (*self.active.gains, used)[-width:]
            result.active = replace(self.active, gains=gains)
            if fsum(gains) < 0:
                result._event("retired", result.active)
                result.active = None
        if self.candidate:
            gain_over_base = (decision.trial - decision.initial) * gain
            trial = replace(self.candidate, gains=(*self.candidate.gains, gain_over_base),
                            increments=(*self.candidate.increments, gain_over_base - used))
            result.candidate = trial
            if len(trial.gains) == width:
                # Require improvement over both the initial policy and the
                # incumbent in each of two subsequent, disjoint blocks.
                passed = all(fsum(series[:self.window]) > 0 and fsum(series[self.window:]) > 0
                             for series in (trial.gains, trial.increments))
                if passed:
                    if result.active:
                        result._event("replaced", result.active)
                    result.active = replace(trial, increments=())
                result._event("promoted" if passed else "rejected", trial)
                result.candidate = None
        if result.candidate is None and result.count % self.window == 0:
            result._discover()
        return result
