"""Paid diagnostic selection and optional revision for discrete predictions."""
from collections import deque
from copy import copy
from dataclasses import dataclass

from .coarse_decision import _scalar
from .sequential_decision import DecisionTrace, SequentialDecisionPolicy
from .types import State


@dataclass(frozen=True)
class MonitorReport:
    initial: bool | int | str
    answer: bool | int | str
    checked: int | None
    reading: int | None
    reviewed: bool
    trace: DecisionTrace


def _hit(answer, actual):
    return type(answer) is type(actual) and answer == actual


class SelfMonitor:
    """Offer one of several binary checks, a fresh prediction or stop.

    The host supplies capabilities, never a recommendation. Only the chosen
    callbacks run. Checks are paired with the *initial* prediction's eventual
    error, even on paths which revised it. No estimates for unread channels.
    The existing sequential learner assigns credit using final accuracy.
    """

    def __init__(self, channels, *, seed=0, use_history=True, exploration=.12,
                 cost=.05, review_units=4, window=64, history_size=12, use_initial=True):
        if (type(use_history) is not bool or type(use_initial) is not bool
                or type(channels) is not int or channels < 0
                or type(history_size) is not int or history_size < 2
                or type(window) is not int or window < 1
                or type(review_units) is not int or review_units < 1):
            raise ValueError("invalid monitor configuration")
        self.checks = tuple(f"check.{i}" for i in range(channels))
        self.history = tuple(deque(maxlen=history_size) for _ in self.checks)
        self.use_history = use_history
        self.initial_errors = deque(maxlen=window if use_initial else 0)
        self.budget = review_units + 1
        names = (("initial.error_bin",) + tuple(k + ".contrast" for k in self.checks)
                 + tuple(k + ".bit" for k in self.checks) + ("reviewed",))
        self.policy = SequentialDecisionPolicy(
            names, self.checks + ("review",), seed=seed, cost=cost,
            exploration=exploration, window=window, work={"review": review_units})
        self.policy.bank.register_internal_inputs(("initial.count", "initial.error"))
        self.policy.bank.register_internal_inputs(
            k + suffix for k in self.checks
            for suffix in (".count.0", ".count.1", ".error.0", ".error.1"))
        self.pending = None

    def _summary(self):
        # Keep rates and support on transitions. Quantize the initial error
        # frequency and each conditional difference for the discrete table.
        raw = {"initial.count": len(self.initial_errors)}
        if self.initial_errors:
            raw["initial.error"] = sum(self.initial_errors) / len(self.initial_errors)
        contrasts = [round(4 * raw.get("initial.error", 0.))]
        for name, records in zip(self.checks, self.history):
            rates = {}
            for bit in (0, 1):
                errors = [e for b, e in records if b == bit]
                raw[f"{name}.count.{bit}"] = len(errors)
                if errors:
                    rates[bit] = sum(errors) / len(errors)
                    raw[f"{name}.error.{bit}"] = rates[bit]
            contrasts.append(round(rates[1] - rates[0]) if len(rates) == 2 else 0)
        return tuple(contrasts), raw

    def issue(self, initial, checks, review, *, learn=False):
        initial = _scalar(initial, label=True)
        checks = tuple(checks)
        if len(checks) != len(self.checks) or not all(map(callable, (*checks, review))):
            raise ValueError("expected one provider per operation")
        contrasts, raw = self._summary()
        answer, reviewed = initial, False
        checked = reading = None
        bits = [-1] * len(checks)

        def observe():
            legal = {}
            if not reviewed:
                legal["review"] = ()
                if checked is None:
                    legal.update((k, ()) for k in self.checks)
            state = State((*contrasts, *bits, reviewed))
            return self.policy.bank.annotate_inputs(state, raw), legal

        def execute(action):
            nonlocal answer, reviewed, checked, reading
            if action.kind == "review":
                answer = _scalar(review(), label=True)
                reviewed = True
                return ()
            checked = self.checks.index(action.kind)
            value = _scalar(checks[checked](), label=True)
            if value not in (0, 1):
                raise ValueError("expected a binary check")
            bits[checked] = reading = int(value)
            return (reading,)

        trace = self.policy.run(observe, execute, budget=self.budget, learn=learn)
        report = MonitorReport(initial, answer, checked, reading, reviewed, trace)
        if learn:
            self.pending = report
        return report

    def _check(self, report):
        if self.pending is None or self.pending is not report:
            raise ValueError("expected the pending monitor report")

    def settle(self, report, actual):
        self._check(report)
        actual = _scalar(actual, label=True)
        rows = self.policy.settle(report.trace, _hit(report.answer, actual))
        initial_error = not _hit(report.initial, actual)
        self.initial_errors.append(initial_error)
        if self.use_history and report.checked is not None:
            self.history[report.checked].append((report.reading, initial_error))
        self.pending = None
        return rows

    def cancel(self, report):
        self._check(report)
        self.policy.cancel(report.trace)
        self.pending = None

    def transfer(self, *, seed):
        """Start without pending requests, source objects or inspection history."""
        other = copy(self)
        other.policy = self.policy.transfer(seed=seed)
        other.history = tuple(deque(maxlen=h.maxlen) for h in self.history)
        other.initial_errors = deque(maxlen=self.initial_errors.maxlen)
        return other
