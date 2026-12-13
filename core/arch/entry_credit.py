"""Online credit for incremental exit predictions, independent of return."""
from dataclasses import dataclass
from math import exp


INITIAL_CREDIT = .25


@dataclass
class EntryCredit:
    """A source-specific confidence. Only resolve issued forecasts once."""

    weight: float = INITIAL_CREDIT
    count: int = 0
    gain: float = 0.
    visits: tuple[int, int] = (0, 0)

    def observe(self, gain):
        # Brier loss is in [0, 2]. Increase towards one on better predictions.
        # A large regression discounts existing trust much faster.
        if gain > 0.:
            self.weight += (1. - self.weight) * (1. - exp(-.5 * gain))
        elif gain < 0.:
            self.weight *= exp(2. * gain)
        self.count += 1
        self.gain += gain


class EntryCreditBook:
    """Only live rule versions and one outstanding real entry per stream."""

    def __init__(self):
        self.rules = {}
        self.versions = {}
        self.pending = None

    def bind(self, trial, sources):
        self.cancel()
        versions = {}
        rules = {}
        for src in sources:
            model = trial.forecasts[src]
            a, h = model.expanded, model.history
            width = trial.detector._obs_dim
            block, index = divmod(a.column - 4*width, len(trial.graph.roots))
            version = (trial.detector.cut_schema(), width, trial.lag, model.labels,
                       trial.graph.roots[index], block, a.threshold, a.rates.tobytes(),
                       h.column, h.threshold, h.rates.tobytes())
            versions[src] = version
            rules[src] = self.rules[src] if self.versions.get(src) == version else EntryCredit()
        self.versions, self.rules = versions, rules

    def cancel(self):
        self.pending = None

    def issue(self, source, labels, expanded, history, *, branch=None):
        if self.pending is not None:
            raise RuntimeError("an entry forecast is still open")
        # Store scalar losses for each possible outcome, never a reference to
        # mutable model arrays. An unseen outcome has zero mass in both.
        offset = float(history @ history - expanded @ expanded)
        gains = {label: offset + 2. * float(a - h)
                 for label, a, h in zip(labels, expanded, history)}
        self.pending = (source, gains, offset, branch)

    def settle(self, outcome):
        if self.pending is None:
            return None
        source, gains, offset, branch = self.pending
        self.cancel()
        credit = self.rules[source]
        before = credit.weight
        gain = gains.get(outcome, offset)
        credit.observe(gain)
        if branch is not None:
            low, high = credit.visits
            credit.visits = (low + int(branch == 0), high + int(branch == 1))
        return dict(source=source, outcome=outcome, gain=gain, before=before, after=credit.weight)
