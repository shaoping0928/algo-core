"""Read-only nominations from already visible scalar nodes."""
from collections import OrderedDict, deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from heapq import nsmallest
from math import isfinite, isqrt
from numbers import Real


def _number(value):
    if not isinstance(value, Real) or not isfinite(value):
        raise ValueError("expected a finite scalar")
    return float(value)


def _difference(value, reference):
    # Opposite finite extremes may have no representable difference.
    # Leave that channel unmeasured without invalidating the others.
    delta = value - reference
    return delta if isfinite(delta) else None


def _relative(value, mean):
    """Magnitude / (magnitude + own past mean), scaled before addition."""
    if value is None or value == 0.:
        return value
    scale = max(abs(value), mean)
    x = abs(value) / scale
    return x / (x + mean / scale)


@dataclass(slots=True)
class _Baseline:
    last: int = -1
    value: float = 0.
    support: int = 0
    prediction_support: int = 0
    motion: float = 0.
    error: float = 0.
    usual: float = 0.
    recent: float = 0.


class AttentionSignals:
    """A bounded passive view, independent of which candidates get used.

    Capacity limits the number of tracked names and the long averaging
    horizon. Means start as sample averages and then decay exponentially.
    A shorter horizon (square root of capacity) tracks shifts in how often
    a value changes. Each channel counts only its own actual opportunities.
    The host matches earlier forecasts to current observations by name.
    """

    def __init__(self, capacity=256, width=8):
        if any(type(n) is not int or n < 1 for n in (capacity, width)):
            raise ValueError("expected positive integer capacity and width")
        self.capacity, self.width = capacity, width
        self._history = OrderedDict()
        self._clock = 0

    def __copy__(self):
        """Keep episode-local updates to mutable baselines out of training history."""
        return deepcopy(self)

    def _events(self, values, predictions, start):
        if predictions is None:
            predictions = {}
        if (not isinstance(values, Mapping) or not isinstance(predictions, Mapping)
                or type(start) is not bool):
            raise ValueError("expected node mappings and a boolean start flag")
        for name, raw in values.items():
            if not isinstance(name, str) or not name:
                raise ValueError("expected nonempty node names")
            value = _number(raw)
            prior = self._history.get(name)
            if prior is None:
                prior = _Baseline()
            delta = recent = residual = None
            if not start and prior.last == self._clock:
                delta = _difference(value, prior.value)
            if delta is not None:
                n = min(prior.support + 1, isqrt(self.capacity))
                recent = prior.recent + (bool(delta) - prior.recent) / n
            if name in predictions:
                residual = _difference(value, _number(predictions[name]))
            yield name, value, prior, delta, recent, residual

    def preview(self, values, *, predictions=None, start=False, peaks=None):
        """Report at most width nominations without advancing any clock.

        The strongest channel determines admission. Scores, signs and
        support remain separate for subsequent decisions. Counts and
        baselines exclude this frame. The provisional recent rate includes
        the visible event, and is discarded if the host cancels. An optional
        output mapping keeps channel maxima before nomination, including
        observed zeros. A channel with no opportunity remains absent.
        """
        maxima = {}

        def candidates():
            events = self._events(values, predictions, start)
            for name, value, prior, delta, recent, residual in events:
                usual = prior.usual if prior.support else None
                drift = abs(recent - usual) if recent is not None and usual is not None else None
                signals = dict(change=_relative(delta, prior.motion),
                               surprise=_relative(residual, prior.error),
                               frequency=drift)
                if peaks is not None:
                    for k, score in signals.items():
                        if score is not None:
                            maxima[k] = max(maxima.get(k, 0.), score)
                reasons = tuple(k for k, score in signals.items() if score)
                if reasons:
                    yield dict(name=name, value=value, delta=delta, residual=residual,
                               support=prior.support, prediction_support=prior.prediction_support,
                               recent_rate=recent, usual_rate=usual, reasons=reasons,
                               strength=max(signals[k] for k in reasons), **signals)

        result = tuple(nsmallest(self.width, candidates(), key=lambda r: (-r["strength"], r["name"])))
        if peaks is not None:
            peaks.update(maxima)
        return result

    def observe(self, values, *, predictions=None, start=False):
        """Commit one factual frame. A gap or episode start breaks a delta."""
        # Validate before mutation. A wide frame cannot evict an entry
        # before that same frame gets to compare against it.
        events = deque(self._events(values, predictions, start), maxlen=self.capacity)
        self._clock += 1
        for name, value, prior, delta, recent, residual in events:
            prior.last, prior.value = self._clock, value
            if delta is not None:
                prior.support += 1
                n = min(prior.support, self.capacity)
                prior.motion += (abs(delta) - prior.motion) / n
                prior.usual += (bool(delta) - prior.usual) / n
                prior.recent = recent
            if residual is not None:
                prior.prediction_support += 1
                n = min(prior.prediction_support, self.capacity)
                prior.error += (abs(residual) - prior.error) / n
            self._history[name] = prior
            self._history.move_to_end(name)
            if len(self._history) > self.capacity:
                self._history.popitem(last=False)
