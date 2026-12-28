"""Read-only forecasts for research outcomes, scored on later, settled facts.

Only a bounded window of normalized effects and their pre-edit contexts is
retained per port. The owner keeps pending receipts and settles each once.
There is no access to the live graph, scheduler, edit costs or target labels.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, fields
from math import fsum, isfinite, isqrt
from operator import index

import numpy as np


@dataclass
class ForecastScore:
    n: int = 0
    covered: int = 0
    kind_covered: int = 0
    mae: float = 0.
    mse: float = 0.
    mean_mae: float = 0.
    mean_mse: float = 0.
    kind_mae: float = 0.
    kind_mse: float = 0.

    def add(self, receipt, actual):
        err, mean_err, kind_err = (abs(actual - _gain(receipt[key]))
                                   for key in ("prediction", "mean", "kind_mean"))
        self.n += 1
        self.covered += receipt["neighbors"] > 0
        self.kind_covered += receipt["kind_support"] > 0
        self.mae += err
        self.mse += err * err
        self.mean_mae += mean_err
        self.mean_mse += mean_err * mean_err
        self.kind_mae += kind_err
        self.kind_mse += kind_err * kind_err

    def report(self) -> dict:
        n = self.n or 1
        result = dict(n=self.n, covered=self.covered, coverage=self.covered / n,
                      kind_coverage=self.kind_covered / n)
        for metric in ("mae", "mse"):
            result[metric] = getattr(self, metric) / n
            for baseline in ("mean", "kind"):
                key = baseline + "_" + metric
                result[key] = getattr(self, key) / n
                result[metric + "_gain_vs_" + baseline] = result[key] - result[metric]
        return result


def _context(values):
    x = tuple(map(float, values))
    if not all(map(isfinite, x)):
        raise ValueError("Research context must be finite")
    return x


def _gain(value):
    y = float(value)
    if not -1. <= y <= 1.:
        raise ValueError("Expected normalized research gain in [-1, 1]")
    return y


def _estimate(rows, context, prior):
    """Scaled mean-square distance as in episodic recall, with tied neighbors.

    Include every tie at the sqrt(n)-th distance. The same-kind mean supplies
    one unit of weight so distant or rare contexts have little leverage.
    """
    if len(rows) < 2 or not context:
        return prior, 0
    features = np.asarray([r[2] for r in rows])
    # Rescaling avoids overflow when measuring dispersion of large observations.
    scale = np.max(np.abs(features), axis=0)
    scale[scale == 0.] = 1.
    features /= scale
    spread = features.std(axis=0)
    varying = spread > 0.
    if not varying.any():
        return prior, 0
    with np.errstate(over="ignore"):
        query = np.asarray(context)[varying] / scale[varying]
        distance = np.mean(np.square((features[:, varying] - query) / spread[varying]), axis=1)
    k = isqrt(len(rows))
    radius = np.partition(distance, k - 1)[k - 1]
    near = np.flatnonzero((distance <= radius) & np.isfinite(distance))
    if not len(near):
        return prior, 0
    weights = 1. / (1. + distance[near])
    correction = fsum(w * (rows[i][3] - prior) for i, w in zip(near, weights))
    pred = prior + correction / (1. + fsum(weights))
    return float(np.clip(pred, -1., 1.)), len(near)


class ResearchForecast:
    """Predict the normalized advantage of the chosen operation, in shadow."""

    def __init__(self, capacity: int = 128):
        self.capacity = index(capacity)
        if self.capacity < 1:
            raise ValueError("Research forecast capacity must be positive")
        self._history: dict[str, deque[tuple[int, str, tuple[float, ...], float]]] = {}
        self._scores: dict[str, ForecastScore] = {}

    def issue(self, port: str, kind: str, context: tuple[float, ...], step: int) -> dict:
        """Freeze all three estimates before learning whether anything is issued."""
        step = index(step)
        context = _context(context)
        rows = [r for r in self._history.get(port, ()) if r[0] < step]
        same = [r for r in rows if r[1] == kind]
        mean = fsum(r[3] for r in rows) / len(rows) if rows else 0.
        kind_mean = fsum(r[3] for r in same) / len(same) if same else mean
        compatible = [r for r in same if len(r[2]) == len(context)]
        pred, neighbors = _estimate(compatible, context, kind_mean)
        return dict(port=port, kind=kind, step=step, context=list(context),
                    prediction=pred, mean=mean, kind_mean=kind_mean,
                    support=len(rows), kind_support=len(same), neighbors=neighbors)

    def settle(self, receipt: dict, actual: float) -> None:
        """Score the forecasts as issued, then expose this observation to later edits."""
        port = receipt["port"]
        actual = _gain(actual)
        sample = (index(receipt["step"]), receipt["kind"], _context(receipt["context"]), actual)
        self._scores.setdefault(port, ForecastScore()).add(receipt, actual)
        self._history.setdefault(port, deque(maxlen=self.capacity)).append(sample)

    def summary(self) -> dict:
        total = ForecastScore(**{f.name: sum(getattr(s, f.name) for s in self._scores.values())
                                 for f in fields(ForecastScore)})
        return dict(overall=total.report(), by_port={p: s.report() for p, s in self._scores.items()})

    def export(self) -> dict:
        return dict(capacity=self.capacity,
                    history={p: [[step, kind, list(x), y] for step, kind, x, y in rows]
                             for p, rows in self._history.items()},
                    scores={p: asdict(s) for p, s in self._scores.items()})

    def restore(self, data: dict) -> None:
        restored = ResearchForecast(data["capacity"])
        for port, rows in data["history"].items():
            restored._history[port] = deque(((index(step), kind, _context(x), _gain(y))
                                             for step, kind, x, y in rows), maxlen=restored.capacity)
        restored._scores = {p: ForecastScore(**s) for p, s in data["scores"].items()}
        self.capacity, self._history, self._scores = restored.capacity, restored._history, restored._scores
