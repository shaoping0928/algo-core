"""Metacognitive trigger for episodic recall.

Mechanism 1 (compiled prior) handles most interpretations.  Mechanism 2
(episodic retrieval) should only run when the fast path is uncertain, in
conflict, surprised, or facing high risk.  This module is deliberately only the
trigger: it does not query memory and does not change the readout.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple


def _clip01(value: float) -> float:
    return float(min(max(float(value), 0.0), 1.0))


class RunningScale:
    """Running mean/std for normalising a scalar confidence signal.

    Raw NLL (or any error scale) is model-specific.  A recall threshold in raw
    units therefore does not transfer across seeds.  ``RunningScale`` lets a
    caller convert a raw signal into a z-score relative to its own observed
    distribution.
    """

    def __init__(
        self,
        *,
        decay: float = 0.99,
        min_count: int = 8,
        eps: float = 1e-6,
    ) -> None:
        self.decay = float(min(max(float(decay), 0.0), 1.0))
        self.min_count = max(int(min_count), 1)
        self.eps = max(float(eps), 0.0)
        self.mean = 0.0
        self.var = 0.0
        self.count = 0

    def update(self, value: float) -> None:
        value = float(value)
        if self.count == 0:
            self.mean = value
            self.var = 0.0
            self.count = 1
            return
        self.mean = self.decay * self.mean + (1.0 - self.decay) * value
        delta = value - self.mean
        self.var = self.decay * self.var + (1.0 - self.decay) * delta * delta
        self.count += 1

    def z(self, value: float) -> float:
        if self.count < self.min_count:
            return 0.0
        return (float(value) - self.mean) / math.sqrt(self.var + self.eps)

    def reset(self) -> None:
        self.mean = 0.0
        self.var = 0.0
        self.count = 0


@dataclass(frozen=True)
class RecallSignal:
    """Fast-path signals that may justify a deliberate recall.

    All fields except ``margin`` are "higher means more need to recall".
    ``margin`` is the fast path's confidence margin; lower means more need.
    """

    uncertainty: float = 0.0
    prediction_error: float = 0.0
    prediction_nll: float = 0.0
    prediction_nll_z: float = 0.0
    conflict: float = 0.0
    novelty: float = 0.0
    risk: float = 0.0
    horizon: float = 0.0
    margin: float = 1.0


@dataclass(frozen=True)
class RecallDecision:
    triggered: bool
    score: float
    reasons: Tuple[str, ...]


class RecallController:
    """Decide whether the slow, explicit memory path should run.

    ``mode='any'`` triggers when any signal exceeds its threshold.
    ``mode='score'`` triggers when the sum of normalised excesses reaches
    ``score_threshold``.  The controller is stateless and task-agnostic.
    """

    def __init__(
        self,
        *,
        uncertainty_threshold: float = 0.5,
        prediction_error_threshold: float = 0.5,
        prediction_nll_threshold: float = 5.0,
        prediction_nll_z_threshold: float = 2.0,
        conflict_threshold: float = 0.5,
        novelty_threshold: float = 0.5,
        risk_threshold: float = 1.0,
        horizon_threshold: float = 1.0,
        margin_threshold: float = 0.1,
        mode: str = "any",
        score_threshold: float = 1.0,
    ) -> None:
        if mode not in ("any", "score"):
            raise ValueError("mode must be 'any' or 'score'")
        self.uncertainty_threshold = _clip01(uncertainty_threshold)
        self.prediction_error_threshold = _clip01(
            prediction_error_threshold
        )
        self.prediction_nll_threshold = max(
            float(prediction_nll_threshold), 0.0,
        )
        self.prediction_nll_z_threshold = max(
            float(prediction_nll_z_threshold), 0.0,
        )
        self.conflict_threshold = _clip01(conflict_threshold)
        self.novelty_threshold = _clip01(novelty_threshold)
        self.risk_threshold = max(float(risk_threshold), 0.0)
        self.horizon_threshold = max(float(horizon_threshold), 0.0)
        self.margin_threshold = _clip01(margin_threshold)
        self.mode = str(mode)
        self.score_threshold = max(float(score_threshold), 0.0)

    @staticmethod
    def _excess(
        value: float, threshold: float, *, clip: bool = True,
    ) -> float:
        value = _clip01(value) if clip else max(float(value), 0.0)
        threshold = _clip01(threshold) if clip else max(float(threshold), 0.0)
        if threshold <= 0.0:
            return value
        return max(value - threshold, 0.0) / threshold

    def evaluate(self, signal: RecallSignal) -> RecallDecision:
        values = (
            (
                "uncertainty",
                self._excess(
                    signal.uncertainty, self.uncertainty_threshold,
                ),
            ),
            (
                "prediction_error",
                self._excess(
                    signal.prediction_error,
                    self.prediction_error_threshold,
                ),
            ),
            (
                "prediction_nll",
                self._excess(
                    signal.prediction_nll,
                    self.prediction_nll_threshold,
                    clip=False,
                ),
            ),
            (
                "prediction_nll_z",
                self._excess(
                    signal.prediction_nll_z,
                    self.prediction_nll_z_threshold,
                    clip=False,
                ),
            ),
            (
                "conflict",
                self._excess(signal.conflict, self.conflict_threshold),
            ),
            (
                "novelty",
                self._excess(signal.novelty, self.novelty_threshold),
            ),
            (
                "risk",
                self._excess(
                    signal.risk, self.risk_threshold, clip=False,
                ),
            ),
            (
                "horizon",
                self._excess(
                    signal.horizon, self.horizon_threshold, clip=False,
                ),
            ),
            (
                "margin",
                max(
                    self.margin_threshold - _clip01(signal.margin), 0.0,
                ) / max(self.margin_threshold, 1e-9),
            ),
        )
        reasons = tuple(name for name, excess in values if excess > 0.0)
        score = float(sum(excess for _, excess in values))
        if self.mode == "any":
            triggered = bool(reasons)
        else:
            triggered = score >= self.score_threshold
        return RecallDecision(
            triggered=triggered, score=score, reasons=reasons,
        )
