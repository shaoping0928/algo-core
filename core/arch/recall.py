"""Metacognitive trigger for episodic recall.

Mechanism 1 (compiled prior) handles most interpretations.  Mechanism 2
(episodic retrieval) should only run when the fast path is uncertain, in
conflict, surprised, or facing high risk.  This module is deliberately only the
trigger: it does not query memory and does not change the readout.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


def _clip01(value: float) -> float:
    return float(min(max(float(value), 0.0), 1.0))


@dataclass(frozen=True)
class RecallSignal:
    """Fast-path signals that may justify a deliberate recall.

    All fields except ``margin`` are "higher means more need to recall".
    ``margin`` is the fast path's confidence margin; lower means more need.
    """

    uncertainty: float = 0.0
    prediction_error: float = 0.0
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
