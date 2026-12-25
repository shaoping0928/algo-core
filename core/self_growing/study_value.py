"""Shadow forecasts of the effect of a single additional study decision.

The observer sees settled predictions only. The two targets are kept separate:
future absolute error avoided, and whether that gain justifies the extra work
at a stated price. No instruction is dispatched by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from core.arch.decision_improvement import DecisionImprover
from core.arch.internal_decision import InternalAction, NodeDecisionPolicy, PairedOutcome

from .memory_observation import nearest_earlier


@dataclass(frozen=True)
class ResidualEvidence:
    mae: float
    recall_gain: float
    distance_pairs: int


def residual_evidence(inputs, residuals) -> ResidualEvidence:
    """Can earlier signed errors correct later predictions on similar inputs?

    The first half supplies the scale and the memory. Lookups never read a
    later target. A zero score also covers an already exact prediction.
    """
    x = np.asarray(inputs, dtype=float)
    r = np.asarray(residuals, dtype=float)
    if (x.ndim != 2 or not x.shape[1] or len(x) < 2 or r.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isfinite(r).all()):
        raise ValueError("expected at least two finite aligned observations and errors")
    split = len(x) // 2
    addresses = nearest_earlier(x)
    # Work in relative units so even large, opposite signed errors can be paired.
    unit = float(np.max(np.abs(r))) or 1.
    normalized = r / unit
    recalled = normalized[:split][addresses]
    loss = np.abs(normalized[split:]).sum()
    corrected = np.abs(normalized[split:] - recalled).sum()
    # Normalize by both errors for a bounded, unit-independent node reading.
    gain = (loss - corrected) / (loss + corrected) if loss + corrected else 0.
    return ResidualEvidence(float(np.abs(normalized).mean()) * unit, float(gain), split * len(addresses))


@dataclass(frozen=True)
class Future:
    """One branch's post-decision absolute errors and incremental kernel cost."""
    errors: tuple[float, ...]
    cost: float

    def __post_init__(self):
        if not self.errors or any(not isfinite(v) or v < 0 for v in (*self.errors, self.cost)):
            raise ValueError("expected nonnegative finite losses and cost")


class StudyValue:
    """Reuse the node value estimator and the independently validated binary policy."""

    def __init__(self, names, *, capacity=128, window=16, price=1.):
        if not isfinite(price) or price < 0:
            raise ValueError("expected a nonnegative price for kernel work")
        self.price = price
        self.value = NodeDecisionPolicy(names, ("study",), capacity=capacity)
        self.gate = DecisionImprover(names, window=window, capacity=capacity)

    def forecast(self, readings, initial):
        """Return predicted future MAE reduction and a separate activation vote."""
        action = InternalAction("study", (), tuple(readings))
        return self.value.advantage(action), self.gate.decide(action.readings, initial).suggested

    def observe_pair(self, readings, initial, *, skip: Future, study: Future):
        """Train on a completed matched experiment with a common future horizon."""
        n = len(skip.errors)
        if n != len(study.errors):
            raise ValueError("branch horizons must match")
        action = InternalAction("study", (), tuple(readings))
        vote = self.gate.decide(action.readings, initial)
        choice = self.value.choose((action,))
        outcome = PairedOutcome(choice, -sum(skip.errors) / n, -sum(study.errors) / n)
        net = n * outcome.gain - self.price * (study.cost - skip.cost)
        gate = self.gate.updated(vote, net)
        self.value = self.value.updated(outcome)
        self.gate = gate
