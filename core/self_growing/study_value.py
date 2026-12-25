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


@dataclass(frozen=True)
class MemoryGateReading:
    """Causal memory-based learnability reading computed strictly from settled frames."""

    mae: float
    recall_gain: float
    full_gain: float
    salient_gain: float
    distance_pairs: int
    n_frames: int


class MemoryStudyGate:
    """Causal learnability & re-open gate over settled short-term frames (v3.9).

    Uses ``residual_evidence`` (nearest-earlier signed-error recall) on both the full input
    vector and the top-k salient columns selected strictly on the first half ``[:split]``
    (zero leakage from ``[split:]`` targets).
    """

    def __init__(self, *, window: int = 32, salient_k: int = 4) -> None:
        self.window = max(int(window), 16)
        self.salient_k = max(int(salient_k), 2)
        self.total_checks: int = 0
        self.total_vetoes: int = 0
        self.total_reopens: int = 0

    def evaluate(self, frames, obs_names) -> MemoryGateReading | None:
        """Compute causal ``MemoryGateReading`` from settled ``ShortTermFrame`` records."""
        valid = [
            fr for fr in frames[-self.window :]
            if fr.formal_pred is not None and isfinite(float(fr.formal_pred)) and isfinite(float(fr.actual_y))
        ]
        n = len(valid)
        if n < 16 or not obs_names:
            return None
        self.total_checks += 1
        x = np.asarray([[float(fr.node_map.get(nm, 0.0)) for nm in obs_names] for fr in valid], dtype=float)
        r = np.asarray([float(fr.actual_y) - float(fr.formal_pred) for fr in valid], dtype=float)
        if not (np.isfinite(x).all() and np.isfinite(r).all()):
            return None

        ev_full = residual_evidence(x, r)
        best_gain = ev_full.recall_gain
        sal_gain = ev_full.recall_gain
        pairs = ev_full.distance_pairs

        d = x.shape[1]
        if d > self.salient_k:
            split = n // 2
            x_early = x[:split]
            r_early = r[:split]
            r_c = r_early - float(r_early.mean())
            r_std = float(r_early.std()) + 1e-8
            ar_early = np.abs(r_early)
            ar_c = ar_early - float(ar_early.mean())
            ar_std = float(ar_early.std()) + 1e-8
            scores = []
            for j in range(d):
                col = x_early[:, j]
                cs = float(col.std())
                if cs < 1e-8:
                    scores.append((0.0, j))
                    continue
                c1 = abs(float(np.mean((col - col.mean()) * r_c)) / (cs * r_std))
                sq = col * col
                c2 = abs(float(np.mean((sq - sq.mean()) * r_c)) / ((float(sq.std()) + 1e-8) * r_std))
                ac = np.abs(col)
                c3 = abs(float(np.mean((ac - ac.mean()) * ar_c)) / ((float(ac.std()) + 1e-8) * ar_std))
                scores.append((max(c1, c2, c3), j))
            scores.sort(key=lambda t: -t[0])
            top_idx = [j for _, j in scores[: self.salient_k]]
            ev_sal = residual_evidence(x[:, top_idx], r)
            sal_gain = ev_sal.recall_gain
            pairs += ev_sal.distance_pairs
            if sal_gain > best_gain:
                best_gain = sal_gain

        return MemoryGateReading(
            mae=ev_full.mae,
            recall_gain=float(best_gain),
            full_gain=float(ev_full.recall_gain),
            salient_gain=float(sal_gain),
            distance_pairs=int(pairs),
            n_frames=n,
        )
