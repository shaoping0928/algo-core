"""Task/output contracts kept above the V4 kernel invariants.

The kernel only needs to freeze predictions, settle real outcomes, and compare
losses. What a prediction means (scalar, probability, bounded interval) and
which loss scores it belong to the task adapter, not to the base substrate.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Tuple


class OutcomeContract:
    """Minimal interface the kernel uses to interpret a port's predictions."""

    def bounded(self, port: str, value: float) -> float:
        return float(value)

    def is_probability(self, port: str) -> bool:
        return False

    def loss(self, port: str, target: float, prediction: float) -> float:
        return abs(float(target) - self.bounded(port, prediction))


@dataclass(frozen=True)
class StandardOutcomeContract(OutcomeContract):
    """Backward-compatible contract derived from the original kernel config."""

    probability_ports: Tuple[str, ...] = ()
    output_bounds: Tuple[Tuple[str, float, float], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "probability_ports", tuple(self.probability_ports))
        bounds = tuple((str(p), float(lo), float(hi)) for p, lo, hi in self.output_bounds)
        if any(
            not (isfinite(lo) and isfinite(hi) and lo < hi)
            or p in self.probability_ports
            for p, lo, hi in bounds
        ) or len({p for p, _, _ in bounds}) != len(bounds):
            raise ValueError("Invalid or duplicate output bounds")
        object.__setattr__(self, "output_bounds", bounds)

    def bounded(self, port: str, value: float) -> float:
        if port in self.probability_ports:
            return min(1.0, max(0.0, value))
        for name, lo, hi in self.output_bounds:
            if port == name:
                return min(hi, max(lo, value))
        return value

    def is_probability(self, port: str) -> bool:
        return port in self.probability_ports

    def loss(self, port: str, target: float, prediction: float) -> float:
        if port in self.probability_ports:
            return (float(target) - min(1.0, max(0.0, float(prediction)))) ** 2
        return abs(float(target) - self.bounded(port, float(prediction)))
