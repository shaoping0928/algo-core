"""Adopt a proposed policy only after paired win-rate and effect evidence."""

from math import isfinite
from statistics import mean, stdev

from node_variables import wilson_lcb


class PolicyAdoptionGate:
    """One gate per fixed incumbent and proposal.

    Each observation represents one independent completed evaluation unit.
    A strict utility improvement counts as a win. At the fixed ``min_trials``
    boundary, adoption requires both a Wilson lower bound on win probability
    and a lower confidence bound on mean paired utility gain. The decision is
    frozen at that boundary so later observations cannot turn repeated looks
    into an uncorrected sequential test. Callers define comparable units and
    utility scale.
    """

    def __init__(
        self,
        *,
        meta_lcb: float,
        min_trials: int = 16,
        z: float = 1.0,
        utility_lcb_z: float = 1.96,
        min_mean_gain: float = 0.0,
    ):
        if not 0.0 <= meta_lcb <= 1.0:
            raise ValueError("meta_lcb must be in [0, 1]")
        if min_trials < 1 or int(min_trials) != min_trials:
            raise ValueError("min_trials must be a positive integer")
        if not isfinite(z) or z < 0.0:
            raise ValueError("z must be finite and nonnegative")
        if not isfinite(utility_lcb_z) or utility_lcb_z < 0.0:
            raise ValueError("utility_lcb_z must be finite and nonnegative")
        if not isfinite(min_mean_gain):
            raise ValueError("min_mean_gain must be finite")
        self.meta_lcb = float(meta_lcb)
        self.min_trials = int(min_trials)
        self.z = float(z)
        self.utility_lcb_z = float(utility_lcb_z)
        self.min_mean_gain = float(min_mean_gain)
        self.trials = 0
        self.wins = 0
        self.gains: list[float] = []
        self.adopted_after: int | None = None
        self.finalized_after: int | None = None
        self._adopted = False

    @property
    def lcb(self) -> float:
        return wilson_lcb(self.wins, self.trials, z=self.z)

    @property
    def adopted(self) -> bool:
        return self._adopted

    @property
    def mean_gain(self) -> float:
        return mean(self.gains) if self.gains else 0.0

    @property
    def mean_gain_lcb(self) -> float:
        if len(self.gains) < 2:
            return float("-inf")
        return self.mean_gain - self.utility_lcb_z * stdev(self.gains) / len(self.gains) ** 0.5

    def observe(self, incumbent_utility: float, proposed_utility: float) -> None:
        """Record evidence after both utilities have been observed."""
        if not isfinite(incumbent_utility) or not isfinite(proposed_utility):
            raise ValueError("Both utilities must be finite")
        if self.finalized_after is not None:
            return
        self.trials += 1
        gain = proposed_utility - incumbent_utility
        self.gains.append(gain)
        self.wins += int(gain > 0.0)
        if self.trials == self.min_trials:
            self.finalized_after = self.trials
            self._adopted = self.lcb >= self.meta_lcb and self.mean_gain_lcb > self.min_mean_gain
            if self._adopted:
                self.adopted_after = self.trials
