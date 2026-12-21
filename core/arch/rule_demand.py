"""A settled discrepancy shared by rule discovery mechanisms."""
from dataclasses import dataclass
from numbers import Real


def same_symbol(left, right):
    """Boolean outputs must not gain numeric credit for True == 1 or False == 0."""
    return (type(left) is bool) == (type(right) is bool) and left == right


def symbol_key(value):
    """Grouping key consistent with same_symbol for arbitration and replay."""
    return type(value) is bool, value


@dataclass(frozen=True)
class DiscoveryDemand:
    """Explain one observed target given the prediction actually issued.

    The caller measures error in its own loss space. The observations need
    neither a numeric representation nor a common type.
    """
    target: object
    prediction: object
    actual: object
    error: Real

    def __post_init__(self):
        if not isinstance(self.error, Real) or not 0 <= self.error < float("inf"):
            raise ValueError("discovery error must be finite and nonnegative")

    @property
    def needed(self) -> bool:
        return bool(self.error > 0)
