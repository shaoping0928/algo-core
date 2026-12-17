"""Two disjoint, randomized episode windows for one frozen search policy."""
from math import fsum, isfinite, sqrt
from numbers import Integral, Real
from random import Random


class ReviewWorlds:
    """Validation ranges belong to a system, even across learner resets."""
    def __init__(self, seed):
        self.start = seed
        self.training_stop = seed
        self.validation = []
        self.evaluation = set()

    def training_seed(self, episode):
        # Preserve consecutive episode IDs while skipping reserved worlds.
        seed = self.start + episode
        for start, stop in self.validation:
            if seed < start:
                break
            seed += max(0, stop - max(self.start, start))
        self.training_stop = max(self.training_stop, seed + 1)
        return seed

    def evaluate(self, start, count):
        if any(start < b and a < start + count for a, b in self.validation):
            raise ValueError("seed range overlaps dedicated control validation")
        self.evaluation.add((start, start + count))

    def reserve(self, start, count):
        used = (*self.validation, *self.evaluation, (self.start, self.training_stop))
        if any(start < b and a < start + count for a, b in used):
            raise ValueError("validation seeds overlap training, evaluation or an earlier review")
        self.validation.append((start, start + count))
        self.validation.sort()


def window_passed(window):
    return (window["complete"] and window["controlled_steps"] > 0
            and window["lower_bound"] is not None and window["lower_bound"] > 0.)


def _episode(rollout, seed, enabled, window, pair):
    net, terminal, steps = rollout(seed, enabled)
    if isinstance(net, bool) or not isinstance(net, Real):
        raise ValueError("net return must be a real number")
    if type(terminal) is not bool:
        raise ValueError("terminal must be a bool")
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
        raise ValueError("controlled_steps must be a nonnegative integer")
    net = float(net)
    return dict(window=window, pair=pair, seed=seed, role="treatment" if enabled else "control",
                net_return=net if isfinite(net) else None, terminal=terminal, controlled_steps=int(steps))


def _bound(gains, confidence):
    if not all(map(isfinite, gains)):
        return None, None, None
    # Normalize before squaring so even large finite returns can be audited.
    scale = max(map(abs, gains)) or 1.
    values = [g / scale for g in gains]
    n = len(values)
    mean = fsum(values) / n
    se = sqrt(fsum((v - mean)**2 for v in values) / (n * (n - 1)))
    lower = (mean - confidence * se) * scale
    return mean * scale, se * scale, lower if isfinite(lower) else None


def review_control(rollout, *, seed_base: int, pairs_per_window: int = 8, confidence: float = 2.,
                   reserve=None) -> dict:
    """Compare complete episodes by assigned arm, including non-interventions.

    The caller supplies a frozen policy and fresh seeds. Each adjacent pair
    contains two different worlds, one per arm. Missing outcomes invalidate
    the entire window. No world is replayed or replaced.
    """
    if not callable(rollout):
        raise TypeError("rollout must be callable")
    if type(seed_base) is not int or seed_base < 0:
        raise ValueError("seed_base must be a nonnegative integer")
    if type(pairs_per_window) is not int or pairs_per_window < 2:
        raise ValueError("each window requires at least two pairs")
    if (isinstance(confidence, bool) or not isinstance(confidence, Real)
            or not isfinite(confidence) or confidence < 0):
        raise ValueError("confidence must be finite and nonnegative")
    confidence = float(confidence)
    if reserve is not None:
        reserve(seed_base, 4 * pairs_per_window)
    # Keep assignment independent of environment and exploration RNG streams.
    rng = Random(f"control-review:{seed_base}")
    windows, ledger = [], []
    for window in range(2):
        gains = []
        complete = True
        controlled = 0
        for pair in range(pairs_per_window):
            first = bool(rng.getrandbits(1))
            returns = {}
            for enabled in (first, not first):
                row = _episode(rollout, seed_base + len(ledger), enabled, window, pair)
                ledger.append(row)
                complete &= row["terminal"]
                if enabled:
                    controlled += row["controlled_steps"]
                elif row["controlled_steps"]:
                    raise RuntimeError("control policy intervened in a baseline episode")
                returns[enabled] = row["net_return"]
            gains.append(returns[True] - returns[False] if None not in returns.values() else float("nan"))
        mean, se, lower = _bound(gains, confidence)
        summary = dict(window=window, pairs=len(gains), mean_gain=mean, se=se, lower_bound=lower,
                       complete=complete, controlled_steps=controlled)
        windows.append(dict(summary, approved=window_passed(summary)))
    return dict(seed_base=seed_base, pairs_per_window=pairs_per_window, confidence=confidence,
                windows=windows, ledger=ledger, approved=all(w["approved"] for w in windows))
