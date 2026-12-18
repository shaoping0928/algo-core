"""Find where a previously rejected forecast was useful on factual inputs."""
from collections import deque
from dataclasses import dataclass
from math import fsum

from .rule_selection import _splits


def _eligible(expr):
    """A new outer branch cannot certify untested inner branches."""
    return (not isinstance(expr, tuple) or
            (expr[0] != "select" and all(_eligible(arg) for arg in expr[1:])))


@dataclass(frozen=True)
class _Rejected:
    source: tuple
    expr: tuple
    gains: tuple
    rows: tuple


def _guard(columns, gains, minimum):
    """One split must beat both using and skipping the rule in each half."""
    n = len(gains) // 2
    halves = (gains[:n], gains[n:])
    if any(not min(block) < 0. < max(block) for block in halves):
        return None
    best = None
    for key, values in columns.items():
        if any(v is None for v in values):
            continue
        for predicate, mask in _splits(key, values, minimum):
            # Use the two sides directly. Subtracting a large total can
            # manufacture apparent evidence for a small or neutral side.
            bits = mask.tolist()
            parts = (bits[:n], bits[n:])
            if any(not minimum <= sum(part) <= n - minimum for part in parts):
                continue
            margins = []
            for block, part in zip(halves, parts):
                margins.append(fsum(g for g, on in zip(block, part) if on))
                margins.append(-fsum(g for g, on in zip(block, part) if not on))
            # Either orientation must help on the selected side and avoid
            # harm on the other side in both windows. Rank by the weakest.
            low, high = min(margins), max(margins)
            score = max(low, -high) / n
            if score > 0. and (best is None or score > best[0]):
                best = score, predicate, low > 0.
    return best


class RuleSpecialization:
    """Short-lived proposals, separate from the active library and its credit."""

    def __init__(self, window, capacity):
        self.reserve_trial = True
        self.rows = deque(maxlen=2 * window)
        self.rejected = deque(maxlen=capacity)
        self.revision = 0

    def refit(self):
        self.rows.clear()
        self.rejected.clear()
        self.revision += 1

    def remember(self, rule, expr, gains):
        if (len(self.rows) == len(gains) == self.rows.maxlen and _eligible(expr)
                and min(gains) < 0. < max(gains)):
            self.rejected.append(_Rejected((rule.rule_id, rule.version), expr,
                                           tuple(gains), tuple(self.rows)))

    def proposals(self, keys, minimum, evaluate):
        """Consume a cohort only when the discovery scheduler grants a turn."""
        while self.rejected:
            item = self.rejected.popleft()
            columns = {key: [evaluate(key, row) for row in item.rows] for key in keys
                       if key != item.expr and _eligible(key)}
            split = _guard(columns, item.gains, minimum)
            if split is None:
                continue
            score, guard, left = split
            arms = (item.expr, "baseline") if left else ("baseline", item.expr)
            yield ("select", guard, *arms), dict(source=item.source,
                                                 revision=self.revision, margin=score)
