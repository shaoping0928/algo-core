"""Use differences in settled errors to direct one conditional repair.

The split spends proposal work only. The resulting computation still has
to compete on subsequent facts before it can issue any prediction.
"""
from dataclasses import dataclass
from math import fsum, hypot, isfinite
from numbers import Real

from .rule_budget import fits_rule_budget
from .rule_selection import _splits


@dataclass(frozen=True)
class RepairRegion:
    step: int
    source: tuple
    predicate: object
    repair_left: bool
    mask: tuple
    contrast: float


def _quality(rows, cfg):
    """Return trust and a unitless error score, including weak credit."""
    wins = sum(r.error < r.baseline_loss for r in rows) / len(rows)
    scale = max(max(r.error, r.baseline_loss) for r in rows)
    if not scale:
        return False, 0.
    errors = fsum(r.error / scale for r in rows)
    base = fsum(r.baseline_loss / scale for r in rows)
    trusted = wins >= cfg.min_positive_rate and errors <= cfg.max_loss_ratio * base
    return trusted, max(1. - wins, errors / (errors + base))


def _separated(good, weak):
    """Avoid chasing chance cuts. This is a search heuristic, not validation."""
    def summary(rows):
        ratios = []
        for r in rows:
            scale = max(r.error, r.baseline_loss)
            ratio = r.error / scale if scale else 0.
            ratios.append(ratio / (ratio + r.baseline_loss / scale) if scale else 0.)
        mean = fsum(ratios) / len(ratios)
        se = hypot(*(v - mean for v in ratios)) / len(ratios)
        return mean, se

    a, sa = summary(good)
    b, sb = summary(weak)
    return b - a > 3 * hypot(sa, sb)


def _columns(learner):
    keys = list(learner.history[0].inputs)
    # Periodic full reviews must not permanently skip the same input block.
    previous = learner.clock // learner.interval - 1
    turn = previous - previous // learner.proposal_config.review_every
    start = (turn * learner.width) % len(keys)
    return (keys[start:] + keys[:start])[:learner.width]


def find_region(learner):
    """Both chronological halves must identify the same reliable side."""
    cfg = learner.proposal_config
    rows = list(learner.history)
    minimum = max(2, (cfg.min_uses + 1) // 2)
    if len(rows) < max(4 * minimum, learner.window):
        return None
    key = rows[-1].issued_by
    # A conditional repair must pin a single executable parent. A dynamic
    # weighted decision cannot be attributed to any one of its members.
    if (key is None or len(key) != 3 or key[0] != learner.archive.revision
            or any(r.issued_by != key or r.baseline_loss is None for r in rows)
            or not any((r.rule_id, r.version) == key[1:] and r.status == "active"
                       for r in learner.library.macro_rules())):
        return None
    # If every prediction passes both checks, every possible subset does too.
    if (not any(r.error > 1e-15 for r in rows)
            or all(r.error < r.baseline_loss and r.error <= cfg.max_loss_ratio * r.baseline_loss
                   for r in rows)):
        return None
    half = len(rows) // 2
    best = None
    # Bound the number of columns inspected per tick even on wide states.
    for name in _columns(learner):
        for predicate, bits in _splits(name, [r.inputs[name] for r in rows], minimum):
            mask = bits.tolist()
            sides = []
            for block, part in ((rows[:half], mask[:half]), (rows[half:], mask[half:])):
                n = sum(part)
                if min(n, len(block) - n) < minimum:
                    break
                left = [r for r, on in zip(block, part) if on]
                right = [r for r, on in zip(block, part) if not on]
                a, x = _quality(left, cfg)
                b, y = _quality(right, cfg)
                if a == b or (a and x >= y) or (b and y >= x):
                    break
                good, weak = (left, right) if a else (right, left)
                if not any(r.error > 1e-15 for r in weak) or not _separated(good, weak):
                    break
                sides.append((b, abs(x - y)))
            if len(sides) == 2 and sides[0][0] == sides[1][0]:
                score = min(s[1] for s in sides)
                if best is None or score > best.contrast:
                    # Array comparisons can coerce wide integers or strings.
                    # Plan only cuts the scalar executor reproduces exactly.
                    if any(learner._evaluate(predicate, row) is not bit
                           for row, bit in zip(rows, mask)):
                        continue
                    repair_left = sides[0][0]
                    best = RepairRegion(learner.clock, key, predicate, repair_left,
                                        tuple(bit == repair_left for bit in mask), score)
    return best


def covered(learner, plan):
    """A pending or newly promoted repair already solves the same examples.

    Check only observations after its issue, on the same fit. The trial
    still needs both independent validation windows to become active.
    """
    for rule in learner.library.macro_rules():
        meta = rule.metadata.get("regional")
        if (not meta or rule.status not in ("candidate", "active")
                or meta["source"] != plan.source[1:] or meta["revision"] != plan.source[0]
                or learner.clock - rule.metadata["born"] < learner.window):
            continue
        term = learner.expressions[rule.rule_id]
        for row, on in zip(learner.history, plan.mask):
            bit = learner._evaluate(term[1], row)
            if not isinstance(bit, bool) or (bit == meta["repair_left"]) != on:
                break
            value = learner._evaluate(term, row)
            if value is None or (on and learner.loss(value, row.actual) >
                                 learner.proposal_config.max_loss_ratio * row.error):
                break
        else:
            return True
    return False


def _options(rows, parent, keys):
    """Fit offsets and slopes only on the side needing work."""
    yield "baseline"
    for key in keys:
        yield key
    if not all(isinstance(r.actual, Real) and not isinstance(r.actual, bool)
               and isinstance(r.demand.prediction, Real) and not isinstance(r.demand.prediction, bool)
               for r in rows):
        return
    residual = [float(r.actual) - float(r.demand.prediction) for r in rows]
    avg = sum(residual) / len(rows)
    if isfinite(avg):
        yield ("add", parent, avg)
    for key in keys:
        xs = [r.inputs[key] for r in rows]
        if not all(isinstance(x, Real) and not isinstance(x, bool) for x in xs):
            continue
        center = sum(map(float, xs)) / len(xs)
        z = [float(x) - center for x in xs]
        variance = sum(x * x for x in z)
        if not isfinite(variance) or variance <= 1e-15:
            continue
        slope = sum(x * (y - avg) for x, y in zip(z, residual)) / variance
        intercept = avg - slope * center
        if isfinite(slope) and isfinite(intercept):
            yield ("add", parent, ("add", intercept, ("mul", slope, key)))


def repairs(learner, plan):
    """Yield complete DSL candidates, leaving the trusted branch unchanged."""
    rows = list(learner.history)
    parent = learner.expressions[plan.source[1]]
    weak = [r for r, on in zip(rows, plan.mask) if on]
    for option in _options(weak, parent, _columns(learner)):
        arms = (option, parent) if plan.repair_left else (parent, option)
        term = ("select", plan.predicate, *arms)
        if fits_rule_budget(term, learner.memory_hops):
            yield term
