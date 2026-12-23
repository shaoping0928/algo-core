"""Combine already-issued rule outputs. No target is available at this point."""
from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Real


@dataclass(frozen=True)
class Forecast:
    """A single rule's own settled prediction, including non-voting trials."""
    version: int
    prediction: object
    weight: float
    loss: float
    gain: float


def _numeric(value):
    return isinstance(value, Real) and not isinstance(value, bool)


def _same(a, b):
    return (type(a) is type(b) or (_numeric(a) and _numeric(b))) and a == b


def _same_path(learner, left, right):
    """Count an identical trace once. Agreement on this step alone is insufficient."""
    if learner.expressions[left.rule_id] == learner.expressions[right.rule_id]:
        return True
    if not learner.history:
        return False
    for row in learner.history:
        if not row.forecasts:
            return False
        a = row.forecasts.get(left.rule_id)
        b = row.forecasts.get(right.rule_id)
        if (a is None or b is None or a.version != left.version or b.version != right.version
                or a.prediction is None or not _same(a.prediction, b.prediction)):
            return False
    return True


def _reliability(learner, distinct):
    """Discount positive gains by the rule's own recent forecast loss.

    Pool one pseudo-observation across distinct voters so an exact match
    on a short record cannot force a division by zero. Normalize loss units
    first. With no observed error there is no reason to change the credits.
    """
    if len(distinct) < 2:
        return distinct
    losses = []
    for rule, _, _ in distinct:
        samples = []
        for row in learner.history:
            entry = row.forecasts.get(rule.rule_id) if row.forecasts else None
            if (entry is not None and entry.version == rule.version
                    and entry.prediction is not None):
                samples.append(entry.loss)
        losses.append(samples)
    scale = max((v for samples in losses for v in samples), default=0.)
    if scale <= 0:
        return distinct
    totals = [fsum(v / scale for v in samples) for samples in losses]
    prior = fsum(totals) / sum(map(len, losses))
    risks = [(s + prior) / (len(samples) + 1) for s, samples in zip(totals, losses)]
    floor = min(risks)
    return [(rule, value, credit * (floor / risk))
            for (rule, value, credit), risk in zip(distinct, risks)]


def combine(learner, candidates, baseline):
    """Return the decision and immutable (rule id, version, weight) records.

    Candidates have positive individual credits from earlier observations.
    Among coincident paths keep only the highest-credit representative.
    """
    distinct = []
    for rule, value, credit in sorted(candidates, key=lambda item: item[2], reverse=True):
        if not isfinite(credit) or (_numeric(value) and not isfinite(value)):
            continue
        if any(_same(value, old) and _same_path(learner, rule, other)
               for other, old, _ in distinct):
            continue
        distinct.append((rule, value, credit))
    if not distinct:
        return baseline, ()
    distinct = sorted(_reliability(learner, distinct), key=lambda item: item[2], reverse=True)
    top = distinct[0][2]
    relative = [credit / top for _, _, credit in distinct]
    total = fsum(relative)
    members = tuple((rule.rule_id, rule.version, mass / total)
                    for (rule, _, _), mass in zip(distinct, relative) if mass / total > 0)
    if len(members) == 1:
        return distinct[0][1], members
    values = [(value, weight) for (_, value, _), (_, _, weight) in zip(distinct, members)]
    if all(_numeric(v) for v, _ in values):
        scale = max(abs(float(v)) for v, _ in values)
        if not scale:
            return 0., members
        # Scale before adding to avoid overflow for large same-sign forecasts.
        mean = fsum((float(v) / scale) * w for v, w in values)
        return scale * max(-1., min(1., mean)), members
    # Non-numeric alternatives are discrete. Ties retain the strongest
    # individual forecast, then the original registration order.
    def support(item):
        return fsum(w for value, w in values if _same(value, item[0]))

    return max(values, key=support)[0], members
