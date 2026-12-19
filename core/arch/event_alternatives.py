"""Competing explanations for a done rule on committed discovery rows only.

These comparisons use actual arrivals. They neither score a prospective trial
nor authorize a change to the rule, the forecast or the selected action.
"""
import numpy as np

from .event_rules import _Rule, _Test, _forecast_support, _guards, _rate, _refinements


def _trigger(tests, x):
    mask = np.ones(len(x), dtype=bool)
    if not len(x):
        return mask
    for test in tests:
        mask &= test.match(x)
    return mask


def _proposals(rule, x, y, active):
    # Remove a component, or split the current trigger using its own contrary
    # outcomes. A weak cut on the whole parent can matter inside this slice.
    if len(rule.tests) > 1:
        for test in rule.tests:
            yield (test,), test.match(x)
    if rule.tests and np.ptp(y[active]):
        for test in _guards(x[active], y[active]):
            yield (*rule.tests, test), active & test.match(x)

    # Replacement conditions compete on the whole parent, including misses.
    # Keep singles even if many equivalent pairs crowd the refinement budget.
    for test in _guards(x, y):
        yield (test,), test.match(x)
    for tests, hit, _ in _refinements(x, y):
        if len(tests) > 1 and not any(np.array_equal(hit, t.match(x)) for t in tests):
            yield tests, hit


def _examples(addresses, indices):
    return tuple((int(addresses[i][0]), int(addresses[i][1])) for i in indices[:3])


def discover_alternatives(features, y, addresses, rule, *, limit=5, available=None):
    """Return a bounded collection of rivals sharing the fitted parent split."""
    if limit <= 0 or rule.root is None or not len(y):
        return ()
    parent = rule.root.match(features) == rule.side
    indices = np.flatnonzero(parent)
    x, values = features[parent], np.asarray(y, dtype=float)[parent]
    if len(values) < 2 or not np.ptp(values):
        return ()
    active = _trigger(rule.tests, x)
    if not active.any():
        return ()

    # A guard may explain safety. Compare partitions by their higher-rate
    # side so that a cut and its negation cannot consume two slots.
    high = not rule.tests or rule.refined[1] >= rule.refined[0]
    current = active if high else ~active
    columns = {t.col for t in rule.tests}
    total = values.sum()
    groups = {}
    supported = _forecast_support(available)
    scope = _Test(rule.root.col, rule.root.threshold, rule.root.above == rule.side)
    for tests, hit in _proposals(rule, x, values, active):
        n = hit.sum()
        if not n or n == len(x):
            continue
        # With binary outcomes, use counts to keep complementary gains tied.
        delta = values[hit].sum() * len(x) - total * n
        if not delta:
            continue
        positive = hit if delta > 0 else ~hit
        if len(tests) == 1 and (delta > 0) != high:
            test, = tests
            tests = (_Test(test.col, test.threshold, not test.above),)
            hit = ~hit
        same = np.array_equal(positive, current)
        if same and {t.col for t in tests} == columns:
            continue
        if frozenset(tests) == frozenset(rule.tests) or not supported(tests, scope):
            continue
        # Same reduction in squared loss as _refinements. Keep one formula
        # per historical partition, including one different explanation that
        # ties the incumbent until a future observation separates them.
        gain = delta**2 / (n * (len(x) - n) * len(x))
        rank = gain, -len(tests), len({t.col for t in tests} - columns)
        key = np.packbits(positive).tobytes()
        if key in groups and groups[key][0] >= rank:
            continue
        if same:
            kind = "tie"
        elif not (hit & ~active).any():
            kind = "narrower"
        elif not (active & ~hit).any():
            kind = "wider"
        else:
            kind = "replacement"
        groups[key] = rank, kind, tests, hit

    # Reserve room for different kinds of challenge before adding more of
    # the strongest kind. The unrefined root is already the single baseline.
    ranked = sorted(groups.values(), key=lambda row: row[0], reverse=True)
    first, rest = {}, []
    for row in ranked:
        if row[1] in first:
            rest.append(row)
        else:
            first[row[1]] = row
    rivals = []
    for _, _, tests, hit in [*first.values(), *rest][:limit]:
        rates = tuple(_rate(values[hit == flag], rule.rates[rule.side])
                      for flag in (False, True))
        other = ~hit
        if len(tests) > 1:
            # Prefer near misses that meet all but one condition.
            matches = sum(test.match(x).astype(int) for test in tests)
            other = matches == len(tests) - 1
        rivals.append(_Rule(rule.prior, rule.root, rule.rates, rule.side, tests, rates,
                            hits=_examples(addresses, indices[hit]),
                            contrasts=_examples(addresses, indices[other])))
    return tuple(rivals)


def evidence(rule, alternatives, features, y, addresses):
    """Count historical facts under the shared parent, in candidate order.

    Trigger differences need not change a done decision. Only the latter
    contribute to the two correctness counts, at the monitor's 0.5 cutoff.
    """
    parent = (rule.root.match(features) == rule.side if rule.root and len(y)
              else np.zeros(len(y), dtype=bool))
    indices = np.flatnonzero(parent)
    x, done = np.asarray(features)[parent], np.asarray(y, dtype=bool)[parent]
    episodes = np.asarray([addresses[i][0] for i in indices])

    def facts(mask):
        return dict(n=int(mask.sum()), episodes=len(np.unique(episodes[mask])),
                    addresses=_examples(addresses, indices[mask]))

    def replay(candidate):
        hit = _trigger(candidate.tests, x)
        if candidate.tests:
            decision = np.where(hit, candidate.refined[1], candidate.refined[0]) >= .5
        else:
            rate = candidate.rates[candidate.side] if candidate.root else candidate.prior
            decision = np.full(len(x), rate >= .5)
        record = dict(triggered_done=facts(hit & done), triggered_safe=facts(hit & ~done),
                      other_done=facts(~hit & done), other_safe=facts(~hit & ~done))
        return hit, decision, record

    active, decision, current = replay(rule)
    records = []
    for candidate in alternatives:
        hit, predicted, record = replay(candidate)
        different = predicted != decision
        record.update(trigger_disagreement=facts(active != hit),
                      disagreement=facts(different),
                      current_correct=facts(different & (decision == done)),
                      alternative_correct=facts(different & (predicted == done)))
        records.append(record)
    return dict(n=len(x), episodes=len(np.unique(episodes)),
                current=current, alternatives=records)
