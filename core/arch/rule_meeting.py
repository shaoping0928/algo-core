"""Meet numeric forward terms by their traces on the settled window."""
from collections import defaultdict
from numbers import Real
from sys import float_info

import numpy as np


MAX_RATIO = 1.0 / float_info.epsilon


def _numeric(vals):
    return all(isinstance(v, Real) and not isinstance(v, bool) for v in vals)


def _keys(values, floor=None):
    # A reverse step such as (x * y) / y can differ by a few ulps.
    # Bucket by significant bits, independently of input units. This is
    # only a shortlist. Recheck the original operation on every fact.
    _, exponent = np.frexp(values)
    if floor is not None:
        # Inverting a sum can involve cancellation at the scale of y.
        exponent = np.maximum(exponent, floor)
    rounded = np.ldexp(np.rint(np.ldexp(values, 30-exponent)), exponent-30)
    rounded[rounded == 0.] = 0.  # normalize negative zero before hashing
    return (row.tobytes() for row in rounded)


def ratio_meetings(columns, target, limit):
    """Look up numerator traces using target * denominator on every fact."""
    if limit <= 0 or not len(target) or not _numeric(target):
        return
    y = np.asarray(target, dtype=float)
    if not np.all(np.abs(y) <= MAX_RATIO):
        return
    terms = [key for key, vals in columns.items() if len(vals) == len(y) and _numeric(vals)]
    if len(terms) < 2:
        return
    values = np.asarray([columns[key] for key in terms], dtype=float)
    finite = np.isfinite(values).all(axis=1)
    denominators = np.flatnonzero(finite & (values != 0.).all(axis=1))
    index = defaultdict(list)
    with np.errstate(all="ignore"):
        for i, key in enumerate(_keys(values)):
            if finite[i] and len(index[key]) <= limit:  # allow for the excluded self-pair
                index[key].append(i)
        keys = _keys(y * values[denominators])
    for j, key in zip(denominators, keys):
        for i in index.get(key, ()):
            if i == j:
                continue
            with np.errstate(all="ignore"):
                predicted = values[i] / values[j]
                matches = np.all(np.abs(predicted) <= MAX_RATIO) and np.all(predicted == y)
            if matches:
                yield "div", terms[i], terms[j]
                limit -= 1
                if not limit:
                    return


def arithmetic_meetings(columns, frontier, target, *, baseline=None, limit):
    """Try a derived right operand without forming a frontier cross product.

    Standard demands already cover a derived left operand with a known
    right operand. Subtraction also needs the reverse orientation. For
    addition and multiplication both sides here must be newly derived.
    """
    atoms = [key for key, vals in columns.items() if _numeric(vals)]
    derived = [key for key, vals in frontier.items() if key not in columns
               and key[0] in ("add", "sub", "mul") and None not in vals]
    if not derived and baseline is None:
        return []
    terms = [*atoms, *derived]
    data = [frontier[k] for k in terms]
    if baseline is not None:
        terms.append("baseline")
        data.append(baseline)
    y = np.asarray(target, dtype=float)
    if not np.isfinite(y).all():
        return []
    values = np.asarray(data, dtype=float)
    cut = len(atoms)
    end = cut + len(derived)
    matches = []
    floor = np.where(y == 0., np.iinfo(np.int32).min, np.frexp(y)[1])
    for name, combine, inverse in (("sub", np.subtract, np.add),
                                   ("add", np.add, np.subtract),
                                   ("mul", np.multiply, np.divide)):
        start = 0 if name == "sub" else cut
        stop = len(terms) if name == "sub" else end
        if start == end or cut == stop:
            continue
        # At zero products the missing factor is unconstrained if the
        # other factor is zero. Omit these facts only from the index.
        mask = y != 0. if name == "mul" else slice(None)
        if name == "mul" and not mask.any():
            continue
        scale = None if name == "mul" else floor
        with np.errstate(all="ignore"):
            index = defaultdict(list)
            for i, key in enumerate(_keys(values[start:end, mask], scale), start):
                # Bound collisions, including repeated and constant columns.
                if len(index[key]) < limit:
                    index[key].append(i)
            demands = inverse(y[mask], values[cut:stop, mask])
            for j, key in enumerate(_keys(demands, scale), cut):
                for i in index.get(key, ()):
                    if name != "sub" and j < i:
                        continue
                    predicted = combine(values[i], values[j])
                    if np.all(np.abs(predicted-y) <= 1e-9 * np.abs(y)):
                        matches.append((name, terms[i], terms[j]))
                        if len(matches) >= limit:
                            return matches
    return matches
