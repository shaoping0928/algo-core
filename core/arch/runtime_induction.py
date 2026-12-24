"""Induce one immutable scalar expression from a chronological stream of facts.

Only columns visible throughout discovery are operands. The newest quarter
can reject the frozen winner but cannot select a different rule or fit a cut.
"""
from itertools import combinations, islice, pairwise
from math import fsum, isfinite, sqrt
from statistics import fmean

from .residual_search import _BINARY, _apply, _required
from .rule_selection import _relations

MIN_FACTS = 4


class InductionTrace:
    """One optional search receipt, reset on each call to induce.

    Attempts are in execution order, including invalid applications and
    repeated expressions. Unscored guards and unused proposals do not count.
    The winner retains its discovery order, before canonicalization. Gain
    measures the held-out reduction in total squared error over the training
    mean. It is unknown if the winner cannot make a complete prediction.
    """

    def __init__(self):
        self._reset(0)

    def _reset(self, visible):
        self.visible = visible
        self.eligible = self._scored = 0
        self.columns = ()
        self.attempts = []
        self.winner = self.gain = None
        self.status = "pending"

    def summary(self):
        return dict(visible=self.visible, eligible=self.eligible, admitted=len(self.columns),
                    columns=list(self.columns), attempts=tuple(self.attempts),
                    invalid=len(self.attempts) - self._scored, winner=self.winner,
                    status=self.status, gain=self.gain)


def _scalar(value):
    if type(value) in (bool, int, float) and isfinite(value):
        return value
    return None


def evaluate(term, values, *, reads=None):
    """Replay a term, optionally recording visited node names, including misses."""
    if not isinstance(term, tuple) or len(term) < 2:
        return None
    op, *args = term
    try:
        if op == "node" and len(args) == 1:
            if reads is not None:
                reads.add(args[0])
            return _scalar(values.get(args[0]))
        if op == "const" and len(args) == 1:
            return _scalar(args[0])
        if op == "select" and len(args) == 3:
            branch = evaluate(args[0], values, reads=reads)
            if type(branch) is not bool:
                return None
            return evaluate(args[1 if branch else 2], values, reads=reads)
        if ((op == "not" and len(args) == 1)
                or ((op in _BINARY or op in ("eq", "le")) and len(args) == 2)):
            return _apply(op, tuple(evaluate(child, values, reads=reads) for child in args), {})
    except (ArithmeticError, TypeError):
        return None
    return None


def _atoms(columns):
    """Type-compatible applications, including squares and noncommuting orders."""
    for a, x in columns.items():
        if type(x[0]) is bool:
            yield "not", a
        else:
            yield "add", a, a
            yield "mul", a, a
    for a, b in combinations(columns, 2):
        if (type(columns[a][0]) is bool) != (type(columns[b][0]) is bool):
            continue
        if type(columns[a][0]) is bool:
            for op in ("xor", "and", "or"):
                yield op, a, b
        else:
            for op in ("add", "mul", "sub", "div"):
                yield op, a, b
                if op in ("sub", "div"):
                    yield op, b, a


def _guards(columns, target, minimum):
    """One fitted cut per column, then the node comparisons of propose_selection."""
    n, total = len(target), fsum(target)
    for term, values in columns.items():
        if type(values[0]) is bool:
            yield term, values
            continue
        # Scan once in sorted order. Maximize the reduction in squared error
        # after fitting the two means. Prefer one operand when two cuts tie.
        best, prefix, cut = 0., 0., None
        for i, ((lo, y), (hi, _)) in enumerate(pairwise(sorted(zip(values, target))), 1):
            prefix += y
            if lo == hi or min(i, n - i) < minimum:
                continue
            merit = (n * prefix - i * total) ** 2 / (i * (n - i))
            if merit > best:
                best, cut = merit, lo * .5 + hi * .5
                if not lo <= cut < hi:
                    cut = lo
        if cut is not None:
            yield ("le", term, ("const", cut)), tuple(v <= cut for v in values)
    yield from _relations(columns)


def _branches(columns, target, budget):
    """Fit the two constants only on past rows."""
    minimum = 2 if len(target) >= 4 else 1
    boolean = type(target[0]) is bool
    for guard, mask in islice(_guards(columns, target, minimum), budget):
        left, right = [], []
        for y, flag in zip(target, mask):
            (left if flag else right).append(y)
        if min(len(left), len(right)) < minimum:
            continue
        a, b = fmean(left), fmean(right)
        if boolean:
            a, b = a >= .5, b >= .5
        if a == b:
            continue
        if boolean:
            term = guard if a else ("not", guard)
        else:
            term = "select", guard, ("const", a), ("const", b)
        yield term, tuple(a if flag else b for flag in mask)


def _compositions(frontier, target):
    """Use an inverse constraint to shortlist pairs, then check every training row."""
    boolean = type(target[0]) is bool
    anchor = max(range(len(target)), key=lambda i: abs(target[i]))
    index = {}
    for term, values in frontier.items():
        if (type(values[0]) is bool) == boolean:
            index.setdefault(round(values[anchor], 8), []).append(term)
    for b, values in frontier.items():
        if (type(values[0]) is bool) != boolean:
            continue
        for op in (("and", "or", "xor") if boolean else ("add", "mul", "sub", "div")):
            needs = _required(op, target[anchor], values[anchor], {})
            for needed in needs or ():
                for a in index.get(round(needed, 8), ()):
                    if a[0] != "node" or b[0] != "node":
                        yield op, a, b


def _loss(values, target):
    return fsum((float(v) - float(y)) ** 2 for v, y in zip(values, target))


def _canonical(term):
    # Correlation ranks may change between windows. Commuting the same two
    # operands must not allocate another callable rule or reset its support.
    op, *args = term
    if op in ("node", "const"):
        return term
    operands = tuple(map(_canonical, args))
    if op in ("add", "mul", "and", "or", "xor", "eq"):
        operands = tuple(sorted(operands))
    return (op, *operands)


def induce(rows, *, limit=256, trace=None):
    """Return one expression improving on the training mean on later facts.

    The limit bounds the number of scored terms. A single target must remain
    numeric or Boolean throughout. The search handles at most two atom layers.
    An optional InductionTrace keeps at most limit terms and limit names.
    """
    if type(limit) is not int or limit <= 0:
        raise ValueError("expected a positive expression budget")
    rows = tuple(rows)
    if trace is not None:
        trace._reset(len(rows[0][0]) if rows else 0)
    if len(rows) < MIN_FACTS:
        if trace is not None:
            trace.status = "insufficient_facts"
        return None
    cut = len(rows) - max(1, len(rows) // 4)
    data, target = zip(*rows[:cut])
    boolean = type(target[0]) is bool
    try:
        if any(_scalar(y) is None or (type(y) is bool) != boolean for _, y in rows):
            if trace is not None:
                trace.status = "invalid_target"
            return None
        mean = fmean(target)
        error = _loss([mean] * cut, target)
        if error == 0.:
            if trace is not None:
                trace.status = "constant_target"
            return None
        # A wide layout spends its first trials on varying, associated columns.
        def association(item):
            x = item[1]
            center = fmean(x)
            scale = sqrt(_loss(x, [center] * cut))
            if not scale:
                return -1.
            return abs(fsum((v - center) * (y - mean) for v, y in zip(x, target))) / scale

        columns = {}
        for name in sorted(data[0]):
            values = tuple(_scalar(row.get(name)) for row in data)
            if None not in values and len({type(v) is bool for v in values}) == 1:
                columns["node", name] = values
        if trace is not None:
            trace.eligible = len(columns)
        columns = dict(sorted(columns.items(), key=association, reverse=True)[:limit])
        if trace is not None:
            trace.columns = tuple(name for _, name in columns)
        best, tried = None, 0
        frontier = dict(columns)

        def score(term, values=None):
            nonlocal error, best, tried
            tried += 1
            if trace is not None:
                trace.attempts.append(term)
            if values is None:
                op, *args = term
                operands = tuple(frontier[a] for a in args)
                if op in _BINARY and op != "div":
                    # _atoms and _compositions already checked operand families.
                    values = tuple(map(_BINARY[op], *operands))
                    if not all(map(isfinite, values)):
                        return
                else:
                    values = tuple(_apply(op, xs, {}) for xs in zip(*operands))
            if None in values or (type(values[0]) is bool) != boolean:
                return
            loss = _loss(values, target)
            if trace is not None:
                trace._scored += 1
            if loss < error:
                best, error = term, loss
            return values

        def expand(terms, budget, remember):
            for term in islice(terms, max(0, budget - tried)):
                if not error:
                    break
                values = score(term)
                if remember and values is not None:
                    frontier[term] = values

        for term, values in columns.items():
            score(term, values)
            if not error:
                break
        if error:
            typed = {k: v for k, v in columns.items() if (type(v[0]) is bool) == boolean}
            expand(_atoms(typed), limit // 2, True)
        if error:
            for term, values in _branches(columns, target, max(0, 3 * limit // 4 - tried)):
                score(term, values)
                if not error:
                    break
        if error:
            expand(_compositions(frontier, target), limit, False)
        if best is None:
            if trace is not None:
                trace.status = "no_gain"
            return None
        if trace is not None:
            trace.winner = best
            trace.status = "rejected"
        actual = [y for _, y in rows[cut:]]
        predicted = [evaluate(best, x) for x, _ in rows[cut:]]
        if all(v is not None and (type(v) is bool) == boolean for v in predicted):
            loss = _loss(predicted, actual)
            baseline = _loss([mean] * len(actual), actual)
            if trace is not None and isfinite(baseline - loss):
                trace.gain = baseline - loss
            if loss < baseline:
                if trace is not None:
                    trace.status = "accepted"
                return _canonical(best)
    except ArithmeticError:
        if trace is not None:
            trace.status = "arithmetic_error"
        return None
    return None
