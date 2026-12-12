"""One-step sparse effects. All guards and effects read the same pre-state."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b

import numpy as np

from .concepts import ConceptGraph


@dataclass(frozen=True)
class Patch:
    target: int
    guard: str
    effect: str
    support: int


@dataclass
class Evidence:
    visits: int = 0
    credit: float = 0.
    losses: int = 0

    def update(self, residual, delta):
        # Bounded improvement over leaving the background prediction alone.
        before, after = abs(residual), abs(residual - delta)
        gain = (before - after) / max(before + after, 1e-12)
        self.visits += 1
        self.credit = .75 * self.credit + float(gain)
        self.losses = self.losses + 1 if gain < 0 else 0


def _pair_columns(x, mask, budget):
    """Spend the pair budget on observed variation, independent of column position."""
    if x.shape[1] <= budget:
        return range(x.shape[1])
    # Include changes in spread as well as location. Equal scores use the
    # observed sequence as a deterministic tie-break, never a task label.
    yes, no = x[mask], x[~mask]
    scale = x.std(axis=0)
    contrast = abs(yes.mean(axis=0) - no.mean(axis=0)) + abs(yes.std(axis=0) - no.std(axis=0))
    scores = np.divide(contrast, scale, out=np.zeros_like(scale), where=scale > 0)
    unique = {}
    for j in range(x.shape[1]):
        digest = blake2b(x[:, j].tobytes(), digest_size=16).digest()
        unique.setdefault(digest, j)
    keys = sorted(unique, key=lambda k: (-scores[unique[k]], k))
    return [unique[k] for k in keys[:budget]]


def _guard(graph, inputs, x, actions, mask, extra, expr, cache, tolerance):
    """Require an observed separator, including negatives on the other side."""
    for key, values in extra.items():
        if np.array_equal(values, mask):
            return key
    for action in np.unique(actions[mask]):
        if np.array_equal(actions == action, mask):
            return graph.add("action", value=action)

    # Prefer the effect itself when it also predicts the quiet examples.
    # This avoids fitting a coincidental threshold on one of its operands.
    if expr[0] != "const":
        values = cache[expr[0]] if len(expr) == 1 else graph.apply_numeric(expr, cache)
        if np.array_equal(np.abs(values) > tolerance, mask):
            return graph.add("gt", graph.add("abs", _materialize(graph, expr)),
                             graph.add("const", value=tolerance))

    def separate(expr, values):
        yes, no = values[mask], values[~mask]
        if yes.max() < no.min():
            op, cut = "lt", (yes.max() + no.min()) / 2
        elif yes.min() > no.max():
            op, cut = "gt", (yes.min() + no.max()) / 2
        else:
            return None
        return graph.add(op, _materialize(graph, expr), graph.add("const", value=cut))

    for i, key in enumerate(inputs):
        guard = separate((key,), x[:, i])
        if guard:
            return guard
    operands = {inputs[i]: x[:, i] for i in _pair_columns(x, mask, 16)}
    for expr, values in graph.numeric_expressions(operands):
        if len(expr) == 1:
            continue
        guard = separate(expr, values)
        if guard:
            return guard
        if len(expr) == 3:
            guard = separate(("abs", expr), np.abs(values))
            if guard:
                return guard
    return None


def _materialize(graph, expr):
    if len(expr) == 1:
        return expr[0]
    if expr[0] == "const":
        return graph.add("const", value=expr[1])
    children = [_materialize(graph, c) if isinstance(c, tuple) else c for c in expr[1:]]
    return graph.add(expr[0], *children)


def _effects(graph, operands, errors, mask, tolerance):
    """Match a whole mode or bounded subsets with the same expression family."""
    idx = np.flatnonzero(mask)
    order = idx[np.argsort(errors[idx])]
    groups = {}
    for block in np.split(order, np.flatnonzero(np.diff(errors[order]) > tolerance) + 1):
        if len(block) < 2:
            continue
        offset = float(np.median(errors[block]))
        if np.all(abs(errors[block] - offset) <= tolerance):
            groups[tuple(sorted(block))] = ("const", offset)
    target = errors[idx]
    if tuple(idx) not in groups:
        for expr, values in graph.numeric_expressions(operands):
            hits = idx[abs(target - values) <= tolerance]
            if len(hits) >= 2:
                groups.setdefault(tuple(hits), expr)
                if len(hits) == len(idx):
                    break
    for group in sorted(groups, key=len, reverse=True)[:16]:
        part = np.zeros_like(mask)
        part[list(group)] = True
        yield part, groups[group]


class TransitionPatches:
    """Fit independent exceptions to a frozen background transition.

    Up to four candidates but only one writer per coordinate. Refit from the real training buffer, including
    rows trimmed by the robust estimator, never from imagined branch outputs.
    """

    def __init__(self):
        self.graph = ConceptGraph()
        self.rules = ()
        self.evidence = {}
        self.last_position = None

    def fit(self, x, actions, residual, concepts=None, previous=None):
        x, actions, residual = np.asarray(x), np.asarray(actions), np.asarray(residual)
        graph = ConceptGraph.restore(concepts.snapshot(concepts.roots)) if concepts else ConceptGraph()
        cache = graph.evaluate(x, actions)
        extra = {k: v for k, v in cache.items() if graph.nodes[k]["boolean"]}
        derived = {k: v for k, v in cache.items() if k not in extra
                   and graph.nodes[k]["op"] not in ("const", "input")}
        inputs = [graph.add("input", value=i) for i in range(x.shape[1])]
        cache.update({key: x[:, i] for i, key in enumerate(inputs)})
        rules = []
        for col, errors in enumerate(residual.T):
            magnitude = abs(errors)
            # At an even 50/50 split do not interpolate the quiet and active modes.
            middle = (len(magnitude) - 1) // 2
            floor = max(1e-4, 8 * float(np.partition(magnitude, middle)[middle]))
            mask = magnitude > floor
            n = int(mask.sum())
            if n < 2 or len(mask) - n < 2:
                continue
            columns = _pair_columns(x, mask, 32)

            operands = {inputs[i]: x[mask, i] for i in columns}
            operands.update({k: v[mask] for k, v in derived.items()})
            covered = np.zeros_like(mask)
            count = 0
            for part, expr in _effects(graph, operands, errors, mask, floor * .1):
                if np.any(covered & part):
                    continue
                guard = _guard(graph, inputs, x, actions, part, extra, expr, cache, floor)
                if guard is None:
                    continue
                effect = _materialize(graph, expr)
                rules.append(Patch(col, guard, effect, int(part.sum())))
                covered |= part
                count += 1
                if count == 4 or np.array_equal(covered, mask):
                    break
        previous = previous or self
        old = {(r.target, r.guard): r for r in previous.rules}
        self.last_position = previous.last_position
        evidence = {}
        for r in rules:
            prior = old.get((r.target, r.guard))
            stat = None
            if prior is not None:
                before = previous.graph.nodes[prior.effect]
                after = graph.nodes[r.effect]
                # The linear background can move by roundoff on refits.
                if prior.effect == r.effect or (
                    before["op"] == after["op"] == "const"
                    and abs(before["value"] - after["value"]) <= 1e-5
                ):
                    stat = previous.evidence[prior]
            evidence[r] = Evidence(**vars(stat)) if stat else Evidence()
        self.evidence = evidence
        roots = dict.fromkeys(k for r in rules for k in (r.guard, r.effect))
        self.graph = ConceptGraph.restore(graph.snapshot(roots))
        self.rules = tuple(rules)

    def _winners(self, values):
        """Equal evidence on overlapping guards abstains, independent of order."""
        by_target = {}
        for r in self.rules:
            if self.evidence[r].losses < 2:
                by_target.setdefault(r.target, []).append(r)
        for group in by_target.values():
            if len(group) == 1:
                yield group[0], values[group[0].guard]
                continue
            scores = np.stack([np.where(values[r.guard], self.evidence[r].credit, -np.inf)
                               for r in group])
            best = scores.max(axis=0)
            unique = np.isfinite(best) & ((scores == best).sum(axis=0) == 1)
            for r, score in zip(group, scores):
                yield r, unique & (score == best)

    def apply(self, x, actions, prediction):
        if self.rules:
            values = self.graph.evaluate(x, actions)
            for rule, mask in self._winners(values):
                prediction[mask, rule.target] += values[rule.effect][mask]
        return prediction

    def observe(self, position, x, action, predicted, actual):
        """Settle only a committed transition. All matching guards see its outcome."""
        if self.last_position is not None and position <= self.last_position:
            return
        if self.rules:
            values = self.graph.evaluate(x, [action])
            error = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
            for r, won in self._winners(values):
                if r.target < len(error) and won[0]:
                    error[r.target] += values[r.effect][0]
            for r in self.rules:
                if r.target < len(error) and values[r.guard][0]:
                    self.evidence[r].update(error[r.target], values[r.effect][0])
        self.last_position = position
