"""Read-only local trials for numerical rules on already observed inputs.

Only pure predictions can share a target this way. Actions that change what the
environment would do next cannot be scored with the observed branch's reward.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import islice
from math import fsum, isfinite
from typing import Mapping, Sequence

from core.arch.decision_improvement import DecisionImprover

from .kernel import BoundExpression
from .operators import AtomicOp, ExprNode, LiftedOperator, default_atomic_seed


@dataclass(frozen=True)
class Edit:
    path: tuple[int, ...]
    kind: str
    before: ExprNode
    after: ExprNode
    expression: ExprNode


def _sites(expr, path=()):
    yield path, expr
    for i, child in enumerate(expr.args):
        yield from _sites(child, (*path, i))


def _replace_at(expr, path, replacement):
    if not path:
        return replacement
    i, *rest = path
    args = list(expr.args)
    args[i] = _replace_at(args[i], rest, replacement)
    return replace(expr, args=tuple(args))


def local_edits(expr: ExprNode, names: Sequence[str], atomics: Mapping[str, AtomicOp]):
    """Change one occurrence, sharing all unchanged subtrees with the original."""
    operators = sorted(atomics.values(), key=lambda op: op.name)
    for path, site in _sites(expr):
        if site.kind == "var":
            for name in names:
                if name != site.value:
                    new = ExprNode("var", name)
                    yield Edit(path, "rebind", site, new, _replace_at(expr, path, new))
        elif site.kind == "call":
            for arg in dict.fromkeys(site.args):
                yield Edit(path, "bypass", site, arg, _replace_at(expr, path, arg))
            for op in operators:
                if op.arity == len(site.args) and op.name != site.value:
                    new = replace(site, value=op.name)
                    yield Edit(path, "operator", site, new, _replace_at(expr, path, new))

    # Also allow the entire existing calculation to become a reusable operand.
    for op in operators:
        if op.arity == 2:
            for name in names:
                extra = ExprNode("var", name)
                new = ExprNode("call", op.name, (expr, extra))
                yield Edit((), "extend", expr, new, new)


@dataclass(frozen=True)
class Comparison:
    edit: Edit
    paired: int
    changed: int
    wins: int
    losses: int
    # Ungated MAE reduction only on rows where the edit could be evaluated.
    paired_mean_gain: float | None
    # Recent mean gains of the active policy, including decisions to keep.
    # These two windows may have moved on since the policy was promoted.
    recent_blocks: tuple[float, float] | None

    @property
    def selection_score(self):
        return fsum(self.recent_blocks) / 2 if self.recent_blocks else None


class LocalRevision:
    """Fit one optional local alternative without modifying the live rule or ledger.

    Each edit gets the same first block for discovery and two later blocks for
    checking its activation policy. More observations let DecisionImprover
    revisit a rejected policy. Ranking uses these checks, so evaluate the
    returned policy on fresh facts. No candidate is installed by this class.
    """

    def __init__(self, bound: BoundExpression, names: Sequence[str], *,
                 atomics: Mapping[str, AtomicOp] | None = None,
                 lifted_ops: Mapping[str, LiftedOperator] | None = None,
                 limit: int = 96, window: int = 16):
        if type(limit) is not int or limit < 1 or type(window) is not int or window < 1:
            raise ValueError("expected positive trial limit and window")
        self.names = tuple(names)
        # Validate the layout even when no edit will have a positive gain.
        DecisionImprover(self.names, window=window, capacity=window)
        if not set(bound.expr.referenced_vars()).issubset(self.names):
            raise ValueError("missing original inputs")
        self.window = window
        self.original = replace(bound)
        self.atomics = default_atomic_seed() if atomics is None else dict(atomics)
        self.lifted = {k: replace(v) for k, v in (lifted_ops or {}).items()}
        self.limit = limit
        self._prior = None
        self._enumerate(bound.expr)
        self.comparisons = ()
        self._fitted = False
        self.selected = None
        self._policy = None

    def _enumerate(self, anchor):
        self.anchor = anchor
        candidates = local_edits(anchor, self.names, self.atomics)
        self.edits = tuple(islice(candidates, self.limit))
        self.truncated = next(candidates, None) is not None

    def follow_up(self, *, reuse_edit=True, limit=None):
        """Start a fresh trial against this frozen policy on later observations.

        Reuse changes only the tree being edited. Both arms retain the complete
        earlier decision (including its guard) as the fallback and comparator.
        """
        if not self._fitted:
            raise RuntimeError("fit the earlier trial first")
        study = LocalRevision(self.original, self.names, atomics=self.atomics, lifted_ops=self.lifted,
                              limit=self.limit if limit is None else limit, window=self.window)
        study._prior = self
        if reuse_edit and self.selected:
            study._enumerate(self.selected.edit.expression)
        return study

    def baseline(self, nodes):
        if self._prior is not None:
            return self._prior.predict(nodes)[0]
        return self.evaluate(self.original.expr, nodes)

    def _readings(self, nodes):
        values = tuple(float(nodes[k]) for k in self.names)
        if not all(map(isfinite, values)):
            raise ValueError("expected finite node readings")
        return values

    def evaluate(self, expr, nodes):
        """Evaluate a variant with the source calibration and operator snapshot."""
        value = expr.eval_dict(nodes, atomic_ops=self.atomics, lifted_ops=self.lifted)
        if value is not None:
            value = self.original.scale * value + self.original.bias
            if isfinite(value):
                return value
        return None

    def fit(self, rows):
        """Consume chronological (visible nodes, actual value) pairs exactly once."""
        if self._fitted:
            raise RuntimeError("use a fresh study for another trial")
        samples = []
        for nodes, target in rows:
            readings = self._readings(nodes)
            base = self.baseline(nodes)
            target = float(target)
            if base is None or not isfinite(target) or not isfinite(abs(base - target)):
                raise ValueError("expected a valid original prediction and a finite target")
            samples.append((dict(zip(self.names, readings)), target, abs(base - target), base))
        size = len(samples)
        if size < 3 * self.window:
            raise ValueError("need one discovery block and two later validation blocks")

        comparisons = []
        best_score, winner, best_policy = 0., None, None
        for edit in self.edits:
            gains = []
            changed = 0
            for nodes, target, error, base in samples:
                alternative = self.evaluate(edit.expression, nodes)
                if alternative is None or not isfinite(abs(alternative - target)):
                    continue
                gains.append(error - abs(alternative - target))
                changed += alternative != base

            # An undefined alternative has no paired evidence on that row.
            # It must not win by skipping the difficult cases.
            blocks = policy = None
            if len(gains) == size and any(g > 0 for g in gains):
                policy = DecisionImprover(self.names, window=self.window, capacity=size)
                for sample, gain in zip(samples, gains, strict=True):
                    decision = policy.decide(sample[0].values(), initial=False)
                    policy = policy.updated(decision, gain)
                if policy.active is not None:
                    recent = policy.active.gains
                    blocks = (fsum(recent[:self.window]) / self.window,
                              fsum(recent[self.window:]) / self.window)
            comparison = Comparison(edit, len(gains), changed, sum(g > 0 for g in gains),
                                    sum(g < 0 for g in gains),
                                    fsum(gains) / len(gains) if gains else None, blocks)
            comparisons.append(comparison)
            score = comparison.selection_score
            if score is not None and score > best_score:
                best_score, winner, best_policy = score, comparison, policy
        self.selected, self._policy = winner, best_policy
        self.comparisons = tuple(comparisons)
        self._fitted = True
        return self

    @property
    def condition(self):
        return self._policy.active.expression if self._policy is not None else None

    @property
    def events(self):
        """Discovery, validation and replacement events for the selected edit."""
        return tuple(map(dict, self._policy.events)) if self._policy is not None else ()

    def predict(self, nodes):
        """Return a prediction and whether this round's alternative was used."""
        if self._policy is not None:
            try:
                readings = self._readings(nodes)
            except (KeyError, ValueError, TypeError, OverflowError):
                return self.baseline(nodes), False
            if self._policy.decide(readings, initial=False).suggested:
                value = self.evaluate(self.selected.edit.expression, nodes)
                if value is not None:
                    return value, True
        return self.baseline(nodes), False
