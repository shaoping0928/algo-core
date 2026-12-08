"""Task-agnostic minimal pure conjunctive boundary rules.

Induces 0/1 DNF rules over non-drift state coordinates (raw and magnitude)
using separate-and-conquer (AQ) search with zero-false-positive purity.
Existing rules are verified against new transitions first: rules that remain
pure (``negatives == 0``) are retained across rounds, falsified rules are
discarded, and uncovered positives trigger new minimal rule growth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class BoundaryLiteral:
    """Single-coordinate threshold test (raw or magnitude)."""

    dim: int
    magnitude: bool
    op: str
    threshold: float

    def mask(self, states: np.ndarray) -> np.ndarray:
        values = np.abs(states[:, self.dim]) if self.magnitude else states[:, self.dim]
        if self.op == "<":
            return values < self.threshold
        return values > self.threshold

    def text(self) -> str:
        name = ("|f%d|" if self.magnitude else "f%d") % self.dim
        return "%s %s %.3f" % (name, self.op, self.threshold)


@dataclass(frozen=True)
class BoundaryRule:
    """Pure conjunction of coordinate literals implying boundary/failure."""

    literals: Tuple[BoundaryLiteral, ...]
    support: int
    positives: int
    negatives: int

    def mask(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states.reshape(1, -1)
        out = np.ones(len(states), dtype=bool)
        for lit in self.literals:
            out &= lit.mask(states)
        return out

    def text(self) -> str:
        if not self.literals:
            return "TRUE"
        return " AND ".join(lit.text() for lit in self.literals)


class BoundaryRuleSet:
    """Minimal pure conjunctive rule set with counterexample falsification."""

    def __init__(
        self,
        max_rules: int = 24,
        max_literals: int = 3,
        min_support: int = 2,
        max_thresholds: int = 128,
        pure_support_fraction: float = 0.5,
        margin_fraction: float = 0.12,
    ):
        self.max_rules = max(int(max_rules), 1)
        self.max_literals = max(int(max_literals), 1)
        self.min_support = max(int(min_support), 1)
        self.max_thresholds = max(int(max_thresholds), 8)
        self.pure_support_fraction = float(pure_support_fraction)
        self.margin_fraction = max(float(margin_fraction), 0.0)
        self.rules_: List[BoundaryRule] = []
        self._coord_margins: Optional[np.ndarray] = None

    def _thresholds(self, values: np.ndarray, labels: np.ndarray) -> List[float]:
        values = np.asarray(values, dtype=float)
        unique = np.unique(values)
        if len(unique) < 2:
            return []
        order = np.argsort(values, kind="stable")
        sorted_vals = values[order]
        sorted_labs = np.asarray(labels, dtype=float)[order]
        unique_vals, inverse = np.unique(sorted_vals, return_inverse=True)
        counts = np.bincount(inverse, minlength=len(unique_vals))
        sums = np.bincount(inverse, weights=sorted_labs, minlength=len(unique_vals))
        rates = sums / np.maximum(counts, 1)
        midpoints = (unique_vals[:-1] + unique_vals[1:]) / 2.0
        if len(midpoints) == 0:
            return []
        changes = np.flatnonzero(np.abs(np.diff(rates)) > 1e-12)
        rate_vals = [float(midpoints[i]) for i in changes]
        if len(midpoints) <= self.max_thresholds:
            spread = [float(v) for v in midpoints]
        else:
            pos = np.linspace(0, len(midpoints) - 1, self.max_thresholds).astype(int)
            spread = [float(midpoints[i]) for i in pos]
        candidates = list(dict.fromkeys(rate_vals + spread))
        if len(candidates) > self.max_thresholds:
            keep = list(dict.fromkeys(rate_vals))
            if len(keep) > self.max_thresholds:
                positions = np.linspace(
                    0, len(keep) - 1, self.max_thresholds,
                ).astype(int)
                keep = [keep[int(index)] for index in positions]
            for v in spread:
                if len(keep) >= self.max_thresholds:
                    break
                if v not in keep:
                    keep.append(v)
            candidates = keep
        if unique_vals[0] < 0.0 < unique_vals[-1]:
            candidates.append(0.0)
        quantiles = np.unique(np.quantile(unique_vals, np.linspace(0.02, 0.98, 32)))
        if len(quantiles) > 1:
            for i in range(len(quantiles) - 1):
                v = float((quantiles[i] + quantiles[i + 1]) / 2.0)
                if v not in candidates:
                    candidates.append(v)
        out: List[float] = []
        for v in candidates:
            if not np.isfinite(v):
                continue
            if any(abs(v - seen) <= 1e-12 for seen in out):
                continue
            out.append(v)
        if len(out) > self.max_thresholds:
            positions = np.linspace(
                0, len(out) - 1, self.max_thresholds,
            ).astype(int)
            out = [out[int(index)] for index in positions]
        return out

    def _candidate_literals(self, states: np.ndarray, labels: np.ndarray) -> List[BoundaryLiteral]:
        literals: List[BoundaryLiteral] = []
        for dim in range(states.shape[1]):
            for magnitude in (False, True):
                vals = np.abs(states[:, dim]) if magnitude else states[:, dim]
                for thr in self._thresholds(vals, labels):
                    literals.append(BoundaryLiteral(dim, magnitude, "<", float(thr)))
                    literals.append(BoundaryLiteral(dim, magnitude, ">", float(thr)))
        return list(dict.fromkeys(literals))

    def _simplify(
        self,
        literals: Sequence[BoundaryLiteral],
        states: np.ndarray,
        target: np.ndarray,
    ) -> Tuple[BoundaryLiteral, ...]:
        kept = list(literals)
        idx = 0
        while idx < len(kept) and len(kept) > 1:
            trial = kept[:idx] + kept[idx + 1:]
            mask = np.ones(len(states), dtype=bool)
            for lit in trial:
                mask &= lit.mask(states)
            if int((mask & ~target).sum()) == 0:
                kept = trial
            else:
                idx += 1
        return tuple(kept)

    def _grow_rule(
        self,
        target: np.ndarray,
        seed: int,
        remaining: np.ndarray,
        literals: Sequence[BoundaryLiteral],
        masks: np.ndarray,
    ) -> Optional[Tuple[Tuple[BoundaryLiteral, ...], np.ndarray]]:
        total = len(target)
        current = np.ones(total, dtype=bool)
        current_neg = int((current & ~target).sum())
        if current_neg == 0:
            return (), current
        selected: List[BoundaryLiteral] = []
        min_sup = self.min_support
        for _ in range(self.max_literals):
            candidates = np.flatnonzero(masks[:, seed])
            if len(candidates) == 0:
                return None
            new_masks = masks[candidates] & current[None, :]
            new_pos = (new_masks & remaining[None, :]).sum(axis=1)
            new_neg = (new_masks & ~target[None, :]).sum(axis=1)
            valid = (new_pos >= min_sup) & (new_neg < current_neg)
            if not valid.any():
                return None
            valid_idx = np.flatnonzero(valid)
            max_pos = int(new_pos[valid_idx].max())
            sup_floor = max(min_sup, int(np.ceil(self.pure_support_fraction * float(max_pos))))
            pure = valid & (new_neg == 0) & (new_pos >= sup_floor)
            if pure.any():
                pure_idx = np.flatnonzero(pure)
                order = np.lexsort((candidates[pure_idx], -new_pos[pure_idx]))
                best = int(pure_idx[order[0]])
            else:
                order = np.lexsort((candidates[valid_idx], new_neg[valid_idx], -new_pos[valid_idx]))
                best = int(valid_idx[order[0]])
            lit_idx = int(candidates[best])
            selected.append(literals[lit_idx])
            current = new_masks[best]
            current_neg = int((current & ~target).sum())
            if current_neg == 0:
                return tuple(selected), current
        return None

    def fit(self, states: np.ndarray, labels: np.ndarray) -> "BoundaryRuleSet":
        states = np.asarray(states, dtype=float)
        if states.ndim != 2 or len(states) == 0:
            self.rules_ = []
            return self
        target = np.asarray(labels, dtype=float) > 0.5
        if (~target).sum() == 0:
            self.rules_ = []
            return self
        q_hi = np.quantile(states, 0.95, axis=0)
        q_lo = np.quantile(states, 0.05, axis=0)
        self._coord_margins = np.maximum(q_hi - q_lo, 1e-3) * self.margin_fraction

        # 1. Counterexample verification: retain existing rules that remain pure
        # (a rule is only dropped if falsified by a safe state or invalid dims,
        # not merely because the improved policy stopped hitting that boundary).
        retained: List[BoundaryRule] = []
        covered = np.zeros(len(states), dtype=bool)
        for rule in self.rules_:
            # Guard against dimension changes
            if any(lit.dim >= states.shape[1] for lit in rule.literals):
                continue
            m = rule.mask(states)
            neg = int((m & ~target).sum())
            pos = int((m & target).sum())
            if neg == 0:
                retained.append(
                    BoundaryRule(rule.literals, max(int(m.sum()), rule.support), max(pos, rule.positives), 0)
                )
                covered |= m

        remaining = target & ~covered
        if not target.any() or not remaining.any() or len(retained) >= self.max_rules:
            self.rules_ = retained[: self.max_rules]
            return self

        # 2. Induce minimal pure conjunctions on uncovered positives
        literals = self._candidate_literals(states, target.astype(float))
        if not literals:
            self.rules_ = retained
            return self
        masks = np.asarray([lit.mask(states) for lit in literals], dtype=bool)
        seen_sigs = {tuple(sorted((lit.dim, lit.magnitude, lit.op, round(lit.threshold, 9)) for lit in r.literals)) for r in retained}

        while remaining.any() and len(retained) < self.max_rules:
            best_rule = None
            best_mask = None
            best_score = None
            for seed in np.flatnonzero(remaining):
                grown = self._grow_rule(target, int(seed), remaining, literals, masks)
                if grown is None:
                    continue
                lits, _ = grown
                lits = self._simplify(lits, states, target)
                sig = tuple(sorted((lit.dim, lit.magnitude, lit.op, round(lit.threshold, 9)) for lit in lits))
                if sig in seen_sigs:
                    continue
                m = np.ones(len(states), dtype=bool)
                for lit in lits:
                    m &= lit.mask(states)
                new_cov = int((m & remaining).sum())
                tot_pos = int((m & target).sum())
                score = (new_cov, tot_pos, -len(lits))
                if best_score is None or score > best_score:
                    best_score = score
                    best_rule = (lits, sig, m)
                    best_mask = m
            if best_rule is None:
                break
            lits, sig, m = best_rule
            seen_sigs.add(sig)
            retained.append(BoundaryRule(
                literals=lits,
                support=int(m.sum()),
                positives=int((m & target).sum()),
                negatives=0,
            ))
            remaining &= ~best_mask

        self.rules_ = retained
        return self

    def predict(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states.reshape(1, -1)
        out = np.zeros(len(states), dtype=float)
        if not self.rules_:
            return out
        margins = self._coord_margins
        if margins is None or len(margins) != states.shape[1] or self.margin_fraction <= 0.0:
            for rule in self.rules_:
                out = np.maximum(out, rule.mask(states).astype(float))
            return out
        for rule in self.rules_:
            rule_score = np.ones(len(states), dtype=float)
            for lit in rule.literals:
                vals = np.abs(states[:, lit.dim]) if lit.magnitude else states[:, lit.dim]
                if lit.op == "<":
                    dist = np.maximum(0.0, vals - lit.threshold)
                else:
                    dist = np.maximum(0.0, lit.threshold - vals)
                mg = float(margins[lit.dim])
                if mg > 0.0:
                    lit_score = np.clip(1.0 - dist / mg, 0.0, 1.0)
                else:
                    lit_score = (dist <= 0.0).astype(float)
                rule_score = np.minimum(rule_score, lit_score)
            out = np.maximum(out, rule_score)
        return out
