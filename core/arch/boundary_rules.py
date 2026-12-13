"""Task-agnostic minimal pure conjunctive boundary rules.

Induces 0/1 DNF rules over non-drift state coordinates (raw and magnitude)
using separate-and-conquer (AQ) search with zero-false-positive purity.
Existing rules are verified against new transitions first: rules that remain
pure (``negatives == 0``) are retained across rounds, falsified rules are
discarded, and uncovered positives trigger new minimal rule growth.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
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
    credit: float = 1.0
    uses: int = 0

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
        min_credit: float = 0.15,
        min_uses_to_keep: int = 2,
        provisional: bool = False,
    ):
        self.max_rules = max(int(max_rules), 1)
        self.max_literals = max(int(max_literals), 1)
        self.min_support = max(int(min_support), 1)
        self.provisional = provisional
        self.max_thresholds = max(int(max_thresholds), 8)
        self.pure_support_fraction = float(pure_support_fraction)
        self.margin_fraction = max(float(margin_fraction), 0.0)
        self.min_credit = float(np.clip(min_credit, 0.0, 1.0))
        self.min_uses_to_keep = max(int(min_uses_to_keep), 1)
        self.rules_: List[BoundaryRule] = []
        self._decayed_rules: List[BoundaryRule] = []
        self._rule_uses: dict[tuple, int] = {}
        # Dormant rules use original feature IDs, never selected-matrix offsets.
        self._dormant: list[tuple[BoundaryRule, bool]] = []
        self._coord_margins: Optional[np.ndarray] = None

    @staticmethod
    def _rule_sig(literals: Sequence[BoundaryLiteral]) -> tuple:
        return tuple(
            sorted((lit.dim, lit.magnitude, lit.op, round(lit.threshold, 9)) for lit in literals)
        )

    @property
    def has_evidence(self) -> bool:
        return bool(self.rules_ or self._decayed_rules)

    def remap(self, previous: Sequence[int], current: Sequence[int]) -> None:
        """Move complete predicates between layouts before validating new rows.

        A missing operand suspends the entire conjunction. Reappearing rules
        are rechecked by fit before use, with their original credit and uses.
        """
        positions = {col: i for i, col in enumerate(current)}
        if len(positions) != len(current) or len(set(previous)) != len(previous):
            raise ValueError("rule coordinates must have unique feature IDs")

        def translate(rule, mapping):
            return replace(rule, literals=tuple(
                replace(lit, dim=mapping[lit.dim]) for lit in rule.literals
            ))

        portable = []
        for rules, decayed in ((self.rules_, False), (self._decayed_rules, True)):
            for rule in rules:
                uses = self._rule_uses.get(self._rule_sig(rule.literals), 0)
                saved = replace(rule, uses=max(uses, rule.uses))
                portable.append((translate(saved, previous), decayed))
        portable.extend(getattr(self, "_dormant", ()))
        active, fading, dormant = [], [], []
        for rule, decayed in portable:
            if all(lit.dim in positions for lit in rule.literals):
                (fading if decayed else active).append(translate(rule, positions))
            else:
                dormant.append((rule, decayed))
        self.rules_, self._decayed_rules = active, fading
        self._dormant = dormant[:self.max_rules]
        self._rule_uses.clear()
        # Margins belong to the previous selected columns. Refit from data.
        self._coord_margins = None

    def _derive_refined_rule(
        self,
        rule: BoundaryRule,
        states: np.ndarray,
        target: np.ndarray,
        fp_mask: np.ndarray,
        cand_literals: Sequence[BoundaryLiteral] | None = None,
        cand_masks: np.ndarray | None = None,
    ) -> Optional[BoundaryRule]:
        """Derive a pure rule inside ``rule`` that excludes ``fp_mask``."""
        fp_states = states[fp_mask]
        if len(fp_states) == 0:
            return None
        best_lits = None
        best_score = None
        # Method A: tighten one literal's threshold just past the counterexamples
        for idx, lit in enumerate(rule.literals):
            fp_vals = np.abs(fp_states[:, lit.dim]) if lit.magnitude else fp_states[:, lit.dim]
            if lit.op == ">":
                new_thr = float(np.max(fp_vals)) + 1e-6
                if new_thr <= lit.threshold:
                    continue
            else:
                new_thr = float(np.min(fp_vals)) - 1e-6
                if new_thr >= lit.threshold:
                    continue
            new_lits = list(rule.literals)
            new_lits[idx] = BoundaryLiteral(lit.dim, lit.magnitude, lit.op, new_thr)
            cand = BoundaryRule(tuple(new_lits), 0, 0, 0, credit=rule.credit, uses=rule.uses)
            m = cand.mask(states)
            neg = int((m & ~target).sum())
            pos = int((m & target).sum())
            if neg == 0 and pos >= 1:
                shift = abs(new_thr - lit.threshold)
                score = (pos, -shift)
                if best_score is None or score > best_score:
                    best_score = score
                    best_lits = tuple(new_lits)
                    best_mask = m
        if best_lits is not None:
            pos_count = int((best_mask & target).sum())
            inherited = float(rule.credit) if pos_count >= self.min_support else min(float(rule.credit), 0.5)
            return BoundaryRule(
                literals=best_lits,
                support=int(best_mask.sum()),
                positives=pos_count,
                negatives=0,
                credit=inherited,
                uses=int(rule.uses),
            )
        # Method B: conjoin one additional literal to exclude counterexamples
        if (
            target.any()
            and len(rule.literals) < self.max_literals
            and cand_literals is not None
            and cand_masks is not None
        ):
            base_mask = rule.mask(states)
            for l_idx, extra_lit in enumerate(cand_literals):
                m = base_mask & cand_masks[l_idx]
                neg = int((m & ~target).sum())
                pos = int((m & target).sum())
                if neg == 0 and pos >= 1:
                    score = (pos, -1.0)
                    if best_score is None or score > best_score:
                        best_score = score
                        best_lits = self._simplify(
                            rule.literals + (extra_lit,), states, target,
                        )
                        best_mask = m
            if best_lits is not None:
                pos_count = int((best_mask & target).sum())
                inherited = float(rule.credit) if pos_count >= self.min_support else min(float(rule.credit), 0.5)
                return BoundaryRule(
                    literals=best_lits,
                    support=int(best_mask.sum()),
                    positives=pos_count,
                    negatives=0,
                    credit=inherited,
                    uses=int(rule.uses),
                )
        return None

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
        *,
        minimum: int | None = None,
    ) -> Optional[Tuple[Tuple[BoundaryLiteral, ...], np.ndarray]]:
        total = len(target)
        current = np.ones(total, dtype=bool)
        not_target = ~target
        current_neg = int(not_target.sum())
        if current_neg == 0:
            return (), current
        candidates = np.flatnonzero(masks[:, seed])
        if len(candidates) == 0:
            return None
        cand_masks = masks[candidates]
        selected: List[BoundaryLiteral] = []
        min_sup = self.min_support if minimum is None else minimum
        for _ in range(self.max_literals):
            pos_cols = np.flatnonzero(current & remaining)
            neg_cols = np.flatnonzero(current & not_target)
            new_pos = cand_masks[:, pos_cols].sum(axis=1)
            new_neg = cand_masks[:, neg_cols].sum(axis=1)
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
            current = current & cand_masks[best]
            current_neg = int(new_neg[best])
            if current_neg == 0:
                return tuple(selected), current
        return None

    def fit(self, states: np.ndarray, labels: np.ndarray) -> "BoundaryRuleSet":
        states = np.asarray(states, dtype=float)
        if not states.size:
            return self
        if states.ndim != 2:
            raise ValueError("expected a matrix of states")
        target = np.asarray(labels, dtype=float) > 0.5
        # A single class can validate old rules, but cannot define a new split.
        q_hi = np.quantile(states, 0.95, axis=0)
        q_lo = np.quantile(states, 0.05, axis=0)
        self._coord_margins = np.maximum(q_hi - q_lo, 1e-3) * self.margin_fraction

        cand_literals = (
            self._candidate_literals(states, target.astype(float))
            if target.any() and not target.all() else []
        )
        cand_masks = (
            np.asarray([lit.mask(states) for lit in cand_literals], dtype=bool)
            if cand_literals else None
        )

        # 1. Counterexample verification:
        #    - Unfalsified rules (neg == 0) remain active and recover credit.
        #    - Falsified rules (neg > 0) decay credit instead of immediate deletion
        #      (forgotten only when both credit and usage are low), and derive a
        #      compatible refined rule inheriting the original credit.
        retained: List[BoundaryRule] = []
        next_decayed: List[BoundaryRule] = []
        covered = np.zeros(len(states), dtype=bool)
        seen_sigs: set[tuple] = set()

        for rule in list(self.rules_) + list(self._decayed_rules):
            if any(lit.dim >= states.shape[1] for lit in rule.literals):
                continue
            sig = self._rule_sig(rule.literals)
            if sig in seen_sigs:
                continue
            uses = max(int(rule.uses), self._rule_uses.get(sig, 0))
            m = rule.mask(states)
            neg = int((m & ~target).sum())
            pos = int((m & target).sum())
            if neg == 0:
                seen_sigs.add(sig)
                new_credit = float(rule.credit)
                if getattr(self, "provisional", False) and rule.positives < self.min_support:
                    # Replaying the same witness or seeing no match is not a vote.
                    if pos > rule.positives:
                        new_credit = min(1., pos / self.min_support)
                elif pos > 0:
                    new_credit += 0.1 * (1.0 - new_credit)
                retained.append(
                    BoundaryRule(
                        rule.literals,
                        max(int(m.sum()), rule.support),
                        max(pos, rule.positives),
                        0,
                        credit=new_credit,
                        uses=uses,
                    )
                )
                covered |= m
            else:
                seen_sigs.add(sig)
                derived = self._derive_refined_rule(
                    rule, states, target, m & ~target, cand_literals, cand_masks,
                )
                if derived is not None:
                    d_sig = self._rule_sig(derived.literals)
                    if d_sig not in seen_sigs:
                        seen_sigs.add(d_sig)
                        retained.append(derived)
                        covered |= derived.mask(states)
                if getattr(self, "provisional", False) and rule.positives < self.min_support:
                    continue  # A contradicted hypothesis has no fading vote.
                decayed_credit = float(rule.credit) * (0.5 ** min(neg, 4))
                if not (decayed_credit < self.min_credit and uses < self.min_uses_to_keep):
                    if decayed_credit >= 0.05:
                        next_decayed.append(
                            BoundaryRule(
                                rule.literals,
                                max(int(m.sum()), rule.support),
                                max(pos, rule.positives),
                                neg,
                                credit=decayed_credit,
                                uses=uses,
                            )
                        )

        self._decayed_rules = next_decayed[: self.max_rules]
        remaining = target & ~covered
        if not target.any() or not remaining.any() or len(retained) >= self.max_rules:
            self.rules_ = retained[: self.max_rules]
            return self

        # 2. Induce minimal pure conjunctions on uncovered positives
        if not cand_literals or cand_masks is None:
            self.rules_ = retained
            return self
        literals = cand_literals
        masks = cand_masks
        minimum = self.min_support

        while remaining.any() and len(retained) < self.max_rules:
            best_rule = None
            best_mask = None
            best_score = None
            for seed in np.flatnonzero(remaining):
                grown = self._grow_rule(target, int(seed), remaining, literals, masks, minimum=minimum)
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
                # Several unrelated singletons may remain. Try them only
                # after exhausting the broad, fully supported cover.
                if getattr(self, "provisional", False) and minimum > 1:
                    minimum = 1
                    continue
                break
            lits, sig, m = best_rule
            seen_sigs.add(sig)
            retained.append(BoundaryRule(
                literals=lits,
                support=int(m.sum()),
                positives=int((m & target).sum()),
                negatives=0,
                credit=min(1., int(m.sum()) / self.min_support),
            ))
            remaining &= ~best_mask

        self.rules_ = retained
        return self

    def _score_rule(
        self, rule: BoundaryRule, states: np.ndarray,
        margins: Optional[np.ndarray], track_uses: bool,
    ) -> np.ndarray:
        # One observation does not establish a surrounding generalization
        # margin. It may vote on exact matches only.
        tentative = getattr(self, "provisional", False) and rule.positives < self.min_support
        if tentative or margins is None or len(margins) != states.shape[1] or self.margin_fraction <= 0.0:
            raw = rule.mask(states).astype(float)
        else:
            raw = np.ones(len(states), dtype=float)
            for lit in rule.literals:
                vals = np.abs(states[:, lit.dim]) if lit.magnitude else states[:, lit.dim]
                dist = np.maximum(0.0, vals - lit.threshold) if lit.op == "<" else np.maximum(0.0, lit.threshold - vals)
                mg = float(margins[lit.dim])
                lit_score = np.clip(1.0 - dist / mg, 0.0, 1.0) if mg > 0.0 else (dist <= 0.0).astype(float)
                raw = np.minimum(raw, lit_score)
        if track_uses and np.any(raw > 0.5):
            sig = self._rule_sig(rule.literals)
            self._rule_uses[sig] = self._rule_uses.get(sig, 0) + 1
        return float(np.clip(rule.credit, 0.0, 1.0)) * raw

    def predict(self, states: np.ndarray, track_uses: bool = True) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states.reshape(1, -1)
        out = np.zeros(len(states), dtype=float)
        all_rules = list(self.rules_) + list(self._decayed_rules)
        if not all_rules:
            return out
        margins = self._coord_margins
        for rule in all_rules:
            out = np.maximum(
                out, self._score_rule(rule, states, margins, track_uses),
            )
        return out
