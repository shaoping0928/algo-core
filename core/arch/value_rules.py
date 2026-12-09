"""Independent, split-growing value rules with slow credit consolidation.

Unlike monolithic value forests that refit all trees from scratch on a
sliding replay window, ``ValueRuleSet`` maintains a persistent collection of
independent conjunctive rules.  New rules grow by splitting from high-residual
parent rules with a damped step and low candidate credit, and consolidate
gradually across rounds only when they continue to reduce prediction error.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .boundary_rules import BoundaryLiteral


@dataclass
class ValueRule:
    """Single conjunctive condition with a damped residual value adjustment."""

    literals: Tuple[BoundaryLiteral, ...]
    delta: float
    credit: float = 0.8
    support: int = 0
    parent_idx: int = -1
    uses: int = 0
    age: int = 0


class ValueRuleSet:
    """Persistent split-growing value rules with slow credit consolidation."""

    def __init__(
        self,
        *,
        max_depth: int = 5,
        min_leaf: int = 8,
        lr: float = 0.35,
        rules_per_round: int = 12,
        init_rules: int = 32,
        max_rules: int = 256,
        col_subsample: float = 0.85,
        cand_credit: float = 0.20,
        grace_age: int = 3,
        seed: int = 0,
    ) -> None:
        self.max_depth = max(int(max_depth), 1)
        self.min_leaf = max(int(min_leaf), 1)
        self.lr = float(lr)
        self.rules_per_round = max(int(rules_per_round), 1)
        self.init_rules = max(int(init_rules), 1)
        self.max_rules = max(int(max_rules), 1)
        self.col_subsample = float(np.clip(col_subsample, 0.1, 1.0))
        self.cand_credit = float(np.clip(cand_credit, 0.05, 1.0))
        self.grace_age = max(int(grace_age), 0)
        self.rng = np.random.RandomState(int(seed))
        self.base_value: float = 0.0
        self.initialized: bool = False
        self.feature_dim: Optional[int] = None
        self.rules: List[ValueRule] = []
        self._cache: Optional[tuple] = None

    def _invalidate(self) -> None:
        self._cache = None

    def _build_cache(self) -> None:
        if not self.rules:
            self._cache = None
            return
        lit_map: dict[tuple, int] = {}
        lits: List[BoundaryLiteral] = []
        for rule in self.rules:
            for lit in rule.literals:
                key = (lit.dim, lit.magnitude, lit.op, round(lit.threshold, 8))
                if key not in lit_map:
                    lit_map[key] = len(lits)
                    lits.append(lit)
        n_lits = len(lits)
        n_rules = len(self.rules)
        lit_dims = np.asarray([lit.dim for lit in lits], dtype=np.int64)
        lit_mags = np.asarray([lit.magnitude for lit in lits], dtype=bool)
        lit_is_lt = np.asarray([lit.op == "<" for lit in lits], dtype=bool)
        lit_thrs = np.asarray([lit.threshold for lit in lits], dtype=np.float64)[None, :]
        rule_lit_mat = np.zeros((n_lits, n_rules), dtype=np.float32)
        rule_lit_counts = np.zeros((1, n_rules), dtype=np.float32)
        rule_weights = np.zeros(n_rules, dtype=np.float64)
        for col, rule in enumerate(self.rules):
            rule_lit_counts[0, col] = float(len(rule.literals))
            rule_weights[col] = float(rule.delta * rule.credit)
            for lit in rule.literals:
                key = (lit.dim, lit.magnitude, lit.op, round(lit.threshold, 8))
                rule_lit_mat[lit_map[key], col] = 1.0
        self._cache = (
            lit_dims, lit_mags, lit_is_lt, lit_thrs,
            rule_lit_mat, rule_lit_counts, rule_weights,
        )

    def _match_matrix(self, states: np.ndarray) -> Optional[np.ndarray]:
        if not self.rules:
            return None
        if self._cache is None:
            self._build_cache()
        (
            lit_dims, lit_mags, lit_is_lt, lit_thrs,
            rule_lit_mat, rule_lit_counts, _weights,
        ) = self._cache
        vals = states[:, lit_dims].copy()
        if np.any(lit_mags):
            vals[:, lit_mags] = np.abs(vals[:, lit_mags])
        lit_bool = np.where(lit_is_lt[None, :], vals < lit_thrs, vals >= lit_thrs)
        counts = lit_bool.astype(np.float32) @ rule_lit_mat
        return counts >= (rule_lit_counts - 0.5)

    def predict(self, states: np.ndarray) -> np.ndarray:
        """Predict scalar values for a batch of states."""
        states = np.asarray(states, dtype=float)
        out = np.full(len(states), self.base_value, dtype=float)
        if not self.rules or len(states) == 0:
            return out
        matches = self._match_matrix(states)
        weights = self._cache[6]
        return out + matches.astype(np.float64) @ weights

    def _consolidate_credits(self, states: np.ndarray, targets: np.ndarray) -> None:
        if not self.rules:
            return
        pred = self.predict(states)
        res = targets - pred
        matches = self._match_matrix(states)
        kept: List[ValueRule] = []
        for idx, rule in enumerate(self.rules):
            mask = matches[:, idx]
            if int(mask.sum()) >= self.min_leaf:
                w = rule.delta * rule.credit
                r_sub = res[mask]
                err_with = float(np.mean(r_sub * r_sub))
                err_without = float(np.mean((r_sub + w) ** 2))
                gain = err_without - err_with
                if gain < -0.02 * max(1.0, err_without):
                    rule.credit *= 0.95
                elif gain > 0.01:
                    rule.credit = min(1.0, rule.credit + 0.05)
                rule.uses += 1
            rule.age += 1
            if rule.credit >= 0.05:
                kept.append(rule)
        self.rules = kept
        self._invalidate()

    def _select_parent_candidates(
        self,
        res: np.ndarray,
        matches: Optional[np.ndarray],
        all_true: np.ndarray,
    ) -> list[tuple]:
        candidates: list[tuple] = [(-1, (), 1.0, all_true)]
        if not self.rules or matches is None:
            return candidates
        scored = []
        for idx, rule in enumerate(self.rules):
            if len(rule.literals) >= self.max_depth:
                continue
            mask = matches[:, idx]
            if int(mask.sum()) >= 2 * self.min_leaf:
                energy = float(np.sum(res[mask] ** 2))
                scored.append((energy, idx, rule.literals, rule.credit, mask))
        scored.sort(key=lambda item: item[0], reverse=True)
        for _energy, idx, lits, credit, mask in scored[:5]:
            candidates.append((idx, lits, credit, mask))
        return candidates

    def fit(self, states: np.ndarray, targets: np.ndarray) -> None:
        """Consolidate existing rule credits and grow new split rules on residuals."""
        states = np.asarray(states, dtype=float)
        targets = np.asarray(targets, dtype=float)
        n, d = states.shape
        if n == 0:
            return
        if self.feature_dim is not None and self.feature_dim != d:
            self.initialized = False
            self.rules = []
            self._invalidate()
        self.feature_dim = d

        if not self.initialized:
            self.base_value = float(np.mean(targets))
            self.initialized = True
            n_grow = self.init_rules
            new_rule_credit = 0.75
        else:
            n_grow = self.rules_per_round
            new_rule_credit = self.cand_credit
            self._consolidate_credits(states, targets)

        res = targets - self.predict(states)
        matches = self._match_matrix(states)
        all_true = np.ones(n, dtype=bool)
        qs = np.linspace(0.15, 0.85, 7)

        for _ in range(n_grow):
            candidates = self._select_parent_candidates(res, matches, all_true)
            k_dims = max(1, min(d, int(round(self.col_subsample * d))))
            cand_dims = (
                self.rng.choice(d, size=k_dims, replace=False)
                if k_dims < d else range(d)
            )
            best_score = 0.0
            best_spec = None
            for p_idx, p_lits, p_credit, p_mask in candidates:
                z_p = states[p_mask]
                res_p = res[p_mask]
                for dim in cand_dims:
                    for mag in (False, True):
                        col = np.abs(z_p[:, dim]) if mag else z_p[:, dim]
                        thrs = np.unique(np.quantile(col, qs))
                        for thr in thrs:
                            for op in ("<", ">="):
                                sub = (col < thr) if op == "<" else (col >= thr)
                                cnt = int(sub.sum())
                                if cnt < self.min_leaf:
                                    continue
                                mean_r = float(np.mean(res_p[sub]))
                                score = float(cnt) * (mean_r * mean_r)
                                if score > best_score and abs(mean_r) > 0.02:
                                    best_score = score
                                    lit = BoundaryLiteral(
                                        dim=int(dim),
                                        magnitude=mag,
                                        op=op,
                                        threshold=float(thr),
                                    )
                                    best_spec = (
                                        p_idx, p_lits, p_credit, p_mask,
                                        lit, sub, mean_r, cnt,
                                    )
            if best_spec is None:
                break
            p_idx, p_lits, p_credit, p_mask, lit, sub_local, mean_r, cnt = best_spec
            init_credit = (
                min(new_rule_credit, max(self.cand_credit, 0.85 * p_credit))
                if new_rule_credit < 0.5 else max(0.5, 0.85 * p_credit)
            )
            new_rule = ValueRule(
                literals=p_lits + (lit,),
                delta=self.lr * mean_r,
                credit=init_credit,
                support=cnt,
                parent_idx=p_idx,
            )
            full_mask = np.zeros(n, dtype=bool)
            full_mask[p_mask] = sub_local
            res[full_mask] -= new_rule.delta * new_rule.credit
            self.rules.append(new_rule)
            matches = (
                full_mask[:, None] if matches is None
                else np.column_stack([matches, full_mask])
            )

        if len(self.rules) > self.max_rules:
            self.rules.sort(
                key=lambda r: (
                    1 if r.age <= self.grace_age else 0,
                    r.credit,
                    r.uses,
                    abs(r.delta),
                ),
                reverse=True,
            )
            self.rules = self.rules[: self.max_rules]
        self._invalidate()


class EnsembleValueRuleSet:
    """Multiple independent split-growing ValueRuleSet subgroups for smooth valuation."""

    def __init__(self, n_groups: int = 6, seed: int = 0, **group_kwargs) -> None:
        self.n_groups = max(int(n_groups), 1)
        self.rng = np.random.RandomState(int(seed))
        self.groups = [
            ValueRuleSet(seed=int(seed) + 17 * g, **group_kwargs)
            for g in range(self.n_groups)
        ]

    @property
    def rules(self) -> List[ValueRule]:
        return [rule for group in self.groups for rule in group.rules]

    def fit(self, states: np.ndarray, targets: np.ndarray) -> None:
        """Fit each subgroup on a bootstrap resample of ``states`` and ``targets``."""
        states = np.asarray(states, dtype=float)
        targets = np.asarray(targets, dtype=float)
        n = len(states)
        if n == 0:
            return
        for group in self.groups:
            idx = self.rng.randint(0, n, size=n)
            group.fit(states[idx], targets[idx])

    def predict(self, states: np.ndarray) -> np.ndarray:
        """Return the mean value prediction across all rule subgroups."""
        states = np.asarray(states, dtype=float)
        if len(states) == 0:
            return np.zeros(0, dtype=float)
        total = np.zeros(len(states), dtype=float)
        for group in self.groups:
            total += group.predict(states)
        return total / float(self.n_groups)
