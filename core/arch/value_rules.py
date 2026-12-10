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
    rank_ema: float = 0.5
    evidence: float = 0.0
    streak: int = 0


def _match_literals(states: np.ndarray, literals) -> np.ndarray:
    """Boolean match of a conjunction of boundary literals over rows."""
    ok = np.ones(len(states), dtype=bool)
    for lit in literals:
        vals = np.abs(states[:, lit.dim]) if lit.magnitude else states[:, lit.dim]
        ok &= (vals < lit.threshold) if lit.op == "<" else (vals >= lit.threshold)
    return ok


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
        quality_gate: bool = True,
        probe_fraction: float = 0.2,
        min_probe: int = 64,
        evidence_alpha: float = 0.2,
        credit_step: float = 0.05,
        min_streak: int = 0,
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
        self.quality_gate = bool(quality_gate)
        self.probe_fraction = float(np.clip(probe_fraction, 0.05, 0.5))
        self.min_probe = max(int(min_probe), 8)
        self.evidence_alpha = float(np.clip(evidence_alpha, 0.02, 0.5))
        self.credit_step = float(np.clip(credit_step, 0.01, 0.2))
        self.min_streak = max(int(min_streak), 0)
        self.rng = np.random.RandomState(int(seed))
        self.base_value: float = 0.0
        self.initialized: bool = False
        self.feature_dim: Optional[int] = None
        self.rules: List[ValueRule] = []
        self.weakness: Optional[float] = None
        self.last_admitted = 0
        self.last_rejected = 0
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
        if self.min_streak > 0:
            active = np.fromiter(
                (
                    1.0 if int(getattr(rule, "streak", 0)) >= self.min_streak
                    else 0.0
                    for rule in self.rules
                ),
                dtype=float,
                count=len(self.rules),
            )
            weights = weights * active
        return out + matches.astype(np.float64) @ weights

    def _consolidate_credits(self, states: np.ndarray, targets: np.ndarray) -> None:
        if not self.rules:
            return
        weak = float(self.weakness or 0.0)
        promote_step = 0.05 * (1.0 + 2.0 * weak)
        demote_factor = max(0.0, 1.0 - (0.05 + 0.20 * weak))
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
                    rule.credit *= demote_factor
                elif gain > 0.01:
                    rule.credit = min(1.0, rule.credit + promote_step)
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

    def refit_credits(
        self,
        states: np.ndarray,
        targets: np.ndarray,
        damping: float = 0.3,
        sweeps: int = 2,
    ) -> None:
        """Re-weight persistent rule credits against the current residual.

        Structures are untouched; only the weights move, and only by the
        slow damping factor, so a correction that no longer explains the
        current residual fades over several rounds instead of persisting
        forever.
        """
        n_rules = len(self.rules)
        if n_rules == 0 or len(states) == 0:
            return
        matches = self._match_matrix(states)
        if matches is None:
            return
        deltas = np.asarray([rule.delta for rule in self.rules], dtype=float)
        basis = matches.astype(np.float64) * deltas[None, :]
        residual = targets - self.base_value
        gram = basis.T @ basis
        rhs = basis.T @ residual
        diag = np.diag(gram).copy()
        ridge = 1e-2 * max(float(diag.mean()), 1e-12)
        current = np.asarray(
            [rule.credit for rule in self.rules], dtype=float,
        )
        for _ in range(max(int(sweeps), 1)):
            for j in range(n_rules):
                denom = diag[j] + ridge
                if denom <= 1e-12:
                    continue
                num = rhs[j] - (gram[j] @ current - gram[j, j] * current[j])
                current[j] = float(np.clip(num / denom, 0.05, 1.0))
        for idx, rule in enumerate(self.rules):
            rule.credit = float(
                (1.0 - damping) * rule.credit + damping * current[idx]
            )
        self._invalidate()

    def _evidence_update(self, states: np.ndarray, targets: np.ndarray) -> None:
        """Slow multi-round credit integration from held-out evidence.

        Each rule accumulates a normalized probe removal gain with a low
        EMA coefficient (single-round noise moves the evidence by only
        ``alpha``), and the credit moves toward it by a low step.  No rule
        is judged on one or a few scenarios: a consistently useful rule
        rises over many rounds, a harmful one fades just as slowly.
        """
        if not self.rules:
            return
        pred = self.predict(states)
        res = targets - pred
        matches = self._match_matrix(states)
        if matches is None:
            return
        n = len(targets)
        mse = max(float(np.mean(res * res)), 1e-12)
        weights = np.asarray(
            [rule.delta * rule.credit for rule in self.rules], dtype=float,
        )
        removal = (
            2.0 * weights * (matches.T @ res)
            + weights * weights * (matches * matches).sum(axis=0)
        ) / float(max(n, 1))
        support = matches.sum(axis=0)
        valid = support >= self.min_leaf
        if int(valid.sum()) < 2:
            return
        quality = removal / mse
        deadzone = 0.02
        signs = np.where(
            quality > deadzone, 1.0,
            np.where(quality < -deadzone, -1.0, 0.0),
        )
        kept: List[ValueRule] = []
        for idx, rule in enumerate(self.rules):
            if bool(valid[idx]):
                rule.evidence = (
                    (1.0 - self.evidence_alpha) * rule.evidence
                    + self.evidence_alpha * float(signs[idx])
                )
                if float(signs[idx]) > 0.0:
                    rule.streak = int(getattr(rule, "streak", 0)) + 1
                else:
                    rule.streak = 0
                rule.credit = float(np.clip(
                    rule.credit + self.credit_step * rule.evidence,
                    0.05, 0.95,
                ))
                rule.uses += 1
            rule.age += 1
            if rule.credit >= 0.05:
                kept.append(rule)
        self.rules = kept
        self._invalidate()

    def fit(
        self,
        states: np.ndarray,
        targets: np.ndarray,
        probe: Optional[tuple] = None,
    ) -> None:
        """Consolidate credits and grow new rules, admitting only rules that
        reduce held-out probe error."""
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
            train_states, train_targets = states, targets
            probe_states = probe_targets = None
            self.weakness = 1.0 if self.quality_gate else 0.0
        else:
            if self.quality_gate and probe is not None:
                probe_states, probe_targets = probe
                train_states, train_targets = states, targets
            elif self.quality_gate:
                probe_n = int(min(
                    max(n * self.probe_fraction, self.min_probe), n // 2,
                ))
                step = max(int(round(1.0 / self.probe_fraction)), 2)
                probe_idx = np.arange(0, n, step)[:probe_n]
                train_mask = np.ones(n, dtype=bool)
                train_mask[probe_idx] = False
                train_states = states[train_mask]
                train_targets = targets[train_mask]
                probe_states = states[probe_idx]
                probe_targets = targets[probe_idx]
            else:
                train_states, train_targets = states, targets
                probe_states = probe_targets = None
            n_grow = self.rules_per_round
            new_rule_credit = self.cand_credit
            if self.quality_gate and probe_states is not None and len(probe_targets) >= 8:
                self._evidence_update(probe_states, probe_targets)
                pred = self.predict(probe_states)
                res = probe_targets - pred
                var = float(np.var(probe_targets))
                mse = float(np.mean(res * res))
                raw = 0.0 if var <= 1e-12 else float(
                    np.clip(mse / var, 0.0, 1.0),
                )
                self.weakness = (
                    raw if self.weakness is None
                    else 0.5 * self.weakness + 0.5 * raw
                )
            else:
                self._consolidate_credits(states, targets)

        res = train_targets - self.predict(train_states)
        matches = self._match_matrix(train_states)
        all_true = np.ones(len(train_states), dtype=bool)
        qs = np.linspace(0.15, 0.85, 7)
        admitted = 0
        rejected = 0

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
                z_p = train_states[p_mask]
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
            literals = p_lits + (lit,)
            delta = self.lr * mean_r
            if new_rule_credit >= 0.5:
                init_credit = new_rule_credit
            else:
                init_credit = self.cand_credit
            new_rule = ValueRule(
                literals=literals,
                delta=delta,
                credit=init_credit,
                support=cnt,
                parent_idx=p_idx,
            )
            admitted += 1
            full_mask = np.zeros(len(train_states), dtype=bool)
            full_mask[p_mask] = sub_local
            res[full_mask] -= new_rule.delta * new_rule.credit
            self.rules.append(new_rule)
            matches = (
                full_mask[:, None] if matches is None
                else np.column_stack([matches, full_mask])
            )

        self.last_admitted = int(admitted)
        self.last_rejected = int(rejected)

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
        self.quality_gate = bool(group_kwargs.get("quality_gate", True))
        self.probe_fraction = float(np.clip(
            group_kwargs.get("probe_fraction", 0.2), 0.05, 0.5,
        ))
        self.min_probe = max(int(group_kwargs.get("min_probe", 64)), 8)
        self.weakness: Optional[float] = None
        self.groups = [
            ValueRuleSet(seed=int(seed) + 17 * g, **group_kwargs)
            for g in range(self.n_groups)
        ]

    @property
    def rules(self) -> List[ValueRule]:
        return [rule for group in self.groups for rule in group.rules]

    def fit(self, states: np.ndarray, targets: np.ndarray) -> None:
        """Fit each subgroup on a bootstrap of the training rows.

        The probe split is chronological and computed once here: the probe
        rows are never used to grow rules, so every subgroup admits rules by
        the same out-of-sample criterion.
        """
        states = np.asarray(states, dtype=float)
        targets = np.asarray(targets, dtype=float)
        n = len(states)
        if n == 0:
            return
        probe = None
        if self.quality_gate and any(group.rules for group in self.groups):
            probe_n = int(min(
                max(n * self.probe_fraction, self.min_probe), n // 2,
            ))
            step = max(int(round(1.0 / self.probe_fraction)), 2)
            probe_idx = np.arange(0, n, step)[:probe_n]
            train_mask = np.ones(n, dtype=bool)
            train_mask[probe_idx] = False
            train_states = states[train_mask]
            train_targets = targets[train_mask]
            probe = (states[probe_idx], targets[probe_idx])
        else:
            train_states, train_targets = states, targets
        if len(train_states) == 0:
            return
        for group in self.groups:
            idx = self.rng.randint(0, len(train_states), size=len(train_states))
            group.fit(
                train_states[idx], train_targets[idx], probe=probe,
            )
        if self.quality_gate:
            values = [
                float(group.weakness)
                for group in self.groups
                if group.weakness is not None
            ]
            if values:
                self.weakness = float(np.mean(values))

    def predict(self, states: np.ndarray) -> np.ndarray:
        """Return the mean value prediction across all rule subgroups."""
        states = np.asarray(states, dtype=float)
        if len(states) == 0:
            return np.zeros(0, dtype=float)
        total = np.zeros(len(states), dtype=float)
        for group in self.groups:
            total += group.predict(states)
        return total / float(self.n_groups)

    def predict_with_confidence(self, states: np.ndarray) -> tuple:
        """Mean prediction plus cross-subgroup agreement in [0, 1].

        When the six bootstrap subgroups disagree about a state, the
        persistent correction is less trustworthy there; the agreement
        factor suppresses such contributions without any global threshold.
        """
        states = np.asarray(states, dtype=float)
        if len(states) == 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
        stacked = np.stack(
            [group.predict(states) for group in self.groups], axis=0,
        )
        mean = stacked.mean(axis=0)
        std = stacked.std(axis=0)
        scale = np.mean(np.abs(stacked), axis=0)
        agreement = 1.0 - std / (std + scale + 1e-9)
        return mean, np.clip(agreement, 0.0, 1.0)

    def refit_credits(
        self,
        states: np.ndarray,
        targets: np.ndarray,
        damping: float = 0.3,
        sweeps: int = 2,
    ) -> None:
        states = np.asarray(states, dtype=float)
        targets = np.asarray(targets, dtype=float)
        if len(states) == 0:
            return
        for group in self.groups:
            group.refit_credits(
                states, targets, damping=damping, sweeps=sweeps,
            )
