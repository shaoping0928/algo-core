"""Neural-independent explicit knowledge, episode memory, and peer evidence arbitration.

This module implements the decoupled peer architecture where:
  1. ``StandaloneRuleKB`` discovers, evaluates, persists, and recursively composes
     explicit symbolic rules based on *standalone* empirical support, precision, and
     gain over prior — never solely on residual gain over a neural network, and never
     pruning valid rules with zero counterexamples.
  2. ``EpisodeMemory`` stores raw verbatim experiences (within-episode and cross-episode)
     completely independent of any neural parameters.
  3. ``PeerEvidenceArbiter`` arbitrates between peer predictors (neural, rule_kb,
     episode) strictly by each source's own real-feedback historical credibility,
     head-to-head conflict track record, and locally verified empirical evidence —
     eliminating the failure mode where an overconfident-wrong neural network silences
     verified rules via entropy gating ``g(H_NN)``.
  4. ``ModularKnowledgeSnapshot`` serializes and restores ``StandaloneRuleKB``,
     ``EpisodeMemory``, and ``PeerEvidenceArbiter`` independently of any neural backend,
     and guarantees that compiling/internalizing rules into neural weights ALWAYS
     preserves the executable, composable explicit rule library and its evidence chain.

Strictly task-agnostic: contains zero task names, punctuation, or domain heuristics.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    arr = np.maximum(arr, 0.0)
    s = float(arr.sum())
    if not math.isfinite(s) or s <= 0.0:
        return np.full_like(arr, 1.0 / max(len(arr), 1), dtype=np.float64)
    return arr / s


def _entropy(probs: np.ndarray) -> float:
    p = np.maximum(np.asarray(probs, dtype=np.float64), 1e-12)
    return float(-np.sum(p * np.log(p)))


@dataclass
class PeerPrediction:
    """Unified causal prediction contract returned by every independent predictor."""

    source: str
    probs: np.ndarray
    has_evidence: bool = True
    evidence_strength: float = 0.0
    support_count: int = 0
    detail: Dict[str, Any] = field(default_factory=dict)

    @property
    def top1(self) -> int:
        return int(np.argmax(self.probs))

    @property
    def top1_prob(self) -> float:
        return float(np.max(self.probs))


@dataclass
class ExplicitRule:
    """An inspectable, serializable, composable symbolic rule with full evidence chain."""

    rule_id: str
    conditions: Tuple[Tuple[str, int], ...]
    depth: int
    parent_ids: Tuple[str, ...] = ()
    target_counts: Dict[int, int] = field(default_factory=dict)
    support: int = 0
    hits: int = 0
    counterexamples: int = 0
    validated_precision: float = 0.0
    validated_support: int = 0
    validated_gain_vs_prior: float = 0.0
    internalized_count: int = 0
    active: bool = True

    @property
    def mode_target(self) -> int:
        if not self.target_counts:
            return 0
        return max(self.target_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]

    @property
    def empirical_precision(self) -> float:
        if self.support <= 0:
            return 0.0
        return float(self.hits / self.support)

    def matches(self, obs_feats: Mapping[str, int]) -> bool:
        for k, v in self.conditions:
            if obs_feats.get(k) != v:
                return False
        return True

    def is_strict_specialization_of(self, other: "ExplicitRule") -> bool:
        if len(self.conditions) <= len(other.conditions):
            return False
        return set(other.conditions).issubset(self.conditions)

    def predict_probs(self, num_classes: int, prior_probs: Optional[np.ndarray] = None, alpha: float = 1.0) -> np.ndarray:
        """Laplace/Dirichlet-smoothed standalone probability distribution over outcomes."""
        k = int(num_classes)
        if prior_probs is not None and len(prior_probs) == k:
            out = np.asarray(prior_probs, dtype=np.float64) * float(alpha)
        else:
            out = np.full(k, float(alpha) / max(k, 1), dtype=np.float64)
        total = float(alpha)
        for tgt, cnt in self.target_counts.items():
            if 0 <= tgt < k and cnt > 0:
                out[tgt] += float(cnt)
                total += float(cnt)
        return out / max(total, 1e-12)

    def evidence_score(self, prior_k: float = 4.0) -> float:
        """Verified standalone evidence strength in [0, 1] (zero dependence on any NN)."""
        # Blend validated precision with live post-deployment feedback precision
        eff_sup = max(self.validated_support, 0) + max(self.support, 0)
        if eff_sup <= 0:
            return 0.0
        if self.validated_support > 0 and self.support > 0:
            prec = (
                self.validated_precision * self.validated_support
                + self.empirical_precision * self.support
            ) / float(eff_sup)
        elif self.validated_support > 0:
            prec = self.validated_precision
        else:
            prec = self.empirical_precision
        shrink = float(eff_sup) / float(eff_sup + max(prior_k, 0.5))
        return float(np.clip(prec * shrink, 0.0, 1.0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "conditions": [[str(k), int(v)] for k, v in self.conditions],
            "depth": int(self.depth),
            "parent_ids": list(self.parent_ids),
            "target_counts": {str(int(k)): int(v) for k, v in self.target_counts.items()},
            "support": int(self.support),
            "hits": int(self.hits),
            "counterexamples": int(self.counterexamples),
            "validated_precision": float(self.validated_precision),
            "validated_support": int(self.validated_support),
            "validated_gain_vs_prior": float(self.validated_gain_vs_prior),
            "internalized_count": int(self.internalized_count),
            "active": bool(self.active),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExplicitRule":
        conds = tuple(sorted((str(k), int(v)) for k, v in data["conditions"]))
        t_counts = {int(k): int(v) for k, v in data.get("target_counts", {}).items()}
        return cls(
            rule_id=str(data["rule_id"]),
            conditions=conds,
            depth=int(data.get("depth", len(conds))),
            parent_ids=tuple(str(p) for p in data.get("parent_ids", ())),
            target_counts=t_counts,
            support=int(data.get("support", sum(t_counts.values()))),
            hits=int(data.get("hits", 0)),
            counterexamples=int(data.get("counterexamples", 0)),
            validated_precision=float(data.get("validated_precision", 0.0)),
            validated_support=int(data.get("validated_support", 0)),
            validated_gain_vs_prior=float(data.get("validated_gain_vs_prior", 0.0)),
            internalized_count=int(data.get("internalized_count", 0)),
            active=bool(data.get("active", True)),
        )


class StandaloneRuleKB:
    """Neural-independent explicit symbolic rule base with recursive composition.

    Key design guarantees:
      - Discovery & validation use ONLY standalone empirical evidence vs class prior
        (never gated on residual gain over a neural network).
      - Valid rules with zero counterexamples are NEVER pruned.
      - Internalization increments ``internalized_count`` while preserving all rules
        as executable, inspectable, composable first-class entities.
      - Specificity override ensures verified Depth-(d+1) specializations cleanly
        override broader Depth-d parent rules when both match.
    """

    def __init__(self, num_classes: int, *, alpha: float = 1.0, evidence_prior_k: float = 4.0) -> None:
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.evidence_prior_k = float(evidence_prior_k)
        self.prior_counts = np.ones(self.num_classes, dtype=np.float64) * 1e-2
        self.rules: Dict[str, ExplicitRule] = {}
        self._cond_to_id: Dict[Tuple[Tuple[str, int], ...], str] = {}
        self._index_by_first: Dict[Tuple[str, int], List[str]] = defaultdict(list)
        self._next_id: int = 1

    @property
    def prior_probs(self) -> np.ndarray:
        return _normalize_probs(self.prior_counts)

    def active_rules(self, *, min_depth: int = 1, max_depth: Optional[int] = None) -> List[ExplicitRule]:
        out = []
        for r in self.rules.values():
            if not r.active:
                continue
            if r.depth < min_depth:
                continue
            if max_depth is not None and r.depth > max_depth:
                continue
            out.append(r)
        return out

    def update_prior(self, targets: Iterable[int]) -> None:
        for t in targets:
            ti = int(t)
            if 0 <= ti < self.num_classes:
                self.prior_counts[ti] += 1.0

    def add_or_update_rule(
        self,
        conditions: Sequence[Tuple[str, int]],
        target_counts: Mapping[int, int],
        *,
        parent_ids: Sequence[str] = (),
        validated_precision: float = 0.0,
        validated_support: int = 0,
        validated_gain_vs_prior: float = 0.0,
    ) -> ExplicitRule:
        canon = tuple(sorted((str(k), int(v)) for k, v in conditions))
        if not canon:
            raise ValueError("ExplicitRule requires at least one condition")
        existing_id = self._cond_to_id.get(canon)
        if existing_id is not None:
            r = self.rules[existing_id]
            for tgt, cnt in target_counts.items():
                ti, ci = int(tgt), int(cnt)
                if ci > 0 and 0 <= ti < self.num_classes:
                    r.target_counts[ti] = r.target_counts.get(ti, 0) + ci
            tot = sum(r.target_counts.values())
            mode_cnt = max(r.target_counts.values()) if r.target_counts else 0
            r.support = tot
            r.hits = mode_cnt
            r.counterexamples = tot - mode_cnt
            if validated_support > 0:
                r.validated_precision = float(validated_precision)
                r.validated_support = int(validated_support)
                r.validated_gain_vs_prior = float(validated_gain_vs_prior)
            r.active = True
            return r

        rid = f"R{self._next_id:05d}_d{len(canon)}"
        self._next_id += 1
        t_clean = {int(k): int(v) for k, v in target_counts.items() if int(v) > 0 and 0 <= int(k) < self.num_classes}
        tot = sum(t_clean.values())
        mode_cnt = max(t_clean.values()) if t_clean else 0
        r = ExplicitRule(
            rule_id=rid,
            conditions=canon,
            depth=len(canon),
            parent_ids=tuple(str(p) for p in parent_ids),
            target_counts=t_clean,
            support=tot,
            hits=mode_cnt,
            counterexamples=tot - mode_cnt,
            validated_precision=float(validated_precision),
            validated_support=int(validated_support),
            validated_gain_vs_prior=float(validated_gain_vs_prior),
            internalized_count=0,
            active=True,
        )
        self.rules[rid] = r
        self._cond_to_id[canon] = rid
        self._index_by_first[canon[0]].append(rid)
        return r

    def _eval_candidate_on_val(
        self,
        t_counts: Mapping[int, int],
        val_targets: Sequence[int],
        prior_p: np.ndarray,
    ) -> Tuple[int, float, float]:
        """Return (val_support, val_precision, val_nll_gain_vs_prior) strictly standalone."""
        n = len(val_targets)
        if n == 0 or not t_counts:
            return 0, 0.0, 0.0
        mode_t = max(t_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        hits = sum(1 for y in val_targets if int(y) == mode_t)
        val_prec = float(hits / n)
        # Sparse smoothed NLL vs prior
        tot_tr = float(sum(t_counts.values())) + self.alpha
        nll_rule = 0.0
        nll_prior = 0.0
        for y in val_targets:
            yi = int(y)
            p_pr = max(float(prior_p[yi]), 1e-12)
            p_r = max((float(t_counts.get(yi, 0)) + self.alpha * p_pr) / tot_tr, 1e-12)
            nll_rule += -math.log(p_r)
            nll_prior += -math.log(p_pr)
        gain = (nll_prior - nll_rule) / float(n)
        return n, val_prec, gain

    def discover_depth1(
        self,
        train_feats: Sequence[Mapping[str, int]],
        train_targets: Sequence[int],
        val_feats: Sequence[Mapping[str, int]],
        val_targets: Sequence[int],
        *,
        min_train_support: int = 5,
        min_val_support: int = 2,
        min_precision: float = 0.25,
        min_prior_gain: float = 0.05,
        max_rules: int = 2000,
        feature_whitelist: Optional[Sequence[str]] = None,
    ) -> List[ExplicitRule]:
        """Induce standalone Depth-1 rules from (feature, value) -> target statistics.

        Evaluates strictly against empirical prior (ZERO dependence on any neural model).
        """
        self.update_prior(train_targets)
        prior_p = self.prior_probs
        allowed = set(feature_whitelist) if feature_whitelist is not None else None

        tr_counts: Dict[Tuple[str, int], Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        for feats, y in zip(train_feats, train_targets):
            yi = int(y)
            if yi < 0 or yi >= self.num_classes:
                continue
            for k, v in feats.items():
                if allowed is not None and k not in allowed:
                    continue
                tr_counts[(str(k), int(v))][yi] += 1

        val_by_cond: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        for feats, y in zip(val_feats, val_targets):
            yi = int(y)
            if yi < 0 or yi >= self.num_classes:
                continue
            for k, v in feats.items():
                key = (str(k), int(v))
                if key in tr_counts:
                    val_by_cond[key].append(yi)

        scored: List[Tuple[float, Tuple[str, int], Dict[int, int], int, float, float]] = []
        for cond, tc in tr_counts.items():
            tr_sup = sum(tc.values())
            if tr_sup < min_train_support:
                continue
            vt = val_by_cond.get(cond)
            if not vt or len(vt) < min_val_support:
                continue
            v_sup, v_prec, v_gain = self._eval_candidate_on_val(tc, vt, prior_p)
            if v_prec < min_precision or v_gain < min_prior_gain:
                continue
            # Rank by total validated information gain (support * gain)
            score = float(v_sup) * float(v_gain)
            scored.append((score, cond, dict(tc), v_sup, v_prec, v_gain))

        scored.sort(key=lambda x: (-x[0], x[1]))
        promoted: List[ExplicitRule] = []
        for _, cond, tc, v_sup, v_prec, v_gain in scored[:max_rules]:
            r = self.add_or_update_rule(
                (cond,),
                tc,
                parent_ids=(),
                validated_precision=v_prec,
                validated_support=v_sup,
                validated_gain_vs_prior=v_gain,
            )
            promoted.append(r)
        return promoted

    def discover_recursive_compositions(
        self,
        train_feats: Sequence[Mapping[str, int]],
        train_targets: Sequence[int],
        val_feats: Sequence[Mapping[str, int]],
        val_targets: Sequence[int],
        *,
        source_depth: int = 1,
        min_train_support: int = 4,
        min_val_support: int = 2,
        min_precision: float = 0.45,
        min_parent_prec_gain: float = 0.05,
        min_parent_nll_gain: float = 0.05,
        max_new_rules: int = 500,
        max_parents: int = 250,
        include_ambiguous_seeds: bool = True,
        max_ambiguous_seeds: int = 48,
        min_bic_gain: float = 1.5,
    ) -> List[ExplicitRule]:
        """Recursively compose preserved Depth-d rules into Depth-(d+1) conjunctive rules.

        Explicitly operates over ALL active rules at ``source_depth`` — INCLUDING rules
        with ``internalized_count > 0`` — AND (when ``source_depth == 1`` and
        ``include_ambiguous_seeds=True``) high-support ambiguous atomic states whose
        marginal precision was too close to 50/50 to pass Depth-1 alone (e.g. XOR or
        upright-balance states requiring a second variable to resolve!).
        """
        prior_p = self.prior_probs
        source_rules = self.active_rules(min_depth=source_depth, max_depth=source_depth)
        parents = [
            r for r in source_rules
            if r.validated_precision < 0.995 or r.counterexamples > 0
        ]
        # Focus budget on parents with highest residual error mass (support * (1 - prec))
        parents.sort(key=lambda r: (
            -max(r.validated_support, r.support) * (1.0 - r.validated_precision + 0.05),
            r.conditions,
        ))
        parents = parents[:max_parents]

        virtual_parents: Dict[str, ExplicitRule] = {}
        if source_depth == 1 and include_ambiguous_seeds and max_ambiguous_seeds > 0:
            # Scan high-support atomic buckets on active Depth-1 feature names (or all features if none)
            d1_feat_names = {r.conditions[0][0] for r in self.active_rules(min_depth=1, max_depth=1)}
            atom_counts: Dict[Tuple[str, int], Dict[int, int]] = defaultdict(lambda: defaultdict(int))
            for feats, y in zip(train_feats, train_targets):
                yi = int(y)
                if yi < 0 or yi >= self.num_classes:
                    continue
                for k, v in feats.items():
                    ks = str(k)
                    if d1_feat_names and ks not in d1_feat_names:
                        continue
                    cond_key = ((ks, int(v)),)
                    if cond_key in self._cond_to_id:
                        continue
                    atom_counts[(ks, int(v))][yi] += 1
            ambig_scored: List[Tuple[float, Tuple[str, int], Dict[int, int]]] = []
            min_ambig_sup = max(min_train_support * 2, 6)
            for cond, tc in atom_counts.items():
                sup = sum(tc.values())
                if sup < min_ambig_sup:
                    continue
                mode_c = max(tc.values())
                purity = float(mode_c / sup)
                # Ambiguity mass: support * (1 - purity)
                ambig_scored.append((float(sup) * (1.0 - purity), cond, dict(tc)))
            ambig_scored.sort(key=lambda x: (-x[0], x[1]))
            for _, cond, tc in ambig_scored[:max_ambiguous_seeds]:
                sup = sum(tc.values())
                mode_c = max(tc.values())
                vid = f"ambig:{cond[0]}={cond[1]}"
                vr = ExplicitRule(
                    rule_id=vid,
                    conditions=(cond,),
                    depth=1,
                    parent_ids=(),
                    target_counts=tc,
                    support=sup,
                    hits=mode_c,
                    counterexamples=sup - mode_c,
                    validated_precision=float(mode_c / max(sup, 1)),
                    validated_support=sup,
                    validated_gain_vs_prior=0.0,
                    active=False,
                )
                virtual_parents[vid] = vr
                parents.append(vr)

        if not parents:
            return []

        # Build fast inverted index over parent rules by their first condition
        p_idx: Dict[Tuple[str, int], List[ExplicitRule]] = defaultdict(list)
        for pr in parents:
            p_idx[pr.conditions[0]].append(pr)

        # Collect candidate extensions: parent.conditions + (extra_k, extra_v)
        cand_tr: Dict[Tuple[Tuple[str, int], ...], Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        # Include verified parents outside the proposal budget in the comparison.
        by_condition = {pr.conditions: pr for pr in source_rules}
        by_condition.update((pr.conditions, pr) for pr in virtual_parents.values())
        for feats, y in zip(train_feats, train_targets):
            yi = int(y)
            if yi < 0 or yi >= self.num_classes:
                continue
            matched_p: List[ExplicitRule] = []
            for k, v in feats.items():
                for pr in p_idx.get((str(k), int(v)), ()):
                    if pr.matches(feats):
                        matched_p.append(pr)
            if not matched_p:
                continue
            f_items = [(str(k), int(v)) for k, v in feats.items()]
            # A+B and B+A are different derivations of the same observation.
            seen_extensions = set()
            for pr in matched_p:
                p_keys = {ck for ck, _ in pr.conditions}
                for fk, fv in f_items:
                    if fk in p_keys:
                        continue
                    new_cond = tuple(sorted(pr.conditions + ((fk, fv),)))
                    if new_cond in self._cond_to_id or new_cond in seen_extensions:
                        continue
                    seen_extensions.add(new_cond)
                    cand_tr[new_cond][yi] += 1

        # Filter candidates meeting min_train_support before scanning val
        eligible_conds = {c: dict(tc) for c, tc in cand_tr.items() if sum(tc.values()) >= min_train_support}
        if not eligible_conds:
            return []

        elig_by_first: Dict[Tuple[str, int], List[Tuple[Tuple[str, int], ...]]] = defaultdict(list)
        for c in eligible_conds:
            elig_by_first[c[0]].append(c)

        cand_val: Dict[Tuple[Tuple[str, int], ...], List[int]] = defaultdict(list)
        for feats, y in zip(val_feats, val_targets):
            yi = int(y)
            if yi < 0 or yi >= self.num_classes:
                continue
            for k, v in feats.items():
                for c in elig_by_first.get((str(k), int(v)), ()):
                    if all(feats.get(ck) == cv for ck, cv in c):
                        cand_val[c].append(yi)

        scored: List[Tuple[float, Tuple[Tuple[str, int], ...], Dict[int, int], Tuple[str, ...], int, float, float]] = []
        for c, tc in eligible_conds.items():
            vt = cand_val.get(c)
            if not vt or len(vt) < min_val_support:
                continue
            v_sup, v_prec, v_gain_prior = self._eval_candidate_on_val(tc, vt, prior_p)
            if v_prec < min_precision or v_gain_prior <= 0.0:
                continue
            # Compare each metric against its strongest parent on identical rows.
            # Recover the parents only after filtering to bound memory consumption.
            matching = []
            for i in range(len(c)):
                parent = by_condition.get(c[:i] + c[i + 1:])
                if parent is not None:
                    matching.append(parent)
            pids = tuple(pr.rule_id for pr in matching)
            parent_metrics = [
                self._eval_candidate_on_val(pr.target_counts, vt, prior_p)
                for pr in matching
            ]
            nll_gain_vs_parent = v_gain_prior - max(m[2] for m in parent_metrics)
            prec_gain_vs_parent = v_prec - max(m[1] for m in parent_metrics)
            if prec_gain_vs_parent < min_parent_prec_gain and nll_gain_vs_parent < min_parent_nll_gain:
                continue
            if nll_gain_vs_parent <= 0.0:
                continue
            score = float(v_sup) * float(nll_gain_vs_parent)
            if min_bic_gain > 0.0 and score < float(min_bic_gain):
                continue
            scored.append((score, c, tc, pids, v_sup, v_prec, v_gain_prior))

        scored.sort(key=lambda x: (-x[0], x[1]))
        promoted: List[ExplicitRule] = []
        for _, c, tc, pids, v_sup, v_prec, v_gain_prior in scored[:max_new_rules]:
            r = self.add_or_update_rule(
                c,
                tc,
                parent_ids=pids,
                validated_precision=v_prec,
                validated_support=v_sup,
                validated_gain_vs_prior=v_gain_prior,
            )
            promoted.append(r)
        return promoted

    def match_rules(self, obs_feats: Mapping[str, int]) -> List[ExplicitRule]:
        seen: set[str] = set()
        matched: List[ExplicitRule] = []
        for k, v in obs_feats.items():
            rids = self._index_by_first.get((str(k), int(v)))
            if not rids:
                continue
            for rid in rids:
                if rid in seen:
                    continue
                seen.add(rid)
                r = self.rules[rid]
                if r.active and r.matches(obs_feats):
                    matched.append(r)
        return matched

    def predict(self, obs_feats: Mapping[str, int]) -> PeerPrediction:
        """Standalone prediction from matching explicit rules with specificity override."""
        prior = self.prior_probs
        matched = self.match_rules(obs_feats)
        if not matched:
            return PeerPrediction(
                source="rule_kb",
                probs=prior,
                has_evidence=False,
                evidence_strength=0.0,
                support_count=0,
                detail={"matched_rules": []},
            )

        # Specificity subsumption: a verified strictly more-specific rule overrides its broader parent
        effective: List[ExplicitRule] = []
        for r in matched:
            subsumed = False
            r_ev = r.evidence_score(self.evidence_prior_k)
            for other in matched:
                if other is r:
                    continue
                if other.is_strict_specialization_of(r):
                    o_ev = other.evidence_score(self.evidence_prior_k)
                    if other.validated_precision >= r.validated_precision - 0.02 or o_ev >= r_ev:
                        subsumed = True
                        break
            if not subsumed:
                effective.append(r)
        if not effective:
            effective = matched

        # Combine effective rules weighted by specificity^2 * evidence^2
        weights = []
        dists = []
        max_ev = 0.0
        tot_sup = 0
        for r in effective:
            ev = r.evidence_score(self.evidence_prior_k)
            w = (float(r.depth) ** 2) * (max(ev, 1e-3) ** 2) * math.log1p(max(r.support, 1))
            weights.append(w)
            dists.append(r.predict_probs(self.num_classes, prior_probs=prior, alpha=self.alpha))
            if ev > max_ev:
                max_ev = ev
            tot_sup += r.support

        w_arr = np.asarray(weights, dtype=np.float64)
        w_sum = float(w_arr.sum())
        if w_sum <= 0.0:
            probs = prior
        else:
            probs = np.zeros(self.num_classes, dtype=np.float64)
            for w, dist in zip(w_arr / w_sum, dists):
                probs += w * dist
            probs = _normalize_probs(probs)

        best_idx = int(np.argmax(w_arr))
        best_r = effective[best_idx]
        return PeerPrediction(
            source="rule_kb",
            probs=probs,
            has_evidence=True,
            evidence_strength=float(max_ev),
            support_count=int(best_r.support),
            detail={
                "top_rule_id": best_r.rule_id,
                "top_rule_depth": best_r.depth,
                "top_rule_conditions": list(best_r.conditions),
                "top_rule_precision": round(best_r.validated_precision, 4),
                "top_rule_internalized": best_r.internalized_count,
                "matched_count": len(matched),
                "effective_count": len(effective),
            },
        )

    def update_feedback(self, obs_feats: Mapping[str, int], true_target: int) -> int:
        """Update real-feedback counters on every matching active rule (never deletes 0-CE rules)."""
        yi = int(true_target)
        if yi < 0 or yi >= self.num_classes:
            return 0
        self.prior_counts[yi] += 1.0
        matched = self.match_rules(obs_feats)
        for r in matched:
            prev_mode = r.mode_target
            r.target_counts[yi] = r.target_counts.get(yi, 0) + 1
            r.support += 1
            if yi == prev_mode:
                r.hits += 1
            else:
                r.counterexamples += 1
        return len(matched)

    def mark_internalized(self, rule_ids: Optional[Iterable[str]] = None) -> int:
        """Record that explicit rules have been compiled into a neural model WITHOUT deleting them."""
        ids = list(self.rules.keys()) if rule_ids is None else list(rule_ids)
        cnt = 0
        for rid in ids:
            r = self.rules.get(rid)
            if r is not None and r.active:
                r.internalized_count += 1
                cnt += 1
        return cnt

    def prune_refuted(self, *, min_counterexamples: int = 5, max_precision: float = 0.20) -> int:
        """Deactivate ONLY rules with real counterexample evidence; 0-CE rules are immune."""
        deactivated = 0
        for r in self.rules.values():
            if not r.active:
                continue
            if r.counterexamples == 0:
                continue  # Structural guarantee: no counterexample => never prune!
            if r.counterexamples >= min_counterexamples and r.empirical_precision < max_precision:
                r.active = False
                deactivated += 1
        return deactivated

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "alpha": self.alpha,
            "evidence_prior_k": self.evidence_prior_k,
            "prior_counts": self.prior_counts.tolist(),
            "next_id": self._next_id,
            "rules": [r.to_dict() for r in self.rules.values()],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StandaloneRuleKB":
        kb = cls(
            num_classes=int(data["num_classes"]),
            alpha=float(data.get("alpha", 1.0)),
            evidence_prior_k=float(data.get("evidence_prior_k", 4.0)),
        )
        pc = np.asarray(data.get("prior_counts", []), dtype=np.float64)
        if len(pc) == kb.num_classes:
            kb.prior_counts = pc
        kb._next_id = int(data.get("next_id", 1))
        for rd in data.get("rules", ()):
            r = ExplicitRule.from_dict(rd)
            kb.rules[r.rule_id] = r
            kb._cond_to_id[r.conditions] = r.rule_id
            kb._index_by_first[r.conditions[0]].append(r.rule_id)
        return kb


class EpisodeMemory:
    """Neural-independent verbatim experience memory (short-term episodic + long-term bank).

    Stores exact context-key -> target histograms across multiple context granularities
    (ordered from most specific to least specific). Works identically for:
      - Text suffix exact-copying (e.g. retrieving unseen entity names from earlier in the doc)
      - Associative key-value binding within an episode
      - Exact symbolic or quantized state-action transition lookup
    """

    def __init__(self, num_classes: int, *, alpha: float = 0.25, prior_k: float = 1.5) -> None:
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.prior_k = float(prior_k)
        # Map: scope ("episodic" | "long_term") -> context_key -> {target: count}
        self._episodic: Dict[Tuple[Any, ...], Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self._long_term: Dict[Tuple[Any, ...], Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        # Causal hit tracking overall AND per (scope, key_rank) for calibrated reliability
        self.ep_hits: int = 0
        self.ep_total: int = 0
        self._rank_hits: Dict[Tuple[str, int], float] = defaultdict(float)
        self._rank_total: Dict[Tuple[str, int], float] = defaultdict(float)

    def reset_episode(self) -> None:
        self._episodic.clear()

    def record(
        self,
        context_keys: Sequence[Tuple[Any, ...]],
        target: int,
        *,
        episodic: bool = True,
        long_term: bool = False,
    ) -> None:
        yi = int(target)
        if yi < 0 or yi >= self.num_classes:
            return
        for key in context_keys:
            ck = tuple(key)
            if episodic:
                self._episodic[ck][yi] += 1
            if long_term:
                self._long_term[ck][yi] += 1

    def predict(
        self,
        context_keys: Sequence[Tuple[Any, ...]],
        *,
        prefer_episodic: bool = True,
        prior_probs: Optional[np.ndarray] = None,
    ) -> PeerPrediction:
        """Query ordered context keys (most specific first) with causal rank-calibrated precision."""
        scopes = (("episodic", self._episodic), ("long_term", self._long_term)) if prefer_episodic else (
            ("long_term", self._long_term), ("episodic", self._episodic)
        )
        bg = (
            _normalize_probs(prior_probs)
            if (prior_probs is not None and len(prior_probs) == self.num_classes)
            else np.full(self.num_classes, 1.0 / max(self.num_classes, 1), dtype=np.float64)
        )
        for scope_name, table in scopes:
            for rank, key in enumerate(context_keys):
                ck = tuple(key)
                counts = table.get(ck)
                if not counts:
                    continue
                tot = sum(counts.values())
                if tot <= 0:
                    continue
                mode_cnt = max(counts.values())
                purity = float(mode_cnt / tot)
                # Causal rank precision learned purely from real feedback
                rk_n = self._rank_total.get((scope_name, rank), 0.0)
                rk_h = self._rank_hits.get((scope_name, rank), 0.0)
                if rk_n >= 4.0:
                    rank_prec = float((rk_h + 1.0) / (rk_n + 2.0))
                else:
                    # Conservative warm-start for lower-specificity ranks before feedback accumulates
                    rank_prec = 0.85 if rank == 0 else max(0.30, 0.70 - 0.15 * rank)
                pk = 0.5 if scope_name == "episodic" else self.prior_k
                m_str = purity * (float(tot) / float(tot + pk))
                ev = float(np.clip(m_str * (0.25 + 0.75 * rank_prec), 0.0, 1.0))

                # Calibrated posterior: mix empirical match histogram with smooth background prior
                # weighted by causal rank precision (prevents 1-count noisy matches from exploding NLL!)
                p_emp = np.zeros(self.num_classes, dtype=np.float64)
                for tgt, c in counts.items():
                    p_emp[tgt] = float(c) / float(tot)
                mix = float(np.clip(m_str * rank_prec, 0.05, 0.96)) if rk_n >= 4.0 else float(np.clip(m_str, 0.10, 0.92))
                probs = _normalize_probs(mix * p_emp + (1.0 - mix) * bg)
                return PeerPrediction(
                    source="episode",
                    probs=probs,
                    has_evidence=True,
                    evidence_strength=ev,
                    support_count=int(tot),
                    detail={
                        "scope": scope_name,
                        "key_rank": int(rank),
                        "key_len": len(ck),
                        "purity": round(purity, 4),
                        "rank_prec": round(rank_prec, 4),
                    },
                )
        return PeerPrediction(
            source="episode",
            probs=bg,
            has_evidence=False,
            evidence_strength=0.0,
            support_count=0,
            detail={},
        )

    def update_feedback(self, pred: PeerPrediction, true_target: int) -> None:
        if pred.has_evidence:
            hit = 1.0 if pred.top1 == int(true_target) else 0.0
            self.ep_total += 1
            if hit > 0.5:
                self.ep_hits += 1
            sc = str(pred.detail.get("scope", "episodic"))
            rk = int(pred.detail.get("key_rank", 0))
            self._rank_total[(sc, rk)] += 1.0
            self._rank_hits[(sc, rk)] += hit

    def to_dict(self) -> Dict[str, Any]:
        # Serialize long-term bank (episodic buffer is per-episode runtime state)
        lt = []
        for k, tc in self._long_term.items():
            lt.append({"key": list(k), "counts": {str(int(t)): int(c) for t, c in tc.items()}})
        return {
            "num_classes": self.num_classes,
            "alpha": self.alpha,
            "prior_k": self.prior_k,
            "ep_hits": self.ep_hits,
            "ep_total": self.ep_total,
            "rank_stats": [
                {"scope": scope, "rank": rank, "total": total,
                 "hits": self._rank_hits.get((scope, rank), 0.0)}
                for (scope, rank), total in sorted(self._rank_total.items())
            ],
            "long_term": lt,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EpisodeMemory":
        mem = cls(
            num_classes=int(data["num_classes"]),
            alpha=float(data.get("alpha", 0.25)),
            prior_k=float(data.get("prior_k", 1.5)),
        )
        mem.ep_hits = int(data.get("ep_hits", 0))
        mem.ep_total = int(data.get("ep_total", 0))
        for row in data.get("rank_stats", ()):
            key = (str(row["scope"]), int(row["rank"]))
            mem._rank_hits[key] = float(row["hits"])
            mem._rank_total[key] = float(row["total"])
        for item in data.get("long_term", ()):
            ck = tuple(item["key"])
            mem._long_term[ck] = defaultdict(int, {int(t): int(c) for t, c in item["counts"].items()})
        return mem


class PeerEvidenceArbiter:
    """Independent credibility & conflict arbiter across peer prediction sources.

    Replaces neural-entropy gating ``L_NN + g(H_NN) * ΔL_rule``:
      - Tracks each source's OWN causal accuracy, log-loss reliability, and pairwise
        conflict win-rate from real feedback.
      - Never allows an overconfident neural distribution (low ``H_NN``) to silence a
        verified rule or verbatim episode match.
      - On top-1 conflicts, shifts weight decisively toward the source backed by higher
        verified evidence & head-to-head real-feedback track record.
    """

    def __init__(
        self,
        *,
        ema_decay: float = 0.96,
        init_credibility: float = 0.50,
        conflict_sharpness: float = 4.0,
        min_override_evidence: float = 0.55,
    ) -> None:
        self.ema_decay = float(ema_decay)
        self.init_credibility = float(init_credibility)
        self.conflict_sharpness = float(conflict_sharpness)
        self.min_override_evidence = float(min_override_evidence)
        self.ema_acc: Dict[str, float] = {}
        self.ema_nll: Dict[str, float] = {}
        self.obs_count: Dict[str, int] = defaultdict(int)
        self.obs_hits: Dict[str, float] = defaultdict(float)
        # Pairwise conflict EMA win-rate: conflict_ema[(winner, loser)] in [0, 1]
        self.conflict_wins: Dict[Tuple[str, str], float] = defaultdict(float)
        self.conflict_counts: Dict[Tuple[str, str], float] = defaultdict(float)

    def credibility(self, source: str) -> float:
        return float(self.ema_acc.get(source, self.init_credibility))

    def conflict_win_rate(self, src_a: str, src_b: str) -> Tuple[float, float]:
        """Return (win_rate_a_over_b, effective_conflict_count) from real causal feedback."""
        n = float(self.conflict_counts.get((src_a, src_b), 0.0))
        if n <= 1e-9:
            return 0.5, 0.0
        w = float(self.conflict_wins.get((src_a, src_b), 0.0))
        # Beta(1, 1) Laplace smoothing so small samples stay conservative
        return float((w + 0.5) / (n + 1.0)), n

    def arbitrate(self, predictions: Sequence[PeerPrediction]) -> Tuple[np.ndarray, Dict[str, Any]]:
        active = [p for p in predictions if p.has_evidence]
        if not active:
            if predictions:
                k = len(predictions[0].probs)
                return np.full(k, 1.0 / max(k, 1), dtype=np.float64), {"active_sources": [], "conflict": False}
            raise ValueError("arbitrate requires at least one prediction")

        if len(active) == 1:
            p0 = active[0]
            return _normalize_probs(p0.probs), {
                "active_sources": [p0.source],
                "weights": {p0.source: 1.0},
                "conflict": False,
                "chosen_source": p0.source,
            }

        top1s = {p.source: p.top1 for p in active}
        has_conflict = len(set(top1s.values())) > 1

        # Compute base score per active peer from causal reliability + verified evidence
        # CRITICAL: neural evidence is capped by its REAL causal reliability, NEVER raw logit sharpness!
        obs_nlls = [self.ema_nll[p.source] for p in active if p.source in self.ema_nll]
        min_nll = min(obs_nlls) if obs_nlls else 0.0
        raw_scores: Dict[str, float] = {}
        for p in active:
            cred = max(self.credibility(p.source), 0.005)
            nll_rel = 1.0
            if p.source in self.ema_nll:
                nll_gap = max(self.ema_nll[p.source] - min_nll, 0.0)
                nll_rel = math.exp(-0.85 * min(nll_gap, 8.0))
            if p.source == "neural":
                # Neural source gets credit ONLY for its real historical accuracy & calibration, NEVER uncalibrated sharpness
                ev_term = cred * nll_rel
            else:
                local_ev = float(np.clip(p.evidence_strength, 0.0, 1.0))
                if not has_conflict:
                    # On non-conflict positions, strictly respect causal log-loss calibration so sparse
                    # low-support rules do not dilute calibrated tail probabilities over large vocabularies
                    ev_term = (0.5 * cred + 0.5 * local_ev) * nll_rel
                else:
                    # On conflicts, allow high-evidence verified rules/episodes to challenge regardless of
                    # sparse-tail NLL penalty, governed by causal conflict track record below
                    floor = 0.35 if local_ev >= self.min_override_evidence else 0.08
                    ev_term = (0.45 * cred * max(nll_rel, floor)) + (0.55 * local_ev * max(nll_rel, floor))
            raw_scores[p.source] = max(ev_term, 1e-5)

        # Head-to-head conflict resolution based on real causal conflict track record & verified evidence
        if has_conflict:
            adj_scores = dict(raw_scores)
            for pa in active:
                bonus = 1.0
                for pb in active:
                    if pa.source == pb.source or pa.top1 == pb.top1:
                        continue
                    wr, n_conf = self.conflict_win_rate(pa.source, pb.source)
                    # Blend conflict win-rate with verified local precision advantage
                    if n_conf >= 2.0:
                        # Strong causal track record on past conflicts directly resolves future conflicts!
                        bonus *= math.exp(self.conflict_sharpness * (wr - 0.5))
                    # Even before many conflicts accumulate, a verified rule/episode with high local evidence
                    # is allowed to challenge a neural predictor whose observed accuracy is lower
                    if pa.source != "neural" and pb.source == "neural":
                        if pa.evidence_strength >= self.min_override_evidence:
                            margin = pa.evidence_strength - self.credibility("neural")
                            if margin > 0.0:
                                bonus *= math.exp(2.5 * margin)
                adj_scores[pa.source] = raw_scores[pa.source] * bonus
            scores = adj_scores
        else:
            scores = raw_scores

        # Convert peer scores into normalized arbitration weights
        # Sharp power on verified scores during conflict avoids 50/50 indecisive dilution
        power = 2.0 if has_conflict else 1.0
        w_raw = {src: (max(sc, 1e-6) ** power) for src, sc in scores.items()}
        w_tot = sum(w_raw.values())
        weights = {src: val / max(w_tot, 1e-12) for src, val in w_raw.items()}

        k = len(active[0].probs)
        combined = np.zeros(k, dtype=np.float64)
        for p in active:
            combined += weights[p.source] * _normalize_probs(p.probs)
        combined = _normalize_probs(combined)

        chosen_src = max(weights.items(), key=lambda kv: kv[1])[0]
        return combined, {
            "active_sources": [p.source for p in active],
            "weights": {k_: round(v_, 4) for k_, v_ in weights.items()},
            "top1_by_source": top1s,
            "conflict": has_conflict,
            "chosen_source": chosen_src,
            "final_top1": int(np.argmax(combined)),
        }

    def update_feedback(self, predictions: Sequence[PeerPrediction], true_target: int) -> None:
        """Independently update each source's causal credibility and pairwise conflict record."""
        yi = int(true_target)
        active = [p for p in predictions if p.has_evidence]
        d = self.ema_decay
        for p in active:
            src = p.source
            pr = _normalize_probs(p.probs)
            acc = 1.0 if p.top1 == yi else 0.0
            nll = -math.log(max(float(pr[yi]), 1e-12))
            self.obs_count[src] += 1
            self.obs_hits[src] += acc
            cnt = self.obs_count[src]
            if cnt <= 15:
                # Fast causal Beta(0.5, 0.5) warmup detects broken/freshly swapped predictors within 3-5 steps!
                self.ema_acc[src] = (self.obs_hits[src] + 0.5) / (float(cnt) + 1.0)
                if src not in self.ema_nll:
                    self.ema_nll[src] = nll
                else:
                    w_new = 1.0 / float(cnt)
                    self.ema_nll[src] = (1.0 - w_new) * self.ema_nll[src] + w_new * nll
            else:
                self.ema_acc[src] = d * self.ema_acc[src] + (1.0 - d) * acc
                self.ema_nll[src] = d * self.ema_nll[src] + (1.0 - d) * nll

        # Update head-to-head conflict win statistics whenever two active sources disagreed
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                pa, pb = active[i], active[j]
                if pa.top1 == pb.top1:
                    continue
                a_ok = 1.0 if pa.top1 == yi else 0.0
                b_ok = 1.0 if pb.top1 == yi else 0.0
                if a_ok == b_ok:
                    continue  # Neither was right; not an informative tie-breaker
                for s1, s2, w1 in ((pa.source, pb.source, a_ok), (pb.source, pa.source, b_ok)):
                    self.conflict_counts[(s1, s2)] = d * self.conflict_counts[(s1, s2)] + 1.0
                    self.conflict_wins[(s1, s2)] = d * self.conflict_wins[(s1, s2)] + w1

    @staticmethod
    def legacy_nn_entropy_gate(
        nn_probs: np.ndarray,
        rule_probs: np.ndarray,
        *,
        entropy_threshold: float = 0.5,
        entropy_scale: float = 1.5,
        residual_scale: float = 1.0,
    ) -> np.ndarray:
        """Exact legacy ``L_NN + g(H_NN) * ΔL_rule`` combination (from feature_factors.py:325)
        for direct head-to-head conflict comparison against ``PeerEvidenceArbiter``."""
        p_nn = np.maximum(_normalize_probs(nn_probs), 1e-12)
        p_ru = np.maximum(_normalize_probs(rule_probs), 1e-12)
        l_nn = np.log(p_nn)
        delta_l = np.log(p_ru) - l_nn
        ent = _entropy(p_nn)
        if entropy_scale > 0.0:
            gate = float(np.clip((ent - entropy_threshold) / entropy_scale, 0.0, 1.0)) * float(residual_scale)
        else:
            gate = float(residual_scale)
        logits = l_nn + gate * delta_l
        logits = logits - float(np.max(logits))
        ex = np.exp(np.clip(logits, -40.0, 0.0))
        return ex / max(float(ex.sum()), 1e-12)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ema_decay": self.ema_decay,
            "init_credibility": self.init_credibility,
            "conflict_sharpness": self.conflict_sharpness,
            "min_override_evidence": self.min_override_evidence,
            "ema_acc": dict(self.ema_acc),
            "ema_nll": dict(self.ema_nll),
            "obs_count": dict(self.obs_count),
            "obs_hits": dict(self.obs_hits),
            "conflict_wins": {f"{a}||{b}": v for (a, b), v in self.conflict_wins.items()},
            "conflict_counts": {f"{a}||{b}": v for (a, b), v in self.conflict_counts.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PeerEvidenceArbiter":
        arb = cls(
            ema_decay=float(data.get("ema_decay", 0.96)),
            init_credibility=float(data.get("init_credibility", 0.50)),
            conflict_sharpness=float(data.get("conflict_sharpness", 4.0)),
            min_override_evidence=float(data.get("min_override_evidence", 0.55)),
        )
        arb.ema_acc = {str(k): float(v) for k, v in data.get("ema_acc", {}).items()}
        arb.ema_nll = {str(k): float(v) for k, v in data.get("ema_nll", {}).items()}
        arb.obs_count = defaultdict(int, {str(k): int(v) for k, v in data.get("obs_count", {}).items()})
        arb.obs_hits = defaultdict(float, {str(k): float(v) for k, v in data.get("obs_hits", {}).items()})
        for key_s, val in data.get("conflict_wins", {}).items():
            a, b = key_s.split("||", 1)
            arb.conflict_wins[(a, b)] = float(val)
        for key_s, val in data.get("conflict_counts", {}).items():
            a, b = key_s.split("||", 1)
            arb.conflict_counts[(a, b)] = float(val)
        return arb


class ModularPeerSystem:
    """Unified neural-decoupled learning system combining swappable NN, RuleKB, EpisodeMemory & Arbiter."""

    def __init__(
        self,
        num_classes: int,
        *,
        rule_kb: Optional[StandaloneRuleKB] = None,
        episode_memory: Optional[EpisodeMemory] = None,
        arbiter: Optional[PeerEvidenceArbiter] = None,
    ) -> None:
        self.num_classes = int(num_classes)
        self.rule_kb = rule_kb if rule_kb is not None else StandaloneRuleKB(num_classes)
        self.episode_memory = episode_memory if episode_memory is not None else EpisodeMemory(num_classes)
        self.arbiter = arbiter if arbiter is not None else PeerEvidenceArbiter()

    def predict(
        self,
        obs_feats: Mapping[str, int],
        *,
        neural_probs: Optional[np.ndarray] = None,
        episode_keys: Optional[Sequence[Tuple[Any, ...]]] = None,
        use_neural: bool = True,
        use_rules: bool = True,
        use_episode: bool = True,
    ) -> Tuple[np.ndarray, List[PeerPrediction], Dict[str, Any]]:
        preds: List[PeerPrediction] = []
        if use_neural and neural_probs is not None:
            p_nn = _normalize_probs(neural_probs)
            preds.append(
                PeerPrediction(
                    source="neural",
                    probs=p_nn,
                    has_evidence=True,
                    evidence_strength=self.arbiter.credibility("neural"),
                    support_count=max(self.arbiter.obs_count.get("neural", 0), 1),
                    detail={"entropy": round(_entropy(p_nn), 4)},
                )
            )
        if use_rules:
            preds.append(self.rule_kb.predict(obs_feats))
        if use_episode and episode_keys:
            preds.append(self.episode_memory.predict(episode_keys, prior_probs=self.rule_kb.prior_probs))

        if not any(p.has_evidence for p in preds):
            return self.rule_kb.prior_probs, preds, {"active_sources": [], "conflict": False, "chosen_source": "prior"}
        probs, trace = self.arbiter.arbitrate(preds)
        return probs, preds, trace

    def observe_feedback(
        self,
        obs_feats: Mapping[str, int],
        true_target: int,
        predictions: Sequence[PeerPrediction],
        *,
        episode_keys: Optional[Sequence[Tuple[Any, ...]]] = None,
        update_rules: bool = True,
        update_episode_short: bool = True,
        update_episode_long: bool = False,
        update_arbiter: bool = True,
    ) -> None:
        if update_arbiter:
            self.arbiter.update_feedback(predictions, true_target)
        if update_rules:
            self.rule_kb.update_feedback(obs_feats, true_target)
        if episode_keys and (update_episode_short or update_episode_long):
            for p in predictions:
                if p.source == "episode":
                    self.episode_memory.update_feedback(p, true_target)
            self.episode_memory.record(
                episode_keys,
                true_target,
                episodic=update_episode_short,
                long_term=update_episode_long,
            )

    def internalize_and_preserve(
        self,
        distill_callback: Callable[[StandaloneRuleKB], Any],
    ) -> Dict[str, Any]:
        """Compile explicit rules into a neural backend while strictly preserving RuleKB."""
        before_count = len(self.rule_kb.active_rules())
        distill_res = distill_callback(self.rule_kb)
        marked = self.rule_kb.mark_internalized()
        after_count = len(self.rule_kb.active_rules())
        assert after_count >= before_count, "Internalization must NEVER erase explicit rules!"
        return {
            "preserved_active_rules": after_count,
            "marked_internalized": marked,
            "distill_result": distill_res,
        }

    def export_knowledge_json(self) -> str:
        """Serialize ONLY neural-independent knowledge (RuleKB + EpisodeMemory + Arbiter)."""
        payload = {
            "num_classes": self.num_classes,
            "rule_kb": self.rule_kb.to_dict(),
            "episode_memory": self.episode_memory.to_dict(),
            "arbiter": self.arbiter.to_dict(),
        }
        return json.dumps(payload, ensure_ascii=False)

    @classmethod
    def from_knowledge_json(cls, raw_json: str) -> "ModularPeerSystem":
        data = json.loads(raw_json)
        return cls(
            num_classes=int(data["num_classes"]),
            rule_kb=StandaloneRuleKB.from_dict(data["rule_kb"]),
            episode_memory=EpisodeMemory.from_dict(data["episode_memory"]),
            arbiter=PeerEvidenceArbiter.from_dict(data["arbiter"]),
        )


class OutcomeRuleHead:
    """Self-validated nonlinear explicit rule head for immediate action outcomes inside ``RidgeWorldModel``.

    Uses ``StandaloneRuleKB`` (Depth-1..3 with ambiguous-seed splitting & BIC gating) over
    automatically discretized ``state`` features to predict which action succeeds
    (``target = action`` conditioned on positive-outcome transitions ``dopamine > 0.5``).
    Mapping ``state -> action`` instead of ``(state, action) -> binary`` keeps every rule
    one full conjunction depth shallower (e.g. 2-bit XOR is Depth-2 instead of Depth-3,
    3-attribute logic is Depth-3 instead of Depth-4) with ``|A|x`` denser statistical support.
    Keeps distinct fit, rule-selection and activation splits (60/20/20).
    Both predictors must be fitted without the activation split.
    """

    def __init__(self, *, max_depth: int = 3, min_bic_gain: float = 0.8) -> None:
        self.max_depth = max(int(max_depth), 2)
        self.min_bic_gain = float(min_bic_gain)
        self.kb: Optional[StandaloneRuleKB] = None
        self._col_specs: List[Tuple[int, str, np.ndarray]] = []
        self._action_to_idx: Dict[int, int] = {}
        self.active: bool = False
        self.val_mse_ridge: float = 0.0
        self.val_mse_blended: float = 0.0

    def _fit_discretizer(self, states: np.ndarray) -> None:
        self._col_specs = []
        n, d = states.shape
        for j in range(d):
            col = states[:, j]
            if float(np.std(col)) < 1e-8:
                continue
            uniq = np.unique(np.round(col, 6))
            if len(uniq) <= 12:
                self._col_specs.append((j, "discrete", uniq))
            else:
                edges = np.unique(np.quantile(col, [0.25, 0.50, 0.75]))
                if len(edges) > 0:
                    self._col_specs.append((j, "edges", edges))

    def _row_feats(self, state_row: np.ndarray) -> Dict[str, int]:
        feats: Dict[str, int] = {}
        for j, kind, arr in self._col_specs:
            v = float(state_row[j])
            if kind == "discrete":
                idx = int(np.argmin(np.abs(arr - v)))
                feats[f"s{j}"] = idx
            else:
                feats[f"s{j}"] = int(np.searchsorted(arr, v, side="right"))
        return feats

    def fit(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        *,
        fit_gate_ridge: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> Dict[str, Any]:
        """Compare against a fresh ridge trained on fit + selection rows only.

        ``fit_gate_ridge(fit_indices, gate_indices)`` returns one prediction per
        gate row. In-sample predictions from a full replay fit are not valid here.
        """
        states = np.asarray(states, dtype=np.float64)
        actions = np.asarray(actions, dtype=np.int64).reshape(-1)
        rewards = np.asarray(rewards, dtype=np.float64).reshape(-1)
        n = len(rewards)
        self.active = False
        self.kb = None
        self.val_mse_ridge = self.val_mse_blended = 0.0
        self._col_specs = []
        self._action_to_idx = {}
        if n < 32:
            return {"active": False, "reason": "too_few_samples"}

        # Group by unique state whenever state space is rich/continuous (>= 40 distinct states).
        rng = np.random.default_rng(17)
        state_groups: Dict[Tuple[float, ...], List[int]] = defaultdict(list)
        for i in range(n):
            skey = tuple(np.round(states[i], 4).tolist())
            state_groups[skey].append(i)
        if len(state_groups) >= 40:
            g_keys = list(state_groups.keys())
            g_order = rng.permutation(len(g_keys))
            c1 = max(int(0.60 * len(g_keys)), 1)
            c2 = max(int(0.80 * len(g_keys)), c1 + 1)
            tr_idx = np.array([i for gi in g_order[:c1] for i in state_groups[g_keys[int(gi)]]], dtype=np.int64)
            sel_idx = np.array([i for gi in g_order[c1:c2] for i in state_groups[g_keys[int(gi)]]], dtype=np.int64)
            gate_idx = np.array([i for gi in g_order[c2:] for i in state_groups[g_keys[int(gi)]]], dtype=np.int64)
        else:
            order = rng.permutation(n)
            c1 = max(int(0.60 * n), 16)
            c2 = max(int(0.80 * n), c1 + 4)
            tr_idx, sel_idx, gate_idx = order[:c1], order[c1:c2], order[c2:]
        if len(tr_idx) < 16 or len(sel_idx) < 6 or len(gate_idx) < 6:
            return {"active": False, "reason": "small_val"}

        y_bin = (rewards > 0.5).astype(np.int64)
        pos_rate = float(np.mean(y_bin[tr_idx]))
        if pos_rate < 0.02 or pos_rate > 0.98:
            return {"active": False, "reason": "degenerate_outcome"}
        fit_idx = np.sort(np.concatenate((tr_idx, sel_idx)))
        uniq_acts = sorted({int(a) for a in actions[fit_idx]})
        if len(uniq_acts) < 2:
            return {"active": False, "reason": "single_action"}
        self._action_to_idx = {a: i for i, a in enumerate(uniq_acts)}
        n_act = len(uniq_acts)
        self._fit_discretizer(states[tr_idx])
        if not self._col_specs:
            return {"active": False, "reason": "constant_state"}

        # Induce StandaloneRuleKB(state -> winning_action) strictly on tr_idx / sel_idx positives
        pos_tr = [i for i in tr_idx if y_bin[i] == 1]
        pos_sel = [i for i in sel_idx if y_bin[i] == 1]
        if len(pos_tr) < 12 or len(pos_sel) < 4:
            return {"active": False, "reason": "too_few_positives"}

        tr_f = [self._row_feats(states[i]) for i in pos_tr]
        tr_y = [self._action_to_idx[int(actions[i])] for i in pos_tr]
        sel_f = [self._row_feats(states[i]) for i in pos_sel]
        sel_y = [self._action_to_idx[int(actions[i])] for i in pos_sel]

        kb = StandaloneRuleKB(num_classes=n_act, alpha=0.25, evidence_prior_k=2.5)
        kb.discover_depth1(
            tr_f, tr_y, sel_f, sel_y,
            min_train_support=3, min_val_support=2,
            min_precision=max(1.0 / n_act + 0.12, 0.35),
            min_prior_gain=0.02,
            max_rules=200,
        )
        for src_d in range(1, self.max_depth):
            kb.discover_recursive_compositions(
                tr_f, tr_y, sel_f, sel_y,
                source_depth=src_d,
                min_train_support=3,
                min_val_support=2,
                min_precision=max(1.0 / n_act + 0.20, 0.50) if src_d == 1 else 0.70,
                min_parent_prec_gain=0.05,
                min_parent_nll_gain=0.03,
                max_new_rules=250,
                max_parents=180,
                include_ambiguous_seeds=(src_d == 1),
                max_ambiguous_seeds=48,
                min_bic_gain=self.min_bic_gain,
            )

        if not kb.active_rules():
            return {"active": False, "reason": "no_rules_promoted"}

        gate_pred = np.asarray(fit_gate_ridge(fit_idx, gate_idx), dtype=float)
        if gate_pred.shape != gate_idx.shape or not np.isfinite(gate_pred).all():
            raise ValueError("expected one finite ridge prediction per gate row")
        va_ridge = np.clip(gate_pred, 0.0, 1.0)
        va_true = y_bin[gate_idx].astype(np.float64)
        va_blend = va_ridge.copy()
        for k, i in enumerate(gate_idx):
            a_idx = self._action_to_idx.get(int(actions[i]))
            if a_idx is None:
                continue
            pr = kb.predict(self._row_feats(states[i]))
            if pr.has_evidence and pr.evidence_strength >= 0.45:
                w = float(np.clip(pr.evidence_strength, 0.0, 1.0))
                p_win = float(pr.probs[a_idx])
                va_blend[k] = (1.0 - w) * va_ridge[k] + w * p_win

        mse_r = float(np.mean((va_ridge - va_true) ** 2))
        mse_b = float(np.mean((va_blend - va_true) ** 2))
        self.val_mse_ridge = mse_r
        self.val_mse_blended = mse_b
        if mse_b < mse_r - 0.015:
            self.kb = kb
            self.active = True
        return {
            "active": self.active,
            "rules": len(kb.active_rules()),
            "val_mse_ridge": round(mse_r, 5),
            "val_mse_blended": round(mse_b, 5),
        }

    def apply_batch(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        ridge_rewards: np.ndarray,
    ) -> np.ndarray:
        if not self.active or self.kb is None:
            return ridge_rewards
        out = np.asarray(ridge_rewards, dtype=np.float64).copy()
        states_arr = np.asarray(states, dtype=np.float64)
        act_arr = np.asarray(actions, dtype=np.int64).reshape(-1)
        for i in range(len(out)):
            a_idx = self._action_to_idx.get(int(act_arr[i]))
            if a_idx is None:
                continue
            pr = self.kb.predict(self._row_feats(states_arr[i]))
            if pr.has_evidence and pr.evidence_strength >= 0.45:
                w = float(np.clip(pr.evidence_strength, 0.0, 1.0))
                out[i] = (1.0 - w) * out[i] + w * float(pr.probs[a_idx])
        return out
