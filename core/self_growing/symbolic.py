"""v3.2 Discrete Symbolic & Multi-Guard Relative-Pointer Growth over ``core/self_growing``.

Extends our Cognitive Von Neumann self-growing core (``ProvenanceLedger`` +
``ExperienceProcessor`` + ``ImmutableKernel`` F1-F5 invariants) to discrete symbol
sequences and variable binding — with ZERO domain/language hardcoding:

  1. **Multi-Guard Relative Pointer Primitives (``SymbolicPointerRule``)**:
     Lifted by construction: stores ONLY ``(query_offset, memory_offset, guards)`` where
     ``guards`` is a conjunction of 0..``max_guards`` relative equality checks
     ``(guard_query_offset, guard_mem_delta)``. Solves both the 1-guard ceiling on real
     text (enabling 2/3/4-point joint matches) AND multi-attribute header binding.
  2. **Rarity-First Anchor Ordering (Anti-Starvation)**:
     When inducing candidate rules from prediction failures, expands the RAREST matching
     query anchors in the focused memory records first — preventing high-frequency
     delimiters (``=``, ``的``, ``是``) from starving informative entity anchors.
  3. **Same Kernel Invariants & ExperienceProcessor**:
     - F1 Causal Freeze (``predict`` freezes before ``settle``)
     - F3 Provenance Ledger + deduplicated cross-round Royalty Credit
     - F4 Shadow-to-Commit Verification Gate (``min_shadow_trials``, ``min_precision``)
     - F5 Active/Archive Homeostasis Cap + low-cost ``WAKE_ARCHIVE`` on returning regimes!
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple

from core.arch.provenance import FactRef, OperationRef

from .ledger import ProvenanceLedger
from .runtime import ExperienceProcessor, INSTR_NOOP, INSTR_STUDY, INSTR_WAKE


@dataclass(frozen=True)
class SymbolicPointerRule:
    """Variable-lifted multi-guard relative pointer (stores zero concrete tokens!)."""

    query_offset: int  # negative offset into context, e.g. -1, -2, -3
    memory_offset: int  # relative offset from matched anchor in record, e.g. +1, +2, +4
    guards: Tuple[Tuple[int, int], ...] = ()  # ((guard_q_offset, guard_mem_delta), ...)

    def resolve(self, context: Sequence[Hashable], records: Sequence[Sequence[Hashable]]) -> Optional[Hashable]:
        """Resolve uniquely across ``records``, or return ``None`` (abstain) on ambiguity/miss."""
        n_ctx = len(context)
        apos = n_ctx + self.query_offset
        if apos < 0 or apos >= n_ctx:
            return None
        anchor = context[apos]
        # Pre-resolve guard tokens in context
        g_tokens: List[Tuple[int, Hashable]] = []
        for gq, gd in self.guards:
            gp = n_ctx + gq
            if gp < 0 or gp >= n_ctx:
                return None
            g_tokens.append((gd, context[gp]))

        preds = set()
        for rec in records:
            rlen = len(rec)
            for idx, tok in enumerate(rec):
                if tok != anchor:
                    continue
                tpos = idx + self.memory_offset
                if tpos < 0 or tpos >= rlen:
                    continue
                ok = True
                for gd, gtok in g_tokens:
                    mpos = idx + gd
                    if mpos < 0 or mpos >= rlen or rec[mpos] != gtok:
                        ok = False
                        break
                if ok:
                    preds.add(rec[tpos])
                    if len(preds) > 1:
                        return None
        if len(preds) == 1:
            return next(iter(preds))
        return None

    def format(self) -> str:
        if not self.guards:
            return f"ptr(q={self.query_offset}, off={self.memory_offset:+d})"
        gs = ",".join(f"(q{gq},d{gd:+d})" for gq, gd in self.guards)
        return f"ptr(q={self.query_offset}, off={self.memory_offset:+d} | {gs})"


@dataclass
class ManagedSymbolicRule:
    """One symbolic rule tracked through Shadow -> Active -> Archived lifecycle."""

    rule_id: str
    rule: SymbolicPointerRule
    origin_ref: OperationRef
    status: str = "shadow"  # "shadow" | "active" | "archived"
    shadow_trials: int = 0
    shadow_hits: int = 0
    shadow_improvements: int = 0
    live_uses: int = 0
    live_hits: int = 0
    live_net_gain: float = 0.0
    recent_acc_ema: float = 0.8
    shadow_verified: bool = False

    def restart_shadow(self) -> None:
        self.status = "shadow"
        self.shadow_verified = False
        self.shadow_trials = 0
        self.shadow_hits = 0
        self.shadow_improvements = 0

    @property
    def shadow_precision(self) -> float:
        return self.shadow_hits / max(self.shadow_trials, 1)

    @property
    def smoothed_precision(self) -> float:
        h = self.shadow_hits + self.live_hits
        t = self.shadow_trials + self.live_uses
        return (h + 0.5) / (t + 1.0)

    @property
    def conservative_precision(self) -> float:
        """Laplace-conservative lower-bias reliability for confidence-calibrated arbitration."""
        h = self.shadow_hits + self.live_hits
        t = self.shadow_trials + self.live_uses
        return (h + 1.0) / (t + 4.0)


@dataclass(frozen=True)
class SymbolicConfig:
    """Configuration for v3.2 SymbolicSelfGrowingRuntime."""

    window: int = 8
    max_guards: int = 3
    max_proposals_per_study: int = 12
    max_active_rules: int = 16
    max_shadow_rules: int = 96
    max_archived_rules: int = 64
    min_shadow_trials: int = 4
    low_guard_trial_mult: int = 1
    min_precision: float = 0.72
    confidence_margin: float = 0.05
    study_cost: float = 0.04
    wake_cost: float = 0.005
    eval_cost: float = 0.0005
    enable_archive_wake: bool = True
    enable_experience_dispatch: bool = True
    stagnation_threshold: int = 4
    min_ctx_trials: int = 3
    wake_cooldown: int = 4


@dataclass(frozen=True, slots=True)
class FrozenSymbolicForecast:
    """Immutable pre-fact symbolic receipt (Kernel F1)."""

    fact_index: int
    fact_ref: FactRef
    context: Tuple[Hashable, ...]
    records: Tuple[Tuple[Hashable, ...], ...]
    baseline_pred: Optional[Hashable]
    formal_pred: Optional[Hashable]
    chosen_rule_id: Optional[str]
    shadow_preds: Mapping[str, Hashable]


class SymbolicSelfGrowingRuntime:
    """v3.2 Discrete Symbolic & Multi-Guard Pointer Runtime sharing v3's exact kernel principles."""

    def __init__(self, config: SymbolicConfig | None = None, *, stream: str = "v3_symbolic") -> None:
        self.cfg = config if config is not None else SymbolicConfig()
        self.ledger = ProvenanceLedger(stream=stream, royalty_decay=0.85, royalty_share=0.50)
        self.processor = ExperienceProcessor(min_ctx_trials=self.cfg.min_ctx_trials)

        self.rules: Dict[str, ManagedSymbolicRule] = {}
        self._rule_to_id: Dict[SymbolicPointerRule, str] = {}
        self._next_rule_id: int = 1

        # Short-term symbolic frames for WAKE_ARCHIVE & regime tracking
        self._short_term: List[Tuple[Tuple[Hashable, ...], Tuple[Tuple[Hashable, ...], ...], Hashable, Optional[Hashable]]] = []
        self._max_short_term: int = 64
        self._pending: Optional[FrozenSymbolicForecast] = None
        self.fact_clock: int = 0
        self.total_cost_spent: float = 0.0
        self.total_studies: int = 0
        self.total_wakes: int = 0
        self._stagnation_steps: int = 0
        self._steps_since_wake: int = 999

    def active_rules(self) -> Dict[str, ManagedSymbolicRule]:
        return {k: v for k, v in self.rules.items() if v.status == "active"}

    def archived_rules(self) -> Dict[str, ManagedSymbolicRule]:
        return {k: v for k, v in self.rules.items() if v.status == "archived"}

    def _enforce_capacity(self, *, exclude: set[str] | None = None) -> List[str]:
        # Prefer this batch, but even a single batch may exceed the entire budget.
        preferred = exclude or set()
        active = list(self.active_rules().values())
        demoted: List[str] = []
        if len(active) > self.cfg.max_active_rules:
            active.sort(key=lambda r: (r.rule_id in preferred, r.smoothed_precision, r.live_net_gain, len(r.rule.guards)))
            need = len(active) - self.cfg.max_active_rules
            for mr in active[:need]:
                mr.status = "archived"
                demoted.append(mr.rule_id)
        archived = list(self.archived_rules().values())
        if len(archived) > self.cfg.max_archived_rules:
            archived.sort(key=lambda r: (r.smoothed_precision, r.live_net_gain))
            for mr in archived[: len(archived) - self.cfg.max_archived_rules]:
                self._rule_to_id.pop(mr.rule, None)
                self.rules.pop(mr.rule_id, None)
        shadows = [mr for mr in self.rules.values() if mr.status == "shadow"]
        if len(shadows) > self.cfg.max_shadow_rules:
            # Keep promising high-precision / multi-guard shadows; evict low-precision or 0-guard noise first
            shadows.sort(
                key=lambda r: (
                    r.rule_id in preferred,
                    r.shadow_trials >= 2 and r.shadow_precision >= self.cfg.min_precision,
                    r.shadow_precision if r.shadow_trials >= 2 else 0.5,
                    len(r.rule.guards),
                    r.shadow_trials,
                )
            )
            for mr in shadows[: len(shadows) - self.cfg.max_shadow_rules]:
                self._rule_to_id.pop(mr.rule, None)
                self.rules.pop(mr.rule_id, None)
        return demoted

    def _arbitrate_active(self, active_votes: List[Tuple[str, Hashable]]) -> Tuple[Optional[Hashable], Optional[str]]:
        """Reliability x specificity weighted arbitration across conflicting active rules."""
        if not active_votes:
            return None, None
        by_val: Dict[Hashable, List[Tuple[float, str]]] = defaultdict(list)
        for rid, val in active_votes:
            mr = self.rules[rid]
            w = mr.smoothed_precision * (1.0 + 0.18 * len(mr.rule.guards))
            by_val[val].append((w, rid))
        scored = []
        for val, items in by_val.items():
            items.sort(key=lambda x: -x[0])
            scored.append((items[0][0], sum(w for w, _ in items), val, items[0][1]))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        if len(scored) >= 2 and abs(scored[0][0] - scored[1][0]) <= 1e-6 and abs(scored[0][1] - scored[1][1]) <= 1e-6:
            return None, None
        return scored[0][2], scored[0][3]

    def predict(
        self,
        context: Sequence[Hashable],
        records: Sequence[Sequence[Hashable]],
        *,
        baseline: Optional[Hashable] = None,
        baseline_confidence: Optional[float] = None,
        freeze: bool = True,
    ) -> FrozenSymbolicForecast:
        """Freeze formal + shadow symbolic predictions BEFORE observing ``actual`` (Kernel F1).

        When ``baseline_confidence`` is supplied, performs evidence-based confidence-calibrated
        arbitration: an active symbolic rule overrides the baseline only when its conservative
        empirical reliability exceeds ``baseline_confidence + confidence_margin``.
        """
        if freeze and self._pending is not None:
            raise RuntimeError("F1 violation: previous symbolic forecast must be settled first")
        ctx_t = tuple(context[-self.cfg.window :])
        recs_t = tuple(tuple(r) for r in records if r)

        shadow_preds: Dict[str, Hashable] = {}
        active_votes: List[Tuple[str, Hashable]] = []
        allowed_statuses = ("shadow", "active") if freeze else ("active",)
        for rid, mr in self.rules.items():
            if mr.status not in allowed_statuses:
                continue
            val = mr.rule.resolve(ctx_t, recs_t)
            if val is not None:
                if freeze:
                    shadow_preds[rid] = val
                if mr.status == "active":
                    active_votes.append((rid, val))

        chosen_val, chosen_rid = self._arbitrate_active(active_votes)
        if (
            chosen_rid is not None
            and baseline is not None
            and baseline_confidence is not None
        ):
            mr_chosen = self.rules[chosen_rid]
            if mr_chosen.conservative_precision < float(baseline_confidence) + self.cfg.confidence_margin:
                chosen_val, chosen_rid = None, None
        formal_pred = chosen_val if chosen_val is not None else baseline
        idx = self.fact_clock
        receipt = FrozenSymbolicForecast(
            fact_index=idx,
            fact_ref=FactRef(self.ledger.stream, idx),
            context=ctx_t,
            records=recs_t,
            baseline_pred=baseline,
            formal_pred=formal_pred,
            chosen_rule_id=chosen_rid,
            shadow_preds=MappingProxyType(shadow_preds),
        )
        if freeze:
            self._pending = receipt
            self.total_cost_spent += self.cfg.eval_cost * max(len(shadow_preds), 1)
        return receipt

    def _propose_multi_guard_rules(
        self,
        context: Tuple[Hashable, ...],
        records: Tuple[Tuple[Hashable, ...], ...],
        actual: Hashable,
    ) -> List[SymbolicPointerRule]:
        """Rarity-first multi-guard pointer induction (eliminates 1-guard ceiling & beam starvation!)."""
        n_ctx = len(context)
        if n_ctx == 0 or not records:
            return []

        # Index token occurrences across records for fast rarity-first ordering
        occ_by_tok: Dict[Hashable, List[Tuple[int, int]]] = defaultdict(list)
        for ri, rec in enumerate(records):
            for pos, tok in enumerate(rec):
                occ_by_tok[tok].append((ri, pos))

        if actual not in occ_by_tok:
            return []

        # Rank query offsets by RARITY (fewest occurrences in records FIRST -> anti-starvation!)
        anchor_cands: List[Tuple[int, int, Hashable]] = []
        for q_off in range(-1, -n_ctx - 1, -1):
            tok = context[n_ctx + q_off]
            occs = occ_by_tok.get(tok)
            if occs:
                anchor_cands.append((len(occs), abs(q_off), q_off))
        anchor_cands.sort()

        proposed: List[SymbolicPointerRule] = []
        seen: set[SymbolicPointerRule] = set()

        for _, _, q_off in anchor_cands:
            if len(proposed) >= self.cfg.max_proposals_per_study:
                break
            anchor = context[n_ctx + q_off]
            for ri, apos in occ_by_tok[anchor]:
                rec = records[ri]
                rlen = len(rec)
                for tpos, val in enumerate(rec):
                    if val != actual or tpos == apos:
                        continue
                    moff = tpos - apos
                    # Collect ALL shared context tokens in this same record (potential guards!)
                    shared_guards: List[Tuple[int, int, int]] = []  # (rarity, dist, (gq, gd))
                    for gq in range(-1, -n_ctx - 1, -1):
                        if gq == q_off:
                            continue
                        gtok = context[n_ctx + gq]
                        for gpos, rtok in enumerate(rec):
                            if gpos in (apos, tpos) or rtok != gtok:
                                continue
                            gd = gpos - apos
                            # Prefer nearby guards (like contiguous multi-char suffixes) and rarer tokens
                            shared_guards.append((abs(gd), len(occ_by_tok[gtok]), gq, gd))
                    shared_guards.sort()

                    # Build progressively stronger guard sets: 0, 1, 2, ..., max_guards!
                    # Always emit the minimal resolving rule AND higher-specificity multi-guard rules (up to max_guards)
                    cur_guards: List[Tuple[int, int]] = []
                    used_gq: set[int] = set()
                    # Check 0-guard first
                    r0 = SymbolicPointerRule(q_off, moff, ())
                    if r0 not in seen and r0.resolve(context, records) == actual:
                        seen.add(r0)
                        proposed.append(r0)
                    for _, _, gq, gd in shared_guards:
                        if gq in used_gq:
                            continue
                        used_gq.add(gq)
                        cur_guards.append((gq, gd))
                        if len(cur_guards) > self.cfg.max_guards:
                            break
                        rg = SymbolicPointerRule(q_off, moff, tuple(sorted(cur_guards)))
                        if rg not in seen and rg.resolve(context, records) == actual:
                            seen.add(rg)
                            proposed.append(rg)
                            if len(proposed) >= self.cfg.max_proposals_per_study:
                                break
                    if len(proposed) >= self.cfg.max_proposals_per_study:
                        break
                if len(proposed) >= self.cfg.max_proposals_per_study:
                    break
        return proposed

    def _exec_wake_archive(
        self, fact_index: int, archived: Mapping[str, ManagedSymbolicRule]
    ) -> Tuple[Dict[str, Any], float, Optional[OperationRef]]:
        """Low-cost archive scan: wake archived symbolic rules that accurately solve recent frames."""
        self._steps_since_wake = 0
        cost = self.cfg.wake_cost
        self.total_cost_spent += cost
        rec = self.ledger.record(fact_index, "wake", "wake_archive", cost=cost, is_growth_origin=True)
        if not archived or len(self._short_term) < 3:
            return {"ran": True, "woken": []}, -cost, rec.ref

        recent = self._short_term[-12:]
        best_rid: Optional[str] = None
        best_score: float = 0.0
        for rid, mr in archived.items():
            hits = fires = wins_vs_base = 0
            for ctx, recs, act, bp in recent:
                p = mr.rule.resolve(ctx, recs)
                if p is not None:
                    fires += 1
                    if p == act:
                        hits += 1
                        if bp != act:
                            wins_vs_base += 1
            if fires >= 3 and (hits / fires) >= self.cfg.min_precision and wins_vs_base >= 2:
                sc = (hits / fires) * wins_vs_base
                if sc > best_score:
                    best_score = sc
                    best_rid = rid

        if best_rid is not None:
            mr = archived[best_rid]
            if not mr.shadow_verified:
                mr.restart_shadow()
                self._enforce_capacity(exclude={best_rid})
                return {"ran": True, "woken": []}, -cost, rec.ref
            mr.status = "active"
            mr.recent_acc_ema = 0.9
            self.total_wakes += 1
            self._stagnation_steps = 0
            demoted = self._enforce_capacity(exclude={best_rid})
            return {"ran": True, "woken": [best_rid], "demoted": demoted}, 0.30 - cost, rec.ref
        return {"ran": True, "woken": []}, -cost, rec.ref

    def _exec_study(
        self,
        fact_index: int,
        context: Tuple[Hashable, ...],
        records: Tuple[Tuple[Hashable, ...], ...],
        actual: Hashable,
    ) -> Tuple[Dict[str, Any], float, Optional[OperationRef]]:
        self.total_studies += 1
        cost = self.cfg.study_cost
        self.total_cost_spent += cost
        rec = self.ledger.record(fact_index, "study", "study", cost=cost, is_growth_origin=True)
        cands = self._propose_multi_guard_rules(context, records, actual)
        added: List[str] = []
        for rule in cands:
            if rule in self._rule_to_id:
                existing = self.rules[self._rule_to_id[rule]]
                # Only re-shadow archived rules that did NOT fail long-run live precision (no amnesia!)
                if existing.status == "archived" and not (
                    existing.live_uses >= 15 and (existing.live_hits / existing.live_uses) < self.cfg.min_precision * 0.90
                ):
                    existing.restart_shadow()
                continue
            rid = f"SR{self._next_rule_id:04d}"
            self._next_rule_id += 1
            mr = ManagedSymbolicRule(rule_id=rid, rule=rule, origin_ref=rec.ref, status="shadow")
            self.rules[rid] = mr
            self._rule_to_id[rule] = rid
            added.append(rid)
        if cands:
            # Count re-shadowed rules too. Repeated proposals retain evidence from prior trials.
            self._enforce_capacity(exclude={self._rule_to_id[rule] for rule in cands})
            added = [rid for rid in added if rid in self.rules]
        if not added:
            self._stagnation_steps += 1
        return {"ran": True, "proposed": len(cands), "added": added}, -cost, rec.ref

    def settle(self, receipt: FrozenSymbolicForecast, actual: Hashable) -> Dict[str, Any]:
        """Settle frozen symbolic forecast, update shadow gates, route royalties, and dispatch next instruction."""
        if self._pending is None or receipt is not self._pending:
            raise RuntimeError("F1 violation: symbolic settlement does not match pending forecast")

        base_ok = (receipt.baseline_pred == actual)
        formal_ok = (receipt.formal_pred == actual)
        net_gain = float(int(formal_ok) - int(base_ok))

        self._short_term.append((receipt.context, receipt.records, actual, receipt.baseline_pred))
        if len(self._short_term) > self._max_short_term:
            self._short_term = self._short_term[-self._max_short_term :]
        self._steps_since_wake += 1

        # 1. Update shadow & active rule evidence (Kernel F4)
        promoted: List[str] = []
        demoted: List[str] = []
        for rid, pred_val in receipt.shadow_preds.items():
            mr = self.rules.get(rid)
            if mr is None:
                continue
            hit = int(pred_val == actual)
            imp = hit - int(base_ok)
            mr.recent_acc_ema = 0.80 * mr.recent_acc_ema + 0.20 * float(hit)
            if mr.status == "shadow":
                mr.shadow_trials += 1
                mr.shadow_hits += hit
                mr.shadow_improvements += imp
                req_trials = self.cfg.min_shadow_trials * (
                    self.cfg.low_guard_trial_mult if len(mr.rule.guards) <= 1 else 1
                )
                if mr.shadow_trials >= req_trials:
                    if mr.shadow_precision >= self.cfg.min_precision and mr.shadow_improvements > 0:
                        mr.shadow_verified = True
                        mr.status = "active"
                        promoted.append(rid)
                    elif mr.shadow_precision < self.cfg.min_precision * 0.75:
                        mr.status = "archived"
                        demoted.append(rid)
                elif mr.shadow_trials >= 6 and mr.shadow_precision < self.cfg.min_precision * 0.60:
                    mr.status = "archived"
                    demoted.append(rid)
            elif mr.status == "active" and (
                (mr.live_uses >= 3 and mr.recent_acc_ema < self.cfg.min_precision * 0.75)
                or (mr.live_uses >= 15 and (mr.live_hits / mr.live_uses) < self.cfg.min_precision * 0.90)
            ):
                mr.status = "archived"
                demoted.append(rid)
                # v3.4 Online Coarse-to-Fine Refinement: before abandoning a partially accurate coarse rule,
                # contrast its Hits vs Misses in short-term memory to spawn refined multi-guard children!
                if len(mr.rule.guards) < self.cfg.max_guards and len(self._short_term) >= 8:
                    from .bridge import SymbolicBidirectionalBridge

                    frames_3 = [(c, r, a) for c, r, a, _ in self._short_term[-32:]]
                    refined_cands = SymbolicBidirectionalBridge.refine_coarse_rule(mr.rule, frames_3, max_refined=3)
                    for rrule in refined_cands:
                        if rrule not in self._rule_to_id:
                            nrid = f"SR{self._next_rule_id:04d}"
                            self._next_rule_id += 1
                            self.rules[nrid] = ManagedSymbolicRule(
                                rule_id=nrid, rule=rrule, origin_ref=mr.origin_ref, status="shadow"
                            )
                            self._rule_to_id[rrule] = nrid

        # 2. Credit live execution & route cross-round Royalty Credit!
        royalties: List[Tuple[OperationRef, float]] = []
        if receipt.chosen_rule_id is not None and receipt.chosen_rule_id in self.rules:
            mr = self.rules[receipt.chosen_rule_id]
            mr.live_uses += 1
            if formal_ok:
                mr.live_hits += 1
            mr.live_net_gain += net_gain - self.cfg.eval_cost
            use_rec = self.ledger.record(
                receipt.fact_index,
                "exec",
                "apply_symbolic",
                parents=(mr.origin_ref,),
                target=mr.rule_id,
                cost=self.cfg.eval_cost,
            )
            if net_gain > 0.0:
                royalties = self.ledger.credit_royalty(use_rec.ref, receipt.fact_ref, net_gain)
                self.processor.apply_royalties(royalties)
                self._stagnation_steps = 0

        # Trim after credit so even an evicted rule receives feedback for its last prediction.
        if promoted or demoted:
            demoted.extend(self._enforce_capacity(exclude=set(promoted)))
            promoted = [rid for rid in promoted if rid in self.rules and self.rules[rid].status == "active"]

        if demoted:
            self._stagnation_steps = 0
            for ck in list(self.processor.ctx_counts.keys()):
                if ck[0] and not ck[2]:
                    self.processor.ctx_counts[ck][INSTR_WAKE] = 0
                    self.processor.ctx_counts[ck][INSTR_STUDY] = 0

        # 3. ExperienceProcessor Dispatch over {NOOP_STOP, WAKE_ARCHIVE, STUDY}
        failed = not formal_ok
        # A wake on this same fact must not undo the gate's capacity decision.
        wake_candidates = self.archived_rules()
        has_archive = bool(wake_candidates)
        for rid in demoted:
            wake_candidates.pop(rid, None)
        stagnant = self._stagnation_steps >= self.cfg.stagnation_threshold
        can_wake = (
            bool(wake_candidates) and self.cfg.max_active_rules > 0 and self.cfg.enable_archive_wake
            and self._steps_since_wake >= self.cfg.wake_cooldown
        )

        ctx_key = (failed, has_archive, stagnant)
        legal: List[str] = [INSTR_NOOP]
        if failed and can_wake:
            legal.append(INSTR_WAKE)
        if failed:
            legal.append(INSTR_STUDY)

        if self.cfg.enable_experience_dispatch:
            chosen_instr = self.processor.choose(ctx_key, legal)
            if chosen_instr == INSTR_NOOP and failed and can_wake and self._steps_since_wake >= 15:
                chosen_instr = INSTR_WAKE
                self.processor.dispatch_counts[INSTR_WAKE] += 1
        else:
            chosen_instr = INSTR_STUDY if INSTR_STUDY in legal else INSTR_NOOP

        proc_out: Dict[str, Any] = {"instruction": chosen_instr}
        if chosen_instr == INSTR_WAKE:
            det, imm, oref = self._exec_wake_archive(receipt.fact_index, wake_candidates)
            if det["woken"]:
                demoted.extend(det.pop("demoted"))
                promoted = [rid for rid in promoted if rid not in demoted]
            self.processor.record_execution(ctx_key, chosen_instr, imm, origin_ref=oref)
            proc_out.update(det)
        elif chosen_instr == INSTR_STUDY:
            det, imm, oref = self._exec_study(receipt.fact_index, receipt.context, receipt.records, actual)
            self.processor.record_execution(ctx_key, chosen_instr, imm, origin_ref=oref)
            proc_out.update(det)

        self._pending = None
        self.fact_clock += 1
        return {
            "fact_index": receipt.fact_index,
            "base_ok": base_ok,
            "formal_ok": formal_ok,
            "promoted": promoted,
            "demoted": demoted,
            "royalties": [(str(r), round(v, 4)) for r, v in royalties],
            "processor": proc_out,
        }
