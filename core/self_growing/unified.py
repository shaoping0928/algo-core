"""v3.5 Unified Hybrid Cognitive Substrate: Continuous Numeric + Discrete Symbolic in ONE Runtime.

Unifies continuous numeric expression growth (``SelfGrowingRuntime`` + ``BidirectionalFrontierBridge`` +
``CooccurrenceGraph``) with discrete symbolic condition partitioning in a single shared
``UnifiedNodeStore``, ``ImmutableKernel`` (F1-F5), and ``ExperienceProcessor``.

Key capability unlocked:
  - **Cross-Modal Piece-Wise Law Induction** (``ConditionalBoundExpression``):
    When no single continuous expression explains a hybrid environment (e.g., discrete mode/context
    symbols switch between distinct nonlinear numeric laws), the runtime extracts the highest-
    separation discrete symbol condition ``(sym_key == sym_val)`` from short-term memory and runs
    the continuous bidirectional bridge on each symbolic branch — strictly verified on unseen
    holdout + live shadow trials under Kernel F1-F5!
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.arch.provenance import FactRef, OperationRef

from .bridge import AssociativeIndex, BidirectionalFrontierBridge
from .kernel import FrozenForecast, ImmutableKernel, KernelConfig
from .nodes import UnifiedNodeStore
from .operators import AtomicOp, ExprNode, default_atomic_seed
from .runtime import (
    INSTR_NOOP,
    INSTR_STUDY,
    INSTR_WAKE,
    ExperienceProcessor,
    GrowthConfig,
)


@dataclass
class ConditionalBoundExpression:
    """Cross-modal rule: if ``obs_sym[sym_key] == sym_val`` use ``expr_true`` else ``expr_false``."""

    rule_id: str
    sym_key: Optional[str]  # None => unconditional global continuous expression
    sym_val: Optional[Hashable]
    expr_true: ExprNode
    expr_false: Optional[ExprNode]
    origin_ref: OperationRef
    status: str = "shadow"  # "shadow" | "active" | "archived"
    shadow_trials: int = 0
    shadow_gain_sum: float = 0.0
    live_uses: int = 0
    live_net_gain: float = 0.0
    recent_err_ema: float = 0.0

    @property
    def mean_shadow_gain(self) -> float:
        return self.shadow_gain_sum / max(self.shadow_trials, 1)

    @property
    def selection_score(self) -> float:
        return -self.recent_err_ema + 0.05 * self.mean_shadow_gain

    def eval_one(
        self,
        node_map: Mapping[str, float],
        obs_sym: Mapping[str, Hashable],
        *,
        atomics: Mapping[str, AtomicOp],
        lifted_ops: Mapping[str, Any],
    ) -> Optional[float]:
        if self.sym_key is None:
            return self.expr_true.eval_dict(node_map, atomic_ops=atomics, lifted_ops=lifted_ops)
        if obs_sym.get(self.sym_key) == self.sym_val:
            return self.expr_true.eval_dict(node_map, atomic_ops=atomics, lifted_ops=lifted_ops)
        if self.expr_false is not None:
            return self.expr_false.eval_dict(node_map, atomic_ops=atomics, lifted_ops=lifted_ops)
        return None

    def eval_batch(
        self,
        mat: Mapping[str, np.ndarray],
        sym_frames: Sequence[Mapping[str, Hashable]],
        *,
        atomics: Mapping[str, AtomicOp],
        lifted_ops: Mapping[str, Any],
    ) -> Optional[np.ndarray]:
        p_t = self.expr_true.eval_batch(mat, atomic_ops=atomics, lifted_ops=lifted_ops)
        if p_t is None:
            return None
        if self.sym_key is None:
            return p_t
        if self.expr_false is None:
            return None
        p_f = self.expr_false.eval_batch(mat, atomic_ops=atomics, lifted_ops=lifted_ops)
        if p_f is None:
            return None
        mask = np.asarray([fr.get(self.sym_key) == self.sym_val for fr in sym_frames], dtype=bool)
        return np.where(mask, p_t, p_f)

    def format(self) -> str:
        if self.sym_key is None:
            return self.expr_true.format()
        ef = self.expr_false.format() if self.expr_false is not None else "baseline"
        return f"if({self.sym_key}=={self.sym_val!r} ? {self.expr_true.format()} : {ef})"


@dataclass(frozen=True, slots=True)
class FrozenHybridForecast:
    """Immutable pre-fact hybrid receipt (Kernel F1)."""

    kernel_receipt: FrozenForecast
    obs_sym: Mapping[str, Hashable]
    chosen_hybrid_id: Optional[str]
    hybrid_shadow_preds: Mapping[str, float]
    formal_pred: float


class UnifiedHybridRuntime:
    """Single Cognitive Runtime unifying continuous numeric & discrete symbolic observations."""

    def __init__(
        self,
        num_names: Sequence[str],
        *,
        kernel_config: KernelConfig | None = None,
        growth_config: GrowthConfig | None = None,
        stream: str = "unified_hybrid",
    ) -> None:
        kcfg = kernel_config if kernel_config is not None else KernelConfig()
        self.gcfg = growth_config if growth_config is not None else GrowthConfig(enable_bidirectional_bridge=True)
        self.store = UnifiedNodeStore(
            num_names,
            max_short_term=max(self.gcfg.history_window * 2, 160),
            max_active_ops=kcfg.max_active_ops,
            max_archived_ops=kcfg.max_archived_ops,
            max_active_exprs=kcfg.max_active_exprs,
        )
        self.kernel = ImmutableKernel(self.store, config=kcfg, stream=stream)
        self.processor = ExperienceProcessor(min_ctx_trials=self.gcfg.min_ctx_trials)
        self.atomics: Dict[str, AtomicOp] = default_atomic_seed()
        self.assoc_index = AssociativeIndex()
        self.bridge = BidirectionalFrontierBridge(associative_index=self.assoc_index)

        # Parallel discrete symbol memory aligned 1-to-1 with UnifiedNodeStore.short_term frames
        self._pending: Optional[FrozenHybridForecast] = None
        self._sym_history: List[Tuple[int, Dict[str, Hashable]]] = []
        self.hybrid_rules: Dict[str, ConditionalBoundExpression] = {}
        self._rule_sigs: Dict[Tuple[Any, ...], str] = {}
        self._next_rule_id: int = 1

        self._stagnation_steps: int = 0
        self._steps_since_study: int = 999
        self._last_surprise: float = 0.0
        self.total_studies: int = 0
        self.total_search_trials: int = 0

    def active_hybrid_rules(self) -> Dict[str, ConditionalBoundExpression]:
        return {k: v for k, v in self.hybrid_rules.items() if v.status == "active"}

    def predict(
        self,
        obs_num: Mapping[str, float] | Sequence[float],
        obs_sym: Optional[Mapping[str, Hashable]] = None,
    ) -> FrozenHybridForecast:
        """Freeze formal + shadow hybrid predictions BEFORE observing ``actual_y`` (Kernel F1)."""
        self.kernel.ensure_ready()
        sym_dict: Dict[str, Hashable] = dict(obs_sym) if obs_sym else {}
        sm_in = {
            "sm.surprise": self._last_surprise,
            "sm.stagnation": float(self._stagnation_steps),
            "sm.study_roi": self.kernel.ledger.growth_kind_net_roi("study"),
        }
        state, node_map, _ = self.store.encode_working(obs_num, sm_overrides=sm_in)
        obs_vec = state.as_array()
        base_pred = self.kernel.predict_v2_baseline(obs_vec)

        lifted_all = self.store.op_pool.operators
        h_shadows: Dict[str, float] = {}
        best_active_id: Optional[str] = None
        best_active_pred: Optional[float] = None
        best_active_score: float = -1e18
        eval_cost = 0.0

        for rid, hrule in self.hybrid_rules.items():
            if hrule.status not in ("shadow", "active"):
                continue
            val = hrule.eval_one(node_map, sym_dict, atomics=self.atomics, lifted_ops=lifted_all)
            eval_cost += self.kernel.config.eval_cost
            if val is None or not isfinite(val):
                continue
            h_shadows[rid] = float(val)
            if hrule.status == "active":
                score = hrule.selection_score
                if score > best_active_score:
                    best_active_score = score
                    best_active_id = rid
                    best_active_pred = float(val)

        formal_pred = best_active_pred if best_active_pred is not None else base_pred
        k_receipt = self.kernel.freeze_forecast(
            obs_vec=obs_vec,
            node_map=node_map,
            formal_pred=formal_pred,
            chosen_source=best_active_id if best_active_id is not None else "v2_ridge",
            chosen_expr_id=None,
            shadow_preds={},
            eval_cost_spent=eval_cost,
            origin_ref=self.hybrid_rules[best_active_id].origin_ref if best_active_id is not None else None,
        )
        receipt = FrozenHybridForecast(
            kernel_receipt=k_receipt,
            obs_sym=MappingProxyType(sym_dict),
            chosen_hybrid_id=best_active_id,
            hybrid_shadow_preds=MappingProxyType(h_shadows),
            formal_pred=formal_pred,
        )
        self._pending = receipt
        return receipt

    def _recent_hybrid_batch(
        self, window: int
    ) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Hashable]], np.ndarray, np.ndarray]:
        mat, y, base = self.store.recent_batch(window, post_shift_only=True)
        n = len(y)
        syms = [s for _, s in self._sym_history[-n:]]
        return mat, syms, y, base

    def _rank_numeric_features(self, mat_tr: Dict[str, np.ndarray], y_tr: np.ndarray, k: int) -> List[str]:
        res = y_tr - float(np.mean(y_tr))
        r_std = float(np.std(res)) + 1e-8
        abs_r = np.abs(res)
        ar_std = float(np.std(abs_r)) + 1e-8
        scored: List[Tuple[float, str]] = []
        for nm, col in mat_tr.items():
            cs = float(np.std(col))
            if cs < 1e-8:
                scored.append((0.0, nm))
                continue
            c1 = abs(float(np.mean((col - col.mean()) * res)) / (cs * r_std))
            sq = col * col
            c2 = abs(float(np.mean((sq - sq.mean()) * res)) / ((float(np.std(sq)) + 1e-8) * r_std))
            ac = np.abs(col)
            c3 = abs(float(np.mean((ac - ac.mean()) * (abs_r - abs_r.mean()))) / ((float(np.std(ac)) + 1e-8) * ar_std))
            sal = (
                0.12 * self.store.cooccurrence.node_salience_score(self.store.name_to_idx[nm])
                if self.store.cooccurrence.is_confident()
                else 0.0
            )
            scored.append((max(c1, c2, c3) + sal, nm))
        scored.sort(key=lambda x: -x[0])
        return [nm for _, nm in scored[: min(k, len(scored))]]

    def _rank_symbolic_splits(
        self,
        mat_tr: Dict[str, np.ndarray],
        sym_tr: Sequence[Mapping[str, Hashable]],
        y_tr: np.ndarray,
        *,
        min_side: int = 10,
        max_splits: int = 4,
    ) -> List[Tuple[str, Hashable]]:
        """Rank candidate discrete symbol splits (sym_key == sym_val) by cross-modal signal separation."""
        n = len(y_tr)
        if n < 2 * min_side or not sym_tr:
            return []
        keys: List[str] = sorted({k for fr in sym_tr for k in fr.keys()})
        total_var = float(np.var(y_tr)) + 1e-8
        num_cols = list(mat_tr.values())[: min(10, len(mat_tr))]

        scored: List[Tuple[float, str, Hashable]] = []
        seen_masks: set[Tuple[bool, ...]] = set()
        for key in keys:
            vals = sorted({fr.get(key) for fr in sym_tr if key in fr}, key=repr)
            for val in vals:
                mask = np.asarray([fr.get(key) == val for fr in sym_tr], dtype=bool)
                n_t = int(np.sum(mask))
                n_f = n - n_t
                if n_t < min_side or n_f < min_side:
                    continue
                mkey = tuple(bool(b) for b in mask)
                if mkey in seen_masks or tuple(not b for b in mask) in seen_masks:
                    continue
                seen_masks.add(mkey)
                yt, yf = y_tr[mask], y_tr[~mask]
                # 1. Variance reduction (mean/scale regime separation)
                var_red = max(0.0, (total_var - ((n_t / n) * float(np.var(yt)) + (n_f / n) * float(np.var(yf)))) / total_var)
                # 2. Cross-modal correlation divergence (different numeric laws in the two branches!)
                corr_div = 0.0
                for col in num_cols:
                    ct = col[mask]
                    cf = col[~mask]
                    st, sf = float(np.std(ct)), float(np.std(cf))
                    syt, syf = float(np.std(yt)), float(np.std(yf))
                    if st > 1e-8 and syt > 1e-8 and sf > 1e-8 and syf > 1e-8:
                        rt = float(np.mean((ct - ct.mean()) * (yt - yt.mean()))) / (st * syt)
                        rf = float(np.mean((cf - cf.mean()) * (yf - yf.mean()))) / (sf * syf)
                        # Also check quadratic divergence (e.g. x*y vs sq(z))
                        sqt, sqf = ct * ct, cf * cf
                        rqt = float(np.mean((sqt - sqt.mean()) * (yt - yt.mean()))) / ((float(np.std(sqt)) + 1e-8) * syt)
                        rqf = float(np.mean((sqf - sqf.mean()) * (yf - yf.mean()))) / ((float(np.std(sqf)) + 1e-8) * syf)
                        corr_div = max(corr_div, abs(rt - rf), abs(rqt - rqf))
                scored.append((var_red + 0.8 * corr_div, key, val))

        scored.sort(key=lambda x: -x[0])
        return [(k, v) for _, k, v in scored[:max_splits]]

    def _exec_study(self, fact_index: int) -> Tuple[Dict[str, Any], float, Optional[OperationRef]]:
        """Unified STUDY: try global continuous bridge first, then cross-modal discrete-branch induction."""
        regime_len = self.store.current_regime_len()
        if regime_len < self.gcfg.min_facts_to_study:
            return {"ran": False, "reason": "insufficient_facts"}, 0.0, None

        self.total_studies += 1
        self._steps_since_study = 0
        mat_all, sym_all, y_all, b_all = self._recent_hybrid_batch(self.gcfg.history_window)
        win = len(y_all)
        split = max(int(0.75 * win), 12)
        if win - split < 4:
            return {"ran": False, "reason": "holdout_too_small"}, 0.0, None

        mat_tr = {nm: arr[:split] for nm, arr in mat_all.items()}
        mat_va = {nm: arr[split:] for nm, arr in mat_all.items()}
        sym_tr, sym_va = sym_all[:split], sym_all[split:]
        y_tr, y_va = y_all[:split], y_all[split:]
        b_va = b_all[split:]

        base_va_mae = float(np.mean(np.abs(y_va - b_va)))
        const_va_mae = float(np.mean(np.abs(y_va - float(np.mean(y_tr)))))
        ref_va_mae = min(base_va_mae, const_va_mae)

        budget = self.kernel.config.max_search_trials
        trials_used = 0
        top_names = self._rank_numeric_features(mat_tr, y_tr, self.gcfg.top_k_operands)

        # 1. Global continuous bridge attempt
        g_budget = budget // 2 if any(sym_tr) else budget
        gres = self.bridge.solve(
            mat_tr,
            y_tr,
            mat_va,
            y_va,
            b_va,
            top_names,
            lifted_ops=self.store.op_pool.operators,
            cooccurrence=self.store.cooccurrence,
            budget_trials=g_budget,
        )
        trials_used += gres.trials_used

        best_cand: Optional[ConditionalBoundExpression] = None
        best_va_mae: float = ref_va_mae
        if gres.best_expr is not None and gres.best_val_mae < best_va_mae:
            best_va_mae = gres.best_val_mae
            best_cand = ConditionalBoundExpression(
                rule_id="",
                sym_key=None,
                sym_val=None,
                expr_true=gres.best_expr,
                expr_false=None,
                origin_ref=OperationRef(FactRef(self.kernel.ledger.stream, fact_index), "study", 0),
            )

        # 2. Cross-Modal Symbolic Branching (if global law is not yet exact and discrete symbols exist!)
        global_rel_gain = (ref_va_mae - best_va_mae) / max(ref_va_mae, 1e-8)
        if global_rel_gain < 0.85 and any(sym_tr) and trials_used < budget:
            splits = self._rank_symbolic_splits(mat_tr, sym_tr, y_tr, min_side=10, max_splits=3)
            per_split_budget = max((budget - trials_used) // max(len(splits) * 2, 1), 24)
            for skey, sval in splits:
                if trials_used >= budget:
                    break
                mask_tr = np.asarray([fr.get(skey) == sval for fr in sym_tr], dtype=bool)
                mask_va = np.asarray([fr.get(skey) == sval for fr in sym_va], dtype=bool)
                if int(np.sum(mask_va)) < 2 or int(np.sum(~mask_va)) < 2:
                    continue

                def _solve_branch(m_tr: np.ndarray, m_va: np.ndarray) -> Tuple[Optional[ExprNode], int]:
                    bm_tr = {nm: arr[m_tr] for nm, arr in mat_tr.items()}
                    bm_va = {nm: arr[m_va] for nm, arr in mat_va.items()}
                    by_tr, by_va = y_tr[m_tr], y_va[m_va]
                    bb_va = b_va[m_va]
                    bnames = self._rank_numeric_features(bm_tr, by_tr, self.gcfg.top_k_operands)
                    bres = self.bridge.solve(
                        bm_tr,
                        by_tr,
                        bm_va,
                        by_va,
                        bb_va,
                        bnames,
                        lifted_ops=self.store.op_pool.operators,
                        budget_trials=per_split_budget,
                    )
                    return bres.best_expr, bres.trials_used

                ex_t, u_t = _solve_branch(mask_tr, mask_va)
                trials_used += u_t
                ex_f, u_f = _solve_branch(~mask_tr, ~mask_va)
                trials_used += u_f
                if ex_t is None or ex_f is None:
                    continue

                cand = ConditionalBoundExpression(
                    rule_id="",
                    sym_key=skey,
                    sym_val=sval,
                    expr_true=ex_t,
                    expr_false=ex_f,
                    origin_ref=OperationRef(FactRef(self.kernel.ledger.stream, fact_index), "study", 0),
                )
                p_va = cand.eval_batch(mat_va, sym_va, atomics=self.atomics, lifted_ops=self.store.op_pool.operators)
                if p_va is None:
                    continue
                va_mae = float(np.mean(np.abs(y_va - p_va)))
                if va_mae + 1e-6 < best_va_mae:
                    best_va_mae = va_mae
                    best_cand = cand
                    if va_mae < 1e-4:
                        break

        self.total_search_trials += trials_used
        study_cost = trials_used * self.kernel.config.trial_cost
        self.kernel.total_cost_spent += study_cost
        study_rec = self.kernel.ledger.record(
            fact_index, "study", "hybrid_study", cost=study_cost, reason=f"trials={trials_used}", is_growth_origin=True
        )

        rel_gain = (ref_va_mae - best_va_mae) / max(ref_va_mae, 1e-8)
        if best_cand is None or rel_gain < self.gcfg.min_holdout_rel_gain:
            self._stagnation_steps += 1
            return {"ran": True, "trials": trials_used, "installed": None, "va_rel_gain": round(rel_gain, 4)}, -study_cost, study_rec.ref

        sig = (
            best_cand.sym_key,
            best_cand.sym_val,
            best_cand.expr_true.canonical_key(),
            best_cand.expr_false.canonical_key() if best_cand.expr_false is not None else None,
        )
        if sig in self._rule_sigs:
            return {"ran": True, "trials": trials_used, "installed": self._rule_sigs[sig], "va_rel_gain": round(rel_gain, 4)}, -study_cost, study_rec.ref

        rid = f"H{self._next_rule_id:04d}"
        self._next_rule_id += 1
        best_cand.rule_id = rid
        best_cand.origin_ref = study_rec.ref
        self.hybrid_rules[rid] = best_cand
        self._rule_sigs[sig] = rid
        return {
            "ran": True,
            "trials": trials_used,
            "installed": rid,
            "expr": best_cand.format(),
            "va_rel_gain": round(rel_gain, 4),
        }, -study_cost, study_rec.ref

    def settle(self, receipt: FrozenHybridForecast, actual_y: float) -> Dict[str, Any]:
        """Settle frozen hybrid forecast, run shadow gate, route royalties, and dispatch next instruction."""
        if self._pending is None or receipt is not self._pending:
            raise RuntimeError("F1 violation: hybrid settlement does not match pending forecast")
        report = self.kernel.commit_fact(receipt.kernel_receipt, actual_y)
        self._pending = None
        self._sym_history.append((receipt.kernel_receipt.fact_index, dict(receipt.obs_sym)))
        if len(self._sym_history) > self.store.max_short_term:
            self._sym_history = self._sym_history[-self.store.max_short_term :]

        base_err = abs(float(actual_y) - float(receipt.kernel_receipt.baseline_pred))
        cur_err = float(report["formal_err"])
        self._last_surprise = cur_err
        self._steps_since_study += 1

        # 1. Update hybrid shadow & active rules (Kernel F4)
        promoted: List[str] = []
        demoted: List[str] = []
        for rid, pred_val in receipt.hybrid_shadow_preds.items():
            hrule = self.hybrid_rules.get(rid)
            if hrule is None:
                continue
            err = abs(actual_y - pred_val)
            gain = base_err - err
            hrule.recent_err_ema = 0.75 * hrule.recent_err_ema + 0.25 * err if (hrule.shadow_trials + hrule.live_uses) > 0 else err
            if hrule.status == "shadow":
                hrule.shadow_trials += 1
                hrule.shadow_gain_sum += gain
                if hrule.shadow_trials >= self.kernel.config.min_shadow_trials:
                    if hrule.mean_shadow_gain > self.kernel.config.min_shadow_mae_gain:
                        hrule.status = "active"
                        promoted.append(rid)
                    elif hrule.mean_shadow_gain < 0.0:
                        hrule.status = "archived"
                        demoted.append(rid)
            elif hrule.status == "active" and hrule.live_uses >= 5 and err > max(base_err * 1.25, 0.35):
                hrule.status = "archived"
                demoted.append(rid)

        if promoted:
            overflow = self.store.expression_overflow(
                {rid: (rule.selection_score, rule.live_net_gain) for rid, rule in self.active_hybrid_rules().items()},
                preferred=set(promoted),
            )
            for rid in overflow:
                self.hybrid_rules[rid].status = "archived"
            report["capacity_demoted"] = overflow
            demoted.extend(overflow)
            promoted = [rid for rid in promoted if self.hybrid_rules[rid].status == "active"]

        # 2. Credit live execution & cross-round Royalty Credit (Kernel F3)
        royalties: List[Tuple[OperationRef, float]] = []
        if receipt.chosen_hybrid_id is not None and receipt.chosen_hybrid_id in self.hybrid_rules:
            hrule = self.hybrid_rules[receipt.chosen_hybrid_id]
            hrule.live_uses += 1
            net_gain = base_err - cur_err
            hrule.live_net_gain += net_gain - self.kernel.config.eval_cost
            use_rec = self.kernel.ledger.record(
                receipt.kernel_receipt.fact_index,
                "exec",
                "apply_hybrid",
                parents=(hrule.origin_ref,),
                target=hrule.rule_id,
                cost=self.kernel.config.eval_cost,
            )
            if net_gain > 0.0:
                royalties = self.kernel.ledger.credit_royalty(use_rec.ref, receipt.kernel_receipt.fact_ref, net_gain)
                self.processor.apply_royalties(royalties)
                self._stagnation_steps = 0

        # 3. ExperienceProcessor Dispatch
        high_surprise = cur_err >= self.gcfg.study_surprise_threshold
        regime_len = self.store.current_regime_len()
        evidence_mature = regime_len >= 48
        if regime_len == 48 and high_surprise:
            self._stagnation_steps = 0
        stagnant = self._stagnation_steps >= self.gcfg.stagnation_threshold
        can_study = regime_len >= self.gcfg.min_facts_to_study and self._steps_since_study >= self.gcfg.study_cooldown

        ctx_key = (high_surprise, False, stagnant, evidence_mature)
        legal = [INSTR_NOOP]
        if high_surprise and can_study:
            legal.append(INSTR_STUDY)

        chosen_instr = self.processor.choose(ctx_key, legal)
        proc_out: Dict[str, Any] = {"instruction": chosen_instr, "ctx": ctx_key}
        if chosen_instr == INSTR_STUDY:
            det, imm, oref = self._exec_study(receipt.kernel_receipt.fact_index)
            if det.get("ran"):
                self.processor.record_execution(ctx_key, chosen_instr, imm, origin_ref=oref)
            proc_out.update(det)

        report["promoted"] = promoted
        report["demoted"] = demoted
        report["royalties"] = [(str(r), round(v, 4)) for r, v in royalties]
        report["processor"] = proc_out
        return report
