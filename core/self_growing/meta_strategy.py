"""v3.6 Self-Optimizing Meta-Thinking Runtime & ``RuntimeRoutine`` Folding.

Replaces the monolithic hard-coded ``STUDY`` pipeline with fine-grained, cost-accounted
**Meta-Thinking Instructions** dispatched purely by ``ExperienceProcessor`` using observable
self-monitoring problem-shape features ``sm_ctx`` + real trial cost + cross-round Royalty Credit:

  - ``NOOP_STOP``          : stop exploring (0 cost)
  - ``WAKE_ARCHIVE``       : low-cost scan of archived zero-CE expressions
  - ``META_SHALLOW``       : fast depth-1/2 atomic + LiftedOperator scan
  - ``META_BIDIR_SPLICE``  : Forward ∩ Backward crack-meeting collision (depth 3-4)
  - ``META_LOCAL_REFINE``  : progressive residual refinement with local self-acceptance
  - ``META_SALIENT_SLICE`` : salient zero-crossing extreme-intensity slice filter (non-injective sq/abs)

ZERO hand-coded routing rules ("if nonneg -> salient_slice") exist anywhere in this module!
Instead, ``ExperienceProcessor`` learns empirically which meta-instruction earns positive
net Royalty Credit in each observable problem-shape context ``sm_ctx``, and folds repeatedly
winning strategies into first-class ``RuntimeRoutine`` objects for fast zero-shot reuse on
brand-new unseen tasks.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.arch.provenance import OperationRef

from .bridge import AssociativeIndex, BidirectionalFrontierBridge
from .kernel import BoundExpression, FrozenForecast, ImmutableKernel, KernelConfig
from .nodes import UnifiedNodeStore
from .operators import (
    AtomicOp,
    ExprNode,
    RuntimeRoutine,
    default_atomic_seed,
    lift_expression,
)
from .runtime import (
    INSTR_NOOP,
    INSTR_WAKE,
    ExperienceProcessor,
    GrowthConfig,
)

META_SHALLOW = "META_SHALLOW"
META_BIDIR_SPLICE = "META_BIDIR_SPLICE"
META_LOCAL_REFINE = "META_LOCAL_REFINE"
META_SALIENT_SLICE = "META_SALIENT_SLICE"

ALL_META_THINKING: Tuple[str, ...] = (
    META_SHALLOW,
    META_BIDIR_SPLICE,
    META_LOCAL_REFINE,
    META_SALIENT_SLICE,
)


@dataclass(frozen=True)
class MetaStrategyConfig:
    """Configuration for v3.6 MetaStrategyRuntime."""

    shallow_budget: int = 72
    bidir_budget: int = 36
    refine_budget: int = 56
    salient_budget: int = 16
    min_meta_trials_per_ctx: int = 1
    routine_fold_min_wins: int = 2
    routine_fold_min_royalty: float = 8.0
    strong_d1_corr_threshold: float = 0.65


class MetaKnowledgeBank:
    """Persistent cross-task meta-knowledge (ExperienceProcessor + folded RuntimeRoutines + royalty history)."""

    def __init__(self, min_ctx_trials: int = 1) -> None:
        self.processor = ExperienceProcessor(min_ctx_trials=min_ctx_trials)
        self.routines: Dict[Tuple[Any, ...], RuntimeRoutine] = {}
        self.ctx_instr_royalty: Dict[Tuple[Tuple[Any, ...], str], float] = defaultdict(float)
        self.ctx_instr_wins: Dict[Tuple[Tuple[Any, ...], str], set[OperationRef]] = defaultdict(set)
        self.next_routine_id: int = 1


class MetaStrategyRuntime:
    """Self-Optimizing Meta-Thinking Runtime built directly on UnifiedNodeStore + ImmutableKernel."""

    def __init__(
        self,
        obs_names: Sequence[str],
        *,
        kernel_config: KernelConfig | None = None,
        growth_config: GrowthConfig | None = None,
        meta_config: MetaStrategyConfig | None = None,
        meta_bank: Optional[MetaKnowledgeBank] = None,
        stream: str = "v3_meta",
    ) -> None:
        kcfg = kernel_config if kernel_config is not None else KernelConfig()
        self.gcfg = growth_config if growth_config is not None else GrowthConfig(enable_bidirectional_bridge=True)
        self.mcfg = meta_config if meta_config is not None else MetaStrategyConfig()

        self.store = UnifiedNodeStore(
            obs_names,
            max_short_term=max(self.gcfg.history_window * 2, 128),
            max_active_ops=kcfg.max_active_ops,
            max_archived_ops=kcfg.max_archived_ops,
            max_active_exprs=kcfg.max_active_exprs,
        )
        self.kernel = ImmutableKernel(self.store, config=kcfg, stream=stream)
        self.meta_bank = (
            meta_bank if meta_bank is not None else MetaKnowledgeBank(min_ctx_trials=self.mcfg.min_meta_trials_per_ctx)
        )
        self.processor = self.meta_bank.processor
        self.atomics: Dict[str, AtomicOp] = default_atomic_seed()
        self.assoc_index = AssociativeIndex()
        self.bridge = BidirectionalFrontierBridge(associative_index=self.assoc_index)

        # Folded RuntimeRoutines keyed by observable problem-shape context sm_ctx
        self.routines = self.meta_bank.routines
        self._ctx_instr_royalty = self.meta_bank.ctx_instr_royalty
        self._ctx_instr_wins = self.meta_bank.ctx_instr_wins
        self._origin_meta_ctx: Dict[OperationRef, Tuple[Tuple[Any, ...], str]] = {}
        self._next_expr_id: int = 1
        self._next_op_id: int = 1

        self._stagnation_steps: int = 0
        self._last_surprise: float = 0.0
        self._surprise_ema: float = 0.0
        self._calm_streak: int = 0
        self._steps_since_study: int = 999
        self._steps_since_wake: int = 999
        self.total_search_trials: int = 0
        self.total_meta_calls: int = 0
        self.routine_hits: int = 0

    def predict(self, obs: Mapping[str, float] | Sequence[float]) -> FrozenForecast:
        """Freeze formal + shadow predictions BEFORE observing ``actual_y`` (Kernel F1)."""
        self.kernel.ensure_ready()
        sm_in = {
            "sm.surprise": self._last_surprise,
            "sm.stagnation": float(self._stagnation_steps),
            "sm.active_ops": float(len(self.store.op_pool.active_operators())),
            "sm.archived_ops": float(len(self.store.op_pool.archived_operators())),
        }
        state, node_map, _ = self.store.encode_working(obs, sm_overrides=sm_in)
        obs_vec = state.as_array()
        base_pred = self.kernel.predict_v2_baseline(obs_vec)

        lifted_all = self.store.op_pool.operators
        shadow_preds: Dict[str, float] = {}
        best_active_id: Optional[str] = None
        best_active_pred: Optional[float] = None
        best_active_score: float = -1e18
        eval_cost = 0.0

        for eid, be in self.store.bound_exprs.items():
            if be.status not in ("shadow", "active"):
                continue
            val = be.expr.eval_dict(node_map, atomic_ops=self.atomics, lifted_ops=lifted_all)
            eval_cost += self.kernel.config.eval_cost
            if val is None or not isfinite(val):
                continue
            val = float(be.scale * float(val) + be.bias)
            if not isfinite(val):
                continue
            shadow_preds[eid] = val
            if be.status == "active":
                score = -be.recent_err_ema + 0.05 * be.mean_shadow_gain
                if score > best_active_score:
                    best_active_score = score
                    best_active_id = eid
                    best_active_pred = float(val)

        if best_active_id is not None and best_active_pred is not None:
            formal_pred = best_active_pred
            chosen_src = best_active_id
            chosen_eid: Optional[str] = best_active_id
        else:
            formal_pred = base_pred
            chosen_src = "v2_ridge"
            chosen_eid = None

        return self.kernel.freeze_forecast(
            obs_vec=obs_vec,
            node_map=node_map,
            formal_pred=formal_pred,
            chosen_source=chosen_src,
            chosen_expr_id=chosen_eid,
            shadow_preds=shadow_preds,
            eval_cost_spent=eval_cost,
        )

    def _nominate(self, mat_tr: Dict[str, np.ndarray], y_tr: np.ndarray, b_tr: np.ndarray) -> List[str]:
        res = y_tr - b_tr
        res_std = float(np.std(res)) + 1e-8
        abs_res = np.abs(res)
        abs_std = float(np.std(abs_res)) + 1e-8
        scored: List[Tuple[float, str]] = []
        for nm in self.store.obs_names:
            col = mat_tr[nm]
            cs = float(np.std(col))
            if cs < 1e-8:
                scored.append((0.0, nm))
                continue
            c1 = abs(float(np.mean((col - col.mean()) * (res - res.mean()))) / (cs * res_std))
            sq = col * col
            c2 = abs(float(np.mean((sq - sq.mean()) * (res - res.mean()))) / ((float(np.std(sq)) + 1e-8) * res_std))
            ac = np.abs(col)
            c3 = abs(float(np.mean((ac - ac.mean()) * (abs_res - abs_res.mean()))) / ((float(np.std(ac)) + 1e-8) * abs_std))
            sal = (
                0.15 * self.store.cooccurrence.node_salience_score(self.store.name_to_idx[nm])
                if self.store.cooccurrence.is_confident()
                else 0.0
            )
            scored.append((max(c1, c2, c3) + sal, nm))
        scored.sort(key=lambda x: -x[0])
        return [nm for _, nm in scored[: min(self.gcfg.top_k_operands, len(scored))]]

    def _observe_problem_shape(self, y_tr: np.ndarray, mat_tr: Dict[str, np.ndarray], operands: Sequence[str]) -> Tuple[bool, bool]:
        """Task-agnostic observable self-monitoring shape features: (is_nonneg, has_strong_d1)."""
        is_nonneg = bool(float(np.min(y_tr)) >= -1e-6 and float(np.max(y_tr)) > 1e-4)
        y_std = float(np.std(y_tr)) + 1e-8
        y_c = y_tr - float(np.mean(y_tr))
        max_c = 0.0
        for nm in operands[: min(8, len(operands))]:
            col = mat_tr[nm]
            for vec in (col, col * col):
                vs = float(np.std(vec))
                if vs > 1e-8:
                    c = abs(float(np.mean((vec - vec.mean()) * y_c)) / (vs * y_std))
                    if c > max_c:
                        max_c = c
        return is_nonneg, bool(max_c >= self.mcfg.strong_d1_corr_threshold)

    def _exec_meta_instruction(
        self,
        fact_index: int,
        instr: str,
        sm_ctx: Tuple[Any, ...],
    ) -> Tuple[Dict[str, Any], float, Optional[OperationRef]]:
        """Execute ONE fine-grained meta-thinking instruction and verify strictly on holdout (Kernel F4)."""
        mat_all, y_all, b_all = self.store.recent_batch(self.gcfg.history_window)
        win = len(y_all)
        split = max(int(0.75 * win), 8)
        if win - split < 3:
            return {"ran": False, "reason": "holdout_too_small"}, 0.0, None

        self.total_meta_calls += 1
        self._steps_since_study = 0
        mat_tr = {nm: arr[:split] for nm, arr in mat_all.items()}
        mat_va = {nm: arr[split:] for nm, arr in mat_all.items()}
        y_tr, y_va = y_all[:split], y_all[split:]
        b_tr, b_va = b_all[:split], b_all[split:]

        base_va_mae = float(np.mean(np.abs(y_va - b_va)))
        const_va_mae = float(np.mean(np.abs(y_va - float(np.mean(y_tr)))))
        ref_va_mae = min(base_va_mae, const_va_mae)
        operands = self._nominate(mat_tr, y_tr, b_tr)
        lifted_all = self.store.op_pool.operators

        best_expr: Optional[ExprNode] = None
        best_va_mae: float = ref_va_mae
        trials_used = 0

        def _score_cand(ex: ExprNode) -> Optional[float]:
            nonlocal trials_used, best_expr, best_va_mae
            trials_used += 1
            p_tr = ex.eval_batch(mat_tr, atomic_ops=self.atomics, lifted_ops=lifted_all)
            if p_tr is None or float(np.std(p_tr)) < 1e-6:
                return None
            p_va = ex.eval_batch(mat_va, atomic_ops=self.atomics, lifted_ops=lifted_all)
            if p_va is None:
                return None
            mae = float(np.mean(np.abs(y_va - p_va)))
            if isfinite(mae) and mae + 1e-6 < best_va_mae:
                best_va_mae = mae
                best_expr = ex
            return mae

        if instr == META_SHALLOW:
            # Fast depth-1 + top depth-2 atomic search
            budget = self.mcfg.shallow_budget
            d1_scored: List[Tuple[float, ExprNode]] = []
            for a in operands[: min(6, len(operands))]:
                for uop in ("sq", "abs"):
                    if trials_used >= budget:
                        break
                    ex = ExprNode("call", uop, (ExprNode("var", a),))
                    p = ex.eval_batch(mat_tr, atomic_ops=self.atomics, lifted_ops=lifted_all)
                    if p is not None:
                        d1_scored.append((float(np.mean(np.abs(y_tr - p))), ex))
                        _score_cand(ex)
            for i in range(min(6, len(operands))):
                for j in range(i + 1, min(6, len(operands))):
                    if trials_used >= budget or best_va_mae < 1e-3:
                        break
                    ea, eb = ExprNode("var", operands[i]), ExprNode("var", operands[j])
                    for bop in ("mul", "add", "sub"):
                        if trials_used >= budget:
                            break
                        ex = ExprNode("call", bop, (ea, eb))
                        p = ex.eval_batch(mat_tr, atomic_ops=self.atomics, lifted_ops=lifted_all)
                        if p is not None:
                            d1_scored.append((float(np.mean(np.abs(y_tr - p))), ex))
                            _score_cand(ex)
            d1_scored.sort(key=lambda x: x[0])
            for _, sub_ex in d1_scored[:6]:
                if trials_used >= budget or best_va_mae < 1e-3:
                    break
                sv = set(sub_ex.referenced_vars())
                for c in [v for v in operands[:6] if v not in sv]:
                    if trials_used >= budget or best_va_mae < 1e-3:
                        break
                    for bop in ("add", "mul", "sub"):
                        if trials_used >= budget:
                            break
                        _score_cand(ExprNode("call", bop, (sub_ex, ExprNode("var", c))))

        elif instr == META_SALIENT_SLICE:
            # Ultra-cheap salient zero-crossing slice ONLY (non-injective sq/abs specialist!)
            frontier = self.bridge._build_forward_frontier(
                mat_tr, y_tr, operands, lifted_all, cooccurrence=self.store.cooccurrence
            )
            hyps = self.bridge._find_salient_zero_slice_hypotheses(
                frontier, y_tr, max_hypotheses=self.mcfg.salient_budget
            )
            for h in hyps:
                if trials_used >= self.mcfg.salient_budget:
                    break
                _score_cand(h)
                if best_va_mae < 1e-4:
                    break

        elif instr == META_BIDIR_SPLICE:
            # Direct Forward ∩ Backward crack-meeting collision ONLY!
            frontier = self.bridge._build_forward_frontier(
                mat_tr, y_tr, operands, lifted_all, cooccurrence=self.store.cooccurrence
            )
            hyps = self.bridge._find_crack_collisions(
                frontier, y_tr, max_hypotheses=self.mcfg.bidir_budget
            )
            for h in hyps:
                if trials_used >= self.mcfg.bidir_budget:
                    break
                _score_cand(h)
                if best_va_mae < 1e-4:
                    break

        elif instr == META_LOCAL_REFINE:
            # Orthogonal progressive residual refinement (accepts partial building blocks round by round)
            cur_expr: Optional[ExprNode] = None
            cur_tr = np.zeros_like(y_tr)
            cur_va = np.zeros_like(y_va)
            for _ in range(3):
                if trials_used >= self.mcfg.refine_budget:
                    break
                res_tr = y_tr - cur_tr
                res_va = y_va - cur_va
                res_tr_mae = float(np.mean(np.abs(res_tr)))
                res_va_mae = float(np.mean(np.abs(res_va)))
                if res_va_mae < 1e-4:
                    break
                r_ops = self._nominate(mat_tr, res_tr, np.zeros_like(res_tr))
                frontier = self.bridge._build_forward_frontier(
                    mat_tr, res_tr, r_ops, lifted_all, cooccurrence=self.store.cooccurrence
                )
                # Try direct collision on remaining residual if we already refined >= 1 step
                if cur_expr is not None:
                    for h in self.bridge._find_crack_collisions(frontier, res_tr, max_hypotheses=12):
                        if trials_used >= self.mcfg.refine_budget:
                            break
                        _score_cand(ExprNode("call", "add", (cur_expr, h)))
                        if best_va_mae < 1e-4:
                            break
                    if best_va_mae < 1e-4:
                        break
                # Select single best local partial block on discovery fold ONLY
                best_p_ex: Optional[ExprNode] = None
                best_p_tr: Optional[np.ndarray] = None
                best_p_mae = res_tr_mae
                for fn in sorted(frontier, key=lambda x: -x.relevance)[:20]:
                    sign = 1.0 if float(np.mean((fn.vec_tr - fn.vec_tr.mean()) * (res_tr - res_tr.mean()))) >= 0.0 else -1.0
                    c_tr = fn.vec_tr if sign > 0 else -fn.vec_tr
                    m_tr = float(np.mean(np.abs(res_tr - c_tr)))
                    if m_tr < best_p_mae:
                        best_p_mae = m_tr
                        best_p_ex = fn.expr if sign > 0 else ExprNode("call", "neg", (fn.expr,))
                        best_p_tr = c_tr
                if best_p_ex is None or best_p_tr is None or (res_tr_mae - best_p_mae) / max(res_tr_mae, 1e-8) < 0.12:
                    break
                trials_used += 1
                c_va = best_p_ex.eval_batch(mat_va, atomic_ops=self.atomics, lifted_ops=lifted_all)
                if c_va is None:
                    break
                new_va_mae = float(np.mean(np.abs(res_va - c_va)))
                if (res_va_mae - new_va_mae) / max(res_va_mae, 1e-8) >= 0.12:
                    cur_expr = best_p_ex if cur_expr is None else ExprNode("call", "add", (cur_expr, best_p_ex))
                    cur_tr = cur_tr + best_p_tr
                    cur_va = cur_va + c_va
                    if new_va_mae + 1e-6 < best_va_mae:
                        best_va_mae = new_va_mae
                        best_expr = cur_expr
                else:
                    break

        # Ensure every executed meta-instruction pays at least a tiny dispatch cost
        trials_used = max(trials_used, 1)
        self.total_search_trials += trials_used
        cost = trials_used * self.kernel.config.trial_cost
        self.kernel.total_cost_spent += cost
        rec = self.kernel.ledger.record(
            fact_index, "meta_study", instr, cost=cost, reason=f"trials={trials_used}", is_growth_origin=True
        )
        self._origin_meta_ctx[rec.ref] = (sm_ctx, instr)

        rel_gain = (ref_va_mae - best_va_mae) / max(ref_va_mae, 1e-8)
        if best_expr is None or rel_gain < self.gcfg.min_holdout_rel_gain:
            self._stagnation_steps += 1
            return {"ran": True, "meta_instr": instr, "trials": trials_used, "installed": None}, -cost, rec.ref

        # Register into UnifiedNodeStore as SHADOW (must still pass Kernel F4!)
        eid = f"E{self._next_expr_id:04d}"
        be_new = BoundExpression(
            expr_id=eid,
            expr=best_expr,
            origin_ref=rec.ref,
            status="shadow",
        )
        reg_be, is_new = self.store.register_bound_expr(be_new)
        if is_new:
            self._next_expr_id += 1
        if self.gcfg.enable_lifting and best_expr.depth() >= 2:
            op_id = f"OP{self._next_op_id:03d}"
            lop = lift_expression(best_expr, op_id, rec.ref, status="shadow")
            if lop is not None:
                reg_op, is_new_op = self.store.op_pool.register_shadow(lop)
                if is_new_op:
                    self._next_op_id += 1
                if rel_gain >= 0.75:
                    self.store.op_pool.promote(reg_op.op_id)

        return {
            "ran": True,
            "meta_instr": instr,
            "trials": trials_used,
            "installed": reg_be.expr_id,
            "expr": best_expr.format(),
            "va_rel_gain": round(rel_gain, 4),
        }, -cost, rec.ref

    def _maybe_fold_routine(self, royalties: Sequence[Tuple[OperationRef, float]]) -> Optional[str]:
        """Fold repeatedly high-royalty (sm_ctx, meta_instr) pairs into a first-class RuntimeRoutine!"""
        folded_id: Optional[str] = None
        for oref, share in royalties:
            if share <= 0.0:
                continue
            ci = self._origin_meta_ctx.get(oref)
            if ci is None:
                continue
            sm_ctx, instr = ci
            key = (sm_ctx, instr)
            self._ctx_instr_royalty[key] += float(share)
            self._ctx_instr_wins[key].add(oref)
            # Fold or UPGRADE RuntimeRoutine once proven across >= min_wins origins and >= min_royalty!
            existing_rt = self.routines.get(sm_ctx)
            can_fold = (
                len(self._ctx_instr_wins[key]) >= self.mcfg.routine_fold_min_wins
                and self._ctx_instr_royalty[key] >= self.mcfg.routine_fold_min_royalty
                and (existing_rt is None or self._ctx_instr_royalty[key] > existing_rt.net_gain * 1.15)
            )
            if can_fold:
                rid = f"RT{self.meta_bank.next_routine_id:04d}"
                self.meta_bank.next_routine_id += 1
                self.routines[sm_ctx] = RuntimeRoutine(
                    routine_id=rid,
                    steps=((instr, sm_ctx),),
                    origin_ref=oref,
                    folded_cost=0.01,
                    status="active",
                    uses=0,
                    net_gain=self._ctx_instr_royalty[key],
                )
                folded_id = rid
        return folded_id

    def settle(self, receipt: FrozenForecast, actual_y: float) -> Dict[str, Any]:
        """Settle forecast, route royalties, fold winning RuntimeRoutines, and dispatch next meta-instruction."""
        report = self.kernel.commit_fact(receipt, actual_y)
        cur_err = float(report["formal_err"])
        self._last_surprise = cur_err
        self._steps_since_study += 1
        self._steps_since_wake += 1

        surprise_spike = self._calm_streak >= 8 and cur_err > max(4.0 * self._surprise_ema, 0.25)
        self._calm_streak = self._calm_streak + 1 if cur_err < self.gcfg.study_surprise_threshold else 0
        self._surprise_ema = 0.85 * self._surprise_ema + 0.15 * cur_err if receipt.fact_index > 0 else cur_err

        if report["demoted"] or surprise_spike:
            self.store.mark_regime_boundary(receipt.fact_index if surprise_spike else max(0, receipt.fact_index - 2))
            self._stagnation_steps = 0

        royalties = report["royalties"]
        folded_routine: Optional[str] = None
        if royalties:
            self.processor.apply_royalties(royalties)
            self._stagnation_steps = 0
            folded_routine = self._maybe_fold_routine(royalties)

        high_surprise = cur_err >= self.gcfg.study_surprise_threshold
        has_archive = bool(self.store.archived_exprs())
        regime_len = self.store.current_regime_len()
        can_wake = has_archive and self._steps_since_wake >= self.gcfg.wake_cooldown and regime_len >= 3
        can_study = regime_len >= self.gcfg.min_facts_to_study and self._steps_since_study >= self.gcfg.study_cooldown

        proc_out: Dict[str, Any] = {"instruction": INSTR_NOOP}
        if high_surprise and (can_wake or can_study):
            # Compute observable problem-shape context sm_ctx (ZERO task labels!)
            mat_all, y_all, b_all = self.store.recent_batch(self.gcfg.history_window)
            split = max(int(0.75 * len(y_all)), 4)
            mat_tr = {nm: arr[:split] for nm, arr in mat_all.items()}
            y_tr, b_tr = y_all[:split], b_all[:split]
            ops = self._nominate(mat_tr, y_tr, b_tr)
            is_nonneg, has_strong_d1 = self._observe_problem_shape(y_tr, mat_tr, ops)
            evidence_mature = regime_len >= 36
            sm_ctx = (is_nonneg, has_strong_d1, has_archive, evidence_mature)
            shape_key = (is_nonneg, has_strong_d1)  # routine key independent of archive/maturity

            legal: List[str] = [INSTR_NOOP]
            if can_wake:
                legal.append(INSTR_WAKE)
            if can_study:
                legal.extend(ALL_META_THINKING)

            # Check if a verified RuntimeRoutine is folded for this problem shape!
            used_routine: Optional[str] = None
            if can_study and shape_key in self.routines and self._stagnation_steps == 0:
                rt_obj = self.routines[shape_key]
                chosen_instr = str(rt_obj.steps[0][0])
                rt_obj.uses += 1
                self.routine_hits += 1
                self.processor.dispatch_counts[chosen_instr] += 1
                used_routine = rt_obj.routine_id
            else:
                chosen_instr = self.processor.choose(sm_ctx, legal)

            proc_out = {"instruction": chosen_instr, "sm_ctx": sm_ctx, "routine": used_routine}
            if chosen_instr == INSTR_WAKE:
                self._steps_since_wake = 0
                cost = self.kernel.config.wake_cost
                self.kernel.total_cost_spent += cost
                woken = self.store.wake_matching_archived_exprs(self.atomics, window=8, min_rel_gain=0.40)
                rec = self.kernel.ledger.record(receipt.fact_index, "wake", "wake_archive", cost=cost, is_growth_origin=True)
                imm = (0.25 - cost) if woken else -cost
                self.processor.record_execution(sm_ctx, chosen_instr, imm, origin_ref=rec.ref)
                proc_out["woken"] = woken
            elif chosen_instr in ALL_META_THINKING:
                det, imm, oref = self._exec_meta_instruction(receipt.fact_index, chosen_instr, shape_key)
                if det.get("ran"):
                    self.processor.record_execution(sm_ctx, chosen_instr, imm, origin_ref=oref)
                proc_out.update(det)
        else:
            self.processor.dispatch_counts[INSTR_NOOP] += 1

        report["folded_routine"] = folded_routine
        report["processor"] = proc_out
        return report
