"""Experience-Driven Processor (``ExperienceProcessor``) & ``SelfGrowingRuntime``.

Clean Cognitive Von Neumann separation:
  - ``UnifiedNodeStore`` = Memory & Storage Hierarchy (Working / Short-Term / Long-Term / Archive)
  - ``ImmutableKernel``  = Bus, Clock, MMU, Provenance Ledger & Shadow Gate (F1-F5)
  - ``ExperienceProcessor`` = Thin experience-driven instruction dispatcher that chooses among
      ``{NOOP_STOP, WAKE_ARCHIVE, STUDY}`` using context-conditioned empirical value updated by
      real execution costs + cross-round Royalty Credit!
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.arch.provenance import OperationRef
from core.arch.types import State

from .bridge import AssociativeIndex, BidirectionalFrontierBridge
from .execution import RuleExecutor
from .gating import discover_conditional_gate
from .program import RuleProgram
from .kernel import BoundExpression, FrozenForecast, ImmutableKernel, KernelConfig
from .nodes import SELF_MONITOR_NODES, UnifiedNodeStore
from .operators import (
    AtomicOp,
    ExprNode,
    default_atomic_seed,
    lift_expression,
)
from .revision_monitor import RevisionMonitor, _edit_op_name
from .retention import RetentionPolicy
from .stateful import diagnose_hidden_state, discover_stateful_program
from .study_value import MemoryStudyGate


INSTR_NOOP = "NOOP_STOP"
INSTR_WAKE = "WAKE_ARCHIVE"
INSTR_REVISE = "REVISE"
INSTR_STUDY = "STUDY"


@dataclass(frozen=True)
class GrowthConfig:
    """Growth-space parameters (strictly bounded by ImmutableKernel)."""

    enable_lifting: bool = True
    enable_coverage_nomination: bool = True
    enable_archive_wake: bool = True
    enable_experience_dispatch: bool = True
    enable_bidirectional_bridge: bool = False
    enable_local_revision: bool = False
    revision_budget: int = 36
    enable_memory_study_gate: bool = False
    memory_gate_min_gain: float = 0.04
    memory_gate_reopen_gain: float = 0.10
    memory_gate_probe_interval: int = 12
    enable_conditional_gating: bool = False
    gate_min_rel_gain: float = 0.15
    enable_stateful_growth: bool = False
    stateful_diag_threshold: float = 0.16
    stateful_min_rel_gain: float = 0.20
    enable_derived_concepts: bool = False
    parsimony_penalty: float = 0.0
    calibrate_linear: bool = False
    min_facts_to_study: int = 16
    study_cooldown: int = 6
    wake_cooldown: int = 5
    study_surprise_threshold: float = 0.15
    top_k_operands: int = 8
    max_depth: int = 2
    min_holdout_rel_gain: float = 0.30
    newborn_trials: int = 8
    history_window: int = 48
    stagnation_threshold: int = 4
    min_ctx_trials: int = 4
    enable_internal_operands: bool = True
    # Paired forecasting assumes that the external observations are passive.
    retention_mode: str = "off"

    @classmethod
    def recommended(cls, **overrides: Any) -> "GrowthConfig":
        """Full passive forecasting stack, including paired retention and revision decisions."""
        params: Dict[str, Any] = dict(
            enable_bidirectional_bridge=True,
            enable_local_revision=True,
            enable_memory_study_gate=True,
            enable_conditional_gating=True,
            enable_stateful_growth=True,
            enable_derived_concepts=True,
            retention_mode="active",
        )
        params.update(overrides)
        return cls(**params)


class ExperienceProcessor:
    """Experience-driven instruction selector: maps working-tier context -> instruction.

    Tracks per-(context, instruction) empirical net value (immediate cost + cross-round
    Royalty Credit back-propagated from ``ProvenanceLedger``!) with context-aware exploration.
    """

    def __init__(self, *, min_ctx_trials: int = 2, ema_decay: float = 0.75) -> None:
        self.min_ctx_trials = max(int(min_ctx_trials), 1)
        self.ema_decay = float(ema_decay)
        self.ctx_counts: Dict[Tuple[Any, ...], Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.ctx_value: Dict[Tuple[Any, ...], Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        # Map growth origin OperationRef -> (ctx_key, instr) so future royalties update the exact context!
        self._origin_to_ctx_instr: Dict[OperationRef, Tuple[Tuple[Any, ...], str]] = {}
        self.dispatch_counts: Dict[str, int] = defaultdict(int)

    def choose(self, ctx_key: Tuple[Any, ...], legal_instructions: Sequence[str]) -> str:
        """Select the highest-value instruction in ``ctx_key``, ensuring context-aware exploration."""
        # 1. Context-aware coverage: ensure each legal non-NOOP instruction is tried in this context
        for instr in legal_instructions:
            if instr != INSTR_NOOP and self.ctx_counts[ctx_key][instr] < self.min_ctx_trials:
                self.dispatch_counts[instr] += 1
                return instr
        # 2. Exploit best empirical net value (NOOP_STOP has exact 0.0 net value baseline!)
        best_instr = INSTR_NOOP
        best_val = 0.0
        for instr in legal_instructions:
            v = 0.0 if instr == INSTR_NOOP else self.ctx_value[ctx_key].get(instr, 0.0)
            if v > best_val + 1e-9:
                best_val = v
                best_instr = instr
        self.dispatch_counts[best_instr] += 1
        return best_instr

    def record_execution(
        self,
        ctx_key: Tuple[Any, ...],
        instr: str,
        immediate_net: float,
        *,
        origin_ref: Optional[OperationRef] = None,
    ) -> None:
        c = self.ctx_counts[ctx_key][instr]
        old = self.ctx_value[ctx_key].get(instr, 0.0)
        self.ctx_value[ctx_key][instr] = immediate_net if c == 0 else (self.ema_decay * old + (1.0 - self.ema_decay) * immediate_net)
        self.ctx_counts[ctx_key][instr] = c + 1
        if origin_ref is not None:
            self._origin_to_ctx_instr[origin_ref] = (ctx_key, instr)

    def apply_royalties(self, royalties: Sequence[Tuple[OperationRef, float]]) -> None:
        """Route cross-round Royalty Credit back to the exact (context, instruction) that earned it!"""
        for origin_ref, share in royalties:
            ci = self._origin_to_ctx_instr.get(origin_ref)
            if ci is None or share <= 0.0:
                continue
            ctx_key, instr = ci
            # Add future royalty credit directly to the instruction's empirical value in that context!
            self.ctx_value[ctx_key][instr] = self.ctx_value[ctx_key].get(instr, 0.0) + float(share)


class SelfGrowingRuntime:
    """Unified Cognitive Von Neumann Self-Growing System:
    ``UnifiedNodeStore`` (memory/storage) + ``ImmutableKernel`` (bus/MMU) + ``ExperienceProcessor`` (CPU).
    """

    # Earlier checkpoints have no retention learner.
    retention: RetentionPolicy | None = None

    def __init__(
        self,
        obs_names: Sequence[str],
        *,
        context_names: Sequence[str] = (),
        kernel_config: KernelConfig | None = None,
        growth_config: GrowthConfig | None = None,
        stream: str = "self_growing",
        retention: RetentionPolicy | None = None,
    ) -> None:
        kcfg = kernel_config if kernel_config is not None else KernelConfig()
        self.gcfg = growth_config if growth_config is not None else GrowthConfig()
        if retention is None and self.gcfg.retention_mode != "off":
            retention = RetentionPolicy(mode=self.gcfg.retention_mode)
        self.retention = retention.fork() if retention is not None else None
        self.store = UnifiedNodeStore(
            obs_names,
            context_names=context_names,
            max_short_term=max(self.gcfg.history_window * 2, 128),
            max_active_ops=kcfg.max_active_ops,
            max_archived_ops=kcfg.max_archived_ops,
            max_active_exprs=kcfg.max_active_exprs,
        )
        # Backward-compatible alias
        self.nodes = self.store
        self.kernel = ImmutableKernel(self.store, config=kcfg, stream=stream)
        self.executor = RuleExecutor(self.kernel)
        self.processor = ExperienceProcessor(min_ctx_trials=self.gcfg.min_ctx_trials)
        self.atomics: Dict[str, AtomicOp] = default_atomic_seed()
        self.assoc_index = AssociativeIndex()
        self.bridge = BidirectionalFrontierBridge(associative_index=self.assoc_index)
        self.revision_monitor: Optional[RevisionMonitor] = (
            RevisionMonitor(self.store.bank, self.store.obs_names, attn_width=self.gcfg.top_k_operands)
            if self.gcfg.enable_local_revision
            else None
        )
        self._last_anchor_id: Optional[str] = None
        self._revise_failures_this_regime: int = 0
        self.total_revisions: int = 0
        self.memory_gate: Optional[MemoryStudyGate] = (
            MemoryStudyGate(window=min(self.gcfg.history_window, 36), salient_k=min(self.store.obs_dim, 4))
            if self.gcfg.enable_memory_study_gate
            else None
        )
        self._steps_since_gate_probe: int = 999
        self._last_recall_gain: Optional[float] = None

        self._next_expr_id: int = 1
        self._next_op_id: int = 1
        self._pair_trial_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        self._stagnation_steps: int = 0
        self._last_surprise: float = 0.0
        self._surprise_ema: float = 0.0
        self._calm_streak: int = 0
        self._last_study_diag: str = ""
        self._dynamic_top_k: int = int(self.gcfg.top_k_operands)
        self._steps_since_study: int = 999
        self._steps_since_wake: int = 999
        self.total_search_trials: int = 0
        self.total_studies: int = 0
        self.total_wakes: int = 0

    @property
    def bound_exprs(self) -> Dict[str, BoundExpression]:
        return self.store.bound_exprs

    def _uncovered_pair_ratio(self) -> float:
        d = self.store.obs_dim
        tot_pairs = max(d * (d - 1) // 2, 1)
        tried = sum(1 for (a, b), c in self._pair_trial_counts.items()
                    if c > 0 and a in self.store.name_to_idx and b in self.store.name_to_idx)
        return float(max(0.0, 1.0 - tried / tot_pairs))

    def propose_program(self, program: RuleProgram) -> str:
        """Admit a bounded candidate to the ordinary future-fact gate."""
        self.kernel.ensure_ready()
        self.executor.check(program)
        allowed = {*self.store.obs_names, *self.store.context_names, *SELF_MONITOR_NODES, *self.store.derived_nodes,
                   *(n for n in self.store.bank.input_ids if n.startswith("vm.")), "feedback.actual"}
        if any(name not in allowed for name, _ in program.inputs):
            raise ValueError("unknown program input")
        if self.retention is not None:
            self.retention.cancel(self, "external program proposal")
        cost = self.kernel.config.trial_cost
        origin = self.kernel.ledger.record(
            self.kernel.fact_clock, "study", "propose_program",
            cost=cost, reason=program.format(), is_growth_origin=True)
        self.kernel.total_cost_spent += cost
        eid = f"E{self._next_expr_id:04d}"
        be, created = self.store.register_bound_expr(BoundExpression(eid, program, origin.ref))
        if created:
            self._next_expr_id += 1
        return be.expr_id

    def predict(
        self,
        obs: Mapping[str, float] | Sequence[float],
        *,
        context: Optional[Mapping[str, float]] = None,
    ) -> FrozenForecast:
        """Load working tier & freeze formal + shadow predictions BEFORE seeing ``actual_y`` (Kernel F1)."""
        self.kernel.ensure_ready()
        sm_in = {
            "sm.surprise": self._last_surprise,
            "sm.budget_left": 1.0,
            "sm.stagnation": float(self._stagnation_steps),
            "sm.uncovered_ratio": self._uncovered_pair_ratio(),
            "sm.active_ops": float(len(self.store.op_pool.active_operators())),
            "sm.archived_ops": float(len(self.store.op_pool.archived_operators())),
            "sm.study_roi": self.kernel.ledger.growth_kind_net_roi("study"),
        }
        state, node_map, _ = self.store.encode_working(obs, sm_overrides=sm_in, context_overrides=context)
        receipt = self.executor.predict(state, node_map)
        if self.retention is not None:
            self.retention.predict_other(receipt)
        return receipt

    def _nominate_operands(self, mat: Dict[str, np.ndarray], y_arr: np.ndarray, base_arr: np.ndarray) -> List[str]:
        """Coverage-aware operand nomination (linear + quadratic + magnitude-modulation + least-tried)."""
        names = list(self.store.obs_names)
        if len(mat) > len(names):
            # A copy or an in-place update often exposes the same number through
            # several ports. Spend only one nomination on a single training signal.
            seen = {mat[name].tobytes() for name in names}
            for name, col in mat.items():
                if name in self.store.name_to_idx or np.all(col == col[0]):
                    continue
                key = col.tobytes()
                if key not in seen:
                    names.append(name)
                    seen.add(key)
        k = min(self._dynamic_top_k, len(names))
        if not self.gcfg.enable_coverage_nomination:
            return names[:k]

        res = y_arr - base_arr
        res_std = float(np.std(res)) + 1e-8
        abs_res = np.abs(res)
        abs_res_std = float(np.std(abs_res)) + 1e-8

        corr_scores: List[Tuple[float, str]] = []
        for nm in names:
            col = mat[nm]
            c_std = float(np.std(col))
            if c_std < 1e-8:
                corr_scores.append((0.0, nm))
            else:
                corr = abs(float(np.mean((col - col.mean()) * (res - res.mean()))) / (c_std * res_std))
                sq = col * col
                sq_std = float(np.std(sq)) + 1e-8
                corr_sq = abs(float(np.mean((sq - sq.mean()) * (res - res.mean()))) / (sq_std * res_std))
                ac = np.abs(col)
                ac_std = float(np.std(ac)) + 1e-8
                corr_mod = abs(float(np.mean((ac - ac.mean()) * (abs_res - abs_res.mean()))) / (ac_std * abs_res_std))
                sal_boost = (
                    0.15 * self.store.cooccurrence.node_salience_score(self.store.name_to_idx[nm])
                    if nm in self.store.name_to_idx and self.store.cooccurrence.is_confident()
                    else 0.0
                )
                corr_scores.append((max(corr, corr_sq, corr_mod) + sal_boost, nm))
        corr_scores.sort(key=lambda x: -x[0])

        chosen: List[str] = []
        n_att = max((k * 3) // 4, min(4, k))
        for _, nm in corr_scores[:n_att]:
            if nm not in chosen:
                chosen.append(nm)
        # Supplement with strongest extreme-frame co-occurring pair if not already nominated
        for a_nm, b_nm, sc in self.store.cooccurrence.top_cooccurring_pairs(k=2):
            if sc >= 0.35:
                for pnm in (a_nm, b_nm):
                    if pnm not in chosen and len(chosen) < k:
                        chosen.append(pnm)

        col_trials = {nm: sum(c for (a, b), c in self._pair_trial_counts.items() if a == nm or b == nm) for nm in names}
        score_map = {n: s for s, n in corr_scores}
        least_tried = sorted(names, key=lambda nm: (col_trials[nm], -score_map[nm]))
        for nm in least_tried:
            if nm not in chosen and len(chosen) < k:
                chosen.append(nm)
        return chosen[:k]

    def _exec_wake_archive(self, report: Dict[str, Any]) -> Tuple[Dict[str, Any], float, Optional[OperationRef]]:
        """Processor instruction WAKE_ARCHIVE: low-cost scan of archived zero-CE structures."""
        self._steps_since_wake = 0
        cost = self.kernel.config.wake_cost
        self.kernel.total_cost_spent += cost
        woken = self.kernel.wake_for_fact(self.atomics, report)
        rec = self.kernel.ledger.record(
            report["fact_index"],
            "wake",
            "wake_archive",
            cost=cost,
            reason=f"woken={len(woken)}",
            is_growth_origin=True,
        )
        if woken:
            self.total_wakes += 1
            self._stagnation_steps = 0
            # Immediate utility signal: waking an archived exact rule avoids a full STUDY!
            return {"ran": True, "woken": woken}, 0.25 - cost - report["replay_cost"], rec.ref
        return {"ran": True, "woken": []}, -cost - report["replay_cost"], rec.ref

    def _select_revision_anchor(self) -> Optional[BoundExpression]:
        """Initial choice before consulting any learned comparison."""
        active_exprs = list(self.store.active_exprs().values())
        if active_exprs:
            return min(active_exprs, key=lambda b: b.recent_err_ema)
        if self._last_anchor_id is not None:
            prev = self.store.bound_exprs.get(self._last_anchor_id)
            if prev is not None and prev.shadow_verified:
                return prev
        archived_verified = [
            be for be in self.store.archived_exprs().values()
            if be.shadow_verified
        ]
        if archived_verified:
            return max(archived_verified, key=lambda b: (b.live_uses, b.mean_shadow_gain))
        return None

    def _exec_revise(
        self, fact_index: int, obs_vec: np.ndarray, *, anchor: BoundExpression | None = None
    ) -> Tuple[Dict[str, Any], float, Optional[OperationRef]]:
        """Processor instruction REVISE: self-monitored local revision of an existing rule anchor."""
        if self.revision_monitor is None:
            return {"ran": False, "reason": "disabled"}, 0.0, None
        if anchor is None:
            anchor = self._select_revision_anchor()
        if anchor is None:
            return {"ran": False, "reason": "no_anchor"}, 0.0, None
        budget = min(int(self.gcfg.revision_budget), int(self.kernel.config.max_search_trials))
        if budget <= 0:
            return {"ran": False, "reason": "no_budget"}, 0.0, None
        if isinstance(anchor.expr, RuleProgram):
            from .program_revision import search_revision

            window = min(self.gcfg.history_window, self.store.current_regime_len())
            rows = self.store.settled_history(window, stop=fact_index + 1)
            result = search_revision(anchor.expr, rows, budget=budget, min_gain=self.gcfg.min_holdout_rel_gain)
            if not result.trials and not result.units:
                return {"ran": False, "reason": "no_program_trial"}, 0.0, None
            self.total_revisions += 1
            self._steps_since_study = 0
            gain = 0.
            if result.before is not None and result.after is not None:
                gain = (result.before - result.after) / max(result.before, 1e-8)
            return self._commit_revision(
                fact_index, obs_vec, anchor, result.program, budget=budget, trials_used=result.trials,
                edit_kind="rebind", edit_op=result.edit, anc_va_mae=result.before,
                va_mae=result.after, rel_gain=gain, units=result.units)

        extra_drive = self.executor.memory.operands() if self.gcfg.enable_internal_operands else ()
        derived_active = self.store.active_derived_names() if self.gcfg.enable_derived_concepts else ()
        ctx_set = set(self.store.context_names)
        extra = tuple(dict.fromkeys([*extra_drive, *derived_active, *self.store.context_names]))
        mat_all, y_all, b_all = self.store.recent_batch(self.gcfg.history_window, extra_inputs=extra)
        win = len(y_all)
        split = max(int(0.75 * win), 6)
        if win - split < 3:
            return {"ran": False, "reason": "holdout_too_small"}, 0.0, None

        mat_tr = {nm: arr[:split] for nm, arr in mat_all.items()}
        mat_va = {nm: arr[split:] for nm, arr in mat_all.items()}
        y_tr, y_va = y_all[:split], y_all[split:]
        b_va = b_all[split:]
        base_va_mae = float(np.mean(np.abs(y_va - b_va)))
        if base_va_mae < 1e-4:
            return {"ran": False, "reason": "baseline_already_exact"}, 0.0, None

        lifted_all = self.store.op_pool.operators
        anc_tr = anchor.expr.eval_batch(mat_tr, atomic_ops=self.atomics, lifted_ops=lifted_all)
        anc_va = anchor.expr.eval_batch(mat_va, atomic_ops=self.atomics, lifted_ops=lifted_all)
        if anc_tr is None or anc_va is None:
            return {"ran": False, "reason": "anchor_unavailable"}, 0.0, None

        self.total_revisions += 1
        self._steps_since_study = 0
        anc_tr_pred = anchor.scale * anc_tr + anchor.bias
        anc_va_pred = anchor.scale * anc_va + anchor.bias
        anc_tr_mae = float(np.mean(np.abs(y_tr - anc_tr_pred)))
        anc_va_mae = float(np.mean(np.abs(y_va - anc_va_pred)))

        # Compute residual-salience scores for drive variables only (exclude gate-only context vars!)
        res_tr = y_tr - anc_tr_pred
        res_std = float(np.std(res_tr)) + 1e-8
        var_scores: Dict[str, float] = {}
        for nm, col in mat_tr.items():
            if nm in ctx_set:
                continue
            cs = float(np.std(col))
            if cs > 1e-8:
                c1 = abs(float(np.mean((col - col.mean()) * (res_tr - res_tr.mean()))) / (cs * res_std))
                sq = col * col
                c2 = abs(float(np.mean((sq - sq.mean()) * (res_tr - res_tr.mean()))) / ((float(np.std(sq)) + 1e-8) * res_std))
                var_scores[nm] = max(c1, c2)
            else:
                var_scores[nm] = 0.0

        # Focus variables: drive anchor vars + top attention nodes + top residual-correlated drive vars
        focus: List[str] = [nm for nm in anchor.expr.referenced_vars() if nm not in ctx_set]
        for nm in self.revision_monitor.recent_attention_names:
            if nm in mat_tr and nm not in ctx_set and nm not in focus and len(focus) < self.gcfg.top_k_operands:
                focus.append(nm)
        for nm, _ in sorted(var_scores.items(), key=lambda kv: -kv[1]):
            if nm not in focus and len(focus) < self.gcfg.top_k_operands:
                focus.append(nm)

        edits = self.revision_monitor.prioritize_edits(
            anchor.expr, focus, self.atomics, var_scores=var_scores, limit=budget
        )
        if not edits:
            return {"ran": False, "reason": "no_edits"}, 0.0, None

        y_tr_mean = float(np.mean(y_tr))
        y_tr_c = y_tr - y_tr_mean

        def _fit_affine(arr: np.ndarray) -> Tuple[float, float]:
            if not self.gcfg.calibrate_linear:
                return 1.0, 0.0
            a_mean = float(np.mean(arr))
            a_c = arr - a_mean
            denom = float(np.dot(a_c, a_c))
            if denom < 1e-8:
                return 1.0, 0.0
            sc = float(np.dot(a_c, y_tr_c) / denom)
            bi = y_tr_mean - sc * a_mean
            if not (isfinite(sc) and isfinite(bi)):
                return 1.0, 0.0
            if abs(sc - 1.0) < 1e-3 and abs(bi) < 1e-3:
                return 1.0, 0.0
            return sc, bi

        best_edit = None
        best_tr_mae = anc_tr_mae
        best_scale, best_bias = 1.0, 0.0
        trials_used = 0
        for ed in edits:
            if trials_used >= budget:
                break
            trials_used += 1
            arr = ed.expression.eval_batch(mat_tr, atomic_ops=self.atomics, lifted_ops=lifted_all)
            if arr is None or float(np.std(arr)) < 1e-6:
                continue
            sc, bi = _fit_affine(arr)
            mae = float(np.mean(np.abs(y_tr - (sc * arr + bi))))
            if mae < best_tr_mae - 1e-6:
                best_tr_mae = mae
                best_edit = ed
                best_scale, best_bias = sc, bi
                if mae < 1e-3:
                    break

        accepted_expr: Optional[ExprNode] = None
        accepted_scale: float = best_scale
        accepted_bias: float = best_bias
        va_mae = anc_va_mae
        const_va_mae = float(np.mean(np.abs(y_va - y_tr_mean)))
        ref_va_mae = min(base_va_mae, const_va_mae, anc_va_mae)
        rel_gain = 0.0
        edit_kind = best_edit.kind if best_edit is not None else edits[0].kind
        edit_op = _edit_op_name(best_edit) if best_edit is not None else _edit_op_name(edits[0])

        if best_edit is not None:
            va_arr = best_edit.expression.eval_batch(mat_va, atomic_ops=self.atomics, lifted_ops=lifted_all)
            if va_arr is not None:
                cand_va = float(np.mean(np.abs(y_va - (best_scale * va_arr + best_bias))))
                cand_gain = (ref_va_mae - cand_va) / max(ref_va_mae, 1e-8)
                if cand_gain >= self.gcfg.min_holdout_rel_gain and cand_va < anc_va_mae * 0.90:
                    accepted_expr = best_edit.expression
                    va_mae = cand_va
                    rel_gain = cand_gain

        # v3.12: When algebraic local edits cannot reconcile partial rules, try stitching
        # anchor + existing verified rules via a continuous conditional gate within F2 budget.
        if (
            self.gcfg.enable_conditional_gating
            and (accepted_expr is None or va_mae > max(0.20 * anc_va_mae, 0.05))
            and anc_va_mae >= 1e-2
        ):
            gate_budget = min(24, max(budget - trials_used, 12))
            verified_branches: List[ExprNode] = [anchor.expr]
            for be_v in self.store.bound_exprs.values():
                if be_v.shadow_verified and isinstance(be_v.expr, ExprNode) and be_v.expr_id != anchor.expr_id:
                    verified_branches.append(be_v.expr)
            drive_ops = list(dict.fromkeys([*focus, *(nm for nm in self.store.obs_names if nm not in ctx_set)]))[: self.gcfg.top_k_operands]
            gate_ops = list(dict.fromkeys([*self.store.obs_names, *self.store.context_names]))
            cur_ref_va = min(ref_va_mae, va_mae)
            gres = discover_conditional_gate(
                mat_tr,
                y_tr,
                mat_va,
                y_va,
                drive_operands=drive_ops,
                gate_operands=gate_ops,
                best_global_va_mae=cur_ref_va,
                global_pred_tr=anc_tr_pred,
                extra_branch_exprs=verified_branches,
                atomic_ops=self.atomics,
                lifted_ops=lifted_all,
                budget_trials=gate_budget,
                calibrate_linear=self.gcfg.calibrate_linear,
                min_gate_rel_gain=self.gcfg.gate_min_rel_gain,
                parsimony_penalty=self.gcfg.parsimony_penalty,
            )
            trials_used += gres.trials_used
            if gres.best_expr is not None:
                cand_gain = (ref_va_mae - gres.best_val_mae) / max(ref_va_mae, 1e-8)
                if cand_gain >= self.gcfg.min_holdout_rel_gain and gres.best_val_mae < anc_va_mae * 0.90:
                    accepted_expr = gres.best_expr
                    accepted_scale = 1.0
                    accepted_bias = 0.0
                    va_mae = gres.best_val_mae
                    rel_gain = cand_gain
                    edit_kind = "extend"
                    edit_op = "select"

        return self._commit_revision(
            fact_index, obs_vec, anchor, accepted_expr, budget=budget, trials_used=trials_used,
            edit_kind=edit_kind, edit_op=edit_op, anc_va_mae=anc_va_mae, va_mae=va_mae,
            rel_gain=rel_gain, accepted_scale=accepted_scale, accepted_bias=accepted_bias)

    def _commit_revision(self, fact_index, obs_vec, anchor, accepted_expr, *, budget, trials_used,
                         edit_kind, edit_op, anc_va_mae, va_mae, rel_gain,
                         accepted_scale=1., accepted_bias=0., units=0):
        """Charge trials once. Both syntax trees and Tapes must earn fresh verification."""
        self.total_search_trials += trials_used
        rev_cost = trials_used * self.kernel.config.trial_cost + units * self.kernel.config.eval_cost / 2
        self.kernel.total_cost_spent += rev_cost
        rev_rec = self.kernel.ledger.record(
            fact_index,
            "revise",
            f"revise_{edit_kind}",
            parents=(anchor.origin_ref,),
            target=anchor.expr_id,
            cost=rev_cost,
            reason=f"trials={trials_used},kind={edit_kind}",
            details=dict(trials=trials_used, budget=budget, operator=edit_op, units=units,
                         anchor_mae=anc_va_mae, proposed_mae=va_mae),
            is_growth_origin=True,
        )
        history = self.kernel.ledger.growth_stats.get(anchor.origin_ref)
        if history is not None:
            history.revision_attempts += 1
            history.revision_trials += trials_used

        accepted = False
        installed_id: Optional[str] = None
        if accepted_expr is not None:
            eid = f"E{self._next_expr_id:04d}"
            be_new = BoundExpression(
                expr_id=eid,
                expr=accepted_expr,
                origin_ref=rev_rec.ref,
                status="shadow",
                scale=accepted_scale,
                bias=accepted_bias,
            )
            try:
                self.executor.prepare(be_new)
                reg_be, is_new_be = self.store.register_bound_expr(be_new)
                if is_new_be:
                    self._next_expr_id += 1
                    if history is not None:
                        history.children += 1
                installed_id = reg_be.expr_id
                accepted = True
                self._stagnation_steps = 0
                self._revise_failures_this_regime = 0
            except ValueError:
                accepted = False

        if not accepted:
            self._stagnation_steps += 1
            self._revise_failures_this_regime += 1

        if anc_va_mae is not None and va_mae is not None:
            inputs = ()
            if isinstance(accepted_expr, ExprNode):
                inputs = accepted_expr.referenced_vars()
            elif isinstance(accepted_expr, RuleProgram):
                inputs = tuple(name for name, _ in accepted_expr.inputs)
            depth = anchor.expr.depth() if isinstance(anchor.expr, ExprNode) else anchor.expr.tape.size
            self.revision_monitor.record_revision(
                self.store.bank.annotate(State(obs_vec)), edit_kind=edit_kind, op_name=edit_op,
                anchor_depth=depth, err_before=anc_va_mae, err_after=va_mae, trials_used=trials_used,
                budget=budget, accepted=accepted, immediate_net=-rev_cost,
                attn_hit=bool(set(inputs).intersection(self.revision_monitor.recent_attention_names)),
                origin_ref=rev_rec.ref,
            )
        return (
            {
                "ran": True,
                "anchor": anchor.expr_id,
                "edit_kind": edit_kind,
                "trials": trials_used,
                "installed": installed_id,
                "expr": accepted_expr.format() if (accepted and accepted_expr is not None) else None,
                "va_rel_gain": round(rel_gain, 4),
            },
            -rev_cost,
            rev_rec.ref,
        )

    def _exec_study(self, fact_index: int) -> Tuple[Dict[str, Any], float, Optional[OperationRef]]:
        """Processor instruction STUDY: recursive search over atomic ops + active LiftedOperators."""
        n_hist = len(self.store.short_term)
        if n_hist < self.gcfg.min_facts_to_study:
            return {"ran": False, "reason": "insufficient_facts"}, 0.0, None

        self.total_studies += 1
        self._steps_since_study = 0
        # Only readings already visible when each prediction was frozen are eligible.
        extra_drive = self.executor.memory.operands() if self.gcfg.enable_internal_operands else ()
        derived_active = self.store.active_derived_names() if self.gcfg.enable_derived_concepts else ()
        ctx_set = set(self.store.context_names)
        extra_all = tuple(dict.fromkeys([*extra_drive, *derived_active, *self.store.context_names]))
        mat_all, y_all, b_all = self.store.recent_batch(self.gcfg.history_window, extra_inputs=extra_all)
        win = len(y_all)
        split = max(int(0.75 * win), 6)
        if win - split < 3:
            return {"ran": False, "reason": "holdout_too_small"}, 0.0, None

        mat_tr = {nm: arr[:split] for nm, arr in mat_all.items()}
        mat_va = {nm: arr[split:] for nm, arr in mat_all.items()}
        mat_drive_tr = {nm: arr for nm, arr in mat_tr.items() if nm not in ctx_set}
        y_tr, y_va = y_all[:split], y_all[split:]
        b_va = b_all[split:]
        base_va_mae = float(np.mean(np.abs(y_va - b_va)))
        if base_va_mae < 1e-4:
            return {"ran": False, "reason": "baseline_already_exact"}, 0.0, None

        operands = self._nominate_operands(mat_drive_tr, y_tr, b_all[:split])
        lifted_active = self.store.op_pool.active_operators()
        lifted_all = self.store.op_pool.operators
        budget = self.kernel.config.max_search_trials
        bridge_reserve = min(96, budget // 3) if self.gcfg.enable_bidirectional_bridge else 0
        gate_reserve = min(32, budget // 5) if self.gcfg.enable_conditional_gating else 0
        shallow_budget = max(budget - bridge_reserve - gate_reserve, 16)
        trials_used = 0

        d1_pool: List[Tuple[float, ExprNode, np.ndarray]] = []
        best_expr: Optional[ExprNode] = None
        best_scale: float = 1.0
        best_bias: float = 0.0
        best_tr_mae: float = float(np.mean(np.abs(y_tr - b_all[:split])))
        best_tr_obj: float = best_tr_mae
        y_tr_mean = float(np.mean(y_tr))
        y_tr_c = y_tr - y_tr_mean

        def _fit_affine(arr: np.ndarray) -> Tuple[float, float]:
            if not self.gcfg.calibrate_linear:
                return 1.0, 0.0
            a_mean = float(np.mean(arr))
            a_c = arr - a_mean
            denom = float(np.dot(a_c, a_c))
            if denom < 1e-8:
                return 1.0, 0.0
            sc = float(np.dot(a_c, y_tr_c) / denom)
            bi = y_tr_mean - sc * a_mean
            if not (isfinite(sc) and isfinite(bi)):
                return 1.0, 0.0
            if abs(sc - 1.0) < 1e-3 and abs(bi) < 1e-3:
                return 1.0, 0.0
            return sc, bi

        def _try_expr(expr: ExprNode) -> Optional[np.ndarray]:
            nonlocal trials_used, best_expr, best_scale, best_bias, best_tr_mae, best_tr_obj
            if trials_used >= budget:
                return None
            trials_used += 1
            arr = expr.eval_batch(mat_tr, atomic_ops=self.atomics, lifted_ops=lifted_all)
            if arr is None:
                return None
            sc, bi = _fit_affine(arr)
            pred_tr = sc * arr + bi
            mae = float(np.mean(np.abs(y_tr - pred_tr)))
            obj = mae + self.gcfg.parsimony_penalty * expr.size()
            if obj < best_tr_obj - 1e-6:
                best_tr_obj = obj
                best_tr_mae = mae
                best_expr = expr
                best_scale = sc
                best_bias = bi
            return arr

        ordered_lifted = sorted(
            lifted_active.values(),
            key=lambda o: (o.newborn_trials_remaining > 0, o.live_net_gain, o.mdl_gain),
            reverse=True,
        )
        pairs = [(operands[i], operands[j]) for i in range(len(operands)) for j in range(i + 1, len(operands))]
        if self.gcfg.enable_coverage_nomination:
            pairs.sort(key=lambda ab: self._pair_trial_counts[(min(ab), max(ab))])

        # Phase A: Active grown LiftedOperators (newborn priority -> recursive leverage)
        for lop in ordered_lifted:
            if trials_used >= budget:
                break
            if lop.arity == 1:
                for a in operands:
                    if trials_used >= budget:
                        break
                    ex = ExprNode("call", lop.op_id, (ExprNode("var", a),))
                    arr = _try_expr(ex)
                    if arr is not None:
                        d1_pool.append((float(np.mean(np.abs(y_tr - arr))), ex, arr))
            elif lop.arity == 2:
                for a, b in pairs:
                    if trials_used >= budget:
                        break
                    ex = ExprNode("call", lop.op_id, (ExprNode("var", a), ExprNode("var", b)))
                    arr = _try_expr(ex)
                    if arr is not None:
                        d1_pool.append((float(np.mean(np.abs(y_tr - arr))), ex, arr))
                    if best_tr_mae < 1e-3:
                        break
            elif lop.arity == 3:
                for i in range(len(operands)):
                    for j in range(i + 1, len(operands)):
                        for k in range(len(operands)):
                            if k == i or k == j or trials_used >= budget:
                                continue
                            ex = ExprNode("call", lop.op_id, (ExprNode("var", operands[i]), ExprNode("var", operands[j]), ExprNode("var", operands[k])))
                            arr = _try_expr(ex)
                            if arr is not None:
                                a_std = float(np.std(arr)) + 1e-8
                                y_std = float(np.std(y_tr)) + 1e-8
                                c_lin = abs(float(np.mean((arr - arr.mean()) * (y_tr - y_tr.mean()))) / (a_std * y_std))
                                aa, ay = np.abs(arr), np.abs(y_tr)
                                c_mod = abs(float(np.mean((aa - aa.mean()) * (ay - ay.mean()))) / ((float(np.std(aa)) + 1e-8) * (float(np.std(ay)) + 1e-8)))
                                d1_pool.append((-max(c_lin, c_mod), ex, arr))
                            if best_tr_mae < 1e-3:
                                break

        # Phase B: Initial Atomic Operators (Depth 1)
        unary_pool: List[Tuple[float, ExprNode, np.ndarray]] = []
        if best_tr_mae >= 1e-3:
            for a in operands:
                if trials_used >= budget:
                    break
                for uop in ("sq", "abs", "neg"):
                    ex = ExprNode("call", uop, (ExprNode("var", a),))
                    arr = _try_expr(ex)
                    if arr is not None:
                        sc_u, bi_u = _fit_affine(arr)
                        u_mae = float(np.mean(np.abs(y_tr - (sc_u * arr + bi_u))))
                        d1_pool.append((u_mae, ex, arr))
                        if uop in ("sq", "abs"):
                            unary_pool.append((u_mae, ex, arr))
            for a, b in pairs:
                if trials_used >= budget:
                    break
                self._pair_trial_counts[(min(a, b), max(a, b))] += 1
                for bop in ("add", "mul", "sub"):
                    if trials_used >= budget:
                        break
                    ex = ExprNode("call", bop, (ExprNode("var", a), ExprNode("var", b)))
                    arr = _try_expr(ex)
                    if arr is not None:
                        sc_b, bi_b = _fit_affine(arr)
                        b_mae = float(np.mean(np.abs(y_tr - (sc_b * arr + bi_b))))
                        d1_pool.append((b_mae, ex, arr))
                    if best_tr_mae < 1e-3:
                        break

        # Phase C: Depth-2 Composition
        # C1: Symmetric pairwise composition over top unary nonlinearities (e.g. abs(a)+abs(b), sq(a)+sq(b), max2(abs(a),abs(b)))
        if self.gcfg.max_depth >= 2 and best_tr_mae >= 1e-3 and trials_used < budget and len(unary_pool) >= 2:
            unary_pool.sort(key=lambda item: item[0])
            top_u = unary_pool[: min(6, len(unary_pool))]
            for i in range(len(top_u)):
                for j in range(i + 1, len(top_u)):
                    if trials_used >= budget or best_tr_mae < 1e-3:
                        break
                    ex_i, ex_j = top_u[i][1], top_u[j][1]
                    if ex_i.referenced_vars() == ex_j.referenced_vars():
                        continue
                    for bop in ("add", "max2"):
                        if trials_used >= budget:
                            break
                        _try_expr(ExprNode("call", bop, (ex_i, ex_j)))
                        if best_tr_mae < 1e-3:
                            break

        # C2: Disjoint composition combining top D1 intermediates (including LiftedOperators!) with fresh operands
        if self.gcfg.max_depth >= 2 and best_tr_mae >= 1e-3 and trials_used < shallow_budget and d1_pool:
            d1_pool.sort(key=lambda item: (0 if item[1].value in lifted_active else 1, item[0]))
            top_d1 = d1_pool[: min(28, len(d1_pool))]
            for _, sub_ex, _ in top_d1:
                if trials_used >= shallow_budget or best_tr_mae < 1e-3:
                    break
                sub_vars = set(sub_ex.referenced_vars())
                for c in [v for v in operands if v not in sub_vars]:
                    if trials_used >= shallow_budget or best_tr_mae < 1e-3:
                        break
                    for bop in ("mul", "add", "sub"):
                        if trials_used >= shallow_budget:
                            break
                        ex2 = ExprNode("call", bop, (sub_ex, ExprNode("var", c)))
                        _try_expr(ex2)
                        if best_tr_mae < 1e-3:
                            break

        # Phase D (v3.3): Bidirectional Crack-Meeting & Progressive Residual Refinement (strictly within F2 budget!)
        bridge_cap = budget - gate_reserve
        if self.gcfg.enable_bidirectional_bridge and best_tr_mae >= 1e-2 and trials_used < bridge_cap:
            rem_budget = bridge_cap - trials_used
            bres = self.bridge.solve(
                mat_tr,
                y_tr,
                mat_va,
                y_va,
                b_all[split:],
                operands,
                lifted_ops=lifted_all,
                cooccurrence=self.store.cooccurrence,
                budget_trials=rem_budget,
                calibrate_linear=self.gcfg.calibrate_linear,
            )
            trials_used += bres.trials_used
            if bres.best_expr is not None:
                cur_best_obj = base_va_mae
                if best_expr is not None:
                    va_cur = best_expr.eval_batch(mat_va, atomic_ops=self.atomics, lifted_ops=lifted_all)
                    if va_cur is not None:
                        cur_best_obj = (
                            float(np.mean(np.abs(y_va - (best_scale * va_cur + best_bias))))
                            + self.gcfg.parsimony_penalty * best_expr.size()
                        )
                bridge_obj = bres.best_val_mae + self.gcfg.parsimony_penalty * bres.best_expr.size()
                if bridge_obj + 1e-6 < cur_best_obj:
                    p_tr_b = bres.best_expr.eval_batch(mat_tr, atomic_ops=self.atomics, lifted_ops=lifted_all)
                    if p_tr_b is not None:
                        sc_b, bi_b = _fit_affine(p_tr_b)
                        best_expr = bres.best_expr
                        best_scale = sc_b
                        best_bias = bi_b
                        best_tr_mae = float(np.mean(np.abs(y_tr - (sc_b * p_tr_b + bi_b))))

        # Phase E (v3.12): Continuous Conditional Gating / Piecewise Rule Discovery (strictly within F2 budget!)
        if self.gcfg.enable_conditional_gating and best_tr_mae >= 1e-2 and trials_used < budget:
            rem_gate_budget = budget - trials_used
            cur_va_mae = min(base_va_mae, float(np.mean(np.abs(y_va - y_tr_mean))))
            global_pred_tr = None
            if best_expr is not None:
                va_cur = best_expr.eval_batch(mat_va, atomic_ops=self.atomics, lifted_ops=lifted_all)
                if va_cur is not None:
                    cur_va_mae = min(cur_va_mae, float(np.mean(np.abs(y_va - (best_scale * va_cur + best_bias)))))
                tr_cur = best_expr.eval_batch(mat_tr, atomic_ops=self.atomics, lifted_ops=lifted_all)
                if tr_cur is not None:
                    global_pred_tr = best_scale * tr_cur + best_bias
            extra_branches: List[ExprNode] = []
            if best_expr is not None:
                extra_branches.append(best_expr)
            d1_pool.sort(key=lambda item: item[0])
            for _, ex_d1, _ in d1_pool[:12]:
                extra_branches.append(ex_d1)
            gate_ops = list(dict.fromkeys([*self.store.obs_names, *self.store.context_names]))
            gres = discover_conditional_gate(
                mat_tr,
                y_tr,
                mat_va,
                y_va,
                drive_operands=operands,
                gate_operands=gate_ops,
                best_global_va_mae=cur_va_mae,
                global_pred_tr=global_pred_tr,
                extra_branch_exprs=extra_branches,
                atomic_ops=self.atomics,
                lifted_ops=lifted_all,
                budget_trials=rem_gate_budget,
                calibrate_linear=self.gcfg.calibrate_linear,
                min_gate_rel_gain=self.gcfg.gate_min_rel_gain,
                parsimony_penalty=self.gcfg.parsimony_penalty,
            )
            trials_used += gres.trials_used
            if gres.best_expr is not None:
                p_tr_g = gres.best_expr.eval_batch(mat_tr, atomic_ops=self.atomics, lifted_ops=lifted_all)
                if p_tr_g is not None:
                    best_expr = gres.best_expr
                    best_scale = 1.0
                    best_bias = 0.0
                    best_tr_mae = float(np.mean(np.abs(y_tr - p_tr_g)))

        # Phase F (v3.13): Hidden-State Diagnostic Routing -> Online Stateful RuleProgram Growth!
        # Only activates when causal temporal self-diagnosis detects unobserved hidden-state dynamics
        # (zero wasted trials on pure noise or solved stateless laws!).
        stateful_prog: Optional[RuleProgram] = None
        stateful_desc: Optional[str] = None
        stateful_va_mae: Optional[float] = None
        if self.gcfg.enable_stateful_growth and best_tr_mae >= 1e-2:
            cur_tr_mae = float(np.mean(np.abs(y_tr - b_all[:split])))
            cur_va_mae = min(base_va_mae, float(np.mean(np.abs(y_va - y_tr_mean))))
            pred_all = b_all
            if best_expr is not None:
                p_all = best_expr.eval_batch(mat_all, atomic_ops=self.atomics, lifted_ops=lifted_all)
                if p_all is not None and len(p_all) == len(y_all):
                    cal_all = best_scale * p_all + best_bias
                    pred_all = cal_all
                    cur_tr_mae = min(cur_tr_mae, float(np.mean(np.abs(y_tr - cal_all[:split]))))
                    cur_va_mae = min(cur_va_mae, float(np.mean(np.abs(y_va - cal_all[split:]))))
            hs = diagnose_hidden_state(
                y_all,
                pred_all,
                mat={nm: mat_all[nm] for nm in self.store.obs_names if nm in mat_all},
                threshold=self.gcfg.stateful_diag_threshold,
            )
            if hs.is_stateful and cur_va_mae >= 1e-2:
                pool = [fr for fr in self.store.short_term if fr.fact_index >= self.store._regime_start_fact]
                if not pool:
                    pool = self.store.short_term
                seq_frames = [(fr.node_map, float(fr.actual_y)) for fr in pool[-win:]]
                extra_drv: List[ExprNode] = []
                if best_expr is not None:
                    extra_drv.append(best_expr)
                d1_pool.sort(key=lambda item: item[0])
                for _, ex_d1, _ in d1_pool[:8]:
                    extra_drv.append(ex_d1)
                rem_st = max(budget - trials_used, 0)
                if rem_st < 24:
                    rem_st = min(36, budget)
                sres = discover_stateful_program(
                    seq_frames,
                    operands=operands,
                    extra_drive_exprs=extra_drv,
                    lifted_ops=lifted_all,
                    best_stateless_tr_mae=cur_tr_mae,
                    best_stateless_va_mae=cur_va_mae,
                    budget_trials=rem_st,
                    min_rel_gain=self.gcfg.stateful_min_rel_gain,
                    max_program_steps=self.kernel.config.max_program_steps,
                )
                trials_used += sres.trials_used
                if sres.program is not None:
                    stateful_prog = sres.program
                    stateful_desc = sres.description
                    stateful_va_mae = sres.val_mae

        self.total_search_trials += trials_used
        study_cost = trials_used * self.kernel.config.trial_cost
        self.kernel.total_cost_spent += study_cost
        study_rec = self.kernel.ledger.record(
            fact_index,
            "study",
            "study",
            cost=study_cost,
            reason=f"trials={trials_used}",
            is_growth_origin=True,
        )

        if stateful_prog is not None and stateful_va_mae is not None:
            const_va_mae = float(np.mean(np.abs(y_va - y_tr_mean)))
            ref_va_mae = min(base_va_mae, const_va_mae)
            st_rel_gain = (ref_va_mae - stateful_va_mae) / max(ref_va_mae, 1e-8)
            if st_rel_gain >= self.gcfg.min_holdout_rel_gain:
                eid = f"E{self._next_expr_id:04d}"
                be_st = BoundExpression(
                    expr_id=eid,
                    expr=stateful_prog,
                    origin_ref=study_rec.ref,
                    status="shadow",
                )
                try:
                    self.executor.prepare(be_st)
                    reg_be, is_new_be = self.store.register_bound_expr(be_st)
                    if is_new_be:
                        self._next_expr_id += 1
                    self._stagnation_steps = 0
                    return (
                        {
                            "ran": True,
                            "trials": trials_used,
                            "budget_hit": trials_used >= budget,
                            "diagnosis": "verified_holdout",
                            "nominated": operands,
                            "installed": reg_be.expr_id,
                            "expr": stateful_desc or stateful_prog.format(),
                            "stateful": True,
                            "lifted": None,
                            "va_rel_gain": round(st_rel_gain, 4),
                        },
                        -study_cost,
                        study_rec.ref,
                    )
                except ValueError:
                    pass

        if best_expr is None:
            self._stagnation_steps += 1
            cause = "budget_exhausted" if trials_used >= budget else "no_signal"
            return {"ran": True, "trials": trials_used, "budget_hit": trials_used >= budget, "diagnosis": cause, "installed": None, "lifted": None}, -study_cost, study_rec.ref

        va_arr = best_expr.eval_batch(mat_va, atomic_ops=self.atomics, lifted_ops=lifted_all)
        if va_arr is None:
            self._stagnation_steps += 1
            return {"ran": True, "trials": trials_used, "budget_hit": trials_used >= budget, "diagnosis": "eval_invalid", "installed": None, "lifted": None}, -study_cost, study_rec.ref

        va_mae = float(np.mean(np.abs(y_va - (best_scale * va_arr + best_bias))))
        const_va_mae = float(np.mean(np.abs(y_va - y_tr_mean)))
        ref_va_mae = min(base_va_mae, const_va_mae)
        tr_rel_gain = (float(np.mean(np.abs(y_tr - b_all[:split]))) - best_tr_mae) / max(float(np.mean(np.abs(y_tr - b_all[:split]))), 1e-8)
        rel_gain = (ref_va_mae - va_mae) / max(ref_va_mae, 1e-8)
        if rel_gain < self.gcfg.min_holdout_rel_gain:
            self._stagnation_steps += 1
            if tr_rel_gain >= self.gcfg.min_holdout_rel_gain:
                cause = "holdout_overfit"
            elif trials_used >= budget:
                cause = "budget_exhausted"
            else:
                cause = "no_signal"
            return {
                "ran": True,
                "trials": trials_used,
                "budget_hit": trials_used >= budget,
                "diagnosis": cause,
                "tr_rel_gain": round(tr_rel_gain, 4),
                "va_rel_gain": round(rel_gain, 4),
                "nominated": operands,
                "installed": None,
                "lifted": None,
            }, -study_cost, study_rec.ref

        # Passed internal holdout -> register into UnifiedNodeStore as SHADOW (must still pass Kernel F4!)
        eid = f"E{self._next_expr_id:04d}"
        be_new = BoundExpression(
            expr_id=eid,
            expr=best_expr,
            origin_ref=study_rec.ref,
            scale=best_scale,
            bias=best_bias,
            status="shadow",
        )
        try:
            self.executor.prepare(be_new)
        except ValueError as exc:
            self._stagnation_steps += 1
            return {"ran": True, "trials": trials_used, "diagnosis": "invalid_program",
                    "reason": str(exc), "installed": None, "lifted": None}, -study_cost, study_rec.ref
        reg_be, is_new_be = self.store.register_bound_expr(be_new)
        if is_new_be:
            self._next_expr_id += 1
        self._stagnation_steps = 0

        # Autonomous Lifting into UnifiedNodeStore op_pool
        lifted_id: Optional[str] = None
        if self.gcfg.enable_lifting and best_expr.depth() >= 2:
            op_id = f"OP{self._next_op_id:03d}"
            mdl_gain = float((base_va_mae - va_mae) * len(y_va))
            lop = lift_expression(
                best_expr,
                op_id,
                study_rec.ref,
                mdl_gain=mdl_gain,
                newborn_trials=self.gcfg.newborn_trials,
                status="shadow",
            )
            if lop is not None:
                reg_op, is_new_op = self.store.op_pool.register_shadow(lop)
                if is_new_op:
                    # A rejected or already known definition has no new growth origin.
                    reg_op.origin_ref = self.kernel.ledger.record(
                        fact_index, "lift", "lift_operator",
                        parents=(study_rec.ref, *(lifted_all[n].origin_ref for n in reg_be.lifted_parents)),
                        target=op_id, cost=self.kernel.config.lift_cost, is_growth_origin=True,
                    ).ref
                    self.kernel.total_cost_spent += self.kernel.config.lift_cost
                    self._next_op_id += 1
                if rel_gain >= 0.75:
                    self.store.op_pool.promote(reg_op.op_id)
                lifted_id = reg_op.op_id

        return (
            {
                "ran": True,
                "trials": trials_used,
                "budget_hit": trials_used >= budget,
                "diagnosis": "verified_holdout",
                "nominated": operands,
                "installed": reg_be.expr_id,
                "expr": best_expr.format(),
                "lifted": lifted_id,
                "va_rel_gain": round(rel_gain, 4),
            },
            -study_cost,
            study_rec.ref,
        )

    def settle(self, receipt: FrozenForecast, actual_y: float) -> Dict[str, Any]:
        """Settle frozen forecast, route royalties to processor, and dispatch next internal instruction."""
        policy = self.retention
        report = self.kernel.commit_fact(receipt, actual_y, review_retention=policy is not None)
        if policy is not None and "initial_keep" in report:
            policy.decide(self, receipt, report)
        self._finish_fact(receipt, report)
        if policy is not None:
            policy.observe(self, receipt, report)
        return report

    def _finish_fact(self, receipt: FrozenForecast, report: Dict[str, Any]) -> None:
        """Apply all consequences of the settled fact, including the retention decision."""
        actual_y = report["actual_y"]
        cur_err = float(report["formal_err"])
        self._last_surprise = cur_err
        self._steps_since_study += 1
        self._steps_since_wake += 1
        self._steps_since_gate_probe += 1

        # General self-monitoring regime-shift detection:
        # Either an active expression degraded & demoted, OR surprise spiked sharply after a calm streak!
        surprise_spike = (self._calm_streak >= 8 and cur_err > max(4.0 * self._surprise_ema, 0.25))
        if cur_err < self.gcfg.study_surprise_threshold:
            self._calm_streak += 1
        else:
            self._calm_streak = 0
        self._surprise_ema = 0.85 * self._surprise_ema + 0.15 * cur_err if receipt.fact_index > 0 else cur_err

        if report["demoted"] or surprise_spike:
            if report["demoted"]:
                for did in report["demoted"]:
                    be_d = self.store.bound_exprs.get(did)
                    if be_d is not None and be_d.shadow_verified:
                        self._last_anchor_id = did
            boundary = receipt.fact_index if surprise_spike else max(0, receipt.fact_index - 2)
            self.store.mark_regime_boundary(boundary)
            self._stagnation_steps = 0
            self._revise_failures_this_regime = 0
            self._dynamic_top_k = int(self.gcfg.top_k_operands)
            for ck in list(self.processor.ctx_counts.keys()):
                if ck[0] and not ck[2]:  # re-open fresh exploration in non-stagnant high-surprise contexts
                    self.processor.ctx_counts[ck][INSTR_WAKE] = 0
                    self.processor.ctx_counts[ck][INSTR_REVISE] = 0
                    self.processor.ctx_counts[ck][INSTR_STUDY] = 0

        if self.revision_monitor is not None:
            self.revision_monitor.observe_committed_fact(
                receipt.node_map,
                formal_pred=receipt.formal_pred,
                actual_y=actual_y,
                regime_reset=bool(report["demoted"] or surprise_spike),
            )

        # Route cross-round Royalty Credit straight into ExperienceProcessor & RevisionMonitor!
        royalties = report["royalties"]
        if royalties:
            self.processor.apply_royalties(royalties)
            if self.revision_monitor is not None:
                self.revision_monitor.apply_royalties(royalties)
            self._stagnation_steps = 0

        # Promote lifted parents & crystallize compact derived concepts from newly promoted rules
        for eid in report["promoted"]:
            be = self.store.bound_exprs.get(eid)
            if be is not None:
                for lop_id in be.lifted_parents:
                    self.store.op_pool.promote(lop_id)
                if self.gcfg.enable_derived_concepts and isinstance(be.expr, ExprNode):
                    self.store.promote_derived_concept(
                        be.expr,
                        be.origin_ref,
                        initial_gain=max(0.0, be.mean_shadow_gain),
                    )
        # Credit live uses & net gain to any derived concept nodes referenced by the executed rule
        if self.gcfg.enable_derived_concepts and receipt.chosen_expr_id is not None:
            be_live = self.store.bound_exprs.get(receipt.chosen_expr_id)
            if be_live is not None and isinstance(be_live.expr, ExprNode):
                for vname in be_live.expr.referenced_vars():
                    dspec = self.store.derived_nodes.get(vname)
                    if dspec is not None and dspec.status == "active":
                        dspec.uses += 1
                        dspec.net_gain += float(report["net_mae_gain"])

        # Experience-Driven Processor Dispatch over {NOOP_STOP, WAKE_ARCHIVE, STUDY}
        high_surprise = report["formal_err"] >= self.gcfg.study_surprise_threshold
        has_archive = self.store.can_wake(report["capacity_demoted"])
        regime_len = self.store.current_regime_len()
        evidence_mature = regime_len >= 36
        # When evidence matures for the first time in a regime, clear early-sample stagnation once
        if regime_len == 36 and high_surprise:
            self._stagnation_steps = 0
        stagnant = self._stagnation_steps >= self.gcfg.stagnation_threshold
        can_wake = has_archive and self.gcfg.enable_archive_wake and self._steps_since_wake >= self.gcfg.wake_cooldown and regime_len >= 3
        can_study = regime_len >= self.gcfg.min_facts_to_study and self._steps_since_study >= self.gcfg.study_cooldown
        can_revise = (
            self.revision_monitor is not None
            and can_study
            and self._revise_failures_this_regime < 1
            and self._select_revision_anchor() is not None
        )

        ctx_key = (high_surprise, has_archive, stagnant, evidence_mature)
        legal: List[str] = [INSTR_NOOP]
        if high_surprise and can_wake:
            legal.append(INSTR_WAKE)
        if high_surprise and can_revise:
            legal.append(INSTR_REVISE)
        if high_surprise and can_study:
            legal.append(INSTR_STUDY)

        # v3.9 MemoryStudyGate: causal signed-error learnability check (vetoes pure-noise waste & breaks NOOP lock!)
        gate_event: Optional[Dict[str, Any]] = None
        if self.memory_gate is not None and high_surprise:
            is_stopped_or_stagnant = stagnant or self.processor.ctx_value[ctx_key].get(INSTR_STUDY, 0.0) < 0.0
            want_probe_reopen = (
                is_stopped_or_stagnant
                and self._steps_since_gate_probe >= self.gcfg.memory_gate_probe_interval
                and len(self.store.short_term) >= 24
            )
            want_pre_veto = (can_study or can_revise) and regime_len >= 24
            if want_probe_reopen or want_pre_veto:
                frames_for_gate = (
                    self.store.short_term[-36:]
                    if is_stopped_or_stagnant
                    else [fr for fr in self.store.short_term if fr.fact_index >= self.store._regime_start_fact][-36:]
                )
                reading = self.memory_gate.evaluate(frames_for_gate, self.store.obs_names)
                if reading is not None:
                    eff_gain = reading.recall_gain
                    temp_score = 0.0
                    if self.gcfg.enable_stateful_growth and len(frames_for_gate) >= 12:
                        y_g = np.asarray([float(fr.actual_y) for fr in frames_for_gate], dtype=np.float64)
                        p_g = np.asarray(
                            [float(fr.formal_pred if fr.formal_pred is not None else fr.baseline_pred) for fr in frames_for_gate],
                            dtype=np.float64,
                        )
                        mat_g = {
                            nm: np.asarray([float(fr.node_map.get(nm, 0.0)) for fr in frames_for_gate], dtype=np.float64)
                            for nm in self.store.obs_names
                        }
                        hs_g = diagnose_hidden_state(
                            y_g, p_g, mat=mat_g, threshold=self.gcfg.stateful_diag_threshold
                        )
                        temp_score = hs_g.temporal_score
                        if temp_score > eff_gain:
                            eff_gain = temp_score
                    self._steps_since_gate_probe = 0
                    self._last_recall_gain = eff_gain
                    obs_cost = reading.distance_pairs * self.kernel.config.eval_cost * 0.02
                    self.kernel.total_cost_spent += obs_cost
                    self.kernel.ledger.record(
                        receipt.fact_index,
                        "observe",
                        "memory_study_gate",
                        cost=obs_cost,
                        reason=f"gain={eff_gain:.4f},temp={temp_score:.4f},n={reading.n_frames}",
                    )
                    gate_event = {
                        "recall_gain": round(eff_gain, 4),
                        "temporal_score": round(temp_score, 4),
                        "obs_cost": round(obs_cost, 5),
                        "action": "pass",
                    }
                    if is_stopped_or_stagnant and eff_gain >= self.gcfg.memory_gate_reopen_gain:
                        # World became learnable again after noise/stop -> break irreversible NOOP lock!
                        self.memory_gate.total_reopens += 1
                        boundary = max(0, receipt.fact_index - reading.n_frames)
                        self.store.mark_regime_boundary(boundary)
                        self._stagnation_steps = 0
                        self._revise_failures_this_regime = 0
                        for ck in list(self.processor.ctx_counts.keys()):
                            if ck[0]:
                                self.processor.ctx_counts[ck][INSTR_REVISE] = 0
                                self.processor.ctx_counts[ck][INSTR_STUDY] = 0
                                if self.processor.ctx_value[ck].get(INSTR_STUDY, 0.0) < 0.0:
                                    self.processor.ctx_value[ck][INSTR_STUDY] = 0.0
                                if self.processor.ctx_value[ck].get(INSTR_REVISE, 0.0) < 0.0:
                                    self.processor.ctx_value[ck][INSTR_REVISE] = 0.0
                        stagnant = False
                        ctx_key = (high_surprise, has_archive, stagnant, True)
                        if INSTR_STUDY not in legal:
                            legal.append(INSTR_STUDY)
                        gate_event["action"] = "reopen"
                    elif want_pre_veto and eff_gain < self.gcfg.memory_gate_min_gain:
                        # Similar inputs show no consistent error -> veto wasteful search on noise!
                        self.memory_gate.total_vetoes += 1
                        legal = [i for i in legal if i not in (INSTR_STUDY, INSTR_REVISE)]
                        self._stagnation_steps += 1
                        gate_event["action"] = "veto"

        if self.gcfg.enable_experience_dispatch:
            # Periodic ultra-low-cost WAKE_ARCHIVE heartbeat during prolonged stagnation so the
            # system can detect when the world exits an unlearnable noise regime back into known territory!
            if high_surprise and stagnant and can_wake and self._steps_since_wake >= 20:
                chosen_instr = INSTR_WAKE
                self.processor.dispatch_counts[INSTR_WAKE] += 1
            else:
                chosen_instr = self.processor.choose(ctx_key, legal)
        else:
            # Legacy fixed fallback for paired G3 ablation
            chosen_instr = INSTR_STUDY if INSTR_STUDY in legal else INSTR_NOOP

        instr_out: Dict[str, Any] = {"instruction": chosen_instr, "ctx": ctx_key}
        if gate_event is not None:
            instr_out["memory_gate"] = gate_event
        if chosen_instr == INSTR_WAKE:
            detail, imm_net, oref = self._exec_wake_archive(report)
            self.processor.record_execution(ctx_key, chosen_instr, imm_net, origin_ref=oref)
            instr_out.update(detail)
        elif chosen_instr == INSTR_REVISE:
            anchor = self._select_revision_anchor()
            if self.retention is not None and anchor is not None:
                anchor = self.retention.choose_anchor(self, receipt, report, ctx_key, anchor)
            detail = self._run_revision(receipt, ctx_key, anchor)
            instr_out.update(detail)
        elif chosen_instr == INSTR_STUDY:
            detail, imm_net, oref = self._exec_study(receipt.fact_index)
            if detail.get("ran"):
                self.processor.record_execution(ctx_key, chosen_instr, imm_net, origin_ref=oref)
                diag = str(detail.get("diagnosis", ""))
                self._last_study_diag = diag
                # Self-runtime adaptation from StudyDiagnosis:
                # If budget was exhausted before finding a solution, focus top_k tighter (down to 4)
                # so Phase C completes inside budget; if solved, restore default top_k!
                if diag == "budget_exhausted" and self._dynamic_top_k > 4:
                    self._dynamic_top_k -= 1
                elif diag == "verified_holdout":
                    self._dynamic_top_k = int(self.gcfg.top_k_operands)
            instr_out.update(detail)

        report["royalties"] = [(str(r), round(v, 4)) for r, v in royalties]
        report["processor"] = instr_out

    def _run_revision(self, receipt, ctx_key, anchor):
        """Execute the same processor instruction in either continuation."""
        detail, imm_net, oref = self._exec_revise(receipt.fact_index, receipt.obs_vec, anchor=anchor)
        if detail.get("ran"):
            self.processor.record_execution(ctx_key, INSTR_REVISE, imm_net, origin_ref=oref)
        return detail
