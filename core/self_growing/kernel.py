"""Immutable Kernel (Invariants F1-F5) protecting ``UnifiedNodeStore`` + v2 ``RidgeWorldModel``.

Hardware Bus / Clock / MMU analogy:
  - The ``UnifiedNodeStore`` holds ALL memory & storage (working / short-term / long-term / archive).
  - The ``ExperienceProcessor`` only dispatches instructions based on experience.
  - The ``ImmutableKernel`` enforces the 5 physical laws that neither store nor processor can alter:
      F1. Causal Freeze: predictions are locked before ``actual_y`` arrives; each fact settles once.
      F2. Bounded Resource Budget: every internal instruction deducts real cost.
      F3. Provenance Ledger: immutable append-only records with deduplicated Royalty Credit.
      F4. Shadow-to-Commit Gate: newly grown structures must beat the v2 baseline on independent
          post-discovery facts before gaining formal execution authority.
      F5. Active-Set Homeostasis: enforces active capacity caps on ``UnifiedNodeStore``.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from core.arch.provenance import FactRef, OperationRef
from core.arch.reference import RidgeWorldModel
from core.arch.types import Signal, State, StateTransition

from .ledger import ProvenanceLedger
from .nodes import UnifiedNodeStore
from .operators import ExprNode


@dataclass(frozen=True)
class KernelConfig:
    """Immutable physical laws of the self-growing kernel."""

    max_search_trials: int = 160
    max_active_ops: int = 8
    max_archived_ops: int = 64
    max_active_exprs: int = 6
    min_shadow_trials: int = 5
    min_shadow_mae_gain: float = 0.05
    trial_cost: float = 0.002
    lift_cost: float = 0.08
    wake_cost: float = 0.005
    eval_cost: float = 0.001
    baseline_refit_every: int = 8
    baseline_window: int = 256
    royalty_decay: float = 0.85
    royalty_share: float = 0.50


@dataclass
class BoundExpression:
    """One concrete bound expression stored in ``UnifiedNodeStore``."""

    expr_id: str
    expr: ExprNode
    origin_ref: OperationRef
    lifted_parents: Tuple[str, ...] = ()
    scale: float = 1.0
    bias: float = 0.0
    status: str = "shadow"  # "shadow" | "active" | "archived"
    shadow_trials: int = 0
    shadow_mae_gain_sum: float = 0.0
    shadow_base_err_sum: float = 0.0
    shadow_expr_err_sum: float = 0.0
    live_uses: int = 0
    live_mae_gain_sum: float = 0.0
    recent_err_ema: float = 0.0

    @property
    def mean_shadow_gain(self) -> float:
        return self.shadow_mae_gain_sum / max(self.shadow_trials, 1)

    def format_calibrated(self) -> str:
        s = self.expr.format()
        if abs(self.scale - 1.0) < 1e-3 and abs(self.bias) < 1e-3:
            return s
        return f"{self.scale:.3f}*{s}{self.bias:+.3f}"


@dataclass(frozen=True, slots=True)
class FrozenForecast:
    """Immutable pre-fact receipt locked before real outcome arrives (F1)."""

    fact_index: int
    fact_ref: FactRef
    obs_vec: np.ndarray
    node_map: Mapping[str, float]
    baseline_pred: float
    formal_pred: float
    chosen_source: str  # "v2_ridge" | expr_id
    chosen_expr_id: Optional[str]
    shadow_preds: Mapping[str, float]
    eval_cost_spent: float


class ImmutableKernel:
    """Enforces F1-F5 over a shared ``UnifiedNodeStore`` and v2 ``RidgeWorldModel``."""

    def __init__(
        self,
        store: UnifiedNodeStore,
        config: KernelConfig | None = None,
        *,
        stream: str = "self_growing",
    ) -> None:
        self.store = store
        self.obs_dim = int(store.obs_dim)
        self.config = config if config is not None else KernelConfig()
        self.ledger = ProvenanceLedger(
            stream=stream,
            royalty_decay=self.config.royalty_decay,
            royalty_share=self.config.royalty_share,
        )
        # Borrow v2 RidgeWorldModel directly as the pluggable baseline predictor!
        self.v2_predictor = RidgeWorldModel(
            state_dim=self.obs_dim + 1,
            action_space=(0,),
            ridge=1e-2,
            history_dim=0,
            select_history=False,
        )
        self._v2_transitions: List[StateTransition] = []
        self._v2_fitted: bool = False
        self._y_history: List[float] = []
        self._pending: Optional[FrozenForecast] = None
        self.fact_clock: int = 0
        self.total_cost_spent: float = 0.0

    @property
    def pool(self):
        return self.store.op_pool

    def predict_v2_baseline(self, obs_vec: np.ndarray) -> float:
        if self._v2_fitted:
            pad = np.zeros(self.obs_dim + 1, dtype=np.float64)
            pad[: self.obs_dim] = obs_vec[: self.obs_dim]
            pred_state = self.v2_predictor.predict(State(pad), 0, np.zeros(0, dtype=np.float64))
            val = float(pred_state.vector[-1])
            if isfinite(val):
                return val
        if self._y_history:
            return float(np.mean(self._y_history[-32:]))
        return 0.0

    def ensure_ready(self) -> None:
        """Check before encoding an observation, which advances the change detector."""
        if self._pending is not None:
            raise RuntimeError("F1 violation: previous frozen forecast must be settled before next request")

    def freeze_forecast(
        self,
        obs_vec: np.ndarray,
        node_map: Dict[str, float],
        formal_pred: float,
        chosen_source: str,
        chosen_expr_id: Optional[str],
        shadow_preds: Dict[str, float],
        eval_cost_spent: float,
    ) -> FrozenForecast:
        self.ensure_ready()
        idx = self.fact_clock
        base_pred = self.predict_v2_baseline(obs_vec)
        # An immutable buffer prevents the caller from re-enabling NumPy writes.
        snapshot = np.asarray(obs_vec, dtype=np.float64).tobytes()
        receipt = FrozenForecast(
            fact_index=idx,
            fact_ref=FactRef(self.ledger.stream, idx),
            obs_vec=np.frombuffer(snapshot, dtype=np.float64),
            node_map=MappingProxyType(dict(node_map)),
            baseline_pred=base_pred,
            formal_pred=float(formal_pred),
            chosen_source=str(chosen_source),
            chosen_expr_id=chosen_expr_id,
            shadow_preds=MappingProxyType(dict(shadow_preds)),
            eval_cost_spent=float(eval_cost_spent),
        )
        self._pending = receipt
        self.total_cost_spent += receipt.eval_cost_spent
        return receipt

    def commit_fact(self, receipt: FrozenForecast, actual_y: float) -> Dict[str, Any]:
        """Settle one frozen forecast against real ``actual_y``, update v2 predictor, store & shadow gates."""
        # Fact coordinates may coincide across independent runtimes.
        if self._pending is None or receipt is not self._pending:
            raise RuntimeError("F1 violation: settlement does not match pending frozen forecast")

        y = float(actual_y)
        base_err = abs(y - receipt.baseline_pred)
        formal_err = abs(y - receipt.formal_pred)
        net_mae_gain = base_err - formal_err

        # 1. Commit real frame into UnifiedNodeStore Short-Term tier + update v2 RidgeWorldModel
        self.store.commit_short_term(
            fact_index=receipt.fact_index,
            node_map=receipt.node_map,
            actual_y=y,
            baseline_pred=receipt.baseline_pred,
            formal_err=formal_err,
        )
        x_pad = np.zeros(self.obs_dim + 1, dtype=np.float64)
        # Read the frozen bytes independently of the public view's shape or dtype.
        x_pad[: self.obs_dim] = np.frombuffer(receipt.obs_vec, dtype=np.float64)[: self.obs_dim]
        y_pad = np.zeros(self.obs_dim + 1, dtype=np.float64)
        y_pad[-1] = y
        self._v2_transitions.append(
            StateTransition(
                state=State(x_pad),
                action=0,
                next_state=State(y_pad),
                signal=Signal(0.0, 0.0),
                episode=0,
                step=receipt.fact_index,
            )
        )
        if len(self._v2_transitions) > self.config.baseline_window:
            self._v2_transitions = self._v2_transitions[-self.config.baseline_window :]
        self._y_history.append(y)
        if len(self._v2_transitions) >= max(self.obs_dim + 2, 6) and (
            not self._v2_fitted or (receipt.fact_index + 1) % self.config.baseline_refit_every == 0
        ):
            self.v2_predictor.fit(self._v2_transitions)
            self._v2_fitted = True

        # 2. Settle shadow & active bound expressions in UnifiedNodeStore (Kernel F4)
        bound_exprs = self.store.bound_exprs
        promoted: List[str] = []
        demoted_exprs: List[str] = []
        for eid, be in bound_exprs.items():
            if eid not in receipt.shadow_preds:
                continue
            pred_e = receipt.shadow_preds[eid]
            err_e = abs(y - pred_e)
            gain_e = base_err - err_e
            be.recent_err_ema = 0.8 * be.recent_err_ema + 0.2 * err_e if (be.shadow_trials + be.live_uses) > 0 else err_e
            if be.status == "shadow":
                be.shadow_trials += 1
                be.shadow_mae_gain_sum += gain_e
                be.shadow_base_err_sum += base_err
                be.shadow_expr_err_sum += err_e
                if be.shadow_trials >= self.config.min_shadow_trials:
                    if be.mean_shadow_gain >= self.config.min_shadow_mae_gain and be.shadow_expr_err_sum < 0.85 * be.shadow_base_err_sum:
                        be.status = "active"
                        promoted.append(eid)
                        self.ledger.record(
                            receipt.fact_index,
                            "gate",
                            "promote_expr",
                            parents=(be.origin_ref,),
                            target=eid,
                            cost=0.0,
                            reason=f"shadow_gain={be.mean_shadow_gain:.4f}",
                        )
                    elif be.mean_shadow_gain <= 0.0:
                        be.status = "archived"
                        demoted_exprs.append(eid)

        if promoted:
            demoted_exprs.extend(self.store.enforce_expr_capacity(exclude=set(promoted)))

        # 3. Credit live execution & back-propagate deduplicated Royalty Credit along provenance!
        royalties: List[Tuple[OperationRef, float]] = []
        if receipt.chosen_expr_id is not None and receipt.chosen_expr_id in bound_exprs:
            be = bound_exprs[receipt.chosen_expr_id]
            be.live_uses += 1
            be.live_mae_gain_sum += net_mae_gain
            parent_refs = [be.origin_ref]
            for lop_id in be.lifted_parents:
                lop = self.store.op_pool.operators.get(lop_id)
                if lop is not None:
                    lop.live_uses += 1
                    lop.live_net_gain += net_mae_gain - self.config.eval_cost
                    if net_mae_gain > 0.0:
                        lop.live_wins += 1
                    else:
                        lop.counterexamples += 1
                    if lop.newborn_trials_remaining > 0:
                        lop.newborn_trials_remaining -= 1
                    parent_refs.append(lop.origin_ref)
            use_rec = self.ledger.record(
                receipt.fact_index,
                "exec",
                "apply_expr",
                parents=tuple(parent_refs),
                target=be.expr_id,
                cost=receipt.eval_cost_spent,
            )
            if net_mae_gain - receipt.eval_cost_spent > 0.0:
                royalties = self.ledger.credit_royalty(
                    use_rec.ref,
                    receipt.fact_ref,
                    net_mae_gain - receipt.eval_cost_spent,
                )
            # If an active bound expression degrades sharply (regime shift!), demote it cleanly to archive!
            if be.status == "active" and be.live_uses >= 3 and be.recent_err_ema > base_err * 1.15 + 0.15:
                be.status = "archived"
                demoted_exprs.append(be.expr_id)

        self._pending = None
        self.fact_clock += 1

        return {
            "fact_index": receipt.fact_index,
            "actual_y": y,
            "baseline_err": base_err,
            "formal_err": formal_err,
            "net_mae_gain": net_mae_gain,
            "promoted": promoted,
            "demoted": demoted_exprs,
            "royalties": royalties,
        }
