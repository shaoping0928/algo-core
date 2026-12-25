"""v3.14 Self-Growing Nonlinear & Contact-Switching World Model.

Drop-in compatible with v2 ``RidgeWorldModel`` (``.fit(transitions)`` & ``.predict(state, action, history)``):
  - Keeps fast exact v2 ``RidgeWorldModel`` on every coordinate whose dynamics are already linear.
  - For any coordinate where linear ``RidgeWorldModel`` leaves substantial held-out transition error
    (e.g. quadratic drag, bilinear state-action coupling ``a * x``, or piecewise contact/bounce walls),
    invokes v3 ``SelfGrowingRuntime`` (algebraic + bidirectional bridge + continuous conditional gating)
    to autonomously discover symbolic delta-dynamics ``Δs_j = f(s, a, hist)``.
  - Installs a grown dynamics rule for coordinate ``j`` ONLY if it strictly beats linear
    ``RidgeWorldModel`` by >= 25% on independent chronological held-out transitions.
"""
from __future__ import annotations

from math import isfinite
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.arch.reference import RidgeWorldModel
from core.arch.types import State, StateTransition

from .kernel import BoundExpression, KernelConfig
from .operators import ExprNode
from .runtime import GrowthConfig, SelfGrowingRuntime


class SelfGrowingWorldModel:
    """Hybrid v2-Linear + v3-Self-Growing Symbolic/Gated Dynamics World Model."""

    def __init__(
        self,
        state_dim: int,
        action_space: Sequence[int],
        *,
        ridge: float = 1e-4,
        outcomes: bool = False,
        history_dim: int = 0,
        select_history: bool = False,
        min_rel_improvement: float = 0.25,
        max_search_trials: int = 160,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_space = tuple(int(a) for a in action_space)
        self.ridge = float(ridge)
        self.outcomes = bool(outcomes)
        self.history_dim = int(history_dim)
        self.select_history = bool(select_history)
        self.min_rel_improvement = float(min_rel_improvement)
        self.max_search_trials = int(max_search_trials)

        self.linear_model = RidgeWorldModel(
            state_dim=self.state_dim,
            action_space=self.action_space,
            ridge=self.ridge,
            outcomes=self.outcomes,
            history_dim=self.history_dim,
            select_history=self.select_history,
        )
        self.feat_names: Tuple[str, ...] = tuple(
            [*(f"s{i}" for i in range(self.state_dim)), "a", *(f"h{k}" for k in range(self.history_dim))]
        )
        self.coord_rules: Dict[int, BoundExpression] = {}
        self.coord_runtimes: Dict[int, SelfGrowingRuntime] = {}
        self.coord_val_mae: Dict[int, Tuple[float, float]] = {}  # j -> (linear_va_mae, grown_va_mae)
        self._fitted: bool = False

    def _encode_feature_row(self, state_vec: np.ndarray, action: int, history: np.ndarray) -> np.ndarray:
        row = np.zeros(len(self.feat_names), dtype=np.float64)
        row[: self.state_dim] = state_vec[: self.state_dim]
        row[self.state_dim] = float(action)
        if self.history_dim > 0 and len(history) > 0:
            m = min(self.history_dim, len(history))
            row[self.state_dim + 1 : self.state_dim + 1 + m] = history[:m]
        return row

    def _eval_rule_delta(self, j: int, feat_row: np.ndarray) -> Optional[float]:
        be = self.coord_rules.get(j)
        rt = self.coord_runtimes.get(j)
        if be is None or rt is None or not isinstance(be.expr, ExprNode):
            return None
        env = {nm: float(feat_row[idx]) for idx, nm in enumerate(self.feat_names)}
        val = be.expr.eval_dict(
            env,
            atomic_ops=rt.atomics,
            lifted_ops=rt.store.op_pool.operators,
        )
        if val is None or not isfinite(val):
            return None
        out = be.scale * float(val) + be.bias
        return out if isfinite(out) and abs(out) <= 1e6 else None

    def fit(self, transitions: Sequence[StateTransition]) -> None:
        """Fit linear base first, then grow symbolic/gated delta rules ONLY on nonlinear coordinates."""
        if not transitions:
            return
        self.linear_model.fit(transitions)
        self._fitted = True

        n = len(transitions)
        if n < 32:
            return

        # Per-episode chronological train/val split:
        # - For single-episode datasets, reduces identically to chronological 75%/25% split.
        # - For multi-episode control replay, ensures every regime/polarity is represented in
        #   both train and validation while keeping every val transition chronologically after train.
        ep_buckets: Dict[int, List[int]] = {}
        ep_order: List[int] = []
        for idx, tr in enumerate(transitions):
            ep_id = int(tr.episode)
            if ep_id not in ep_buckets:
                ep_buckets[ep_id] = []
                ep_order.append(ep_id)
            ep_buckets[ep_id].append(idx)

        tr_idx_list: List[int] = []
        va_idx_list: List[int] = []
        tr_ep_buckets: List[List[int]] = []
        for ep_id in ep_order:
            idxs = ep_buckets[ep_id]
            L = len(idxs)
            if L < 2:
                tr_idx_list.extend(idxs)
                tr_ep_buckets.append(idxs)
            else:
                k = max(1, min(L - 1, int(0.75 * L)))
                tr_part = idxs[:k]
                va_part = idxs[k:]
                tr_idx_list.extend(tr_part)
                va_idx_list.extend(va_part)
                tr_ep_buckets.append(tr_part)

        if len(tr_idx_list) < 20 or len(va_idx_list) < 8:
            split = max(int(0.75 * n), 20)
            if n - split < 8:
                return
            tr_idx_list = list(range(split))
            va_idx_list = list(range(split, n))
            tr_ep_buckets = [tr_idx_list]

        tr_trans = [transitions[i] for i in tr_idx_list]
        va_trans = [transitions[i] for i in va_idx_list]

        shadow_lin = RidgeWorldModel(
            state_dim=self.state_dim,
            action_space=self.action_space,
            ridge=self.ridge,
            outcomes=False,
            history_dim=self.history_dim,
            select_history=self.select_history,
        )
        shadow_lin.fit(tr_trans)

        feat_rows = np.asarray(
            [self._encode_feature_row(tr.state.vector, tr.action, tr.history) for tr in transitions],
            dtype=np.float64,
        )
        deltas = np.asarray(
            [tr.next_state.vector[: self.state_dim] - tr.state.vector[: self.state_dim] for tr in transitions],
            dtype=np.float64,
        )
        lin_va_preds = np.asarray(
            [shadow_lin.predict(tr.state, tr.action, tr.history).vector[: self.state_dim] for tr in va_trans],
            dtype=np.float64,
        )
        va_actual_next = np.asarray(
            [tr.next_state.vector[: self.state_dim] for tr in va_trans],
            dtype=np.float64,
        )
        lin_va_maes = np.mean(np.abs(va_actual_next - lin_va_preds), axis=0)
        delta_stds = np.std(deltas, axis=0)

        va_idx_arr = np.asarray(va_idx_list, dtype=int)
        va_mat = {nm: feat_rows[va_idx_arr, idx] for idx, nm in enumerate(self.feat_names)}
        va_deltas = deltas[va_idx_arr]

        # Build episode-balanced training feed (strictly inside tr_idx_list, zero leakage from va_trans!)
        # Round-robin stride across episodes prevents long surviving episodes from drowning out
        # short failing episodes (e.g. 120:3 imbalance) before nonlinear physics is learned.
        n_feed = min(128, len(tr_idx_list))
        if len(tr_ep_buckets) == 1:
            sel = np.linspace(0, len(tr_idx_list) - 1, n_feed, dtype=int)
            feed_idx = [tr_idx_list[int(s)] for s in sel]
        else:
            n_eps = len(tr_ep_buckets)
            # Allocate equal base quota per episode, then fill remaining slots round-robin
            quotas = [min(len(b), max(1, n_feed // n_eps)) for b in tr_ep_buckets]
            rem = n_feed - sum(quotas)
            # Distribute leftover slots evenly across episodes that still have spare transitions
            while rem > 0:
                progressed = False
                for i in range(n_eps):
                    if rem <= 0:
                        break
                    if quotas[i] < len(tr_ep_buckets[i]):
                        quotas[i] += 1
                        rem -= 1
                        progressed = True
                if not progressed:
                    break
            # Sample within each episode via linspace, then interleave across episodes so every
            # sliding history_window inside SelfGrowingRuntime sees all regimes/polarities!
            per_ep_picks: List[List[int]] = []
            for b, q in zip(tr_ep_buckets, quotas):
                if q <= 0:
                    continue
                if q >= len(b):
                    per_ep_picks.append(list(b))
                else:
                    sel = np.linspace(0, len(b) - 1, q, dtype=int)
                    per_ep_picks.append([b[int(s)] for s in sel])
            feed_idx = []
            max_q = max((len(p) for p in per_ep_picks), default=0)
            for k in range(max_q):
                for p in per_ep_picks:
                    if k < len(p):
                        feed_idx.append(p[k])
            feed_idx = feed_idx[:n_feed]

        for j in range(self.state_dim):
            lin_mae = float(lin_va_maes[j])
            std_j = float(delta_stds[j])
            # Linear coordinate already exact -> keep fast RidgeWorldModel with 0 extra overhead!
            if lin_mae <= max(0.02 * std_j, 1e-3):
                self.coord_rules.pop(j, None)
                self.coord_runtimes.pop(j, None)
                continue

            # Evaluate any existing grown rule on fresh va_trans.
            existing_be = self.coord_rules.get(j)
            existing_rt = self.coord_runtimes.get(j)
            ex_mae: Optional[float] = None
            if existing_be is not None and existing_rt is not None and isinstance(existing_be.expr, ExprNode):
                arr = existing_be.expr.eval_batch(
                    va_mat,
                    atomic_ops=existing_rt.atomics,
                    lifted_ops=existing_rt.store.op_pool.operators,
                )
                if arr is not None:
                    pred_ex = existing_be.scale * arr + existing_be.bias
                    if np.all(np.isfinite(pred_ex)):
                        ex_mae = float(np.mean(np.abs(va_deltas[:, j] - pred_ex)))
                        if ex_mae <= lin_mae * (1.0 - self.min_rel_improvement) and ex_mae <= max(0.03 * std_j, 2e-3):
                            self.coord_val_mae[j] = (lin_mae, ex_mae)
                            continue

            # Grow a symbolic/gated delta-dynamics rule on tr_trans ONLY (strictly zero leakage from va_trans!)
            rt = SelfGrowingRuntime(
                self.feat_names,
                kernel_config=KernelConfig(
                    max_search_trials=self.max_search_trials,
                    max_active_exprs=3,
                    min_shadow_trials=5,
                    min_shadow_mae_gain=max(0.01, 0.05 * lin_mae),
                ),
                growth_config=GrowthConfig(
                    enable_lifting=True,
                    enable_coverage_nomination=True,
                    enable_bidirectional_bridge=True,
                    enable_conditional_gating=True,
                    enable_local_revision=False,
                    enable_internal_operands=False,
                    calibrate_linear=True,
                    min_facts_to_study=16,
                    study_cooldown=8,
                    study_surprise_threshold=max(1e-3, 0.05 * std_j),
                    top_k_operands=min(len(self.feat_names), 6),
                    max_depth=2,
                    min_holdout_rel_gain=0.15,
                    history_window=min(96, len(feed_idx)),
                ),
                stream=f"world_coord_{j}",
            )
            for idx in feed_idx:
                rt.settle(rt.predict(feat_rows[int(idx)]), float(deltas[int(idx), j]))

            # Evaluate all verified active ExprNodes strictly on independent va_trans
            best_be: Optional[BoundExpression] = None
            best_va_mae = lin_mae
            for be in rt.store.active_exprs().values():
                if not isinstance(be.expr, ExprNode):
                    continue
                arr = be.expr.eval_batch(
                    va_mat,
                    atomic_ops=rt.atomics,
                    lifted_ops=rt.store.op_pool.operators,
                )
                if arr is None:
                    continue
                pred_d = be.scale * arr + be.bias
                if not np.all(np.isfinite(pred_d)):
                    continue
                mae_j = float(np.mean(np.abs(va_deltas[:, j] - pred_d)))
                if mae_j < best_va_mae:
                    best_va_mae = mae_j
                    best_be = be

            thresh_mae = lin_mae * (1.0 - self.min_rel_improvement)
            new_wins = best_be is not None and best_va_mae <= thresh_mae
            ex_wins = existing_be is not None and ex_mae is not None and ex_mae <= thresh_mae
            if new_wins and (not ex_wins or best_va_mae < float(ex_mae)):
                self.coord_rules[j] = best_be
                self.coord_runtimes[j] = rt
                self.coord_val_mae[j] = (lin_mae, best_va_mae)
            elif ex_wins:
                # Retain the verified existing rule when fresh search did not beat it!
                self.coord_val_mae[j] = (lin_mae, float(ex_mae))
            else:
                self.coord_rules.pop(j, None)
                self.coord_runtimes.pop(j, None)

    def predict(self, state: State, action: int, history: np.ndarray | None = None) -> State:
        """Predict next state using exact linear base + any verified grown nonlinear/contact delta rules."""
        hist = np.zeros(0, dtype=np.float64) if history is None else np.asarray(history, dtype=np.float64)
        pred_state = self.linear_model.predict(state, action, hist)
        if not self.coord_rules:
            return pred_state
        vec = pred_state.vector.copy()
        feat_row = self._encode_feature_row(state.vector, action, hist)
        for j in self.coord_rules:
            d = self._eval_rule_delta(j, feat_row)
            if d is not None:
                vec[j] = float(state.vector[j]) + d
        return State(vec)

    def grown_dynamics_exprs(self) -> Dict[int, str]:
        """Return human-readable symbolic/gated delta expressions grown per nonlinear coordinate."""
        return {j: be.format_calibrated() for j, be in sorted(self.coord_rules.items())}
