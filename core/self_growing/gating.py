"""v3.12 Continuous Conditional Gating / Piecewise Rule Discovery (Task-Agnostic).

Discovers bounded conditional expressions of the form:
    select(lt(gate_var, threshold), branch_left, branch_right)

Key properties:
  - Compiles natively to ``Tape`` / ``RuleProgram`` using existing atomic ops
    (``lt``, ``select``, ``const``) with exact 1e-10 parity to vectorized ``eval_batch``.
  - Strictly distinguishes ``drive_operands`` (allowed inside branch formulas) from
    ``gate_operands`` (allowed as threshold splitters), enabling control agents to use
    uncontrollable context coordinates as conditional gates without ever letting them
    leak into algebraic risk terms.
  - Enforces strict holdout validation on BOTH branches and a minimum relative gain
    over the best single global expression (preventing overfitting on smooth laws or noise).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .operators import AtomicOp, ExprNode, LiftedOperator


@dataclass(frozen=True)
class ConditionalGateResult:
    """Result of one budgeted conditional-gating discovery pass."""

    best_expr: Optional[ExprNode]
    best_val_mae: float
    gate_var: Optional[str]
    threshold: Optional[float]
    left_expr: Optional[ExprNode]
    right_expr: Optional[ExprNode]
    trials_used: int


def _round_const(val: float) -> float:
    if abs(val) < 1e-6:
        return 0.0
    return float(f"{val:.4g}")


def _wrap_affine_expr(expr: ExprNode, scale: float, bias: float) -> ExprNode:
    """Represent ``scale * expr + bias`` cleanly as a native ``ExprNode``."""
    if expr.kind == "const":
        return ExprNode("const", _round_const(scale * float(expr.value) + bias))
    s = _round_const(scale)
    b = _round_const(bias)
    if abs(s) < 1e-4:
        return ExprNode("const", b)
    if abs(s - 1.0) <= 0.04 and abs(b) <= 0.04:
        return expr
    node = expr if abs(s - 1.0) <= 0.04 else ExprNode("call", "mul", (ExprNode("const", s), expr))
    if abs(b) <= 0.02:
        return node
    return ExprNode("call", "add", (node, ExprNode("const", b)))


def _fit_affine_subset(
    arr: np.ndarray, y: np.ndarray, *, calibrate_linear: bool
) -> Tuple[float, float, float]:
    """Fit 1D affine calibration on a subset and return ``(scale, bias, mae)``."""
    if not calibrate_linear:
        mae = float(np.mean(np.abs(y - arr)))
        return 1.0, 0.0, mae
    raw_mae = float(np.mean(np.abs(y - arr)))
    a_mean = float(np.mean(arr))
    y_mean = float(np.mean(y))
    a_c = arr - a_mean
    denom = float(np.dot(a_c, a_c))
    if denom < 1e-8:
        const_mae = float(np.mean(np.abs(y - y_mean)))
        return 0.0, y_mean, const_mae
    sc = float(np.dot(a_c, y - y_mean) / denom)
    bi = y_mean - sc * a_mean
    if not (isfinite(sc) and isfinite(bi)) or abs(sc) > 1e4 or abs(bi) > 1e4:
        return 1.0, 0.0, raw_mae
    pred = sc * arr + bi
    cal_mae = float(np.mean(np.abs(y - pred)))
    # Prefer uncalibrated form if calibration does not meaningfully help
    if cal_mae >= raw_mae * 0.96:
        return 1.0, 0.0, raw_mae
    return sc, bi, cal_mae


def _candidate_thresholds(col: np.ndarray, min_side: int) -> List[float]:
    """Generate compact zero-crossing & max-margin quantile thresholds with >= ``min_side`` points per side."""
    n = len(col)
    if n < 2 * min_side:
        return []
    raw: List[float] = []
    cmin, cmax = float(np.min(col)), float(np.max(col))
    if cmin < 0.0 < cmax:
        raw.append(0.0)
    raw.extend(float(np.quantile(col, q)) for q in (0.50, 0.33, 0.67, 0.25, 0.75))
    out: List[float] = []
    seen_masks = set()
    for t in raw:
        mask = col < t
        n_left = int(np.sum(mask))
        if n_left < min_side or (n - n_left) < min_side:
            continue
        mkey = mask.tobytes()
        if mkey in seen_masks:
            continue
        seen_masks.add(mkey)
        # Prefer exact 0.0 if it achieves this partition; otherwise use max-margin midpoint
        lo = float(np.max(col[mask]))
        hi = float(np.min(col[~mask]))
        tau = 0.0 if (lo < 0.0 <= hi) else _round_const(0.5 * (lo + hi))
        if tau not in out:
            out.append(tau)
    return out


def _refine_threshold_1d(
    col_tr: np.ndarray,
    y_tr: np.ndarray,
    pred_l_tr: np.ndarray,
    pred_r_tr: np.ndarray,
    min_side: int,
    fallback_tau: float,
) -> float:
    """Exact O(N log N) 1D minimum-MAE threshold refinement for fixed left/right branch predictions."""
    n = len(y_tr)
    if n < 2 * min_side:
        return fallback_tau
    order = np.argsort(col_tr, kind="mergesort")
    c_sorted = col_tr[order]
    err_l = np.abs(y_tr[order] - pred_l_tr[order])
    err_r = np.abs(y_tr[order] - pred_r_tr[order])
    prefix_l = np.cumsum(err_l)
    suffix_r = np.cumsum(err_r[::-1])[::-1]
    best_k = -1
    best_err = float("inf")
    for k in range(min_side, n - min_side + 1):
        if c_sorted[k - 1] == c_sorted[k]:
            continue
        tot = float(prefix_l[k - 1] + suffix_r[k])
        if tot < best_err - 1e-12:
            best_err = tot
            best_k = k
    if best_k < 0:
        return fallback_tau
    lo, hi = float(c_sorted[best_k - 1]), float(c_sorted[best_k])
    if lo < 0.0 <= hi:
        return 0.0
    return _round_const(0.5 * (lo + hi))


def _build_branch_library(
    drive_operands: Sequence[str],
    extra_exprs: Sequence[ExprNode],
    mat_tr: Mapping[str, np.ndarray],
    mat_va: Mapping[str, np.ndarray],
    *,
    atomic_ops: Mapping[str, AtomicOp],
    lifted_ops: Mapping[str, LiftedOperator],
    max_branches: int = 28,
) -> List[Tuple[ExprNode, np.ndarray, np.ndarray]]:
    """Pre-evaluate compact branch candidates strictly over ``drive_operands``."""
    drive_set = set(drive_operands)
    raw_exprs: List[ExprNode] = [ExprNode("const", 0.0)]
    for ex in extra_exprs:
        if ex is not None and set(ex.referenced_vars()).issubset(drive_set):
            raw_exprs.append(ex)
    for nm in drive_operands[:6]:
        v = ExprNode("var", nm)
        raw_exprs.append(v)
        raw_exprs.append(ExprNode("call", "neg", (v,)))
        raw_exprs.append(ExprNode("call", "abs", (v,)))
        raw_exprs.append(ExprNode("call", "sq", (v,)))

    dedup: List[Tuple[ExprNode, np.ndarray, np.ndarray]] = []
    seen_keys = set()
    for ex in raw_exprs:
        if len(dedup) >= max_branches:
            break
        ck = ex.canonical_key()
        if ck in seen_keys:
            continue
        arr_tr = ex.eval_batch(mat_tr, atomic_ops=atomic_ops, lifted_ops=lifted_ops)
        arr_va = ex.eval_batch(mat_va, atomic_ops=atomic_ops, lifted_ops=lifted_ops)
        if arr_tr is None or arr_va is None:
            continue
        if not (np.all(np.isfinite(arr_tr)) and np.all(np.isfinite(arr_va))):
            continue
        seen_keys.add(ck)
        dedup.append((ex, arr_tr, arr_va))
    return dedup


def discover_conditional_gate(
    mat_tr: Mapping[str, np.ndarray],
    y_tr: np.ndarray,
    mat_va: Mapping[str, np.ndarray],
    y_va: np.ndarray,
    *,
    drive_operands: Sequence[str],
    gate_operands: Sequence[str],
    best_global_va_mae: float,
    global_pred_tr: Optional[np.ndarray] = None,
    extra_branch_exprs: Sequence[ExprNode] = (),
    atomic_ops: Mapping[str, AtomicOp],
    lifted_ops: Mapping[str, LiftedOperator],
    budget_trials: int = 32,
    calibrate_linear: bool = False,
    min_gate_rel_gain: float = 0.15,
    parsimony_penalty: float = 0.0,
) -> ConditionalGateResult:
    """Search for a single-gate piecewise rule ``select(lt(g, tau), f_L, f_R)`` within F2 budget."""
    empty = ConditionalGateResult(None, best_global_va_mae, None, None, None, None, 0)
    n_tr = len(y_tr)
    n_va = len(y_va)
    if (
        budget_trials < 4
        or best_global_va_mae < 1e-3
        or n_tr < 12
        or n_va < 4
        or not drive_operands
        or not gate_operands
    ):
        return empty

    min_side_tr = max(3, int(0.18 * n_tr))

    # Deduplicate non-constant gate columns (avoids duplicate work when ctx overlaps obs)
    unique_gates: List[str] = []
    seen_bytes = set()
    for g in gate_operands:
        col = mat_tr.get(g)
        col_va = mat_va.get(g)
        if col is None or col_va is None or float(np.std(col)) < 1e-6:
            continue
        key = col.tobytes()
        if key in seen_bytes:
            continue
        seen_bytes.add(key)
        unique_gates.append(g)
    if not unique_gates:
        return empty

    branches = _build_branch_library(
        drive_operands,
        extra_branch_exprs,
        mat_tr,
        mat_va,
        atomic_ops=atomic_ops,
        lifted_ops=lifted_ops,
        max_branches=36,
    )
    if len(branches) < 2:
        return empty

    # Pre-score (gate, threshold) pairs by BOTH target/residual variance reduction AND
    # conditional correlation shift across branch features (catches symmetric regime switches
    # like ``x0 < 0 ? sq(x1) : sq(x2)`` where left/right mean and variance are identical!).
    res_tr = (y_tr - global_pred_tr) if global_pred_tr is not None else (y_tr - float(np.mean(y_tr)))
    tot_y_var = float(np.var(y_tr)) + 1e-8
    tot_r_var = float(np.var(res_tr)) + 1e-8
    # Stack non-constant branch arrays (B_nc x N_tr) for ultra-fast vectorized correlation contrast
    feat_rows = [arr_tr for _, arr_tr, _ in branches if float(np.std(arr_tr)) > 1e-6][:18]
    feat_mat = np.vstack(feat_rows) if feat_rows else None

    splits: List[Tuple[float, str, float]] = []
    for g in unique_gates:
        col = mat_tr[g]
        for tau in _candidate_thresholds(col, min_side_tr):
            mask = col < tau
            n_l = int(np.sum(mask))
            n_r = n_tr - n_l
            y_l, y_r = y_tr[mask], y_tr[~mask]
            r_l, r_r = res_tr[mask], res_tr[~mask]
            w_l, w_r = n_l / n_tr, n_r / n_tr
            var_red_y = max(0.0, 1.0 - (w_l * float(np.var(y_l)) + w_r * float(np.var(y_r))) / tot_y_var)
            var_red_r = max(0.0, 1.0 - (w_l * float(np.var(r_l)) + w_r * float(np.var(r_r))) / tot_r_var)
            mean_gap = abs(float(np.mean(r_l)) - float(np.mean(r_r))) / (float(np.std(res_tr)) + 1e-8)

            corr_gap = 0.0
            if feat_mat is not None:
                yl_c = y_l - float(np.mean(y_l))
                yr_c = y_r - float(np.mean(y_r))
                yl_n = float(np.linalg.norm(yl_c))
                yr_n = float(np.linalg.norm(yr_c))
                if yl_n > 1e-6 or yr_n > 1e-6:
                    fl = feat_mat[:, mask]
                    fr = feat_mat[:, ~mask]
                    fl_c = fl - np.mean(fl, axis=1, keepdims=True)
                    fr_c = fr - np.mean(fr, axis=1, keepdims=True)
                    fl_n = np.linalg.norm(fl_c, axis=1) + 1e-8
                    fr_n = np.linalg.norm(fr_c, axis=1) + 1e-8
                    cl = (fl_c @ yl_c) / (fl_n * max(yl_n, 1e-8)) if yl_n > 1e-6 else np.zeros(len(feat_mat))
                    cr = (fr_c @ yr_c) / (fr_n * max(yr_n, 1e-8)) if yr_n > 1e-6 else np.zeros(len(feat_mat))
                    corr_gap = float(np.max(np.abs(cl - cr)))

            splits.append((1.5 * corr_gap + 0.5 * var_red_r + 0.25 * var_red_y + 0.2 * mean_gap, g, tau))

    if not splits:
        return empty
    splits.sort(key=lambda item: -item[0])

    # Keep the strongest threshold per distinct gate variable first (wide coverage across variables!)
    chosen_splits: List[Tuple[str, float]] = []
    per_gate: Dict[str, int] = {}
    max_splits = min(10, max(4, budget_trials // 3))
    for _, g, tau in splits:
        if len(chosen_splits) >= max_splits:
            break
        if per_gate.get(g, 0) >= 1:
            continue
        per_gate[g] = 1
        chosen_splits.append((g, tau))
    # Fill any leftover slots with runner-up thresholds on top gate variables
    for _, g, tau in splits:
        if len(chosen_splits) >= max_splits:
            break
        if (g, tau) not in chosen_splits and per_gate.get(g, 0) < 2:
            per_gate[g] = per_gate.get(g, 0) + 1
            chosen_splits.append((g, tau))

    trials_used = 0
    best_tr_cand: Optional[Tuple[float, float, ExprNode, str, float, ExprNode, ExprNode]] = None
    best_global_tr_mae = (
        float(np.mean(np.abs(y_tr - global_pred_tr)))
        if global_pred_tr is not None
        else float(np.mean(np.abs(y_tr - float(np.mean(y_tr)))))
    )
    required_tr_mae = best_global_tr_mae * (1.0 - max(min_gate_rel_gain, 0.0))
    required_va_mae = best_global_va_mae * (1.0 - max(min_gate_rel_gain, 0.0))

    # Select strictly on training data (zero holdout selection bias / p-hacking!),
    # then verify the winning piecewise candidate ONCE on independent holdout mat_va.
    for g, tau in chosen_splits:
        if trials_used >= budget_trials:
            break
        mask_tr = mat_tr[g] < tau
        y_tr_l, y_tr_r = y_tr[mask_tr], y_tr[~mask_tr]
        best_l: Optional[Tuple[float, ExprNode, float, float]] = None
        best_r: Optional[Tuple[float, ExprNode, float, float]] = None

        for b_expr, arr_tr, _ in branches:
            sc_l, bi_l, mae_l = _fit_affine_subset(arr_tr[mask_tr], y_tr_l, calibrate_linear=calibrate_linear)
            obj_l = mae_l + parsimony_penalty * b_expr.size()
            if best_l is None or obj_l < best_l[0] - 1e-9:
                best_l = (obj_l, b_expr, sc_l, bi_l)

            sc_r, bi_r, mae_r = _fit_affine_subset(arr_tr[~mask_tr], y_tr_r, calibrate_linear=calibrate_linear)
            obj_r = mae_r + parsimony_penalty * b_expr.size()
            if best_r is None or obj_r < best_r[0] - 1e-9:
                best_r = (obj_r, b_expr, sc_r, bi_r)

        trials_used += 4  # charge real F2 budget per (gate, threshold) pair evaluated
        if best_l is None or best_r is None:
            continue

        left_node = _wrap_affine_expr(best_l[1], best_l[2], best_l[3])
        right_node = _wrap_affine_expr(best_r[1], best_r[2], best_r[3])
        if left_node.canonical_key() == right_node.canonical_key():
            continue

        # Exact O(N log N) 1D threshold refinement for the chosen (left, right) branches on mat_tr!
        p_l_tr = left_node.eval_batch(mat_tr, atomic_ops=atomic_ops, lifted_ops=lifted_ops)
        p_r_tr = right_node.eval_batch(mat_tr, atomic_ops=atomic_ops, lifted_ops=lifted_ops)
        tau_ref = (
            _refine_threshold_1d(mat_tr[g], y_tr, p_l_tr, p_r_tr, min_side_tr, tau)
            if (p_l_tr is not None and p_r_tr is not None)
            else tau
        )

        cand = ExprNode(
            "call",
            "select",
            (
                ExprNode("call", "lt", (ExprNode("var", g), ExprNode("const", tau_ref))),
                left_node,
                right_node,
            ),
        )
        tr_pred = cand.eval_batch(mat_tr, atomic_ops=atomic_ops, lifted_ops=lifted_ops)
        if tr_pred is None:
            continue
        tr_mae = float(np.mean(np.abs(y_tr - tr_pred)))
        tr_obj = tr_mae + parsimony_penalty * cand.size()
        if tr_mae <= required_tr_mae + 1e-9 and (best_tr_cand is None or tr_obj < best_tr_cand[0] - 1e-6):
            best_tr_cand = (tr_obj, tr_mae, cand, g, tau_ref, left_node, right_node)

    if best_tr_cand is None:
        return ConditionalGateResult(None, best_global_va_mae, None, None, None, None, trials_used)

    _, _, cand, g, tau_ref, left_node, right_node = best_tr_cand
    mask_va = mat_va[g] < tau_ref
    n_va_l = int(np.sum(mask_va))
    n_va_r = n_va - n_va_l
    if n_va_l < 1 or n_va_r < 1:
        return ConditionalGateResult(None, best_global_va_mae, None, None, None, None, trials_used)

    va_pred = cand.eval_batch(mat_va, atomic_ops=atomic_ops, lifted_ops=lifted_ops)
    if va_pred is None:
        return ConditionalGateResult(None, best_global_va_mae, None, None, None, None, trials_used)
    va_mae = float(np.mean(np.abs(y_va - va_pred)))
    if va_mae > required_va_mae + 1e-9:
        return ConditionalGateResult(None, best_global_va_mae, None, None, None, None, trials_used)

    return ConditionalGateResult(
        best_expr=cand,
        best_val_mae=va_mae,
        gate_var=g,
        threshold=tau_ref,
        left_expr=left_node,
        right_expr=right_node,
        trials_used=trials_used,
    )
