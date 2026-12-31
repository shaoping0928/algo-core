"""v4.0 Primitive 4: Five General Atomic Graph Edits + Self-Learned Edit Scheduler.

Replaces v3's Phase A-F waterfall, hardcoded 4 stateful templates, dedicated
gating engine, and manual study-cooldown gates with:
  1. ``EditScheduler``: an online F2/F4-credit bandit over ``("idle", "compose",
     "branch", "wire_prev", "tune", "shortcut")`` — learns autonomously when to
     stay idle (e.g. on pure noise), which structural edit pays off, and which
     source nodes deserve higher salience.
  2. Five domain-free atomic graph edits compiling directly onto native ``Tape``:
     - ``compose``: wire 1-2 source nodes (inputs OR active internal nodes) via
       atomic ops + affine calibration.
     - ``branch``: wrap a conditional ``select(lt(g, c), L, R)`` branch over
       any graph node ``g`` with 1D threshold calibration.
     - ``wire_prev``: wire private Tape cells via algebraic feedback or
       compositions of observation-driven, conditionally enabled copies.
     - ``tune``: recalibrate or add a 1-node residual term to an active node.
     - ``shortcut``: distill an expensive multi-step rollout port into a direct
       cheap ``RuleProgram`` competing under the exact same F4 utility law.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import permutations
from math import exp, isclose, isfinite
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np

from ..operators import ExprNode, default_atomic_seed
from ..program import RuleProgram
from ..tape import Tape, instruction
from .activity import ActivityField
from .branch_routing import port_losses, screen_partitions, supported_assignment
from .fit_history import select_fit_history
from .graph import GraphNode, HistoryFrame, UnifiedGraph
from .lifted import LiftedOperatorBank
from .kernel import UnifiedKernel, _lcb_and_winrate
from .memory import EpisodicMemoryBank, ReplayKeys, WritePolicy
from .register_wiring import compile_registers, register_traces
from .split_evidence import SplitEvidence, propose_split
from .wire_batch import wire_losses

if TYPE_CHECKING:
    from .learning_core import ContextualMetaStrategy, LiftedMotifBank
    from .resource_policy import ResourcePolicy


_ATOMICS = default_atomic_seed()
_MIN_STATELESS_HISTORY = 28  # chronological compose and branch split
_EDIT_ACTIONS: Tuple[str, ...] = ("idle", "compose", "branch", "wire_prev", "tune", "cultivate_memory")


@dataclass
class _SplitWork:
    """Local to one edit. Neither saved trials nor fitted leaves cross facts."""
    left: np.ndarray
    saved: int = 0
    cached: Optional[Tuple[ExprNode, ExprNode]] = None


def _improves_split(loss: float, incumbent: float) -> bool:
    """Equivalent affine rewrites can differ by roundoff after adding a parent."""
    return loss < incumbent and not isclose(loss, incumbent, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Universal numerical helpers (zero domain knowledge!)
# ---------------------------------------------------------------------------

def _std(values: np.ndarray) -> float:
    """Population std without NumPy's per-call wrapper overhead."""
    mean = float(values.mean())
    centered = values - mean
    return float(np.sqrt((centered * centered).mean()))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 4:
        return 0.0
    sa = _std(a)
    sb = _std(b)
    if sa < 1e-9 or sb < 1e-9:
        return 0.0
    c = float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))
    return abs(c) if isfinite(c) else 0.0


def _fit_loss(
    y: np.ndarray, prediction: np.ndarray | float, probabilistic: bool,
    offset: Optional[np.ndarray] = None,
) -> float:
    """Residual fits score the final forecast, never a clipped signed correction."""
    if probabilistic and offset is not None:
        return float(port_losses(y + offset, prediction + offset, True).mean())
    return float(port_losses(y, prediction, probabilistic).mean())


def _fit_affine_1d(
    x: np.ndarray,
    y: np.ndarray,
    *,
    probabilistic: bool = False,
    ridge: float = 0.0,
    offset: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """Fit ``s * x + b ≈ y`` on training slice; return the scale, bias and port loss."""
    mx = float(x.mean())
    my = float(y.mean())
    dx = x - mx
    var = float((dx * dx).mean())
    if var < 1e-10:
        b = my
        mae = _fit_loss(y, b, probabilistic, offset)
        return 0.0, b, mae
    cov = float((dx * (y - my)).mean())
    if probabilistic:
        reg = max(float(ridge), 0.05 * var + 1e-4)
        s = float(np.clip(cov / (var + reg), -5.0, 5.0))
        b = my - s * mx
        if not (isfinite(s) and isfinite(b)) or abs(b) > 10.0:
            return 0.0, my, _fit_loss(y, my, probabilistic, offset)
        pred = s * x + b
        return float(s), float(b), _fit_loss(y, pred, probabilistic, offset)
    s = cov / var
    b = my - s * mx
    if not (isfinite(s) and isfinite(b)) or abs(s) > 1e4 or abs(b) > 1e4:
        return 0.0, my, _fit_loss(y, my, probabilistic, offset)
    if abs(s - round(s)) < 1e-4 and abs(round(s)) <= 10:
        s = float(round(s))
    if abs(b) < 1e-4:
        b = 0.0
    pred = s * x + b
    return float(s), float(b), _fit_loss(y, pred, probabilistic, offset)


def _fit_linear_2d(
    u: np.ndarray,
    v: np.ndarray,
    y: np.ndarray,
    *,
    ridge: float = 1e-6,
    max_abs_w: float = 1e4,
    probabilistic: bool = False,
    offset: Optional[np.ndarray] = None,
) -> Optional[Tuple[float, float, float, float]]:
    """Fit ``w1 * u + w2 * v + b ≈ y`` via 3x3 ridge-stabilized OLS on training slice."""
    eff_max_w = min(float(max_abs_w), 5.0) if probabilistic else float(max_abs_w)
    max_b = 10.0 if probabilistic else 1e4
    if probabilistic:
        if float(np.var(u)) < 1e-6 or float(np.var(v)) < 1e-6:
            return None
    elif ridge >= 1e-2 and (float(np.var(u)) < 5e-4 or float(np.var(v)) < 5e-4):
        return None
    X = np.column_stack([u, v, np.ones_like(u)])
    try:
        if probabilistic:
            reg_u = max(float(ridge), 0.05 * float(np.sum((u - np.mean(u)) ** 2)) + 1e-3)
            reg_v = max(float(ridge), 0.05 * float(np.sum((v - np.mean(v)) ** 2)) + 1e-3)
            xtx = X.T @ X + np.diag([reg_u, reg_v, 1e-6])
        else:
            reg = max(1e-6, float(ridge))
            xtx = X.T @ X + np.diag([reg, reg, 1e-6])
        w = np.linalg.solve(xtx, X.T @ y)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(w)) or float(np.max(np.abs(w[:2]))) > eff_max_w or abs(float(w[2])) > max_b:
        return None
    w1, w2, b = float(w[0]), float(w[1]), float(w[2])
    if abs(w1) < 1e-3 or abs(w2) < 1e-3:
        return None
    pred = w1 * u + w2 * v + b
    return w1, w2, b, _fit_loss(y, pred, probabilistic, offset)


def _max_const_abs(expr: ExprNode) -> float:
    if expr.kind == "const":
        return abs(float(expr.value))
    if expr.kind == "call" and expr.args:
        return max(_max_const_abs(a) for a in expr.args)
    return 0.0


def _make_affine_expr(base: ExprNode, scale: float, bias: float) -> ExprNode:
    expr = base
    if abs(scale - 1.0) >= 1e-3:
        expr = ExprNode("call", "mul", (ExprNode("const", round(scale, 5)), expr))
    if abs(bias) >= 1e-3:
        expr = ExprNode("call", "add", (expr, ExprNode("const", round(bias, 5))))
    return expr


def _build_history_matrices(
    history: Sequence[HistoryFrame],
    port: str,
    source_names: Sequence[str],
    *,
    graph: Optional[UnifiedGraph] = None,
    max_rows: Optional[int] = None,
    stride: bool = True,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, List[HistoryFrame]]:
    """Extract aligned numeric arrays for frames where ``port`` exists.

    For newly promoted stateless active nodes that did not yet exist during earlier settled
    frames, deterministically backfills their values from past settled inputs (zero leakage!)
    so downstream multi-layer / stateful / cross-head edits can wire them immediately.
    """
    valid = [f for f in history if port in f.targets]
    if not valid:
        return {}, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), []
    if max_rows is not None and len(valid) > max_rows:
        if stride:
            idxs = np.linspace(0, len(valid) - 1, max_rows, dtype=int)
            valid = [valid[int(i)] for i in idxs]
        else:
            valid = valid[-max_rows:]

    # Backfill missing stateless active/dormant nodes in dependency-first order (pure function of settled past inputs)
    if graph is not None:
        topo = graph.readable_neural_order()
        src_set = set(source_names)
        needed = [
            nid
            for nid in topo
            if nid in src_set and not graph.nodes[nid].stateful
        ]
        if needed:
            for i, f in enumerate(valid):
                # An edit-local feature view must not rewrite historical observations.
                view = f
                for nid in needed:
                    if nid in view.node_values:
                        continue
                    nd = graph.nodes[nid]
                    if graph.all_deps_available(nd, view.node_values):
                        val, _ = graph.evaluate_node_forward(nd, view.node_values, trace=False)
                        if val is not None:
                            if view is f:
                                view = valid[i] = replace(f, node_values=dict(f.node_values))
                            view.node_values[nid] = val

    y = np.asarray([f.targets[port] for f in valid], dtype=np.float64)
    r = np.asarray([f.residuals.get(port, f.targets[port]) for f in valid], dtype=np.float64)
    mat: Dict[str, np.ndarray] = {}
    for nm in source_names:
        if all(nm in f.node_values for f in valid):
            arr = np.asarray([f.node_values[nm] for f in valid], dtype=np.float64)
            if np.all(np.isfinite(arr)):
                mat[nm] = arr
    return mat, y, r, valid


def _corr_terms(values: np.ndarray) -> Tuple[float, np.ndarray]:
    """Reuse a column only within the current ranking and its exact row slice."""
    mean = float(values.mean())
    centered = values - mean
    return float(np.sqrt(np.mean(centered * centered))), centered


def _rank_corr(a: Tuple[float, np.ndarray], b: Tuple[float, np.ndarray]) -> float:
    """Keep _safe_corr's reduction order so ties still follow source order."""
    sa, da = a
    sb, db = b
    if len(da) < 4 or sa < 1e-9 or sb < 1e-9:
        return 0.0
    c = float((da * db).mean() / (sa * sb))
    return abs(c) if isfinite(c) else 0.0


def _rank_sources_vectorized(
    mat_tr: Mapping[str, np.ndarray],
    y_tr: np.ndarray,
    r_tr: np.ndarray,
    active_ids: Sequence[str],
    salience: Mapping[str, float],
    *,
    top_k: int = 8,
) -> Optional[List[str]]:
    """Row-wise vectorized form of the non-temporal ``_rank_sources`` loop.

    Returns ``None`` for inputs outside the fast path so the scalar path keeps
    its original behavior for unusual dtypes, shapes or non-finite values.
    """
    names = list(mat_tr.keys())
    if not names:
        return []
    n = len(y_tr)
    arrays = list(mat_tr.values())
    if n < 4 or any(
        not isinstance(arr, np.ndarray)
        or arr.ndim != 1
        or arr.shape[0] != n
        or arr.dtype != np.float64
        for arr in arrays
    ):
        return None
    stacked = np.stack(arrays, axis=0)
    if not (np.isfinite(stacked).all() and np.isfinite(y_tr).all() and np.isfinite(r_tr).all()):
        return None

    r_mean = float(r_tr.mean())
    r_centered = r_tr - r_mean
    r_std = float(np.sqrt(np.mean(r_centered * r_centered)))
    same_target = r_tr is y_tr
    if same_target:
        t_centered, t_std = r_centered, r_std
    else:
        t_mean = float(y_tr.mean())
        t_centered = y_tr - t_mean
        t_std = float(np.sqrt(np.mean(t_centered * t_centered)))
    abs_r = np.abs(r_tr)
    ar_mean = float(abs_r.mean())
    ar_centered = abs_r - ar_mean
    ar_std = float(np.sqrt(np.mean(ar_centered * ar_centered)))

    means = stacked.mean(axis=1)
    centered = stacked - means[:, None]
    stds = np.sqrt((centered * centered).mean(axis=1))
    keep = stds >= 1e-9
    if not np.any(keep):
        scored: List[Tuple[float, str]] = []
        names = []
        scores = np.empty(0)
    else:
        names = [nm for nm, ok in zip(names, keep) if ok]
        scores = np.zeros(int(np.sum(keep)), dtype=np.float64)
        C = centered[keep]
        S = stds[keep]

        def abs_corr(X: np.ndarray, XS: np.ndarray, Y: np.ndarray, YS: float) -> np.ndarray:
            if YS < 1e-9:
                return np.zeros(len(XS), dtype=np.float64)
            out = np.zeros(len(XS), dtype=np.float64)
            valid = XS >= 1e-9
            if np.any(valid):
                out[valid] = np.abs((X[valid] * Y).mean(axis=1) / (XS[valid] * YS))
            return out

        base = abs_corr(C, S, r_centered, r_std)
        if same_target:
            scores = base
        else:
            scores = np.maximum(base, abs_corr(C, S, t_centered, t_std))
        values = stacked[keep]
        squared = values * values
        sq_centered = squared - squared.mean(axis=1)[:, None]
        sq_std = np.sqrt((sq_centered * sq_centered).mean(axis=1))
        scores = np.maximum(scores, abs_corr(sq_centered, sq_std, r_centered, r_std))
        magnitude = np.abs(values)
        mag_centered = magnitude - magnitude.mean(axis=1)[:, None]
        mag_std = np.sqrt((mag_centered * mag_centered).mean(axis=1))
        scores = np.maximum(scores, abs_corr(mag_centered, mag_std, r_centered, r_std))
        scores = np.maximum(scores, 0.95 * abs_corr(mag_centered, mag_std, ar_centered, ar_std))

    active_set = set(active_ids)
    scored = []
    for j, nm in enumerate(names):
        sc = float(scores[j])
        sc += 0.12 * min(float(salience.get(nm, 0.0)), 1.5)
        if nm in active_set:
            sc += 0.15
        scored.append((sc, nm))
    scored.sort(key=lambda x: -x[0])
    chosen = [nm for _, nm in scored[:top_k]]
    for nid in active_ids:
        if nid in mat_tr and nid not in chosen and len(chosen) < top_k + 2:
            chosen.append(nid)
    return chosen


def _rank_sources(
    mat_tr: Mapping[str, np.ndarray],
    y_tr: np.ndarray,
    r_tr: np.ndarray,
    active_ids: Sequence[str],
    salience: Mapping[str, float],
    *,
    top_k: int = 8,
    temporal: bool = False,
) -> List[str]:
    """Universal error-modulated source ranking (works identically from 2D to 128D+)."""
    if not mat_tr:
        return []
    if not temporal:
        fast = _rank_sources_vectorized(mat_tr, y_tr, r_tr, active_ids, salience, top_k=top_k)
        if fast is not None:
            return fast
    residual = _corr_terms(r_tr)
    target = residual if r_tr is y_tr else _corr_terms(y_tr)
    abs_r = _corr_terms(np.abs(r_tr))
    temporal_terms = None
    if temporal and len(y_tr) >= 6:
        dy = np.diff(y_tr)
        temporal_terms = _corr_terms(dy), _corr_terms(np.abs(dy))
    scored: List[Tuple[float, str]] = []
    active_set = set(active_ids)

    for nm, arr in mat_tr.items():
        source = _corr_terms(arr)
        if source[0] < 1e-9:
            continue
        magnitude = _corr_terms(np.abs(arr))
        base = _rank_corr(source, residual)
        sc = max(
            base,
            base if target is residual else _rank_corr(source, target),
            _rank_corr(_corr_terms(arr * arr), residual),
            _rank_corr(magnitude, residual),
            # Contrastive magnitude correlation: catches pure zero-mean bilinear x_a * x_b in 64D+!
            0.95 * _rank_corr(magnitude, abs_r),
        )
        if temporal_terms is not None:
            delta, abs_delta = temporal_terms
            diff = np.diff(arr)
            sc_t = max(
                _rank_corr(_corr_terms(arr[1:]), delta),
                _rank_corr(_corr_terms(diff), delta),
                # Magnitude of temporal diff cancels arbitrary hidden bias drift (catches x0*x1 + bias_t!)
                0.95 * _rank_corr(_corr_terms(np.abs(arr[1:])), abs_delta),
                0.95 * _rank_corr(_corr_terms(np.abs(diff)), abs_delta),
            )
            # Also check piecewise-constant ratio y / arr persistence (multiplicative hidden scale!)
            nz = np.abs(arr) > 0.15
            if int(np.sum(nz)) >= 8:
                ratios = y_tr[nz] / arr[nz]
                if np.all(np.isfinite(ratios)) and float(np.std(ratios)) > 1e-6:
                    r_lag = _safe_corr(ratios[:-1], ratios[1:])
                    if r_lag > 0.70:
                        sc_t = max(sc_t, 0.9 * r_lag)
            sc = max(sc, sc_t)
        # Gentle learned salience bonus from past F4 promotions + active internal node bonus
        sc += 0.12 * min(float(salience.get(nm, 0.0)), 1.5)
        if nm in active_set:
            sc += 0.15
        scored.append((sc, nm))

    scored.sort(key=lambda x: -x[0])
    chosen = [nm for _, nm in scored[:top_k]]
    # Ensure at least the top 2 active internal nodes are always reachable for multi-layer/cross-head reuse
    for nid in active_ids:
        if nid in mat_tr and nid not in chosen and len(chosen) < top_k + 2:
            chosen.append(nid)
    return chosen


def _balance_tail_training_slice(
    mat_tr: Mapping[str, np.ndarray],
    y_tr: np.ndarray,
    r_tr: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Balance worst-residual tail rows with routine contrast rows on training slice ONLY."""
    n = len(y_tr)
    if n < 20:
        return dict(mat_tr), y_tr, r_tr
    abs_r = np.abs(r_tr)
    if float(np.quantile(abs_r, 0.90)) <= max(2.2 * float(np.median(abs_r)), 0.15):
        return dict(mat_tr), y_tr, r_tr
    k = max(8, n // 3)
    order = np.argsort(abs_r, kind="mergesort")
    hi_idx = order[-k:]
    lo_pool = order[:-k]
    if len(lo_pool) > 0:
        take = min(k, len(lo_pool))
        lo_pick = lo_pool[np.linspace(0, len(lo_pool) - 1, take, dtype=int)]
        sel = np.unique(np.concatenate((hi_idx, lo_pick)))
    else:
        sel = np.sort(hi_idx)
    return {nm: arr[sel] for nm, arr in mat_tr.items()}, y_tr[sel], r_tr[sel]


def _split_balanced_sign(
    mat: Mapping[str, np.ndarray],
    y: np.ndarray,
    r: np.ndarray,
    *,
    max_rows: int = 96,
    validation_only: Optional[Mapping[str, np.ndarray]] = None,
) -> Optional[
    Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray]
]:
    """Chronological within-class stratified split preventing mono-class bursts from collapsing holdout."""
    pos_idx = np.flatnonzero(y > 0.0)
    neg_idx = np.flatnonzero(y <= 0.0)
    if len(pos_idx) < 4 or len(neg_idx) < 4:
        return None
    half = max(8, int(max_rows) // 2)
    cap_pos = min(len(pos_idx), half, 2 * len(neg_idx))
    cap_neg = min(len(neg_idx), half, 2 * len(pos_idx))
    def _split_class_chronologically(
        cls_idx: np.ndarray,
        cap_total: int,
        prio_mask: Optional[np.ndarray],
        prio_frac: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if prio_mask is not None:
            prio = cls_idx[prio_mask]
            rest = cls_idx[~prio_mask]
            if len(prio) >= 2 and len(rest) >= 2:
                cap_p = min(len(prio), max(2, int(round(cap_total * prio_frac))))
                cap_r = min(len(rest), max(2, cap_total - cap_p))
                if cap_p + cap_r < cap_total:
                    if len(prio) > cap_p:
                        cap_p = min(len(prio), cap_total - cap_r)
                    if cap_p + cap_r < cap_total and len(rest) > cap_r:
                        cap_r = min(len(rest), cap_total - cap_p)
                p_pick = prio if cap_p == len(prio) else prio[np.linspace(0, len(prio) - 1, cap_p, dtype=int)]
                r_pick = rest if cap_r == len(rest) else rest[np.linspace(0, len(rest) - 1, cap_r, dtype=int)]
                n_pv = max(1, len(p_pick) // 4)
                n_rv = max(1, len(r_pick) // 4)
                return np.concatenate((p_pick[:-n_pv], r_pick[:-n_rv])), np.concatenate((p_pick[-n_pv:], r_pick[-n_rv:]))
        pick = cls_idx if cap_total == len(cls_idx) else cls_idx[np.linspace(0, len(cls_idx) - 1, cap_total, dtype=int)]
        n_va = max(2, len(pick) // 4)
        return pick[:-n_va], pick[-n_va:]

    pos_mask = (
        (mat["int_err_ratio"][pos_idx] < 0.35) & (mat["int_tail_err"][pos_idx] >= 0.55)
        if ("int_err_ratio" in mat and "int_tail_err" in mat)
        else None
    )
    neg_mask = (
        (mat["int_fail_streak"][neg_idx] >= 0.75) & (mat["int_err_ratio"][neg_idx] > 0.25)
        if ("int_fail_streak" in mat and "int_err_ratio" in mat)
        else None
    )
    pos_tr, pos_va = _split_class_chronologically(pos_idx, cap_pos, pos_mask, 1.0 / 3.0)
    neg_tr, neg_va = _split_class_chronologically(neg_idx, cap_neg, neg_mask, 0.5)

    tr_idx = np.sort(np.concatenate((pos_tr, neg_tr)))
    va_idx = np.sort(np.concatenate((pos_va, neg_va)))
    mat_va = {k: v[va_idx] for k, v in mat.items()}
    if validation_only:
        mat_va.update({k: v[va_idx] for k, v in validation_only.items()})
    return (
        {k: v[tr_idx] for k, v in mat.items()},
        y[tr_idx],
        r[tr_idx],
        mat_va,
        y[va_idx],
    )


def _eval_expr_batch(expr: ExprNode, mat: Mapping[str, np.ndarray]) -> Optional[np.ndarray]:
    arr = expr.eval_batch(mat, atomic_ops=_ATOMICS, lifted_ops=None)
    if arr is None or not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > 1e6:
        return None
    return arr


def _checked_array(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Apply the same bounds as ``_eval_expr_batch`` to a directly built column."""
    if arr is None or not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > 1e6:
        return None
    return arr


def _shared_subexpression(expr: ExprNode) -> Optional[ExprNode]:
    """Choose a deterministic nontrivial call subtree for port-independent sharing."""
    if expr.kind != "call":
        return None
    best: Optional[ExprNode] = None
    best_rank: Optional[Tuple[int, int]] = None
    stack = list(expr.args)
    while stack:
        node = stack.pop()
        if node.kind == "call":
            rank = (node.size(), node.depth())
            if best_rank is None or rank > best_rank:
                best, best_rank = node, rank
            stack.extend(node.args)
    return best


def _replace_subexpression(expr: ExprNode, target: ExprNode, replacement: ExprNode) -> ExprNode:
    if expr is target:
        return replacement
    if expr.kind == "call":
        return ExprNode("call", expr.value, tuple(
            _replace_subexpression(arg, target, replacement) for arg in expr.args
        ))
    return expr


# ---------------------------------------------------------------------------
# Universal algebraic Tape builders for ``wire_prev`` (4 general wiring laws)
# ---------------------------------------------------------------------------

def _compile_inline_expr(
    expr: ExprNode,
    data: List[float],
    words: List[Tuple[int, ...]],
    ports: Dict[str, int],
) -> int:
    """Compile a compact ``ExprNode`` directly onto the shared ``Tape`` cells/words."""
    def cell(v: float = 0.0) -> int:
        pos = 2 + len(data)
        data.append(float(v))
        return pos

    if expr.kind == "const":
        return cell(float(expr.value))
    if expr.kind == "var":
        nm = str(expr.value)
        if nm not in ports:
            ports[nm] = cell(0.0)
        return ports[nm]
    if expr.kind == "call":
        arg_cells = [_compile_inline_expr(a, data, words, ports) for a in expr.args]
        dst = cell(0.0)
        words.append(instruction(str(expr.value), dst, *arg_cells))
        return dst
    raise ValueError(f"unsupported inline expr kind: {expr.kind}")


def _build_wire_prev_program(
    law: str,
    drive_expr: Optional[ExprNode],
    init_state: float,
    init_vel: float = 0.0,
) -> Tuple[RuleProgram, Tuple[str, ...], str]:
    """Assemble a native 2-phase stateful ``RuleProgram`` on ``Tape`` for one universal wiring law.

    ``drive_expr`` may be ``None``, a single graph node (input or active internal node), or
    any compact ``ExprNode`` (e.g. ``sq(x0)``, ``mul(x0, x1)``), compiled natively inline onto Tape!

    Laws:
      - ``"add_accum"``:  fwd: ``pred = S + u``;        fb: ``S <- actual``
      - ``"add_track"``:  fwd: ``pred = S + u``;        fb: ``S <- actual - u`` (inverse of add)
      - ``"mul_track"``:  fwd: ``pred = S * u``;        fb: ``if |u| > 1e-3: S <- actual / u`` (inverse of mul)
      - ``"add_delta"``:  fwd: ``pred = (S + V) + u``;  fb: ``S_new = actual - u; V <- S_new - S; S <- S_new``
    """
    data: List[float] = []
    words: List[Tuple[int, ...]] = []
    ports: Dict[str, int] = {}

    def cell(v: float = 0.0) -> int:
        pos = 2 + len(data)
        data.append(float(v))
        return pos

    c_actual = cell(0.0)
    ports["feedback.actual"] = c_actual
    c_u: Optional[int] = None
    deps: Tuple[str, ...] = ()
    drive_label = "0"
    if drive_expr is not None:
        c_u = _compile_inline_expr(drive_expr, data, words, ports)
        deps = tuple(sorted(drive_expr.referenced_vars()))
        drive_label = drive_expr.format()

    c_state = cell(init_state)
    c_out = cell(init_state)

    def _fb_u() -> Optional[int]:
        if drive_expr is None:
            return None
        # Input port variables are reloaded automatically by RuleProgram.run(feedback=True);
        # compound ExprNodes (e.g. mul(x0, x1), sq(x0)) must be recomputed after ``split``
        # because forward Tape writes do not persist across F1 freeze!
        if drive_expr.kind == "var":
            return c_u
        return _compile_inline_expr(drive_expr, data, words, ports)

    if law == "add_accum":
        if c_u is not None:
            words.append(instruction("add", c_out, c_state, c_u))
        else:
            words.append(instruction("copy", c_out, c_state))
        split = len(words)
        words.append(instruction("copy", c_state, c_actual))
        label = f"prev(S)+{drive_label} [S<-y]"
    elif law == "add_track":
        if c_u is not None:
            words.append(instruction("add", c_out, c_state, c_u))
        else:
            words.append(instruction("copy", c_out, c_state))
        split = len(words)
        c_u_fb = _fb_u()
        if c_u_fb is not None:
            words.append(instruction("sub", c_state, c_actual, c_u_fb))
        else:
            words.append(instruction("copy", c_state, c_actual))
        label = f"prev(S)+{drive_label} [S<-y-u]"
    elif law == "mul_track":
        assert c_u is not None
        c_eps = cell(1e-3)
        c_abs_u = cell(0.0)
        c_guard = cell(0.0)
        words.append(instruction("mul", c_out, c_state, c_u))
        split = len(words)
        c_u_fb = _fb_u()
        assert c_u_fb is not None
        # Native Tape when=GUARD zero-division guard: update S <- actual / u only if |u| > eps
        words.append(instruction("abs", c_abs_u, c_u_fb))
        words.append(instruction("lt", c_guard, c_eps, c_abs_u))
        words.append(instruction("div", c_state, c_actual, c_u_fb, when=c_guard))
        label = f"prev(S)*{drive_label} [guard:S<-y/u]"
    elif law == "add_delta":
        c_vel = cell(init_vel)
        c_s_pred = cell(0.0)
        c_s_new = cell(0.0)
        words.append(instruction("add", c_s_pred, c_state, c_vel))
        if c_u is not None:
            words.append(instruction("add", c_out, c_s_pred, c_u))
        else:
            words.append(instruction("copy", c_out, c_s_pred))
        split = len(words)
        c_u_fb = _fb_u()
        if c_u_fb is not None:
            words.append(instruction("sub", c_s_new, c_actual, c_u_fb))
        else:
            words.append(instruction("copy", c_s_new, c_actual))
        words.append(instruction("sub", c_vel, c_s_new, c_state))
        words.append(instruction("copy", c_state, c_s_new))
        label = f"prev(S+dS)+{drive_label}"
    else:
        raise ValueError(f"unknown wiring law: {law}")

    prog = RuleProgram(Tape.assemble(data, words), tuple(ports.items()), c_out, split, limit=128)
    return prog, deps, label


def _roll_program_causally(
    prog: RuleProgram,
    frames: Sequence[HistoryFrame],
    port: str,
    *,
    init_image: Optional[Tape] = None,
    probabilistic: bool = False,
) -> Tuple[Optional[Tape], List[float], int]:
    """Roll a stateful ``RuleProgram`` causally over settled frames, returning final Tape image."""
    img = prog.tape if init_image is None else init_image
    errs: List[float] = []
    cost_units = 0
    for f in frames:
        if port not in f.targets:
            continue
        r_fwd = prog.run(f.node_values, image=img, feedback=False, trace=False)
        cost_units += r_fwd.cost
        if r_fwd.status != "end":
            return None, errs, cost_units
        pred = float(r_fwd.image.cells[prog.output])
        y = float(f.targets[port])
        if not isfinite(pred) or abs(pred) > 1e7:
            return None, errs, cost_units
        errs.append((y - min(1., max(0., pred))) ** 2 if probabilistic else abs(y - pred))
        fb_map = dict(f.node_values)
        fb_map["feedback.actual"] = y
        r_fb = prog.run(fb_map, image=img, feedback=True, trace=False)
        cost_units += r_fb.cost
        if r_fb.status != "end":
            return None, errs, cost_units
        img = r_fb.image
    return img, errs, cost_units


# ---------------------------------------------------------------------------
# Self-Learned Edit Scheduler (Replaces Phase A-F & Manual Cooldowns!)
# ---------------------------------------------------------------------------

@dataclass
class _ArmStats:
    pulls: int = 0
    reward_ema: float = 0.02  # slight optimistic prior so all edits are explored initially


class EditScheduler:
    """Self-learned meta-scheduler choosing ``idle`` vs the 5 atomic edits by F2/F4 ROI."""

    def __init__(
        self,
        *,
        seed: int = 0,
        eps_explore: float = 0.12,
        decay: float = 0.90,
        temperature: float = 0.015,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.eps_explore = float(eps_explore)
        self.decay = float(decay)
        self.temperature = float(temperature)
        self.arms: Dict[Tuple[str, str], _ArmStats] = {}
        self.node_salience: Dict[str, float] = {}
        self.meta_strategy: Optional["ContextualMetaStrategy"] = None
        self.resources: Optional["ResourcePolicy"] = None
        self.feasible_edits: Optional[Callable[[str], Tuple[str, ...]]] = None

    def _get_arm(self, port: str, action: str) -> _ArmStats:
        key = (port, action)
        if key not in self.arms:
            # Neutral 0.0 prior for idle; tiny optimistic prior for edits so each gets tried
            init = 0.0 if action == "idle" else 0.015
            self.arms[key] = _ArmStats(pulls=0, reward_ema=init)
        return self.arms[key]

    def choose_action(
        self,
        port: str,
        allowed_actions: Sequence[str] = _EDIT_ACTIONS,
        *,
        context: Optional[np.ndarray] = None,
        split_evidence: Optional[Callable[[], Optional[SplitEvidence]]] = None,
    ) -> str:
        """Sample an edit action (or ``idle``) via decayed reward-softmax + optional contextual strategy."""
        acts = list(allowed_actions)
        use_ctx = (
            self.meta_strategy is not None
            and context is not None
            and self.meta_strategy.total_pulls() >= 8
        )
        # Ensure every arm gets at least 1 initial probe before settling (when no warmed contextual prior)
        unpulled = [a for a in acts if a != "idle" and self._get_arm(port, a).pulls == 0]
        if unpulled and not use_ctx:
            return unpulled[int(self.rng.integers(0, len(unpulled)))]
        draw = float(self.rng.random())
        if draw < self.eps_explore:
            index = int(self.rng.integers(0, len(acts)))
            if self.resources is not None:
                exploration = self.resources.exploration(port, acts)
                if exploration is not None:
                    # Conditional on this draw exploring, its fractional rank
                    # is uniform. Reuse both original draws so comparison
                    # streams do not diverge from changing the RNG schedule.
                    rank = (index + draw / min(1., self.eps_explore)) / len(acts)
                    original = index
                    index = min(len(acts) - 1, int(np.searchsorted(np.cumsum(exploration), rank, side="right")))
                    self.resources.record_change("exploration", acts[original] != acts[index])
            return acts[index]
        local_scores = np.asarray([self._get_arm(port, a).reward_ema for a in acts], dtype=np.float64)
        logits = (local_scores - float(np.max(local_scores))) / max(self.temperature, 1e-4)
        original_logits = None
        if self.resources is not None:
            bias = self.resources.preference(port, acts)
            if len(set(bias)) > 1:
                self.resources.record_draw()
                if not self.resources._private:
                    original_logits = logits.copy()
                logits += bias
                logits -= np.max(logits)
        if split_evidence is not None and "branch" in acts:
            hint = split_evidence()
            if hint is not None:
                # A bounded contextual prior in the normal draw. This is not a
                # reward and cannot replace initial probes or epsilon exploration.
                split_bonus = np.log1p((len(acts) - 1) * hint.strength)
                logits[acts.index("branch")] += split_bonus
                logits -= np.max(logits)
                if original_logits is not None:
                    original_logits[acts.index("branch")] += split_bonus
                    original_logits -= np.max(original_logits)
        if use_ctx:
            assert self.meta_strategy is not None and context is not None
            meta_scores = self.meta_strategy.predict_scores(context, acts)
            m_arr = np.asarray([meta_scores.get(a, 0.0) for a in acts], dtype=np.float64)
            m_arr = m_arr - float(np.mean(m_arr))
            w_prior = np.asarray(
                [max(0.25, 1.0 - 0.75 * min(1.0, float(self._get_arm(port, a).pulls) / 8.0)) for a in acts],
                dtype=np.float64,
            )
            prior_logits = np.clip(w_prior * (m_arr / 0.12), -1.2, 1.2)
            logits = logits + prior_logits
            logits = logits - float(np.max(logits))
            if original_logits is not None:
                original_logits += prior_logits
                original_logits -= np.max(original_logits)

        def probabilities(values):
            probs = np.exp(np.clip(values, -20.0, 0.0))
            probs /= float(np.sum(probs))
            if use_ctx:
                probs = 0.90 * probs + 0.10 / float(len(acts))
                probs /= float(np.sum(probs))
            return probs

        # Counterfactual keeps the split and meta priors, with the very same
        # categorical draw. No second call to either actor or the live RNG.
        if original_logits is not None:
            original = int(deepcopy(self.rng).choice(len(acts), p=probabilities(original_logits)))
        index = int(self.rng.choice(len(acts), p=probabilities(logits)))
        if original_logits is not None:
            self.resources.record_change("preference", acts[original] != acts[index])
        return acts[index]

    def update(self, port: str, action: str, reward: float, deps: Sequence[str] = ()) -> None:
        arm = self._get_arm(port, action)
        arm.pulls += 1
        r = float(np.clip(reward, -0.5, 2.0))
        arm.reward_ema = self.decay * arm.reward_ema + (1.0 - self.decay) * r
        if reward > 0.0 and deps:
            for d in deps:
                self.node_salience[d] = 0.85 * self.node_salience.get(d, 0.0) + 0.15 * min(reward, 1.0)

    def action_probs(self, port: str, allowed_actions: Sequence[str] = _EDIT_ACTIONS) -> Dict[str, float]:
        """Report local softmax on reachable arms only. Unavailable priors are not preferences."""
        acts = list(allowed_actions)
        result = dict.fromkeys(acts, 0.0)
        if self.feasible_edits is not None and "shortcut" not in acts:
            available = self.feasible_edits(port)
            acts = [a for a in acts if a == "idle" or a in available]
        if not acts:
            return result
        scores = np.asarray([
            self.arms[port, a].reward_ema if (port, a) in self.arms else (0. if a == "idle" else .015)
            for a in acts
        ], dtype=np.float64)
        scaled = (scores - np.max(scores)) / max(self.temperature, 1e-4)
        if self.resources is not None:
            scaled += self.resources.preference(port, acts)
            scaled -= np.max(scaled)
        probs = np.exp(np.clip(scaled, -20.0, 0.0))
        probs /= float(np.sum(probs))
        result.update({a: round(float(p), 3) for a, p in zip(acts, probs)})
        return result


# ---------------------------------------------------------------------------
# The 5 General Atomic Graph Edits
# ---------------------------------------------------------------------------

def _matching_chunk_motifs(
    expr: ExprNode,
    chunk_seeds: Sequence[Tuple[ExprNode, np.ndarray, str]],
    exclude_mid: Optional[str] = None,
) -> Tuple[str, ...]:
    """Return unique motif IDs of any chunk expressions embedded inside ``expr``."""
    if not chunk_seeds:
        return ()
    subkeys: set[Any] = set()
    stack = [expr]
    while stack:
        cur = stack.pop()
        subkeys.add(cur.canonical_key())
        if cur.kind == "call":
            stack.extend(cur.args)
    seen: set[str] = set()
    out: List[str] = []
    for chunk_expr, _, mid in chunk_seeds:
        if exclude_mid is not None and mid == exclude_mid:
            continue
        if mid not in seen and chunk_expr.canonical_key() in subkeys:
            seen.add(mid)
            out.append(mid)
    return tuple(out)


class AtomicGraphEditor:
    """Executes the 5 domain-free atomic graph edits under F2 cost accounting and 0-peeking validation."""

    def __init__(
        self,
        graph: UnifiedGraph,
        kernel: UnifiedKernel,
        scheduler: EditScheduler,
        *,
        min_history: int = 20,
        min_rel_val_gain: float = 0.12,
        activity: Optional[ActivityField] = None,
    ) -> None:
        self.graph = graph
        self.kernel = kernel
        self.scheduler = scheduler
        self.activity = activity
        self.min_history = int(min_history)
        self.min_rel_val_gain = float(min_rel_val_gain)
        self.conditional_gates = True
        self.reuse_branches = True
        self.forbidden_inputs_by_port: Dict[str, Tuple[str, ...]] = {}
        # Ports whose settled frames are NOT consecutive time steps (e.g. post-episode hazard):
        # stateful ``wire_prev`` is meaningless there.
        self.non_temporal_ports: set[str] = set()
        # Ports predicting conditional expected sign/value (e.g. meta_voc) where online data
        # arrives in mono-class temporal bursts and requires balanced stratified train/val splits.
        self.balanced_sign_ports: set[str] = set()
        # Block cross-target-port dependencies (e.g., independent action ports on ContextualMetaStrategy).
        self.isolate_target_ports: bool = False
        # Uncontrollable inputs (external clocks) excluded from regression terms on a port but
        # still usable as read-only conditional gates in ``branch``.
        self.gate_only_inputs_by_port: Dict[str, Tuple[str, ...]] = {}
        self.inferred_gate_only: Dict[str, Tuple[str, ...]] = {}
        self.motif_bank: Optional["LiftedMotifBank"] = None
        self.pending_motifs: Dict[str, str] = {}
        self.pending_chunk_motifs: Dict[str, Tuple[str, ...]] = {}
        self.lifted_bank = LiftedOperatorBank()
        self.pending_lifted_ops: Dict[str, Tuple[str, ...]] = {}
        self.pending_entity_contexts: Dict[str, np.ndarray] = {}
        self.pending_strategy_receipts: Dict[str, int] = {}
        self.control_provider: Optional[Callable[[str], Mapping[str, float]]] = None
        self.bootstrap_control: Dict[str, float] = {}
        self.control_context: Dict[str, Any] = {}
        self.feasible_actions: Tuple[str, ...] = ()
        self.on_proposal: Optional[Callable[[str, str], None]] = None
        self.on_attempt: Optional[Callable[[str, str, Optional[GraphNode | WritePolicy]], None]] = None
        self._last_motif_seeds: List[Tuple[ExprNode, np.ndarray, str]] = []
        self.kernel.permitted = self.permitted
        self.scheduler.feasible_edits = self._feasible_edits

    def gate_only_inputs(self, port: str) -> Tuple[str, ...]:
        """Keep policy restrictions separate from revisable dynamics estimates."""
        return tuple(dict.fromkeys((*self.gate_only_inputs_by_port.get(port, ()),
                                    *self.inferred_gate_only.get(port, ()))))

    def permitted(self, node: GraphNode | WritePolicy) -> bool:
        """Permissions can change after the program was compiled or put to sleep."""
        port = node.target_port
        if isinstance(node, GraphNode) and node.stateful and port in self.non_temporal_ports:
            return False
        if self.isolate_target_ports:
            deps = node.deps if isinstance(node, GraphNode) else node.key_names
            if any(d in self.graph.nodes and self.graph.nodes[d].target_port != port for d in deps):
                return False
        if not (self.forbidden_inputs_by_port.get(port) or self.gate_only_inputs(port)):
            return True
        if isinstance(node, WritePolicy):
            blocked = self._blocked_values(port)
            return not any(self.graph.depends_on_any(k, blocked) for k in node.key_names)
        if node.expr_tree is not None:
            return self._allowed_expr(port, node.expr_tree)
        blocked = self._blocked_values(port)
        return not any(self.graph.depends_on_any(d, blocked) for d in node.deps)

    def _try_lifted_motifs(
        self,
        mat_tr: Mapping[str, np.ndarray],
        y_tr: np.ndarray,
        top_src: Sequence[str],
        *,
        max_motifs: int = 6,
        max_total_trials: int = 96,
        motifs_override: Optional[Sequence[Any]] = None,
        probabilistic: bool = False,
        offset: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[Tuple[ExprNode, float, float]], float, int, Optional[str]]:
        """Instantiate top de-identified structural motifs onto current ranked sources."""
        self._last_motif_seeds = []
        if self.motif_bank is None or not self.motif_bank.motifs or not top_src:
            return None, float("inf"), 0, None

        comm = frozenset({"add", "mul", "max2", "min2"})

        def _motif_dedup_key(expr: ExprNode) -> Any:
            if expr.kind != "call":
                return (expr.kind, expr.value)
            if expr.value in ("abs", "sq") and len(expr.args) == 1:
                inner = expr.args[0]
                if inner.kind == "call" and inner.value == "sub" and len(inner.args) == 2:
                    s_args = tuple(sorted((_motif_dedup_key(inner.args[0]), _motif_dedup_key(inner.args[1])), key=repr))
                    return ("call", expr.value, (("call", "sym_sub", s_args),))
            cargs = tuple(_motif_dedup_key(a) for a in expr.args)
            if expr.value in comm:
                cargs = tuple(sorted(cargs, key=repr))
            return ("call", expr.value, cargs)

        best_spec: Optional[Tuple[ExprNode, float, float]] = None
        best_mae = float("inf")
        best_motif_id: Optional[str] = None
        best_2ary_vars: Optional[Tuple[str, str]] = None
        best_2ary_mae = float("inf")
        chunk_records: Dict[str, Tuple[ExprNode, np.ndarray, str, float]] = {}
        trials = 0

        selected = list(motifs_override) if motifs_override is not None else self.motif_bank.top_motifs(limit=max_motifs)
        if not selected:
            return None, float("inf"), 0, None
        per_motif_cap = max(8, max_total_trials // max(len(selected), 1))
        for motif in selected:
            if trials >= max_total_trials:
                break
            pool_n = min(len(top_src), 8) if motif.arity == 2 else (5 if motif.arity == 3 else 4)
            pool = [s for s in top_src[:pool_n] if s in mat_tr]
            if len(pool) < motif.arity:
                continue
            seen_ck: set[Any] = set()
            motif_trials = 0
            var_tuples: List[Tuple[str, ...]] = []
            if motif.arity == 3 and best_2ary_vars is not None:
                u2, v2 = best_2ary_vars
                for w in top_src[:5]:
                    if w in mat_tr and w != u2 and w != v2:
                        var_tuples.append((u2, v2, w))
                        var_tuples.append((v2, u2, w))
            var_tuples.extend(permutations(pool, motif.arity))
            for vars_tuple in var_tuples:
                if trials >= max_total_trials or motif_trials >= per_motif_cap:
                    break
                inst = self.motif_bank.instantiate(motif, vars_tuple)
                ck = _motif_dedup_key(inst)
                if ck in seen_ck:
                    continue
                seen_ck.add(ck)
                arr = _eval_expr_batch(inst, mat_tr)
                if arr is None:
                    continue
                trials += 1
                motif_trials += 1
                s, b, mae = _fit_affine_1d(arr, y_tr, probabilistic=probabilistic, offset=offset)
                inst_ck = inst.canonical_key()
                prev_rec = chunk_records.get(inst_ck)
                if prev_rec is None or mae < prev_rec[3]:
                    chunk_records[inst_ck] = (inst, arr, motif.motif_id, mae)
                if motif.arity == 2 and mae < best_2ary_mae:
                    best_2ary_mae = mae
                    best_2ary_vars = (str(vars_tuple[0]), str(vars_tuple[1]))
                if mae < best_mae:
                    best_mae = mae
                    best_spec = (inst, s, b)
                    best_motif_id = motif.motif_id
                if trials < max_total_trials and inst.kind == "call" and inst.value in ("add", "sub") and len(inst.args) == 2:
                    a0 = _eval_expr_batch(inst.args[0], mat_tr)
                    a1 = _eval_expr_batch(inst.args[1], mat_tr)
                    if a0 is not None and a1 is not None:
                        lin2 = _fit_linear_2d(a0, a1, y_tr, probabilistic=probabilistic, offset=offset)
                        if lin2 is not None:
                            w1, w2, b2, mae2 = lin2
                            trials += 1
                            if mae2 < best_mae:
                                best_mae = mae2
                                e_lin = ExprNode(
                                    "call",
                                    "add",
                                    (
                                        ExprNode("call", "mul", (ExprNode("const", round(w1, 5)), inst.args[0])),
                                        ExprNode("call", "mul", (ExprNode("const", round(w2, 5)), inst.args[1])),
                                    ),
                                )
                                best_spec = (e_lin, 1.0, b2)
                                best_motif_id = motif.motif_id

        top_chunks = sorted(chunk_records.values(), key=lambda r: r[3])[:2]
        self._last_motif_seeds = [(inst, arr, mid) for inst, arr, mid, _ in top_chunks]
        for inst, arr, mid, _ in top_chunks:
            if trials >= max_total_trials:
                break
            used_vars = inst.referenced_vars()
            for v_nm in top_src[:4]:
                if trials >= max_total_trials:
                    break
                if v_nm in used_vars or v_nm not in mat_tr:
                    continue
                lin2 = _fit_linear_2d(arr, mat_tr[v_nm], y_tr, probabilistic=probabilistic, offset=offset)
                if lin2 is not None:
                    w1, w2, b2, mae2 = lin2
                    trials += 1
                    if mae2 + 0.002 < best_mae:
                        best_mae = mae2
                        e_lin = ExprNode(
                            "call",
                            "add",
                            (
                                ExprNode("call", "mul", (ExprNode("const", round(w1, 5)), inst)),
                                ExprNode("call", "mul", (ExprNode("const", round(w2, 5)), ExprNode("var", v_nm))),
                            ),
                        )
                        best_spec = (e_lin, 1.0, b2)
                        best_motif_id = mid
        return best_spec, best_mae, trials, best_motif_id

    def _fit_history(self, port: str) -> Sequence[HistoryFrame]:
        if self.activity is not None and self.activity.config.adaptive_history:
            return select_fit_history(self.graph.history, port)
        return self.graph.history

    def _blocked_values(self, port: str) -> Tuple[str, ...]:
        return (*self.forbidden_inputs_by_port.get(port, ()), *self.gate_only_inputs(port))

    def _allowed_expr(self, port: str, expr: ExprNode) -> bool:
        """Check emitted values as well as inputs injected by an incumbent, motif or replay."""
        forbidden = self.forbidden_inputs_by_port.get(port, ())
        if any(self.graph.depends_on_any(n, forbidden) for n in expr.referenced_vars()):
            return False
        gates = self.gate_only_inputs(port)
        if not gates:
            return True
        # A read-only signal can decide which value to emit, never supply a leaf.
        def check(part: ExprNode) -> bool:
            if part.kind == "var":
                return not self.graph.depends_on_any(part.value, gates)
            children = part.args[1:] if part.kind == "call" and part.value == "select" else part.args
            return all(check(child) for child in children)
        return check(expr)

    def _allowed_sources(
        self,
        port: str,
        *,
        exclude_same_port: bool = True,
        exclude_same_port_stateful: bool = False,
        include_same_port_consolidated: bool = False,
    ) -> List[str]:
        forb = self._blocked_values(port)
        if self.isolate_target_ports and exclude_same_port:
            blocked = set(self.graph.active_nodes().keys())
        elif self.isolate_target_ports and exclude_same_port_stateful:
            blocked = {
                nid
                for nid, nd in self.graph.active_nodes().items()
                if nd.target_port != port or nd.stateful
            }
        elif exclude_same_port:
            blocked = set(self.graph.active_nodes(port).keys())
        elif exclude_same_port_stateful:
            blocked = {nid for nid, nd in self.graph.active_nodes(port).items() if nd.stateful}
        else:
            blocked = set()
        out = [
            s
            for s in self.graph.available_source_names()
            if s not in blocked and not self.graph.depends_on_any(s, forb)
        ]
        if include_same_port_consolidated:
            seen_canon: set[str] = set()
            proven: List[GraphNode] = [
                nd
                for nd in self.graph.nodes.values()
                if nd.target_port == port
                and not nd.stateful
                and nd.status in ("consolidated", "dormant")
                and not self.graph.depends_on_any(nd.node_id, forb)
            ]
            proven.sort(
                key=lambda n: (1 if n.status == "consolidated" else 0, n.wake_count, n.total_value),
                reverse=True,
            )
            added = 0
            for nd in proven:
                if nd.canonical_key in seen_canon:
                    continue
                seen_canon.add(nd.canonical_key)
                if nd.node_id not in out:
                    out.append(nd.node_id)
                    added += 1
                if added >= 6:
                    break
        return out

    def _validation_only(
        self,
        port: str,
        frames: Sequence[HistoryFrame],
        sources: Mapping[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Keep every available incumbent in the comparison, outside candidate wiring.

        A newly promoted stateless node can be replayed on earlier inputs. A stateful
        node must use its own recorded prediction, never the present register image.
        """
        missing = [nid for nid in self.graph.active_nodes(port) if nid not in sources]
        if not missing:
            return {}
        # Replay only the required stateless ancestry. Intermediate results belong
        # to this comparison and must never become inputs in a later edit.
        order = self.graph.active_topological_order()
        needed = set(missing)
        for nid in reversed(order):
            nd = self.graph.nodes[nid]
            if nid in needed and not nd.stateful:
                needed.update(nd.deps)
        replay = [self.graph.nodes[nid] for nid in order if nid in needed and not self.graph.nodes[nid].stateful]
        columns = {nid: np.full(len(frames), np.nan) for nid in missing}
        for i, frame in enumerate(frames):
            values = frame.node_values
            for nd in replay:
                if nd.node_id not in values and self.graph.all_deps_available(nd, values):
                    val, _ = self.graph.evaluate_node_forward(nd, values, trace=False)
                    if val is not None:
                        if values is frame.node_values:
                            values = dict(values)
                        values[nd.node_id] = val
            for nid in missing:
                if nid in values:
                    columns[nid][i] = values[nid]
        return columns

    def _current_va_ref_mae(
        self,
        port: str,
        mat_va: Mapping[str, np.ndarray],
        y_va: np.ndarray,
        y_tr: np.ndarray,
    ) -> float:
        """Compare against the best available incumbent or training-mean baseline."""
        is_prob = self.kernel.is_probability_port(port)
        ref_mae = _fit_loss(y_va, float(np.mean(y_tr)), is_prob)
        # Compare against the best active stateless/stateful incumbent on this port
        act_nodes = self.graph.active_nodes(port)
        if not act_nodes:
            return ref_mae
        # Use recorded node_values from va frames if available (works for BOTH stateless & stateful!)
        for nid in act_nodes:
            if nid in mat_va and np.all(np.isfinite(mat_va[nid])):
                mae_n = _fit_loss(y_va, mat_va[nid], is_prob)
                if mae_n < ref_mae:
                    ref_mae = mae_n
        return ref_mae

    def _register_stateless_candidate(
        self,
        port: str,
        edit_kind: str,
        expr: ExprNode,
        scale: float,
        bias: float,
        mat_tr: Mapping[str, np.ndarray],
        y_tr: np.ndarray,
        mat_va: Mapping[str, np.ndarray],
        y_va: np.ndarray,
        *,
        allow_tie_for_shortcut: bool = False,
        trials_used: int = 1,
        extra_min_rel_gain: float = 0.0,
        routing: Optional[Dict[str, Any]] = None,
        lifted_ops: Sequence[str] = (),
    ) -> Optional[GraphNode]:
        """Single zero-peeking holdout check + compile to native Tape + register F4 shadow."""
        self.kernel.charge_cost(
            trials_used * self.kernel.config.trial_cost,
            phase="edit",
            kind=edit_kind,
            target=port,
            details={"trials": trials_used, **(routing or {})},
        )
        if not self._allowed_expr(port, expr):
            return None
        arr_va = _eval_expr_batch(expr, mat_va)
        if arr_va is None:
            return None
        is_prob = self.kernel.is_probability_port(port)
        va_mae = _fit_loss(y_va, scale * arr_va + bias, is_prob)
        if not isfinite(va_mae):
            return None
        ref_mae = self._current_va_ref_mae(port, mat_va, y_va, y_tr)

        if allow_tie_for_shortcut:
            # For shortcut distillation, matching accuracy (low error on recorded actions) is sufficient!
            if va_mae > max(0.35, ref_mae * 1.05):
                return None
        else:
            if port in self.balanced_sign_ports and (abs(scale) > 15.0 or _max_const_abs(expr) > 15.0):
                return None
            eff_min_rel = max(self.min_rel_val_gain, float(extra_min_rel_gain))
            if va_mae > ref_mae * (1.0 - eff_min_rel):
                return None
            if ref_mae - va_mae < 1e-3:
                return None

        canon = f"{expr.canonical_key()}|s={round(scale, 2)}|b={round(bias, 2)}"
        if self.graph.has_canonical(port, canon):
            return None

        if self.kernel.config.enable_shared_computations:
            shared_expr = _shared_subexpression(expr)
            if shared_expr is not None:
                sid = self.graph.allocate_node_id()
                readout_expr = _replace_subexpression(expr, shared_expr, ExprNode("var", sid))
                try:
                    shared_prog = RuleProgram.compile(shared_expr, scale=1.0, bias=0.0, limit=128)
                    readout_prog = RuleProgram.compile(readout_expr, scale=scale, bias=bias, limit=128)
                except ValueError:
                    pass
                else:
                    shared_origin = self.kernel.charge_cost(
                        0.0, phase="edit", kind="propose_shared_computation",
                        target=sid,
                        details={"port": port, "expr": shared_expr.format()},
                    )
                    shared_node = GraphNode(
                        node_id=sid,
                        target_port=None,
                        program=shared_prog,
                        image=shared_prog.tape,
                        deps=tuple(sorted(shared_expr.referenced_vars())),
                        edit_kind="shared_computation",
                        origin_ref=shared_origin,
                        canonical_key=f"shared|{shared_expr.canonical_key()}",
                        expr_tree=shared_expr,
                        scale=1.0,
                        bias=0.0,
                        stateful=False,
                        created_step=self.kernel.step_clock,
                    )
                    nid = self.graph.allocate_node_id()
                    origin = self.kernel.charge_cost(
                        0.0,
                        phase="edit",
                        kind=f"propose_{edit_kind}",
                        target=nid,
                        details={"port": port, "expr": readout_expr.format(),
                                 ("va_brier" if is_prob else "va_mae"): round(va_mae, 4),
                                 "shared_node": sid, **(routing or {})},
                    )
                    node = GraphNode(
                        node_id=nid,
                        target_port=port,
                        program=readout_prog,
                        image=readout_prog.tape,
                        deps=tuple(sorted(readout_expr.referenced_vars())),
                        edit_kind=edit_kind,
                        origin_ref=origin,
                        canonical_key=canon,
                        expr_tree=readout_expr,
                        scale=scale,
                        bias=bias,
                        stateful=False,
                        created_step=self.kernel.step_clock,
                    )
                    if self.graph.register_node(shared_node):
                        if self.graph.register_node(node):
                            if lifted_ops:
                                self.pending_lifted_ops[node.node_id] = tuple(sorted(set(lifted_ops)))
                            return node
                        self.graph.nodes.pop(sid, None)
                        self.graph.invalidate_topo()
                    return None

        try:
            prog = RuleProgram.compile(expr, scale=scale, bias=bias, limit=128)
        except ValueError:
            return None

        deps = tuple(sorted(expr.referenced_vars()))
        nid = self.graph.allocate_node_id()
        origin = self.kernel.charge_cost(
            0.0,
            phase="edit",
            kind=f"propose_{edit_kind}",
            target=nid,
            details={"port": port, "expr": expr.format(), ("va_brier" if is_prob else "va_mae"): round(va_mae, 4),
                     **(routing or {})},
        )
        node = GraphNode(
            node_id=nid,
            target_port=port,
            program=prog,
            image=prog.tape,
            deps=deps,
            edit_kind=edit_kind,
            origin_ref=origin,
            canonical_key=canon,
            expr_tree=expr,
            scale=scale,
            bias=bias,
            stateful=False,
            created_step=self.kernel.step_clock,
        )
        if not self.graph.register_node(node):
            return None
        if lifted_ops:
            self.pending_lifted_ops[node.node_id] = tuple(sorted(set(lifted_ops)))
        return node

    def _try_lifted_operators(
        self,
        mat_tr: Mapping[str, np.ndarray],
        y_tr: np.ndarray,
        top_src: Sequence[str],
        *,
        probabilistic: bool = False,
        max_trials: int = 32,
    ) -> Tuple[Optional[Tuple[ExprNode, float, float]], float, int, Tuple[str, ...]]:
        """Try active/shadow lifted macro operators on the top ranked sources."""
        if not self.kernel.config.enable_lifted_operators:
            return None, float("inf"), 0, ()
        ops = self.lifted_bank.available()
        pool = [str(name) for name in top_src[:6] if name in mat_tr]
        if not ops or not pool:
            return None, float("inf"), 0, ()
        best_spec: Optional[Tuple[ExprNode, float, float]] = None
        best_mae = float("inf")
        best_ids: Tuple[str, ...] = ()
        trials = 0
        for op in ops[:6]:
            if op.arity > len(pool):
                continue
            for args in permutations(pool, op.arity):
                if trials >= max_trials:
                    break
                arg_exprs = tuple(ExprNode("var", name) for name in args)
                expr = self.lifted_bank.instantiate(op, arg_exprs)
                if expr is None:
                    continue
                trials += 1
                arr = _eval_expr_batch(expr, mat_tr)
                if arr is None:
                    continue
                s, b, mae = _fit_affine_1d(arr, y_tr, probabilistic=probabilistic)
                if mae < best_mae:
                    best_mae = mae
                    best_spec = (expr, s, b)
                    best_ids = (op.op_id,)
            if trials >= max_trials:
                break
        return best_spec, best_mae, trials, best_ids

    def _edit_compose(
        self,
        port: str,
        *,
        as_shortcut: bool = False,
        focus_tail: bool = False,
        deep_compose: bool = False,
    ) -> Optional[GraphNode]:
        """Atomic Edit 1: Wire & compose 1-2 nodes from the unified graph via atomic ops."""
        edit_kind = "shortcut" if as_shortcut else "compose"
        same_port_active = set(self.graph.active_nodes(port).keys())
        allow_reusable = (not as_shortcut) and (port not in self.balanced_sign_ports)
        sources = self._allowed_sources(
            port,
            exclude_same_port=True,
            include_same_port_consolidated=allow_reusable,
        )
        if allow_reusable:
            forb = self._blocked_values(port)
            inc_cands = [
                n
                for n in self.graph.active_nodes(port).values()
                if n.status == "consolidated" and n.expr_tree is not None and not n.stateful
                and not self.graph.depends_on_any(n.node_id, forb)
            ]
            if inc_cands:
                inc_cands.sort(key=lambda n: n.recent_err_ema)
                if inc_cands[0].node_id not in sources:
                    sources.append(inc_cands[0].node_id)
        # When a port has no active model yet (cold start or just demoted after a regime shift),
        # focus on the FRESH tail frames so stale pre-shift data doesn't block recovery!
        if port in self.balanced_sign_ports:
            mat, y, r, valid = _build_history_matrices(
                self._fit_history(port),
                port,
                sources,
                graph=self.graph,
                max_rows=max(len(self.graph.history), 96),
                stride=False,
            )
            if len(y) < max(self.min_history, 16) or not mat:
                return None
            bal = _split_balanced_sign(
                mat, y, r, max_rows=96, validation_only=self._validation_only(port, valid, mat)
            )
            if bal is None:
                return None
            mat_tr, y_tr, r_tr, mat_va, y_va = bal
        else:
            use_stride = bool(same_port_active) or as_shortcut
            max_r = 96 if use_stride else 72
            mat, y, r, valid = _build_history_matrices(
                self._fit_history(port), port, sources, graph=self.graph, max_rows=max_r, stride=use_stride
            )
            n = len(y)
            if n < max(self.min_history, _MIN_STATELESS_HISTORY) or not mat:
                return None
            split = max(20, int(0.75 * n))
            if n - split < 7:
                return None

            mat_tr = {k: v[:split] for k, v in mat.items()}
            mat_va = {k: v[split:] for k, v in mat.items()}
            mat_va.update(self._validation_only(port, valid[split:], mat))
            y_tr, y_va = y[:split], y[split:]
            r_tr = r[:split]
            if focus_tail:
                mat_tr, y_tr, r_tr = _balance_tail_training_slice(mat_tr, y_tr, r_tr)

        active_other = [nid for nid in self.graph.readable_neural_order() if nid in sources]
        top_src = _rank_sources(mat_tr, y_tr, r_tr, active_other, self.scheduler.node_salience, top_k=7)
        if not top_src:
            return None

        is_prob = self.kernel.is_probability_port(port)
        trials = 0
        motif_src = (
            _rank_sources(mat_tr, y_tr, r_tr, active_other, self.scheduler.node_salience, top_k=9)
            if (not as_shortcut and self.motif_bank is not None and self.motif_bank.motifs)
            else []
        )
        if motif_src and self.motif_bank is not None:
            cons_motifs = self.motif_bank.consolidated_motifs(limit=4)
            if cons_motifs:
                cm_spec, cm_mae, cm_trials, cm_id = self._try_lifted_motifs(
                    mat_tr,
                    y_tr,
                    motif_src,
                    max_motifs=4,
                    max_total_trials=40,
                    motifs_override=cons_motifs, probabilistic=is_prob,
                )
                trials += cm_trials
                base_tr_mae = _fit_loss(y_tr, float(np.mean(y_tr)), is_prob)
                if (
                    cm_spec is not None
                    and cm_id is not None
                    and cm_mae < min(0.08 * max(base_tr_mae, 0.1), 0.35 * base_tr_mae)
                ):
                    cm_expr, cm_s, cm_b = cm_spec
                    fast_node = self._register_stateless_candidate(
                        port,
                        edit_kind,
                        cm_expr,
                        cm_s,
                        cm_b,
                        mat_tr,
                        y_tr,
                        mat_va,
                        y_va,
                        allow_tie_for_shortcut=as_shortcut,
                        trials_used=trials,
                        extra_min_rel_gain=0.12,
                    )
                    if fast_node is not None:
                        self.pending_motifs[fast_node.node_id] = cm_id
                    return fast_node

        best_tr_mae = float("inf")
        best_spec: Optional[Tuple[ExprNode, float, float]] = None

        field = None if as_shortcut else self.activity
        seeds: Dict[ExprNode, np.ndarray] = {}

        def consider(expr: ExprNode, arr: Optional[np.ndarray], *, rehearsed: bool = False) -> None:
            nonlocal best_tr_mae, best_spec, trials
            if arr is None:
                return
            if not rehearsed:
                trials += 1
                if field is not None:
                    seeds[expr] = arr
            s, b, mae = _fit_affine_1d(arr, y_tr, probabilistic=is_prob)
            pen = (0.004 if rehearsed else 1e-4) * expr.size()
            if mae + pen < best_tr_mae:
                if rehearsed and best_spec is not None:
                    atomic_raw = max(0.0, best_tr_mae - 1e-4 * best_spec[0].size())
                    if mae >= atomic_raw * 0.95:
                        return
                best_tr_mae = mae + pen
                best_spec = (expr, s, b)

        # 1. Unary atomic ops over top sources
        for u_nm in top_src:
            u = ExprNode("var", u_nm)
            u_arr = mat_tr[u_nm]
            consider(u, u_arr)
            for uop in ("sq", "abs", "sign", "sqrt"):
                e = ExprNode("call", uop, (u,))
                consider(e, _eval_expr_batch(e, mat_tr))

        # 2. Binary atomic ops & 2-term linear combinations over top-6 sources
        pair_src = top_src[:6]
        for i in range(len(pair_src)):
            u_nm = pair_src[i]
            u = ExprNode("var", u_nm)
            u_arr = mat_tr[u_nm]
            for j in range(i + 1, len(pair_src)):
                v_nm = pair_src[j]
                v = ExprNode("var", v_nm)
                v_arr = mat_tr[v_nm]
                for bop in ("mul", "add", "sub", "div"):
                    e = ExprNode("call", bop, (u, v))
                    consider(e, _eval_expr_batch(e, mat_tr))
                # General 2-input affine combo (e.g. 0.5*s1 + 0.2*a) compiled natively to Tape
                lin2 = _fit_linear_2d(u_arr, v_arr, y_tr, probabilistic=is_prob)
                if lin2 is not None:
                    w1, w2, b, mae2 = lin2
                    trials += 1
                    e_lin = ExprNode(
                        "call",
                        "add",
                        (
                            ExprNode("call", "mul", (ExprNode("const", round(w1, 5)), u)),
                            ExprNode("call", "mul", (ExprNode("const", round(w2, 5)), v)),
                        ),
                    )
                    if mae2 + 1e-4 * e_lin.size() < best_tr_mae:
                        best_tr_mae = mae2 + 1e-4 * e_lin.size()
                        best_spec = (e_lin, 1.0, b)

        # 3. Depth-2 unary-in-binary over top-4 sources (e.g. sq(n0) + x3, w1*sq(n0) + w2*s2 + b)
        d2_src = top_src[:4]
        for u_nm in d2_src:
            u = ExprNode("var", u_nm)
            for uop in ("sq", "abs"):
                un = ExprNode("call", uop, (u,))
                un_arr = _eval_expr_batch(un, mat_tr)
                if un_arr is None:
                    continue
                for v_nm in d2_src:
                    if v_nm == u_nm:
                        continue
                    v = ExprNode("var", v_nm)
                    v_arr = mat_tr[v_nm]
                    for bop in ("add", "mul"):
                        e = ExprNode("call", bop, (un, v))
                        consider(e, _eval_expr_batch(e, mat_tr))
                    lin2 = _fit_linear_2d(un_arr, v_arr, y_tr, probabilistic=is_prob)
                    if lin2 is not None:
                        w1, w2, b, mae2 = lin2
                        trials += 1
                        e_lin = ExprNode(
                            "call",
                            "add",
                            (
                                ExprNode("call", "mul", (ExprNode("const", round(w1, 5)), un)),
                                ExprNode("call", "mul", (ExprNode("const", round(w2, 5)), v)),
                            ),
                        )
                        if mae2 + 1e-4 * e_lin.size() < best_tr_mae:
                            best_tr_mae = mae2 + 1e-4 * e_lin.size()
                            best_spec = (e_lin, 1.0, b)

        # Candidate-level lifted structural motifs from previous proven circuits
        win_motif_id: Optional[str] = None
        injected_chunks: List[Tuple[ExprNode, np.ndarray, str]] = []
        if motif_src and self.motif_bank is not None and self.motif_bank.motifs:
            m_spec, _, m_trials, m_id = self._try_lifted_motifs(mat_tr, y_tr, motif_src, probabilistic=is_prob)
            trials += m_trials
            if field is not None and self._last_motif_seeds:
                injected_chunks = list(self._last_motif_seeds)
                for chunk_expr, chunk_arr, _ in injected_chunks:
                    seeds[chunk_expr] = chunk_arr
            if m_spec is not None and m_id is not None:
                m_expr, m_s, m_b = m_spec
                m_arr = _eval_expr_batch(m_expr, mat_tr)
                if m_arr is not None:
                    mae_m = _fit_loss(y_tr, m_s * m_arr + m_b, is_prob)
                    atomic_raw_mae = (
                        max(0.0, best_tr_mae - 1e-4 * best_spec[0].size())
                        if best_spec is not None
                        else float("inf")
                    )
                    margin_ok = best_spec is None or mae_m < atomic_raw_mae * 0.92
                    if margin_ok and mae_m + 0.004 * m_expr.size() < best_tr_mae:
                        best_tr_mae = mae_m + 0.004 * m_expr.size()
                        best_spec = m_spec
                        win_motif_id = m_id

        win_lifted_ids: Tuple[str, ...] = ()
        if self.kernel.config.enable_lifted_operators and self.lifted_bank.available():
            l_spec, l_mae, l_trials, l_ids = self._try_lifted_operators(
                mat_tr, y_tr, top_src, probabilistic=is_prob
            )
            trials += l_trials
            if l_spec is not None:
                l_expr = l_spec[0]
                atomic_raw_mae = (
                    max(0.0, best_tr_mae - 1e-4 * best_spec[0].size())
                    if best_spec is not None else float("inf")
                )
                if (best_spec is None or l_mae < atomic_raw_mae * 0.95) and (
                    l_mae + 0.004 * l_expr.size() < best_tr_mae
                ):
                    best_tr_mae = l_mae + 0.004 * l_expr.size()
                    best_spec = l_spec
                    win_lifted_ids = l_ids
                    win_motif_id = None
                    injected_chunks = []

        # Rehearsal buys more train-only trials. Exactly one winner sees the holdout.
        initial_best = best_spec
        search_ref = None
        if field is not None and (best_tr_mae > 1e-3 or deep_compose):
            orig_cfg = field.config
            if deep_compose and not orig_cfg.independent_growth:
                field.config = replace(orig_cfg, independent_growth=True)
            try:
                candidates, search_ref = field.expand(port, seeds, mat_tr, y_tr, r_tr, _eval_expr_batch, self.kernel)
            finally:
                field.config = orig_cfg
            for expr, arr in candidates:
                consider(expr, arr, rehearsed=True)

        if best_spec is None:
            self.kernel.charge_cost(trials * self.kernel.config.trial_cost, phase="edit", kind=edit_kind, target=port)
            return None
        expr, s, b = best_spec
        is_rehearsed = field is not None and search_ref is not None and best_spec is not initial_best
        is_motif = win_motif_id is not None and (field is None or best_spec is initial_best)
        node = self._register_stateless_candidate(
            port,
            edit_kind,
            expr,
            s,
            b,
            mat_tr,
            y_tr,
            mat_va,
            y_va,
            allow_tie_for_shortcut=as_shortcut,
            trials_used=trials,
            extra_min_rel_gain=(0.22 if is_rehearsed else (0.12 if is_motif else 0.0)),
            lifted_ops=win_lifted_ids,
        )
        if node is not None and is_motif and win_motif_id is not None:
            self.pending_motifs[node.node_id] = win_motif_id
        if node is not None and is_rehearsed and injected_chunks:
            chunk_mids = _matching_chunk_motifs(
                expr, injected_chunks, exclude_mid=self.pending_motifs.get(node.node_id)
            )
            if chunk_mids:
                self.pending_chunk_motifs[node.node_id] = chunk_mids
        if node is not None and is_rehearsed:
            field.pending[node.node_id] = (node, search_ref)
        return node

    def _fit_branch_leaf(
        self,
        sub_mat: Mapping[str, np.ndarray],
        sub_y: np.ndarray,
        cand_names: Sequence[str],
        *,
        ridge_2d: float = 1e-4,
        max_abs_w: float = 1e4,
        probabilistic: bool = False,
        offset: Optional[np.ndarray] = None,
        reuse: Optional[_SplitWork] = None,
        trial_limit: Optional[int] = None,
    ) -> Tuple[ExprNode, float, int]:
        """Fit the simplest accurate leaf expression on one side of a conditional branch."""
        if trial_limit is not None and trial_limit < 1:
            raise ValueError("A leaf needs at least one trial")
        sub_mean = float(sub_y.mean())
        best_mae = _fit_loss(sub_y, sub_mean, probabilistic, offset)
        best_expr = ExprNode("const", round(sub_mean, 5))
        trials = 1
        for nm in cand_names:
            arr = sub_mat[nm]
            if _std(arr) < 1e-8:
                continue
            v = ExprNode("var", nm)
            variants = (
                (v, _checked_array(arr)),
                (ExprNode("call", "sq", (v,)), _checked_array(arr * arr)),
                (ExprNode("call", "abs", (v,)), _checked_array(np.abs(arr))),
            )
            for e_raw, earr in variants:
                if trial_limit is not None and trials >= trial_limit:
                    return best_expr, best_mae, trials
                if earr is None:
                    trials += int(trial_limit is not None)
                    continue
                # The variable was tried first. Identical columns produce
                # identical affine fits and cannot win the strict tie-break.
                if reuse is not None and e_raw is not v and np.array_equal(earr, arr):
                    reuse.saved += 1
                    continue
                trials += 1
                s, b, mae = _fit_affine_1d(earr, sub_y, probabilistic=probabilistic, offset=offset)
                if mae + 5e-4 < best_mae:
                    best_mae = mae
                    best_expr = _make_affine_expr(e_raw, s, b)
        if len(sub_y) >= 12:
            pair_n = min(len(cand_names), 3)
            for i in range(pair_n):
                u_nm = cand_names[i]
                u_arr = sub_mat[u_nm]
                if _std(u_arr) < 1e-8:
                    continue
                u = ExprNode("var", u_nm)
                for j in range(i + 1, pair_n):
                    if trial_limit is not None and trials >= trial_limit:
                        return best_expr, best_mae, trials
                    v_nm = cand_names[j]
                    v_arr = sub_mat[v_nm]
                    if _std(v_arr) < 1e-8:
                        continue
                    v = ExprNode("var", v_nm)
                    marr = _checked_array(u_arr * v_arr)
                    if marr is None and trial_limit is not None:
                        trials += 1
                    if marr is not None:
                        trials += 1
                        s, b, mae = _fit_affine_1d(marr, sub_y, probabilistic=probabilistic, offset=offset)
                        if mae < best_mae * 0.88 and (best_mae - mae) >= 0.015:
                            best_mae = mae
                            best_expr = _make_affine_expr(ExprNode("call", "mul", (u, v)), s, b)
                    if trial_limit is not None and trials >= trial_limit:
                        return best_expr, best_mae, trials
                    lin2 = _fit_linear_2d(
                        u_arr,
                        v_arr,
                        sub_y,
                        ridge=ridge_2d,
                        max_abs_w=max_abs_w,
                        probabilistic=probabilistic,
                        offset=offset,
                    )
                    # A bounded refinement must also pay for a rejected solve.
                    if lin2 is None and trial_limit is not None:
                        trials += 1
                    if lin2 is not None:
                        w1, w2, b, mae2 = lin2
                        trials += 1
                        if mae2 < best_mae * 0.85 and (best_mae - mae2) >= 0.02:
                            best_mae = mae2
                            best_expr = _make_affine_expr(
                                ExprNode(
                                    "call",
                                    "add",
                                    (
                                        ExprNode("call", "mul", (ExprNode("const", round(w1, 5)), u)),
                                        ExprNode("call", "mul", (ExprNode("const", round(w2, 5)), v)),
                                    ),
                                ),
                                1.0,
                                b,
                            )
        return best_expr, best_mae, trials

    def _refine_branch_leaf_with_activity(
        self,
        port: str,
        side_mat: Mapping[str, np.ndarray],
        side_y: np.ndarray,
        side_cands: Sequence[str],
        cur_expr: ExprNode,
        cur_mae: float,
    ) -> Tuple[ExprNode, float, int, Optional[Any], bool]:
        """Use ``ActivityField`` inside a winning branch subspace when a shallow leaf has high residual."""
        if self.activity is None or len(side_y) < 12 or cur_mae <= 0.05 or not side_cands:
            return cur_expr, cur_mae, 0, None, False

        best_expr = cur_expr
        best_mae = float(cur_mae)
        trials = 0
        leaf_seeds: Dict[ExprNode, np.ndarray] = {}

        is_prob = self.kernel.is_probability_port(port)

        def _try_leaf(cand_e: ExprNode, arr: Optional[np.ndarray], *, rehearsed: bool = False) -> bool:
            nonlocal best_expr, best_mae, trials
            if arr is None:
                return False
            if not rehearsed:
                trials += 1
                if len(leaf_seeds) < 20:
                    leaf_seeds[cand_e] = arr
            if cand_e.size() > 16:
                return False
            s, b, mae = _fit_affine_1d(arr, side_y, probabilistic=is_prob)
            if abs(s) < 1e-3:
                return False
            if mae < best_mae * 0.85 and (best_mae - mae) >= 0.015:
                best_mae = mae
                best_expr = _make_affine_expr(cand_e, s, b)
                return True
            return False

        for nm in side_cands[:4]:
            arr = side_mat.get(nm)
            if arr is None or _std(arr) < 1e-8:
                continue
            v = ExprNode("var", nm)
            _try_leaf(v, arr)
            for uop in ("sq", "abs"):
                ue = ExprNode("call", uop, (v,))
                _try_leaf(ue, _eval_expr_batch(ue, side_mat))

        pair_n = min(len(side_cands), 4)
        for i in range(pair_n):
            u_nm = side_cands[i]
            u_arr = side_mat.get(u_nm)
            if u_arr is None or _std(u_arr) < 1e-8:
                continue
            u = ExprNode("var", u_nm)
            for j in range(i + 1, pair_n):
                v_nm = side_cands[j]
                v_arr = side_mat.get(v_nm)
                if v_arr is None or _std(v_arr) < 1e-8:
                    continue
                v = ExprNode("var", v_nm)
                for e_pair in (
                    ExprNode("call", "mul", (u, v)),
                    ExprNode("call", "sub", (u, v)),
                    ExprNode("call", "abs", (ExprNode("call", "sub", (u, v)),)),
                ):
                    _try_leaf(e_pair, _eval_expr_batch(e_pair, side_mat))

        initial_expr = best_expr
        search_ref = None
        improved_by_expand = False
        if self.motif_bank is not None and self.motif_bank.motifs:
            m_spec, m_mae, m_trials, _ = self._try_lifted_motifs(
                side_mat, side_y, side_cands, max_motifs=4, max_total_trials=24
            )
            trials += m_trials
            if m_spec is not None and m_mae < best_mae * 0.85 and (best_mae - m_mae) >= 0.015:
                m_expr, m_s, m_b = m_spec
                if m_expr.size() <= 16:
                    best_mae = m_mae
                    best_expr = _make_affine_expr(m_expr, m_s, m_b)
        if leaf_seeds:
            cands, search_ref = self.activity.expand(
                port, leaf_seeds, side_mat, side_y, side_y, _eval_expr_batch, self.kernel
            )
            for ec, earr in cands:
                if _try_leaf(ec, earr, rehearsed=True):
                    improved_by_expand = True

        used_ref = search_ref if (improved_by_expand and best_expr is not initial_expr) else None
        return best_expr, best_mae, trials, used_ref, (best_expr is not cur_expr)

    def _try_receptive_field_patch(
        self,
        port: str,
        mat_tr: Mapping[str, np.ndarray],
        leaf_mat_tr: Mapping[str, np.ndarray],
        mat_va: Mapping[str, np.ndarray],
        y_tr: np.ndarray,
        gate_cands: Sequence[str],
        leaf_active_other: Sequence[str],
        min_side: int,
    ) -> Tuple[Optional[ExprNode], float, int, Optional[Any]]:
        """Grow a localized specialist patch ``select(cond, spec, inc)`` isolating high-error pockets.

        Uses native half-space (``lt`` / ``gt``) and band-pass tuning-curve receptive fields
        (``lt(abs(sub(g, c)), r)``) while preserving ``inc`` untouched outside the gate.
        """
        blocked = self._blocked_values(port)
        act = [n for n in self.graph.active_nodes(port).values()
               if n.expr_tree is not None and not n.stateful and not self.graph.depends_on_any(n.node_id, blocked)]
        if not act:
            return None, float("inf"), 0, None
        act.sort(key=lambda n: n.recent_err_ema)
        inc = act[0]

        if inc.status == "consolidated" and inc.node_id in mat_tr and inc.node_id in mat_va:
            inc_expr = ExprNode("var", inc.node_id)
            inc_pred_tr = mat_tr[inc.node_id]
        elif inc.expr_tree is not None and inc.expr_tree.size() <= 24:
            raw = _eval_expr_batch(inc.expr_tree, mat_tr)
            if raw is None:
                return None, float("inf"), 0, None
            inc_pred_tr = inc.scale * raw + inc.bias
            inc_expr = _make_affine_expr(inc.expr_tree, inc.scale, inc.bias)
        else:
            return None, float("inf"), 0, None

        is_prob = self.kernel.is_probability_port(port)
        e_inc = port_losses(y_tr, inc_pred_tr, is_prob)
        inc_mae = float(np.mean(e_inc))
        if inc_mae <= 0.02:
            return None, float("inf"), 0, None

        high_thr = max(float(np.quantile(e_inc, 0.65)), 0.15)
        high_mask = e_inc >= high_thr
        if int(np.sum(high_mask)) < min_side or int(np.sum(~high_mask)) < min_side:
            return None, float("inf"), 0, None

        trials = 0
        scored_gates: List[Tuple[float, ExprNode, np.ndarray]] = []
        seen_masks: set[bytes] = set()
        n_tot = len(y_tr)

        for g_nm in gate_cands:
            g_arr = mat_tr.get(g_nm)
            if g_arr is None or float(np.std(g_arr)) < 1e-8:
                continue

            g_high = g_arr[high_mask]
            g_low = g_arr[~high_mask]
            thresholds = [
                0.0,
                float(np.median(g_arr)),
                0.5 * (float(np.median(g_high)) + float(np.median(g_low))),
            ]
            uniq = np.unique(g_arr)
            if len(uniq) == 2:
                thresholds.append(0.5 * float(uniq[0] + uniq[1]))
            else:
                thresholds.extend([float(np.quantile(g_arr, 0.30)), float(np.quantile(g_arr, 0.70))])

            cand_conds: List[Tuple[ExprNode, np.ndarray]] = []
            seen_t: List[float] = []
            for tau in thresholds:
                if any(abs(tau - prev) < 1e-3 for prev in seen_t):
                    continue
                seen_t.append(tau)
                tr_val = round(tau, 5)
                lt_mask = g_arr < tr_val
                cand_conds.append(
                    (ExprNode("call", "lt", (ExprNode("var", g_nm), ExprNode("const", tr_val))), lt_mask)
                )
                cand_conds.append(
                    (ExprNode("call", "gt", (ExprNode("var", g_nm), ExprNode("const", tr_val))), g_arr > tr_val)
                )

            c_center = round(float(np.median(g_high)), 5)
            d_high = np.abs(g_high - c_center)
            d_low = np.abs(g_low - c_center)
            r_cands = [max(float(np.quantile(d_high, 0.80)) * 1.15, 0.25)]
            q_low15 = float(np.quantile(d_low, 0.15))
            q_high85 = float(np.quantile(d_high, 0.85))
            if q_low15 > q_high85 + 1e-4:
                r_cands.append(0.5 * (q_high85 + q_low15))
            d_all = np.abs(g_arr - c_center)
            seen_r: List[float] = []
            for r_val in r_cands:
                rr = round(r_val, 5)
                if rr <= 1e-4 or any(abs(rr - prev) < 1e-3 for prev in seen_r):
                    continue
                seen_r.append(rr)
                in_mask = d_all < rr
                cond_bp = ExprNode(
                    "call",
                    "lt",
                    (
                        ExprNode("call", "abs", (ExprNode("call", "sub", (ExprNode("var", g_nm), ExprNode("const", c_center))),)),
                        ExprNode("const", rr),
                    ),
                )
                cand_conds.append((cond_bp, in_mask))

            for cond, in_mask in cand_conds:
                n_in = int(np.sum(in_mask))
                n_out = n_tot - n_in
                if n_in < min_side or n_out < min_side:
                    continue
                mkey = np.packbits(in_mask.astype(np.uint8)).tobytes()
                if mkey in seen_masks:
                    continue
                seen_masks.add(mkey)
                trials += 1
                err_in = float(np.mean(e_inc[in_mask]))
                err_out = float(np.mean(e_inc[~in_mask]))
                if err_in <= 1.5 * max(err_out, 0.02):
                    continue
                sep_score = (err_in - err_out) * (n_in / float(n_tot))
                scored_gates.append((sep_score, cond, in_mask))

        if not scored_gates:
            return None, float("inf"), trials, None

        scored_gates.sort(key=lambda item: -item[0])
        sub_mat_base = {k: v for k, v in leaf_mat_tr.items() if k != inc.node_id}
        sub_active = [nid for nid in leaf_active_other if nid != inc.node_id]

        best_patch_mae = float("inf")
        best_patch_expr: Optional[ExprNode] = None
        best_ref: Optional[Any] = None

        for _, cond, in_mask in scored_gates[:3]:
            n_in = int(np.sum(in_mask))
            sub_mat = {k: v[in_mask] for k, v in sub_mat_base.items()}
            sub_y = y_tr[in_mask]
            sub_cands = _rank_sources(sub_mat, sub_y, sub_y, sub_active, self.scheduler.node_salience, top_k=5)
            spec_expr, spec_mae, t1 = self._fit_branch_leaf(sub_mat, sub_y, sub_cands, probabilistic=is_prob)
            spec_expr, spec_mae, t2, ref_s, _ = self._refine_branch_leaf_with_activity(
                port, sub_mat, sub_y, sub_cands, spec_expr, spec_mae
            )
            trials += t1 + t2
            err_in = float(np.mean(e_inc[in_mask]))
            if spec_mae >= err_in * 0.70:
                continue
            patch_mae = (n_in * spec_mae + float(np.sum(e_inc[~in_mask]))) / float(n_tot)
            if patch_mae < inc_mae * 0.90 and patch_mae < best_patch_mae:
                best_patch_mae = patch_mae
                best_patch_expr = ExprNode("call", "select", (cond, spec_expr, inc_expr))
                best_ref = ref_s

        return best_patch_expr, best_patch_mae, trials, best_ref

    def _passive_evidence(self, port: str):
        """Only expressions actually emitted in the fitting prefix can apply."""
        field = self.kernel.passive
        if field is None or port in self.balanced_sign_ports:
            return None
        cfg = field.config
        rows = [f for f in self.graph.history if port in f.targets]
        if len(rows) < max(4, self.min_history):
            return None
        split = len(rows) * 3 // 4
        fit = rows[max(0, split - cfg.history_span):split]
        available = set(self._allowed_sources(port))
        support: Dict[ExprNode, int] = {}
        for frame in reversed(fit):
            for expr in frame.responses.get(port, ()):
                if (expr.kind == "call" and "recall" not in expr.called_ops()
                        and available.issuperset(expr.referenced_vars())):
                    support[expr] = support.get(expr, 0) + 1
        support = {expr: count for expr, count in support.items()
                   if not self.graph.has_canonical(port, f"{expr.canonical_key()}|s=1.0|b=0.0")}
        return (fit, rows[split:], available, support) if support else None

    def _passive_request(self, port: str, priority: float, evidence=None) -> Tuple[bool, Optional[GraphNode]]:
        """Replay unchanged forecasts on every fit row, including missed triggers."""
        if priority <= 0.:
            return False, None
        if evidence is None:
            evidence = self._passive_evidence(port)
        if evidence is None:
            return False, None
        cfg = self.kernel.passive.config
        fit, heldout, available, support = evidence
        mat, y, residuals, _ = _build_history_matrices(fit, port, sorted(available))
        prob = self.kernel.is_probability_port(port)
        baseline = port_losses(y, float(np.mean(y)), prob)
        formal = port_losses(y, y - residuals, prob)
        budget = min(cfg.capacity, max(1, round(cfg.trial_budget * min(1., priority))))
        best, winner, trials = 0., None, 0
        for expr in sorted(support, key=support.get, reverse=True):
            if trials >= budget:
                break
            if not all(n in mat for n in expr.referenced_vars()):
                continue
            trials += 1
            pred = _eval_expr_batch(expr, mat)
            if pred is None:
                continue
            loss = port_losses(y, pred, prob)
            # Select by conservative gain over both the constant and the
            # original, causally issued predictions. F4 will start from zero.
            gain = min(_lcb_and_winrate((ref - loss).tolist(), self.kernel.config.lcb_z)[1]
                       for ref in (baseline, formal))
            if gain > best:
                best, winner = gain, expr
        if not trials:
            return False, None
        ref = self.kernel.charge_cost(
            trials * self.kernel.config.trial_cost, phase="edit", kind="passive_replay",
            target=port, details={"trials": trials, "budget": budget, "gain": best},
        )
        if winner is None:
            return False, None
        mat_va, y_va, _, validation = _build_history_matrices(heldout, port, winner.referenced_vars())
        mat_va.update(self._validation_only(port, validation, mat_va))
        node = self._register_stateless_candidate(
            port, "compose", winner, 1., 0., mat, y, mat_va, y_va,
            routing={"passive_request": True, "fit_occurrences": support[winner]},
        )
        if node is not None and self.activity is not None:
            self.activity.pending[node.node_id] = (node, ref)
        return True, node

    def _response_branch(
        self, port: str, frames: Sequence[HistoryFrame], leaves: Mapping[str, np.ndarray],
        y: np.ndarray, min_side: int,
    ) -> Tuple[Optional[ExprNode], float, int]:
        """Replay computations that actually fired in the fit prefix, even weak forecasts.

        Never consult the live passive pool: later validation events may have
        changed its membership or priorities. Recheck permissions at replay time.
        """
        field = self.kernel.passive
        if field is None:
            return None, float("inf"), 0
        cfg = field.config
        trials = 0
        seen = set()
        blocked = self.gate_only_inputs(port)
        usable = {n: col for n, col in leaves.items() if not self.graph.depends_on_any(n, blocked)}
        pool = {ExprNode("var", n): col for n, col in usable.items()}
        for frame in reversed(frames[-cfg.history_span:]):
            for expr in frame.responses.get(port, ()):
                if trials >= cfg.capacity:
                    break
                key = expr.canonical_key()
                if key in seen or not all(n in usable for n in expr.referenced_vars()):
                    continue
                seen.add(key)
                trials += 1
                col = _eval_expr_batch(expr, usable)
                if col is not None:
                    pool[expr] = col
        if len(pool) == len(usable):
            return None, float("inf"), trials
        is_prob = self.kernel.is_probability_port(port)

        def eligible(choice) -> bool:
            if all(e.kind == "var" for e in (choice.gate, choice.left, choice.right)):
                return False
            return supported_assignment(pool[choice.gate] < choice.threshold, pool[choice.left],
                                        pool[choice.right], y, min_side, probabilistic=is_prob)

        choice, work = screen_partitions(pool, pool, y, min_side, probabilistic=is_prob, eligible=eligible)
        if choice is None:
            return None, float("inf"), trials + work
        cond = ExprNode("call", "lt", (choice.gate, ExprNode("const", choice.threshold)))
        expr = ExprNode("call", "select", (cond, choice.left, choice.right))
        return expr, choice.mae, trials + work

    def _reuse_branch(
        self, port: str, mat: Mapping[str, np.ndarray], y: np.ndarray,
        fitted: Optional[ExprNode], min_side: int,
    ) -> Tuple[Optional[GraphNode], int]:
        """Try a different assignment of proven leaves without recalibrating them.

        Compare the emitted programs on the same recent *training* rows. Require
        evidence for both sides. Old and new assignments own separate credit.
        """
        parents = []
        for name in mat:
            node = self.graph.nodes.get(name)
            if (node is None or node.target_port != port or node.stateful
                    or node.status not in ("consolidated", "dormant")):
                continue
            tree = node.expr_tree
            if tree is None or tree.kind != "call" or tree.value != "select":
                continue
            if not all(n in mat for n in tree.referenced_vars()):
                continue
            if not self._allowed_expr(port, tree):
                continue
            parents.append(node)
        if not parents:
            return None, 0
        span = max(self.min_history, 4 * min_side)
        recent = {k: v[-span:] for k, v in mat.items()}
        target = y[-span:]
        incumbent = _eval_expr_batch(fitted, recent) if fitted is not None else None
        is_prob = self.kernel.is_probability_port(port)
        best = _fit_loss(target, incumbent, is_prob) if incumbent is not None else float("inf")
        trials = int(fitted is not None)
        winner = None
        for node in parents:
            cond, a, b = node.expr_tree.args
            trials += 1
            gate = _eval_expr_batch(cond, recent)
            if gate is None:
                continue
            left = gate > 0.5
            if min(left.sum(), (~left).sum()) < min_side:
                continue
            trials += 1
            arr = _eval_expr_batch(ExprNode("call", "select", (cond, b, a)), recent)
            if arr is None:
                continue
            loss = port_losses(target, node.scale * arr + node.bias, is_prob)
            old = port_losses(target, recent[node.node_id], is_prob)
            # The switched predictions already include the parent's calibration.
            # Requiring genuine wins on each side excludes large blocks of ties.
            if min(np.count_nonzero((old - loss)[side] > 1e-8) for side in (left, ~left)) < min_side:
                continue
            if (loss.mean() < best and loss[left].sum() < old[left].sum()
                    and loss[~left].sum() < old[~left].sum()):
                best = float(loss.mean())
                winner = node
        return winner, trials

    def _split_evidence(self, port: str) -> Tuple[Optional[SplitEvidence], int]:
        if port in self.balanced_sign_ports or not self.conditional_gates:
            return None, 0
        parents = [node.node_id for node in self.graph.consolidated_nodes(port).values()
                   if self.permitted(node) and not node.stateful and self.kernel.may_restore(node)]
        if not parents:
            return None, 0
        gates = self._allowed_sources(port, include_same_port_consolidated=True)
        gates.extend(g for g in self.gate_only_inputs(port) if g in self.graph.input_names
                     and g not in gates and g not in self.forbidden_inputs_by_port.get(port, ()))
        gates = [g for g in gates if g in self.graph.input_names or self.kernel.may_restore(self.graph.nodes[g])]
        history = [f for f in self._fit_history(port) if port in f.targets]
        if len(history) > 96:
            history = [history[i] for i in np.linspace(0, len(history) - 1, 96, dtype=int)]
        return propose_split(history, port, parents, gates, config=self.kernel.config, contract=self.kernel.contract, min_side=5)

    def _recombine_split(
        self, port: str, work: _SplitWork, hint: SplitEvidence, proposal: ExprNode,
        initial: np.ndarray, leaf_mat: Mapping[str, np.ndarray], y: np.ndarray,
        active: Sequence[str], routing: Dict[str, Any],
    ) -> Tuple[ExprNode, int]:
        """Choose each leaf separately, spending only duplicate fits from this edit.

        The original parent corrections are already scored. Reuse leaves from
        ordinary search on identical partitions, or fit new ones. A third option
        models the signed error on that side and adds it to the parent.
        """
        prob = self.kernel.is_probability_port(port)
        parent = ExprNode("var", hint.parent)
        cond, *leaves = proposal.args
        sides = ["offset", "offset"]
        spent = 0
        # Symmetric quotas, including scoring the emitted, rounded expressions.
        # Reserve one final full-program check if either side changes.
        quota = max(0, (work.saved - 1) // 2)
        for i, mask in enumerate((work.left, ~work.left)):
            if quota < 1:
                break
            mat = {k: v[mask] for k, v in leaf_mat.items()}
            target = y[mask]
            best = _fit_loss(target, initial[mask], prob)
            remaining = quota
            for kind in ("direct", "correction"):
                correction = kind == "correction"
                if not correction and work.cached is not None:
                    expr = work.cached[i]
                else:
                    # Without a cached direct fit, split the quota between
                    # discovery from scratch and adaptation of the parent.
                    budget = remaining if correction else remaining // 2
                    if budget < 2:
                        continue
                    offset = mat[hint.parent] if correction else None
                    response = target - offset if correction else target
                    names = _rank_sources(mat, response, response, active,
                                          self.scheduler.node_salience, top_k=4)
                    expr, _, used = self._fit_branch_leaf(
                        mat, response, names, probabilistic=prob, offset=offset, trial_limit=budget - 1)
                    spent += used
                    remaining -= used
                    if correction:
                        expr = ExprNode("call", "add", (parent, expr))
                pred = _eval_expr_batch(expr, mat)
                spent += 1
                remaining -= 1
                if pred is None:
                    continue
                loss = _fit_loss(target, pred, prob)
                if _improves_split(loss, best):
                    leaves[i], sides[i], best = expr, kind, loss
        routing.update(recombination_saved=work.saved, recombination_cached=work.cached is not None,
                       recombination_sides=sides, recombination_compared=bool(spent))
        if sides == ["offset", "offset"]:
            return proposal, spent
        return ExprNode("call", "select", (cond, *leaves)), spent

    def _edit_branch(
        self,
        port: str,
        *,
        as_shortcut: bool = False,
        focus_tail: bool = False,
        split_hint: Optional[SplitEvidence] = None,
    ) -> Optional[GraphNode]:
        """Atomic Edit 2: Conditional fork ``select(lt(g, c), L, R)`` over any unified graph node."""
        edit_kind = "shortcut" if as_shortcut else "branch"
        same_port_active = set(self.graph.active_nodes(port).keys())
        allow_reusable = (not as_shortcut) and (port not in self.balanced_sign_ports)
        sources = self._allowed_sources(
            port,
            exclude_same_port=True,
            include_same_port_consolidated=allow_reusable,
        )
        if allow_reusable:
            forb = self._blocked_values(port)
            inc_cands = [
                n
                for n in self.graph.active_nodes(port).values()
                if n.status == "consolidated" and n.expr_tree is not None and not n.stateful
                and not self.graph.depends_on_any(n.node_id, forb)
            ]
            if inc_cands:
                inc_cands.sort(key=lambda n: n.recent_err_ema)
                if inc_cands[0].node_id not in sources:
                    sources.append(inc_cands[0].node_id)
        # Uncontrollable external clocks are still valid read-only gate variables
        gate_only = set(self.gate_only_inputs(port))
        for g_nm in gate_only:
            if (g_nm in self.graph.input_names and g_nm not in sources
                    and g_nm not in self.forbidden_inputs_by_port.get(port, ())):
                sources.append(g_nm)
        if gate_only and allow_reusable and self.reuse_branches:
            # A parent using a read-only input solely as a switch may still
            # exchange its leaves. Its numeric output stays out of leaf_mat_tr.
            for nd in self.graph.nodes.values():
                tree = nd.expr_tree
                if (nd.target_port == port and nd.status in ("consolidated", "dormant")
                        and not nd.stateful and tree is not None and tree.kind == "call"
                        and tree.value == "select" and nd.node_id not in sources
                        and self.graph.depends_on_any(nd.node_id, gate_only)
                        and self._allowed_expr(port, tree)):
                    sources.append(nd.node_id)
        # When a port has no active model yet (cold start or just demoted after a regime shift),
        # focus on the FRESH tail frames so stale pre-shift data doesn't block recovery!
        fit_frames: Sequence[HistoryFrame] = ()
        if port in self.balanced_sign_ports:
            mat, y, r, valid = _build_history_matrices(
                self._fit_history(port),
                port,
                sources,
                graph=self.graph,
                max_rows=max(len(self.graph.history), 96),
                stride=False,
            )
            if len(y) < max(self.min_history, 16) or not mat:
                return None
            bal = _split_balanced_sign(
                mat, y, r, max_rows=96, validation_only=self._validation_only(port, valid, mat)
            )
            if bal is None:
                return None
            mat_tr, y_tr, r_tr, mat_va, y_va = bal
        else:
            use_stride = bool(same_port_active) or as_shortcut
            max_r = 96 if use_stride else 72
            mat, y, r, valid = _build_history_matrices(
                self._fit_history(port), port, sources, graph=self.graph, max_rows=max_r, stride=use_stride
            )
            n = len(y)
            if n < max(self.min_history, _MIN_STATELESS_HISTORY) or not mat:
                return None
            split = max(20, int(0.75 * n))
            if n - split < 7:
                return None

            mat_tr = {k: v[:split] for k, v in mat.items()}
            mat_va = {k: v[split:] for k, v in mat.items()}
            mat_va.update(self._validation_only(port, valid[split:], mat))
            fit_frames = valid[:split]
            y_tr, y_va = y[:split], y[split:]
            r_tr = r[:split]
            if focus_tail:
                mat_tr, y_tr, r_tr = _balance_tail_training_slice(mat_tr, y_tr, r_tr)

        active_other = [nid for nid in self.graph.readable_neural_order() if nid in sources]
        leaf_mat_tr = ({k: v for k, v in mat_tr.items() if not self.graph.depends_on_any(k, gate_only)}
                       if gate_only else mat_tr)
        leaf_active_other = [nid for nid in active_other if nid in leaf_mat_tr]
        top_src = _rank_sources(
            leaf_mat_tr, y_tr, r_tr, leaf_active_other, self.scheduler.node_salience, top_k=6
        )
        min_side = 4 if port in self.balanced_sign_ports else 5
        trials = 0
        gate_cands = list(top_src[:5])
        routing: Dict[str, Any] = {}
        if self.conditional_gates and len(leaf_mat_tr) > 5:
            choice, trials = screen_partitions(
                leaf_mat_tr, leaf_mat_tr, y_tr, min_side, probabilistic=self.kernel.is_probability_port(port)
            )
            routing["screen_trials"] = trials
            if choice is not None:
                routing["suggested_gate"] = choice.gate
                if choice.gate not in gate_cands:
                    gate_cands = [choice.gate, *gate_cands[:4]]
        routing["priority_gates"] = list(gate_cands)
        # Also include low-cardinality / switching external inputs (like binary action ``a``)
        # and explicit gate-only variables (uncontrollable external clocks) as candidate gates
        for g_nm in self.gate_only_inputs(port):
            if g_nm in mat_tr and g_nm not in gate_cands:
                gate_cands.append(g_nm)
        for nm in self.graph.input_names:
            if nm in mat_tr and nm not in gate_cands and len(np.unique(np.round(mat_tr[nm], 3))) <= 4:
                gate_cands.append(nm)
        best_tr_mae = float("inf")
        best_expr: Optional[ExprNode] = None
        best_split: Optional[Tuple[Any, ...]] = None

        work = None
        if (self.kernel.config.enable_split_recombination and split_hint is not None
                and allow_reusable and split_hint.gate in mat_tr and split_hint.parent in leaf_mat_tr):
            left = mat_tr[split_hint.gate] < split_hint.threshold
            if min(int(left.sum()), int((~left).sum())) >= min_side:
                work = _SplitWork(left)

        for g_nm in gate_cands:
            g_arr = mat_tr[g_nm]
            if _std(g_arr) < 1e-8:
                continue
            thresholds = [0.0, float(np.median(g_arr))]
            uniq = np.unique(g_arr)
            if len(uniq) == 2:
                thresholds.append(0.5 * float(uniq[0] + uniq[1]))
            else:
                thresholds.extend([float(np.quantile(g_arr, 0.30)), float(np.quantile(g_arr, 0.70))])
            seen_t: List[float] = []
            for tau in thresholds:
                tau = round(tau, 5)
                if any(abs(tau - prev) < 1e-3 for prev in seen_t):
                    continue
                seen_t.append(tau)
                left_mask = g_arr < tau
                right_mask = ~left_mask
                nl = int(np.sum(left_mask))
                nr = int(np.sum(right_mask))
                if nl < min_side or nr < min_side:
                    continue
                l_mat = {k: v[left_mask] for k, v in leaf_mat_tr.items()}
                r_mat = {k: v[right_mask] for k, v in leaf_mat_tr.items()}
                l_y, r_y = y_tr[left_mask], y_tr[right_mask]
                l_cands = _rank_sources(
                    l_mat, l_y, l_y, leaf_active_other, self.scheduler.node_salience, top_k=4
                )
                r_cands = _rank_sources(
                    r_mat, r_y, r_y, leaf_active_other, self.scheduler.node_salience, top_k=4
                )
                is_prob_branch = self.kernel.is_probability_port(port)
                bal_ridge = 0.05 if port in self.balanced_sign_ports else 1e-4
                bal_cap = 12.0 if port in self.balanced_sign_ports else 1e4
                l_expr, l_mae, t1 = self._fit_branch_leaf(
                    l_mat, l_y, l_cands, ridge_2d=bal_ridge, max_abs_w=bal_cap,
                    probabilistic=is_prob_branch, reuse=work
                )
                r_expr, r_mae, t2 = self._fit_branch_leaf(
                    r_mat, r_y, r_cands, ridge_2d=bal_ridge, max_abs_w=bal_cap,
                    probabilistic=is_prob_branch, reuse=work
                )
                if work is not None and work.cached is None:
                    if np.array_equal(work.left, left_mask):
                        work.cached = l_expr, r_expr
                    elif np.array_equal(work.left, right_mask):
                        work.cached = r_expr, l_expr
                trials += t1 + t2
                comb_mae = (nl * l_mae + nr * r_mae) / float(nl + nr)
                if comb_mae < best_tr_mae:
                    best_tr_mae = comb_mae
                    cond = ExprNode("call", "lt", (ExprNode("var", g_nm), ExprNode("const", tau)))
                    best_expr = ExprNode("call", "select", (cond, l_expr, r_expr))
                    best_split = (cond, l_mat, l_y, l_cands, l_expr, l_mae, r_mat, r_y, r_cands, r_expr, r_mae)

        branch_search_ref = None
        if best_split is not None and allow_reusable and self.activity is not None:
            cond, l_mat, l_y, l_cands, l_expr, l_mae, r_mat, r_y, r_cands, r_expr, r_mae = best_split
            new_l, new_l_mae, tl, ref_l, imp_l = self._refine_branch_leaf_with_activity(
                port, l_mat, l_y, l_cands, l_expr, l_mae
            )
            new_r, new_r_mae, tr_r, ref_r, imp_r = self._refine_branch_leaf_with_activity(
                port, r_mat, r_y, r_cands, r_expr, r_mae
            )
            trials += tl + tr_r
            if imp_l or imp_r:
                best_expr = ExprNode("call", "select", (cond, new_l, new_r))
                nl = int(len(l_y))
                nr = int(len(r_y))
                best_tr_mae = (nl * new_l_mae + nr * new_r_mae) / float(nl + nr)
                branch_search_ref = ref_r if ref_r is not None else ref_l

        if allow_reusable:
            p_expr, p_mae, p_trials, p_ref = self._try_receptive_field_patch(
                port, mat_tr, leaf_mat_tr, mat_va, y_tr, gate_cands, leaf_active_other, min_side
            )
            trials += p_trials
            if p_expr is not None and p_mae < best_tr_mae:
                best_tr_mae = p_mae
                best_expr = p_expr
                branch_search_ref = p_ref

        scale, bias = 1.0, 0.0
        if allow_reusable and self.conditional_gates and self.kernel.passive is not None:
            response, error, response_trials = self._response_branch(port, fit_frames, leaf_mat_tr, y_tr, min_side)
            trials += response_trials
            routing["response_trials"] = response_trials
            if response is not None and error < best_tr_mae:
                best_expr = response
                routing["response_branch"] = True
                branch_search_ref = None
        if allow_reusable and self.reuse_branches:
            parent, extra = self._reuse_branch(port, mat_tr, y_tr, best_expr, min_side)
            trials += extra
            if parent is not None:
                cond, a, b = parent.expr_tree.args
                best_expr = ExprNode("call", "select", (cond, b, a))
                scale, bias = parent.scale, parent.bias
                routing["rebound_from"] = parent.node_id
                routing.pop("response_branch", None)
                branch_search_ref = None

        # Compare the actual residual correction to the ordinary winner on fit
        # rows only. A hint must never evict a gate, replace its median, or
        # silently change a different leaf's search. Only one winner sees VA.
        if (split_hint is not None and allow_reusable and split_hint.gate in mat_tr
                and split_hint.parent in leaf_mat_tr):
            h = split_hint
            routing.update(residual_gate=h.gate, residual_parent=h.parent, residual_threshold=h.threshold)
            cond = ExprNode("call", "lt", (ExprNode("var", h.gate), ExprNode("const", h.threshold)))
            parent = ExprNode("var", h.parent)
            leaves = tuple(ExprNode("call", "add", (parent, ExprNode("const", v)))
                           for v in (h.left_offset, h.right_offset))
            proposal = ExprNode("call", "select", (cond, *leaves))
            orig = _eval_expr_batch(best_expr, mat_tr) if best_expr is not None else None
            alt = _eval_expr_batch(proposal, mat_tr)
            prob = self.kernel.is_probability_port(port)
            trials += 1 + int(orig is not None)
            ordinary_loss = _fit_loss(y_tr, orig * scale + bias, prob) if orig is not None else float("inf")
            alt_loss = _fit_loss(y_tr, alt, prob) if alt is not None else float("inf")
            recombined = False
            if work is not None and alt is None:
                routing.update(recombination_saved=work.saved, recombination_trials=0,
                               recombination_compared=False)
            if work is not None and alt is not None:
                candidate, used = self._recombine_split(
                    port, work, h, proposal, alt, leaf_mat_tr, y_tr, leaf_active_other, routing)
                if candidate is not proposal:
                    combined = _eval_expr_batch(candidate, mat_tr)
                    used += 1
                    if combined is not None and self._allowed_expr(port, candidate):
                        loss = _fit_loss(y_tr, combined, prob)
                        if _improves_split(loss, min(alt_loss, ordinary_loss)):
                            proposal, alt_loss, recombined = candidate, loss, True
                if used > work.saved:
                    raise RuntimeError("Split recombination exceeded its saved trials")
                routing["recombination_trials"] = used
                trials += used
            if alt_loss < ordinary_loss and self._allowed_expr(port, proposal):
                best_expr, scale, bias = proposal, 1., 0.
                branch_search_ref = None
                routing["recombination_selected" if recombined else "residual_selected"] = True
                routing.pop("response_branch", None)
                routing.pop("rebound_from", None)
        if best_expr is None:
            self.kernel.charge_cost(trials * self.kernel.config.trial_cost, phase="edit", kind=edit_kind,
                                    target=port, details={"trials": trials, **routing})
            return None
        node = self._register_stateless_candidate(
            port,
            edit_kind,
            best_expr,
            scale,
            bias,
            mat_tr,
            y_tr,
            mat_va,
            y_va,
            allow_tie_for_shortcut=as_shortcut,
            trials_used=trials,
            routing=routing,
        )
        if node is not None and self.activity is not None:
            if routing.get("response_branch"):
                branch_search_ref = self.kernel.charge_cost(
                    0., phase="edit", kind="passive_branch", target=port,
                    details={"trials": routing["response_trials"]},
                )
            if branch_search_ref is not None:
                self.activity.pending[node.node_id] = (node, branch_search_ref)
        return node

    def _edit_wire_prev(self, port: str) -> Optional[GraphNode]:
        """Fit a stateful program, then continue its exact image into validation."""
        # Allow wiring state on top of external inputs, other ports' active nodes, AND
        # already-active stateless nodes on THIS port (enabling natural multi-layer composition
        # like compose -> n0 = x0*x1, then wire_prev -> prev(S) + n0 for nonlinear bias drift!).
        same_port_stateful = {nid for nid, nd in self.graph.active_nodes(port).items() if nd.stateful}
        sources = self._allowed_sources(port, exclude_same_port=False, exclude_same_port_stateful=True)
        mat, y, r, valid_frames = _build_history_matrices(
            self._fit_history(port), port, sources, graph=self.graph, max_rows=96, stride=False
        )
        n = len(valid_frames)
        if n < self.min_history or not mat:
            return None
        split = max(12, int(0.75 * n))
        if n - split < 5:
            return None
        tr_frames = valid_frames[:split]
        va_frames = valid_frames[split:]
        mat_tr = {k: v[:split] for k, v in mat.items()}
        mat_va = {k: v[split:] for k, v in mat.items()}
        mat_va.update(self._validation_only(port, va_frames, mat))
        y_tr, y_va = y[:split], y[split:]
        r_tr = r[:split]

        active_stateless = [
            nid for nid in self.graph.active_topological_order() if nid not in same_port_stateful
        ]
        # Rank sources with temporal difference correlation enabled!
        top_drives = _rank_sources(
            mat_tr,
            y_tr,
            r_tr,
            active_stateless,
            self.scheduler.node_salience,
            top_k=5,
            temporal=True,
        )
        # Build compact ExprNode drive candidates: None, top single nodes, active stateless nodes,
        # plus depth-1 sq(u) & mul(u, v) over top-3 temporal-ranked sources (compiled natively on Tape!)
        drive_exprs: List[Tuple[Optional[ExprNode], Tuple[str, ...]]] = [
            (None, ("add_accum", "add_delta"))
        ]
        for nm in top_drives[:4]:
            drive_exprs.append((ExprNode("var", nm), ("add_accum", "add_track", "mul_track", "add_delta")))
        for nid, nd in self.graph.active_nodes(port).items():
            if not nd.stateful and nid in mat_tr and nid not in top_drives[:4]:
                drive_exprs.append((ExprNode("var", nid), ("add_track", "mul_track")))
        top3 = top_drives[:3]
        for i, u_nm in enumerate(top3):
            u_e = ExprNode("var", u_nm)
            drive_exprs.append((ExprNode("call", "sq", (u_e,)), ("add_track", "mul_track")))
            for j in range(i + 1, len(top3)):
                drive_exprs.append((ExprNode("call", "mul", (u_e, ExprNode("var", top3[j]))), ("add_track", "mul_track")))

        y0 = float(y_tr[0])
        is_prob = self.kernel.is_probability_port(port)
        wirings = []
        programs = []
        static_drive = None
        static_loss = float("inf")
        trials = 0

        for d_expr, laws in drive_exprs:
            u0 = 0.0
            if d_expr is None:
                u_arr = np.zeros_like(y_tr)
            else:
                u_arr = _eval_expr_batch(d_expr, mat_tr)
                if u_arr is None:
                    continue
                u0 = float(u_arr[0])
                # A smooth input can masquerade as a useful accumulator,
                # even when the winning temporal rule has *no* drive. Pick one
                # static control on training rows only, across the same drives.
                s, b, loss = _fit_affine_1d(u_arr, y_tr, probabilistic=is_prob)
                trials += 1
                if loss < static_loss:
                    static_drive, static_loss = (d_expr, s, b), loss
            for law in laws:
                if law == "mul_track" and d_expr is None:
                    continue
                if d_expr is not None:
                    if law == "mul_track":
                        init_s = (y0 / u0) if abs(u0) > 1e-3 else 1.0
                    elif law in ("add_track", "add_delta"):
                        init_s = y0 - u0
                    else:
                        init_s = y0
                else:
                    init_s = y0
                prog, deps, label = _build_wire_prev_program(law, d_expr, init_s)
                wirings.append((law, init_s, u_arr))
                programs.append((prog, deps, label, d_expr))
                trials += 1

        self.kernel.charge_cost(
            trials * self.kernel.config.trial_cost,
            phase="edit",
            kind="wire_prev",
            target=port,
            details={"trials": trials},
        )
        if not wirings or len(tr_frames) < 6:
            return None
        # Reject faults even on the two unscored warm-up frames. Preserve
        # trial order for ties and charge every candidate, including faults.
        losses = wire_losses(wirings, y_tr, is_prob)
        # A compound drive can mask an out-of-range input. The reserved
        # feedback binding also has different forward and feedback values.
        # Keep exact Tape semantics for these uncommon bindings.
        exceptional = {nm for nm, values in mat_tr.items()
                       if nm == "feedback.actual" or np.any(np.abs(values) > 1e12)}
        if exceptional:
            for i, (prog, deps, _, _) in enumerate(programs):
                if exceptional.intersection(deps):
                    img, errs, _ = _roll_program_causally(prog, tr_frames, port, probabilistic=is_prob)
                    losses[i] = np.inf if img is None else np.mean(errs[2:])
        scores = losses + np.asarray([1e-4 * p.tape.size for p, *_ in programs])
        winner = int(np.argmin(scores))
        prog, deps, label, d_expr = programs[winner]
        law = wirings[winner][0]
        canon = f"wire_prev|{law}|{d_expr.canonical_key() if d_expr is not None else 'none'}"
        # A register is not forced to store the last target. Its writer and
        # enable signals compete on the same fit prefix as the original wirings.
        best = float(scores[winner])
        count = 0
        for name, gates, values in register_traces(mat_tr, self.kernel.config.register_trials):
            count += 1
            scale, bias, loss = _fit_affine_1d(values[2:], y_tr[2:], probabilistic=is_prob)
            score = loss + 1e-4 * (len(gates) + 2)
            if not scale or not score < best:
                continue
            prog = compile_registers(name, gates, scale, bias)
            deps = tuple(key for key, _ in prog.inputs)
            canon = f"wire_prev|register|{(name, gates)!r}"
            label = f"{scale:.4g} * register({name}, writes={gates!r}) {bias:+.4g}"
            best = score
        if count:
            self.kernel.charge_cost(count * self.kernel.config.trial_cost,
                                    phase="edit", kind="register_trials", target=port,
                                    details={"trials": count})
        if not isfinite(best) or self.graph.has_canonical(port, canon):
            return None
        img_tr, _, _ = _roll_program_causally(prog, tr_frames, port, probabilistic=is_prob)
        if img_tr is None:
            return None

        # Single zero-peeking causal continuation onto va_frames!
        img_va, errs_va, _ = _roll_program_causally(prog, va_frames, port, init_image=img_tr, probabilistic=is_prob)
        if img_va is None or len(errs_va) < 4:
            return None
        va_mae = float(np.mean(errs_va))
        ref_mae = self._current_va_ref_mae(port, mat_va, y_va, y_tr)
        if va_mae > ref_mae * (1.0 - self.min_rel_val_gain) or (ref_mae - va_mae) < 1e-3:
            return None

        if static_drive is not None:
            control_expr, s, b = static_drive
            drive = _eval_expr_batch(control_expr, mat_va)
            if drive is not None:
                static_va = _fit_loss(y_va, s * drive + b, is_prob)
                if va_mae > static_va * (1.0 - self.min_rel_val_gain) or (static_va - va_mae) < 1e-3:
                    return None

        nid = self.graph.allocate_node_id()
        origin = self.kernel.charge_cost(
            0.0,
            phase="edit",
            kind="propose_wire_prev",
            target=nid,
            details={"port": port, "label": label, ("va_brier" if is_prob else "va_mae"): round(va_mae, 4)},
        )
        node = GraphNode(
            node_id=nid,
            target_port=port,
            program=prog,
            image=img_va,  # Carries exact synchronized live Tape state into F4 shadow!
            deps=deps,
            edit_kind="wire_prev",
            origin_ref=origin,
            canonical_key=canon,
            expr_tree=None,
            stateful=True,
            label=label,
            created_step=self.kernel.step_clock,
        )
        if not self.graph.register_node(node):
            return None
        return node

    def _edit_tune(self, port: str, *, deep_compose: bool = False) -> Optional[GraphNode]:
        """Atomic Edit 4: Recalibrate or add a residual / multiplicative term to an active node."""
        blocked = self._blocked_values(port)
        act = [n for n in self.graph.active_nodes(port).values()
               if n.expr_tree is not None and not n.stateful and not self.graph.depends_on_any(n.node_id, blocked)]
        if not act:
            return None
        # Pick the currently lowest-error active stateless node on this port to refine
        act.sort(key=lambda n: n.recent_err_ema)
        inc = act[0]

        allow_reusable = port not in self.balanced_sign_ports
        sources = self._allowed_sources(
            port,
            exclude_same_port=True,
            include_same_port_consolidated=allow_reusable,
        )
        forb = blocked
        for dep_nm in inc.deps:
            if dep_nm not in sources and not self.graph.depends_on_any(dep_nm, forb):
                sources.append(dep_nm)
        use_synaptic_ref = (
            allow_reusable
            and (inc.status == "consolidated")
            and (not self.graph.depends_on_any(inc.node_id, forb))
        )
        if use_synaptic_ref and inc.node_id not in sources:
            sources.append(inc.node_id)
        if port in self.balanced_sign_ports:
            mat, y, r, valid = _build_history_matrices(
                self._fit_history(port),
                port,
                sources,
                graph=self.graph,
                max_rows=max(len(self.graph.history), 96),
                stride=False,
            )
            if len(y) < max(self.min_history, 16) or not mat:
                return None
            bal = _split_balanced_sign(
                mat, y, r, max_rows=96, validation_only=self._validation_only(port, valid, mat)
            )
            if bal is None:
                return None
            mat_tr, y_tr, _, mat_va, y_va = bal
        else:
            mat, y, r, valid = _build_history_matrices(
                self._fit_history(port), port, sources, graph=self.graph, max_rows=96, stride=True
            )
            n = len(y)
            if n < self.min_history or not mat:
                return None
            split = max(12, int(0.75 * n))
            if n - split < 5:
                return None
            mat_tr = {k: v[:split] for k, v in mat.items()}
            mat_va = {k: v[split:] for k, v in mat.items()}
            mat_va.update(self._validation_only(port, valid[split:], mat))
            y_tr, y_va = y[:split], y[split:]

        base_tr = _eval_expr_batch(inc.expr_tree, mat_tr)
        if base_tr is None:
            return None

        is_prob = self.kernel.is_probability_port(port)
        trials = 1
        # Candidate A: recalibrate (scale, bias) on recent training window
        s_re, b_re, mae_re = _fit_affine_1d(base_tr, y_tr, probabilistic=is_prob)
        best_tr_mae = mae_re
        best_spec: Tuple[ExprNode, float, float] = (inc.expr_tree, s_re, b_re)

        # Candidate B: residual refinement (unary + multiplicative gating + ActivityField)
        if use_synaptic_ref and (inc.node_id in mat_tr) and (inc.node_id in mat_va):
            inc_cal_tr = mat_tr[inc.node_id]
            inc_expr_cal = ExprNode("var", inc.node_id)
        else:
            inc_cal_tr = inc.scale * base_tr + inc.bias
            inc_expr_cal = _make_affine_expr(inc.expr_tree, inc.scale, inc.bias)
        res_tr = y_tr - inc_cal_tr
        gate_only = set(self.gate_only_inputs(port))
        active_other = [
            nid
            for nid in self.graph.readable_neural_order()
            if nid in sources and nid != inc.node_id and nid not in gate_only
        ]
        rank_mat = {k: v for k, v in mat_tr.items() if k != inc.node_id and k not in gate_only}
        top_src = _rank_sources(rank_mat, res_tr, res_tr, active_other, self.scheduler.node_salience, top_k=6)

        pair_cands = list(top_src)
        for nm in self.graph.input_names:
            if nm in rank_mat and nm not in pair_cands and len(np.unique(np.round(rank_mat[nm], 3))) <= 4:
                pair_cands.append(nm)

        res_seeds: Dict[ExprNode, np.ndarray] = {}
        best_res_mae = _fit_loss(y_tr, inc_cal_tr, is_prob)
        best_res_spec: Optional[Tuple[ExprNode, float, float]] = None
        win_tune_motif: Optional[str] = None
        fast_tune_hit = False

        if allow_reusable and self.motif_bank is not None and self.motif_bank.motifs:
            cons_tune = self.motif_bank.consolidated_motifs(limit=3)
            if cons_tune:
                cm_spec, cm_mae, cm_trials, cm_id = self._try_lifted_motifs(
                    rank_mat,
                    res_tr,
                    top_src,
                    max_motifs=3,
                    max_total_trials=32,
                    motifs_override=cons_tune, probabilistic=is_prob, offset=inc_cal_tr,
                )
                trials += cm_trials
                if (
                    cm_spec is not None
                    and cm_id is not None
                    and inc_expr_cal.size() + cm_spec[0].size() <= 40
                    and cm_mae < min(0.08 * max(best_res_mae, 0.1), 0.35 * best_res_mae)
                    and abs(cm_spec[1]) >= 1e-3
                ):
                    best_res_mae = cm_mae
                    best_res_spec = cm_spec
                    win_tune_motif = cm_id
                    fast_tune_hit = True

        def _try_res(expr_cand: ExprNode, arr_cand: Optional[np.ndarray], *, rehearsed: bool = False) -> None:
            nonlocal trials, best_res_mae, best_res_spec
            if arr_cand is None:
                return
            if not rehearsed:
                trials += 1
                if self.activity is not None and len(res_seeds) < 24:
                    res_seeds[expr_cand] = arr_cand
            sz, bz, mae_z = _fit_affine_1d(arr_cand, res_tr, probabilistic=is_prob, offset=inc_cal_tr)
            if abs(sz) < 1e-3:
                return
            if mae_z + 1e-3 < best_res_mae and (inc_expr_cal.size() + expr_cand.size() <= 40):
                best_res_mae = mae_z
                best_res_spec = (expr_cand, sz, bz)

        injected_tune_chunks: List[Tuple[ExprNode, np.ndarray, str]] = []
        if not fast_tune_hit:
            for z_nm in top_src:
                z = ExprNode("var", z_nm)
                _try_res(z, rank_mat.get(z_nm))
                for uop in ("sq", "abs"):
                    ze = ExprNode("call", uop, (z,))
                    _try_res(ze, _eval_expr_batch(ze, rank_mat))

            if allow_reusable:
                p6 = pair_cands[:6]
                for i in range(len(p6)):
                    u = ExprNode("var", p6[i])
                    for j in range(i + 1, len(p6)):
                        e = ExprNode("call", "mul", (u, ExprNode("var", p6[j])))
                        _try_res(e, _eval_expr_batch(e, rank_mat))
                for u_nm in pair_cands[:4]:
                    u = ExprNode("var", u_nm)
                    for v_nm in top_src[:3]:
                        if v_nm == u_nm:
                            continue
                        v = ExprNode("var", v_nm)
                        for uop in ("sq", "abs"):
                            e = ExprNode("call", "mul", (u, ExprNode("call", uop, (v,))))
                            _try_res(e, _eval_expr_batch(e, rank_mat))

            if allow_reusable and self.motif_bank is not None and self.motif_bank.motifs:
                m_spec, m_mae, m_trials, m_id = self._try_lifted_motifs(
                    rank_mat, res_tr, top_src, max_motifs=5, max_total_trials=48,
                    probabilistic=is_prob, offset=inc_cal_tr,
                )
                trials += m_trials
                if self.activity is not None and self._last_motif_seeds:
                    injected_tune_chunks = list(self._last_motif_seeds)
                    for chunk_expr, chunk_arr, _ in injected_tune_chunks:
                        res_seeds[chunk_expr] = chunk_arr
                if m_spec is not None and m_id is not None:
                    m_expr, m_s, m_b = m_spec
                    margin_ok = best_res_spec is None or m_mae < best_res_mae * 0.92
                    if (
                        inc_expr_cal.size() + m_expr.size() <= 40
                        and margin_ok
                        and m_mae + 0.004 * m_expr.size() < best_res_mae
                        and m_mae + 1e-3 < best_res_mae
                        and abs(m_s) >= 1e-3
                    ):
                        best_res_mae = m_mae
                        best_res_spec = (m_expr, m_s, m_b)
                        win_tune_motif = m_id

        search_ref = None
        initial_res = best_res_spec
        field = self.activity if allow_reusable else None
        if field is not None and res_seeds and (best_res_mae > 1e-3 or deep_compose):
            orig_cfg = field.config
            if deep_compose and not orig_cfg.independent_growth:
                field.config = replace(orig_cfg, independent_growth=True)
            try:
                cands, search_ref = field.expand(
                    port, res_seeds, rank_mat, res_tr, res_tr, _eval_expr_batch, self.kernel
                )
            finally:
                field.config = orig_cfg
            for ec, earr in cands:
                _try_res(ec, earr, rehearsed=True)

        # Carry provenance only from the winning branch. An excellent residual
        # fit can still lose to recalibration of the incumbent alone.
        chosen_residual = None
        if best_res_spec is not None and best_res_mae + 1e-3 < best_tr_mae:
            z_expr, sz, bz = best_res_spec
            chosen_residual = z_expr
            comb = ExprNode("call", "add", (inc_expr_cal, _make_affine_expr(z_expr, sz, bz)))
            best_spec = (comb, 1.0, 0.0)

        expr, s, b = best_spec
        is_rehearsed_tune = (
            chosen_residual is not None and field is not None
            and search_ref is not None and best_res_spec is not initial_res
        )
        is_motif_tune = (
            chosen_residual is not None and win_tune_motif is not None and best_res_spec is initial_res
        )
        node = self._register_stateless_candidate(
            port,
            "tune",
            expr,
            s,
            b,
            mat_tr,
            y_tr,
            mat_va,
            y_va,
            trials_used=trials,
            extra_min_rel_gain=(0.22 if is_rehearsed_tune else (0.12 if is_motif_tune else 0.0)),
        )
        if node is not None and is_motif_tune and win_tune_motif is not None:
            self.pending_motifs[node.node_id] = win_tune_motif
        if node is not None and is_rehearsed_tune and injected_tune_chunks:
            chunk_mids = _matching_chunk_motifs(
                chosen_residual, injected_tune_chunks, exclude_mid=self.pending_motifs.get(node.node_id)
            )
            if chunk_mids:
                self.pending_chunk_motifs[node.node_id] = chunk_mids
        if node is not None and is_rehearsed_tune:
            field.pending[node.node_id] = (node, search_ref)
        return node

    def _edit_cultivate_memory(self, port: str, *, sparse_surprise: bool = False) -> Optional[WritePolicy]:
        """Atomic Edit 6: Cultivate a rent-constrained ``WritePolicy`` for episodic case storage.

        Discovers compact key subsets, write gate (``high_residual`` for rule+exception vs
        ``always_novel`` for one-shot formula-free tables), payload kind, and match radius
        strictly via causal replay on ``tr`` followed by ONE zero-peeking check on ``va``.
        """
        if self.graph.memory.max_slots <= 0 or len(self.graph.memory.shadow_policies(port)) >= 1 or len(self.graph.memory.active_policies(port)) >= 1:
            return None
        same_port_active = set(self.graph.active_nodes(port).keys())
        sources = self._allowed_sources(port, exclude_same_port=True)
        mat, y, r, valid = _build_history_matrices(
            self._fit_history(port), port, sources, graph=self.graph, max_rows=128, stride=False
        )
        n = len(valid)
        if n < max(self.min_history, 24) or not mat:
            return None
        split = max(16, int(0.70 * n))
        if n - split < 8:
            return None

        tr_frames = valid[:split]
        va_frames = valid[split:]
        mat_tr = {k: v[:split] for k, v in mat.items()}
        y_tr = y[:split]
        r_tr = r[:split]

        # Score candidate key channels by BOTH repeatability (do key values recur?) AND residual relevance!
        # Completely general: identifies discrete keys & recurring exception landmarks without hardcoding.
        active_other = [nid for nid in self.graph.active_topological_order() if nid not in same_port_active]
        res_ranked = _rank_sources(mat_tr, y_tr, r_tr, active_other, self.scheduler.node_salience, top_k=5)
        abs_r_tr = np.abs(r_tr)
        has_rule = bool(same_port_active)
        hi_mask = abs_r_tr > max(0.25, float(np.quantile(abs_r_tr, 0.75))) if has_rule else np.ones(split, dtype=bool)
        key_scores: List[Tuple[float, str]] = []
        for nm, arr in mat_tr.items():
            std = _std(arr)
            if std < 1e-8:
                continue
            sub = arr[hi_mask] if int(np.sum(hi_mask)) >= 4 else arr
            # Repeatability score: fraction of points with a close duplicate in the training slice
            diffs = np.abs(sub[:, None] - sub[None, :])
            np.fill_diagonal(diffs, 1e9)
            rep_rate = float(np.mean(np.min(diffs, axis=1) <= 0.12 * std))
            uniq_bonus = 0.45 if len(np.unique(np.round(arr, 3))) <= max(16, split // 2) else 0.0
            corr_sc = _safe_corr(arr, r_tr) + 0.5 * _safe_corr(np.abs(arr), abs_r_tr)
            key_scores.append((rep_rate + uniq_bonus + 0.5 * corr_sc, nm))
        key_scores.sort(key=lambda x: -x[0])
        top_keys = [nm for _, nm in key_scores[:4]]
        for nm in res_ranked[:2]:
            if nm not in top_keys:
                top_keys.append(nm)
        if not top_keys:
            return None

        # Candidate compact key tuples: top-1, top-2 pairs, and top-3 triple
        key_tuples: List[Tuple[str, ...]] = [(top_keys[0],)]
        for i in range(min(3, len(top_keys))):
            for j in range(i + 1, min(4, len(top_keys))):
                key_tuples.append((top_keys[i], top_keys[j]))
        if len(top_keys) >= 3:
            key_tuples.append(tuple(top_keys[:3]))

        # Always offer BOTH selective high-residual storage (exception/surprise gating)
        # AND novel storage (one-shot discrete lookup) — F2 write+rent economics selects the winner!
        specs: List[Tuple[str, str, float, float]] = []
        med_r = float(np.median(abs_r_tr))
        std_r = _std(r_tr)
        thr = max(0.25, 2.2 * med_r, 0.50 * std_r)
        p_hi = "residual" if has_rule else "actual"
        radii = (0.05, 0.15, 0.30, 0.45) if sparse_surprise else (0.05, 0.15, 0.30)
        for rad in radii:
            specs.append((p_hi, "high_residual", thr, rad))
        for rad in (0.05, 0.15, 0.30):
            specs.append(("actual", "always_novel", 0.0, rad))

        prepared_cache: Dict[int, List[Tuple[HistoryFrame, float, float, float, float, int]]] = {}

        def _prepared_frames(frames: Sequence[HistoryFrame]) -> List[Tuple[HistoryFrame, float, float, float, float, int]]:
            key = id(frames)
            cached = prepared_cache.get(key)
            if cached is not None:
                return cached
            port_mean = self.graph.port_mean[port]
            cached = []
            for f in frames:
                y_f = float(f.targets[port])
                # Reconstruct pre-memory rule prediction from settled frame
                res_f = float(f.residuals.get(port, y_f - port_mean))
                rpred_f = y_f - res_f
                ref_err = self.kernel._selection_loss(port, y_f, rpred_f)
                cached.append((f, y_f, res_f, rpred_f, ref_err, f.step))
            prepared_cache[key] = cached
            return cached

        def _simulate_policy(
            k_names: Tuple[str, ...],
            k_scale: np.ndarray,
            p_kind: str,
            g_kind: str,
            g_thr: float,
            rad: float,
            frames: Sequence[HistoryFrame],
            bank: Optional[EpisodicMemoryBank] = None,
            pol: Optional[WritePolicy] = None,
            *,
            train_keys: Optional[ReplayKeys] = None,
        ) -> Tuple[EpisodicMemoryBank, WritePolicy, List[float], float]:
            if bank is None or pol is None:
                bank = EpisodicMemoryBank(
                    max_slots=32,
                    write_cost=self.graph.memory.write_cost,
                    read_cost=self.graph.memory.read_cost,
                    rent_per_step=self.graph.memory.rent_per_step,
                    grace_steps=self.graph.memory.grace_steps,
                )
                pol = WritePolicy(
                    policy_id="sim",
                    target_port=port,
                    key_names=k_names,
                    key_scale=k_scale,
                    payload_kind=p_kind,
                    gate_kind=g_kind,
                    gate_threshold=g_thr,
                    match_radius=rad,
                    origin_ref=self.kernel.charge_cost(0.0, phase="edit", kind="sim_mem", target=port),
                    canonical_key="sim",
                    status="provisional",
                )
                bank.policies["sim"] = pol
            gains: List[float] = []
            wcost_sum = 0.0
            queries = iter(train_keys) if train_keys is not None else None
            read = bank.read_for_policy
            write = bank.maybe_write
            rent = bank.charge_rent_and_evaporate
            settle_credit = bank.settle_retrieval_credit
            selection_loss = self.kernel._selection_loss
            cost_weight = self.kernel.config.cost_weight
            for f, y_f, _res_f, rpred_f, ref_err, step in _prepared_frames(frames):
                query = next(queries) if queries is not None else None
                hit = read(pol, f.node_values, rpred_f, _replay=query)
                if hit is not None:
                    mem_err = selection_loss(port, y_f, hit.predicted_value)
                    g = (ref_err - mem_err) - cost_weight * hit.read_cost
                    gains.append(g)
                    settle_credit(hit, gain=g, step=step, is_live=True)
                _, wc = write(pol, f.node_values, actual_y=y_f, base_pred=rpred_f,
                               step=step, _replay=query)
                if bank.cases:
                    rc, _ = rent(step)
                else:
                    rc = 0.0
                wcost_sum += wc + rc
            return bank, pol, gains, wcost_sum

        best_score = 0.0
        best_pack = None
        trials = 0
        prepared_tr = _prepared_frames(tr_frames)
        abs_res_tr = np.asarray([abs(row[2]) for row in prepared_tr], dtype=np.float64)

        for k_names in key_tuples:
            k_scale = np.asarray([max(_std(mat_tr[nm]), 0.25) for nm in k_names], dtype=np.float64)
            # Share distances only across specifications of this key. The
            # winning bank continues into validation with ordinary live lookups.
            train_keys = ReplayKeys([mat_tr[nm] for nm in k_names], k_scale)
            min_pair = min((min(row) for row in train_keys.distances if row), default=float("inf"))
            for p_kind, g_kind, g_thr, rad in specs:
                trials += 1
                # No write can pass the gate, or no two keys can ever fall
                # inside the read radius: the simulation necessarily has zero
                # hits and is rejected below without touching graph state.
                if (g_kind == "high_residual" and (not len(abs_res_tr) or float(np.max(abs_res_tr)) < g_thr)) or min_pair > rad:
                    # Keep the zero-cost provenance record the skipped
                    # simulation would have emitted.
                    self.kernel.charge_cost(0.0, phase="edit", kind="sim_mem", target=port)
                    continue
                sim_bank, sim_pol, tr_gains, tr_wcost = _simulate_policy(
                    k_names, k_scale, p_kind, g_kind, g_thr, rad, tr_frames, train_keys=train_keys
                )
                min_tr_hits = 1 if (sparse_surprise and g_kind == "high_residual") else 2
                if len(tr_gains) < min_tr_hits:
                    continue
                # Charge full F2 write + rent cost (scaled so compact high-residual storage beats blind always_novel!)
                net_tr = float(np.sum(tr_gains)) - 4.0 * tr_wcost
                if net_tr > best_score and float(np.mean(tr_gains)) > 0.08:
                    best_score = net_tr
                    best_pack = (k_names, k_scale, p_kind, g_kind, g_thr, rad, sim_bank, sim_pol)

        self.kernel.charge_cost(
            trials * self.kernel.config.trial_cost,
            phase="edit",
            kind="cultivate_memory",
            target=port,
            details={"trials": trials},
        )
        if best_pack is None:
            return None

        k_names, k_scale, p_kind, g_kind, g_thr, rad, sim_bank, sim_pol = best_pack
        canon = f"mem|{p_kind}|{g_kind}|{','.join(k_names)}|r={rad:.2f}"
        if self.graph.memory.has_canonical_policy(port, canon):
            return None

        # Single zero-peeking causal continuation onto va_frames!
        sim_bank, sim_pol, va_gains, va_wcost = _simulate_policy(
            k_names, k_scale, p_kind, g_kind, g_thr, rad, va_frames, bank=sim_bank, pol=sim_pol
        )
        # Selective single-hit sparse-surprise allowance ONLY when residuals truly exhibit a sharp spike tail
        true_sparse_tail = sparse_surprise and (
            float(np.quantile(abs_r_tr, 0.90)) > max(2.2 * med_r, 0.25)
        )
        if true_sparse_tail and g_kind == "high_residual":
            if len(va_gains) < 1:
                return None
            va_arr = np.asarray(va_gains, dtype=np.float64)
            va_mean = float(np.mean(va_arr))
            va_wr = float(np.mean(va_arr > 0.0))
            if va_mean < 0.35 or va_wr < 0.80 or float(np.sum(va_arr)) <= va_wcost * 0.5:
                return None
        else:
            if len(va_gains) < 2:
                return None
            va_arr = np.asarray(va_gains, dtype=np.float64)
            va_mean = float(np.mean(va_arr))
            va_wr = float(np.mean(va_arr > 0.0))
            va_se = float(np.std(va_arr, ddof=1)) / float(np.sqrt(len(va_arr))) if len(va_arr) > 1 else 0.0
            va_lcb = va_mean - 0.8 * va_se
            if va_lcb <= 0.0 or va_mean < 0.10 or va_wr < 0.70 or float(np.sum(va_arr)) <= va_wcost * 0.5:
                return None
        # Guard: a case table must not replace smooth continuous dynamics (large residual spread
        # on held-out frames means lookup is only a coarse patch, not real recall).
        if p_kind == "actual" and not (true_sparse_tail and g_kind == "high_residual"):
            y_va_arr = np.asarray([float(f.targets[port]) for f in va_frames], dtype=np.float64)
            if va_mean < 0.35 * max(float(np.std(y_va_arr)), 0.1) and not has_rule:
                return None

        pid = self.graph.memory.allocate_policy_id()
        origin = self.kernel.charge_cost(
            0.0,
            phase="edit",
            kind="propose_memory_policy",
            target=pid,
            details={"port": port, "keys": list(k_names), "payload": p_kind, "va_mean_gain": round(va_mean, 4)},
        )
        policy = WritePolicy(
            policy_id=pid,
            target_port=port,
            key_names=k_names,
            key_scale=k_scale,
            payload_kind=p_kind,
            gate_kind=g_kind,
            gate_threshold=g_thr,
            match_radius=rad,
            origin_ref=origin,
            canonical_key=canon,
            status="shadow",
            created_step=self.kernel.step_clock,
        )
        self.graph.memory.policies[pid] = policy
        # Seed shadow policy's memory slots strictly from causally settled past frames (zero future peeking!)
        for f in valid:
            y_f = float(f.targets[port])
            res_f = float(f.residuals.get(port, y_f - self.graph.port_mean[port]))
            rpred_f = y_f - res_f
            self.graph.memory.maybe_write(policy, f.node_values, actual_y=y_f, base_pred=rpred_f, step=f.step)
        # Reset write_cost_paid before F4 shadow trial clock starts so shadow tracks post-discovery cost cleanly
        policy.write_cost_paid = 0.0
        policy.writes_made = 0
        return policy

    def _edit_shortcut(self, port: str) -> Optional[GraphNode]:
        """Atomic Edit 5: Distill a multi-step rollout port into a direct cheap Tape node."""
        # Try fast direct compose first, then conditional branch
        node = self._edit_compose(port, as_shortcut=True)
        if node is not None:
            return node
        return self._edit_branch(port, as_shortcut=True)

    def _feasible_edits(self, port: str) -> Tuple[str, ...]:
        """Check prerequisites without fitting, drawing randomness or inspecting holdout quality."""
        rows = [f for f in self._fit_history(port) if port in f.targets]
        n = len(rows)
        if n < self.min_history:
            return ()
        active = self.graph.active_nodes(port)
        balanced = port in self.balanced_sign_ports
        # These are the actual per-editor window caps and split requirements.
        # The chronological 75/25 split needs 12 fit and 5 validation rows.
        small = min(n, 96) >= max(self.min_history, 17)
        if balanced:
            positive = sum(f.targets[port] > 0. for f in rows)
            can_fit = n >= 16 and min(positive, n - positive) >= 4
        else:
            can_fit = min(n, 96 if active else 72) >= max(self.min_history, _MIN_STATELESS_HISTORY)

        sources = self._allowed_sources(port)
        can_read = bool(sources)
        if can_fit and not balanced and not can_read:
            can_read = bool(self._allowed_sources(port, include_same_port_consolidated=True))
        actions = []
        if can_fit and can_read:
            actions.append("compose")
        gates = self.gate_only_inputs(port)
        if can_fit and (can_read or any(
            g in self.graph.input_names and g not in self.forbidden_inputs_by_port.get(port, ()) for g in gates
        )):
            actions.append("branch")
        # A lone recurrent arm would otherwise be forced to take the entire
        # cold-start budget before any stateless explanation can compete.
        # Once warmed, a shortened adaptive suffix still uses the 12/5 split.
        warm = len(self.graph.history) >= min(_MIN_STATELESS_HISTORY, self.graph.max_history)
        if small and warm and port not in self.non_temporal_ports and self._allowed_sources(
            port, exclude_same_port=False, exclude_same_port_stateful=True
        ):
            actions.append("wire_prev")
        if (can_fit if balanced else small) and any(
            nd.expr_tree is not None and not nd.stateful
            and not self.graph.depends_on_any(nd.node_id, self._blocked_values(port))
            for nd in active.values()
        ):
            actions.append("tune")
        memory = self.graph.memory
        if (sources and min(n, 128) >= max(self.min_history, 24) and memory.max_slots > 0
                and not memory.shadow_policies(port) and not memory.active_policies(port)):
            actions.append("cultivate_memory")
        return tuple(actions)

    def maybe_edit_port(
        self,
        port: str,
        *,
        is_shortcut_port: bool = False,
        force_think: bool = False,
        focus_tail: bool = False,
        deep_compose: bool = False,
        sparse_surprise: bool = False,
        plasticity: Optional[float] = None,
        edit_context: Optional[np.ndarray] = None,
        control: Optional[Mapping[str, float]] = None,
    ) -> Tuple[str, Optional[GraphNode | WritePolicy]]:
        """Let the self-learned ``EditScheduler`` decide ``idle`` vs an atomic edit for ``port``."""
        self.control_context = dict(is_shortcut_port=is_shortcut_port, force_think=force_think,
                                    plasticity=plasticity, edit_context=edit_context,
                                    focus_tail=focus_tail, deep_compose=deep_compose,
                                    sparse_surprise=sparse_surprise)
        self.feasible_actions = ()
        meta_active_think = plasticity is not None and float(plasticity) >= 0.20
        if plasticity is not None:
            p_val = float(plasticity)
            if p_val < 0.20:
                return "meta_idle", None
            deep = p_val >= 0.65
            focus_tail = focus_tail or deep
            deep_compose = deep_compose or deep
            sparse_surprise = sparse_surprise or deep
        if len(self.graph.history) < self.min_history:
            return "idle", None
        occupied = len(self.graph.shadow_nodes(port)) + len(self.graph.memory.shadow_policies(port))
        if occupied >= self.kernel.config.max_shadow_per_port:
            return "idle", None
        if not force_think and not meta_active_think and not focus_tail and not deep_compose and not sparse_surprise:
            if not is_shortcut_port and self.graph.port_err_ema[port] <= 1e-4:
                return "idle", None
            # Immediately idle once the last 3 settled frames are already exact (avoids wasting trials
            # while the slow 0.88 EMA catches up).
            if not is_shortcut_port:
                tail_res = [abs(f.residuals[port]) for f in self.graph.history[-3:] if port in f.residuals]
                if len(tail_res) == 3 and max(tail_res) <= 1e-3:
                    return "idle", None

        actions = ("shortcut",) if is_shortcut_port else self._feasible_edits(port)
        evidence = None if is_shortcut_port else self._passive_evidence(port)
        if not actions and evidence is None:
            return "idle", None
        allowed = actions if force_think or meta_active_think else ("idle", *actions)
        self.feasible_actions = allowed
        if evidence is not None and "compose" not in actions:
            # Private replay can nominate a complete expression before the
            # larger composition search is ready. Do not force that search.
            self.feasible_actions = (*allowed, "compose")

        using_provider = control is None and self.control_provider is not None
        if using_provider:
            # Show the actor the actual available fallback. It can learn the
            # return of this plan without running an unvalidated mutation.
            cfg = self.activity.config if self.activity is not None else None
            budget = cfg.trial_budget if cfg is not None else 0
            if cfg is not None and plasticity is not None:
                budget = min(budget, max(cfg.rounds, 24, round(budget * min(max(float(plasticity), .25), 1.))))
            self.bootstrap_control = dict(focus_tail=int(focus_tail), deep_compose=int(deep_compose),
                                          sparse_surprise=int(sparse_surprise), passive_priority=1,
                                          trial_budget=budget)
            control = self.control_provider(port)
        overrides = control or {}
        focus_tail = bool(overrides.get("focus_tail", focus_tail))
        deep_compose = bool(overrides.get("deep_compose", deep_compose))
        sparse_surprise = bool(overrides.get("sparse_surprise", sparse_surprise))

        cost_before = len(self.kernel.ledger.ordered_refs)
        result = None
        research = self.kernel.research
        tickets = (research.prepare(self.graph, port, self.feasible_actions, self.kernel.step_clock,
                                    edit_context) if research is not None else {})

        def finish(action: str, proposal: Optional[GraphNode | WritePolicy]):
            nonlocal result
            if self.scheduler.resources is not None and action not in ("idle", "cultivate_memory"):
                self.scheduler.resources.attempted(
                    port, action, proposal, self.kernel.edit_cost_since(cost_before))
            if proposal is None:
                reward = 0.0 if action == "idle" else -0.015
                if using_provider and self.on_attempt is not None:
                    # Include failed replay/front-loaded trials even on idle.
                    # Comparing control plans was already charged separately.
                    reward = -self.kernel.config.cost_weight * self.kernel.edit_cost_since(cost_before)
                self.scheduler.update(port, action, reward)
            else:
                eid = proposal.node_id if isinstance(proposal, GraphNode) else proposal.policy_id
                if self.scheduler.meta_strategy is not None and edit_context is not None and not is_shortcut_port:
                    self.pending_entity_contexts[eid] = np.asarray(edit_context, dtype=np.float64).copy()
                if self.kernel.origin_credit is not None:
                    from .candidate_retention import discovery_source
                    plan = dict(focus_tail=int(focus_tail), deep_compose=int(deep_compose),
                                sparse_surprise=int(sparse_surprise),
                                passive_priority=overrides.get("passive_priority", 1),
                                trial_budget=self.activity.config.trial_budget if self.activity else 0)
                    source = discovery_source(
                        self.kernel, port, action, plan, kind="live",
                        discovery_cost=self.kernel.edit_cost_since(cost_before),
                    )
                    self.kernel.origin_credit.record_issue(proposal, source=source)
                if self.on_proposal is not None:
                    self.on_proposal(port, eid)
            if action in tickets:
                research.bind(tickets[action], proposal, self.kernel.edit_cost_since(cost_before))
            result = action, proposal
            return result

        orig_act_cfg = self.activity.config if self.activity is not None else None
        if orig_act_cfg is not None and (plasticity is not None or "trial_budget" in overrides):
            base = orig_act_cfg.trial_budget
            if plasticity is not None:
                base = max(24, int(round(base * min(max(float(plasticity), 0.25), 1.0))))
            scaled_budget = min(orig_act_cfg.trial_budget, max(1, round(overrides.get("trial_budget", base))))
            self.activity.config = replace(orig_act_cfg, trial_budget=scaled_budget,
                                           rounds=min(orig_act_cfg.rounds, scaled_budget))
        try:
            if evidence is not None:
                attempted, node = self._passive_request(port, overrides.get("passive_priority", 1.), evidence)
                if attempted:
                    # Even a failed holdout consumes this opportunity.
                    return finish("compose", node)
            if sparse_surprise and "cultivate_memory" in actions:
                mem_pol = self._edit_cultivate_memory(port, sparse_surprise=True)
                if mem_pol is not None or len(actions) == 1:
                    return finish("cultivate_memory", mem_pol)
                allowed = tuple(a for a in allowed if a != "cultivate_memory")

            if not actions:
                return finish("idle", None)
            hint = None
            if self.kernel.config.enable_residual_split and "branch" in allowed:
                work = 0

                def consult():
                    nonlocal hint, work
                    hint, work = self._split_evidence(port)
                    return hint

                action = self.scheduler.choose_action(port, allowed_actions=allowed, context=edit_context,
                                                      split_evidence=consult)
                if work:
                    self.kernel.charge_cost(work * self.kernel.config.trial_cost, phase="edit",
                                            kind="residual_split", target=port,
                                            details=dict(trials=work, selected=action == "branch",
                                                         **(vars(hint) if hint is not None else {})))
            else:
                action = self.scheduler.choose_action(port, allowed_actions=allowed, context=edit_context)
            if action == "idle":
                return finish("idle", None)

            proposed: Optional[GraphNode | WritePolicy] = None
            if action == "compose":
                proposed = self._edit_compose(port, focus_tail=focus_tail, deep_compose=deep_compose)
            elif action == "branch":
                proposed = self._edit_branch(port, focus_tail=focus_tail, **({"split_hint": hint} if hint else {}))
            elif action == "wire_prev":
                proposed = self._edit_wire_prev(port)
            elif action == "tune":
                proposed = self._edit_tune(port, deep_compose=deep_compose)
            elif action == "shortcut":
                proposed = self._edit_shortcut(port)
            elif action == "cultivate_memory":
                proposed = self._edit_cultivate_memory(port, sparse_surprise=sparse_surprise)

            return finish(action, proposed)
        finally:
            if orig_act_cfg is not None and self.activity is not None:
                self.activity.config = orig_act_cfg
            if using_provider and result is not None and self.on_attempt is not None:
                self.on_attempt(port, *result)
