"""Local nonlinear regression-forest value and pain field over ``φ``.

Linear/quadratic global readouts fail on two-sided boundaries and rare
conjunctive failures, and monotone clock/progress counters can dominate splits
and extrapolate out of bounds. ``LocalForestValue`` removes strictly constant-
drift channels, augments remaining coordinates with ``|x|`` so symmetric
thresholds need one split, and packs axis-aligned trees into contiguous arrays
for fast batched evaluation during rollout search.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Sequence, Tuple

import numpy as np

from .boundary_rules import BoundaryRuleSet
from .types import State, StateTransition
from .value_rules import EnsembleValueRuleSet


def _load_forest_numba_backend():
    """Optional Numba traversal backend, enabled by ``ALGO_FOREST_NUMBA``.

    ``ALGO_FOREST_NUMBA=serial`` compiles a serial traversal (6.5x on the
    microbenchmark), ``parallel`` adds ``prange`` (9.2x but competes with
    other worker processes).  Unset or ``0`` keeps the numpy path, so the
    main environment needs no extra dependency.
    """
    mode = os.environ.get("ALGO_FOREST_NUMBA", "0").strip().lower()
    if mode not in ("1", "serial", "parallel"):
        return None
    try:
        from numba import njit, prange
    except Exception:
        return None

    if mode == "parallel":
        @njit(cache=True, parallel=True)
        def _traverse(offsets, fs, ts, ls, rs, vs, max_depth, X):
            n = X.shape[0]
            n_trees = offsets.shape[0]
            out = np.zeros(n, dtype=np.float64)
            for i in prange(n):
                acc = 0.0
                for j in range(n_trees):
                    node = offsets[j]
                    for _ in range(max_depth):
                        if X[i, fs[node]] <= ts[node]:
                            node = ls[node]
                        else:
                            node = rs[node]
                    acc += vs[node]
                out[i] = acc / n_trees
            return out
    else:
        @njit(cache=True)
        def _traverse(offsets, fs, ts, ls, rs, vs, max_depth, X):
            n = X.shape[0]
            n_trees = offsets.shape[0]
            out = np.zeros(n, dtype=np.float64)
            for i in range(n):
                acc = 0.0
                for j in range(n_trees):
                    node = offsets[j]
                    for _ in range(max_depth):
                        if X[i, fs[node]] <= ts[node]:
                            node = ls[node]
                        else:
                            node = rs[node]
                    acc += vs[node]
                out[i] = acc / n_trees
            return out

    return _traverse


_FOREST_NUMBA = _load_forest_numba_backend()


def _load_forest_c_backend():
    """Compile/load bit-identical C traversal kernel if ``gcc`` is available."""
    if os.environ.get("ALGO_FOREST_C", "1").strip().lower() in ("0", "false", "off"):
        return None
    src = Path(__file__).with_name("_forest_kernel.c")
    if not src.exists():
        return None
    ext = ".dll" if sys.platform == "win32" else ".so"
    dll_path = Path(tempfile.gettempdir()) / f"algo_core_forest_kernel_v1{ext}"
    try:
        if not dll_path.exists() or src.stat().st_mtime > dll_path.stat().st_mtime:
            cc = shutil.which("gcc") or shutil.which("clang")
            if not cc:
                return None
            tmp_path = dll_path.with_name(f"{dll_path.stem}_{os.getpid()}{ext}")
            subprocess.run(
                [cc, "-O3", "-shared", "-fPIC" if sys.platform != "win32" else "-O3", str(src), "-o", str(tmp_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                os.replace(tmp_path, dll_path)
            except OSError:
                if tmp_path.exists():
                    tmp_path.unlink()
        lib = ctypes.CDLL(str(dll_path))
        fn = lib.traverse_forest_idx
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
        ]
        fn.restype = None
        return fn
    except Exception:
        return None


_FOREST_C = _load_forest_c_backend()


def _is_pure_clock(
    by_episode: dict[int, list[StateTransition]], col: int,
) -> bool:
    """True when a channel is a deterministic function of time.

    A pure clock has the same value at step ``t`` in every episode.  This
    distinguishes the alive counter (or a countdown) from informative
    decreasing features such as a pipe-distance channel, which varies by
    episode even though it is monotone within one episode.
    """
    by_step: dict[int, list[float]] = {}
    for items in by_episode.values():
        for row in items:
            by_step.setdefault(int(row.step), []).append(
                float(row.state.as_array()[col])
            )
    shared = [values for values in by_step.values() if len(values) >= 2]
    if len(shared) < 2:
        return False
    return all(float(np.std(values)) <= 1e-6 for values in shared)


def _detect_monotone_drift(
    rows: Sequence[StateTransition], width: int,
    drop_decreasing: bool = False,
) -> set[int]:
    """Identify channels that advance at a near-constant positive rate."""
    by_episode: dict[int, list[StateTransition]] = {}
    for row in rows:
        by_episode.setdefault(int(row.episode), []).append(row)
    drift: set[int] = set()
    for col in range(width):
        usable = 0
        mono_const = 0
        for items in by_episode.values():
            if len(items) < 4:
                continue
            items_sorted = sorted(items, key=lambda r: int(r.step))
            series = np.asarray(
                [float(r.state.as_array()[col]) for r in items_sorted],
                dtype=float,
            )
            if abs(float(series[-1] - series[0])) < 1e-8:
                continue
            usable += 1
            diff = np.diff(series)
            mean_diff = float(np.mean(diff))
            if drop_decreasing:
                mean_diff = abs(mean_diff)
            if (
                float(np.std(diff)) < 1e-5
                and mean_diff > 0.0
                and _is_pure_clock(by_episode, col)
            ):
                mono_const += 1
        if (
            usable > 0
            and mono_const / usable >= 0.9
            and _is_pure_clock(by_episode, col)
        ):
            drift.add(col)
    return drift


def _build_flat_tree(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    max_depth: int,
    min_leaf: int,
    rng: np.random.RandomState,
    n_thresh: int = 10,
    include_positive_quantiles: bool = False,
):
    """Build one weighted regression tree stored in flat index arrays.

    Split search is vectorized per feature: thresholds are evaluated as a
    ``(n_thresh, n)`` comparison matrix with BLAS mat-vec sums instead of a
    Python loop over thresholds.  The split criterion is unchanged.
    """
    feats: list[int] = []
    thrs: list[float] = []
    lefts: list[int] = []
    rights: list[int] = []
    vals: list[float] = []
    base_grid = np.linspace(0.05, 0.95, n_thresh)

    def build(Xm: np.ndarray, ym: np.ndarray, wm: np.ndarray, depth: int) -> int:
        nid = len(feats)
        wsum = float(wm.sum())
        mean = float((wm * ym).sum() / max(wsum, 1e-12))
        feats.append(0)
        thrs.append(0.0)
        lefts.append(nid)
        rights.append(nid)
        vals.append(mean)
        if depth >= max_depth or len(ym) < 2 * min_leaf or float(ym.max() - ym.min()) < 1e-9:
            return nid
        n, d = Xm.shape
        best_gain = 1e-9
        best_split = None
        if d > 4:
            cand_f = rng.choice(d, size=max(1, int(np.ceil(d * 0.75))), replace=False)
        else:
            cand_f = np.arange(d)
        wy = wm * ym
        wy_tot = float(wy.sum())
        pos_mask = ym > 0.5
        has_pos = bool(include_positive_quantiles and pos_mask.any())
        cols = Xm[:, cand_f]
        thr_mat = np.quantile(cols, base_grid, axis=0)
        pos_thr_mat = None
        pos_bounds = None
        if has_pos:
            pcols = cols[pos_mask]
            pos_grid = np.linspace(0.0, 1.0, min(len(pcols), 6))
            pos_thr_mat = np.quantile(pcols, pos_grid, axis=0)
            pos_bounds = np.vstack([
                pcols.min(axis=0) - 1e-4,
                pcols.max(axis=0) + 1e-4,
            ])
        for j, f in enumerate(cand_f):
            col = cols[:, j]
            if float(col.max() - col.min()) < 1e-9:
                continue
            parts = [thr_mat[:, j]]
            if pos_thr_mat is not None:
                parts.append(pos_thr_mat[:, j])
                parts.append(pos_bounds[:, j])
            qs = np.unique(np.concatenate(parts))
            for thr in qs:
                mask = col <= thr
                nl = int(mask.sum())
                if nl < min_leaf or (n - nl) < min_leaf:
                    continue
                wl = float(wm[mask].sum())
                wr = wsum - wl
                if wl < 1e-9 or wr < 1e-9:
                    continue
                sl = float(wy[mask].sum())
                sr = wy_tot - sl
                gain = sl * sl / wl + sr * sr / wr - wy_tot * wy_tot / wsum
                if gain > best_gain:
                    best_gain = gain
                    best_split = (int(f), float(thr), mask)
        if best_split is None:
            return nid
        f, thr, mask = best_split
        l_id = build(Xm[mask], ym[mask], wm[mask], depth + 1)
        r_id = build(Xm[~mask], ym[~mask], wm[~mask], depth + 1)
        feats[nid] = f
        thrs[nid] = thr
        lefts[nid] = l_id
        rights[nid] = r_id
        return nid

    build(X, y, w, 0)
    return (
        np.asarray(feats, dtype=np.int32),
        np.asarray(thrs, dtype=float),
        np.asarray(lefts, dtype=np.int32),
        np.asarray(rights, dtype=np.int32),
        np.asarray(vals, dtype=float),
    )


def _pack_forest(trees, max_depth: int):
    offsets, fs, ts, ls, rs, vs = [], [], [], [], [], []
    offset = 0
    for f, t, l, r, v in trees:
        offsets.append(offset)
        fs.append(f)
        ts.append(t)
        ls.append(l + offset)
        rs.append(r + offset)
        vs.append(v)
        offset += len(f)
    return (
        np.asarray(offsets, dtype=np.int32),
        np.concatenate(fs),
        np.concatenate(ts),
        np.concatenate(ls),
        np.concatenate(rs),
        np.concatenate(vs),
        int(max_depth),
    )


def _leaf_node_ids(packed, X: np.ndarray) -> np.ndarray:
    """Return the packed leaf node index reached by every row in each tree."""
    offsets, fs, ts, ls, rs, _vs, max_depth = packed
    n = len(X)
    idx = np.broadcast_to(offsets[None, :], (n, len(offsets))).copy()
    row_idx = np.arange(n)[:, None]
    for _ in range(max_depth):
        idx = np.where(X[row_idx, fs[idx]] <= ts[idx], ls[idx], rs[idx])
    return idx


def _refit_leaves(packed, leaf_idx: np.ndarray, targets: np.ndarray):
    """Update packed leaf values in place from new targets without rebuilding splits."""
    offsets, fs, ts, ls, rs, vs, max_depth = packed
    n_nodes = len(vs)
    flat_idx = leaf_idx.ravel()
    flat_tgt = np.repeat(targets, leaf_idx.shape[1])
    counts = np.bincount(flat_idx, minlength=n_nodes)
    sums = np.bincount(flat_idx, weights=flat_tgt, minlength=n_nodes)
    new_vs = np.where(counts > 0, sums / np.maximum(counts, 1), vs)
    return (offsets, fs, ts, ls, rs, new_vs, max_depth)


def _predict_forest(packed, X: np.ndarray) -> np.ndarray:
    if _FOREST_NUMBA is not None:
        offsets, fs, ts, ls, rs, vs, max_depth = packed
        return _FOREST_NUMBA(
            offsets, fs, ts, ls, rs, vs, max_depth,
            np.ascontiguousarray(X, dtype=np.float64),
        )
    if _FOREST_C is not None:
        offsets, fs, ts, ls, rs, vs, max_depth = packed
        Xq = (
            X if isinstance(X, np.ndarray)
            and X.dtype == np.float64 and X.flags.c_contiguous
            else np.ascontiguousarray(X, dtype=np.float64)
        )
        n, d = Xq.shape
        n_trees = len(offsets)
        out = np.empty((n, n_trees), dtype=np.float64)
        _FOREST_C(
            offsets.ctypes.data, fs.ctypes.data, ts.ctypes.data,
            ls.ctypes.data, rs.ctypes.data, vs.ctypes.data,
            int(max_depth), int(n_trees), Xq.ctypes.data,
            int(n), int(d), out.ctypes.data,
        )
        return out.mean(axis=1)
    offsets, fs, ts, ls, rs, vs, max_depth = packed
    n = len(X)
    idx = np.broadcast_to(offsets[None, :], (n, len(offsets))).copy()
    row_idx = np.arange(n)[:, None]
    for _ in range(max_depth):
        idx = np.where(X[row_idx, fs[idx]] <= ts[idx], ls[idx], rs[idx])
    return vs[idx].mean(axis=1)


class LocalForestValue:
    """Task-agnostic local regression-forest field for ``(pain, value)``."""

    def __init__(
        self,
        n_trees: int = 24,
        max_depth: int = 6,
        min_leaf: int = 2,
        gamma: float = 0.98,
        pain_horizon: int = 1,
        max_pos_weight: float = 150.0,
        drop_drift: bool = True,
        drop_decreasing_drift: bool = False,
        augment_abs: bool = True,
        augment_quadratic: bool = False,
        value_trees: int = 0,
        value_depth: int = 0,
        seed: int = 0,
        pain_gamma: float = 0.80,
        precursor_weight: float = 0.0,
        ensemble_rounds: int = 1,
        use_boundary_rules: bool = True,
        risk_target: str = "horizon",
        td_iters: int = 4,
        td_damping: float = 1.0,
        risk_action: bool = False,
        risk_model: str = "forest",
        risk_ridge: float = 1e-2,
        risk_combine: str = "gated",
        risk_forest_threshold: float = 0.8,
        value_gamma: float | None = None,
        value_target: str = "mc",
        value_td_iters: int = 4,
        value_td_damping: float = 0.5,
        value_td_truncated: str = "bootstrap",
        value_model: str = "forest",
        value_ridge: float = 1.0,
        value_rules_quality_gate: bool = True,
        value_rules_scale: float = 1.0,
        value_rules_confidence: bool = False,
        value_rules_min_streak: int = 0,
        value_td_refit_leaves: bool = False,
    ):
        self.n_trees = max(int(n_trees), 1)
        self.value_td_refit_leaves = bool(value_td_refit_leaves)
        self.max_depth = max(int(max_depth), 1)
        self.min_leaf = max(int(min_leaf), 1)
        self.gamma = float(gamma)
        self.value_gamma = float(
            self.gamma if value_gamma is None else value_gamma
        )
        if not 0.0 <= self.value_gamma <= 1.0:
            raise ValueError("value_gamma must be in [0, 1]")
        if value_target not in ("mc", "td"):
            raise ValueError(
                "value_target must be 'mc' or 'td', got %r" % (value_target,)
            )
        self.value_target = str(value_target)
        self.value_td_iters = max(int(value_td_iters), 0)
        self.value_td_damping = float(np.clip(value_td_damping, 0.0, 1.0))
        if value_td_truncated not in ("bootstrap", "mc"):
            raise ValueError(
                "value_td_truncated must be 'bootstrap' or 'mc'"
            )
        self.value_td_truncated = str(value_td_truncated)
        if value_model not in ("forest", "residual", "quadratic", "rules", "boost"):
            raise ValueError(
                "value_model must be 'forest', 'residual', 'quadratic', 'rules', or 'boost', got %r"
                % (value_model,)
            )
        self.value_model = str(value_model)
        self.value_rules_scale = float(value_rules_scale)
        self.value_rules_confidence = bool(value_rules_confidence)
        self.value_ridge = float(value_ridge)
        if self.value_ridge <= 0.0:
            raise ValueError("value_ridge must be positive")
        self.pain_horizon = max(int(pain_horizon), 1)
        self.max_pos_weight = float(max_pos_weight)
        self.drop_drift = bool(drop_drift)
        self.drop_decreasing_drift = bool(drop_decreasing_drift)
        self.augment_abs = bool(augment_abs)
        self.augment_quadratic = bool(augment_quadratic)
        self.value_trees = (
            int(value_trees) if int(value_trees) > 0 else self.n_trees
        )
        self.value_depth = (
            int(value_depth) if int(value_depth) > 0 else self.max_depth
        )
        self.seed = int(seed)
        self.pain_gamma = float(pain_gamma)
        self.precursor_weight = float(precursor_weight)
        self.ensemble_rounds = max(int(ensemble_rounds), 1)
        self.use_boundary_rules = bool(use_boundary_rules)
        if risk_target not in ("horizon", "discounted_pain", "td"):
            raise ValueError(
                "risk_target must be 'horizon', 'discounted_pain', or 'td', got %r"
                % (risk_target,)
            )
        self.risk_target = str(risk_target)
        self.td_iters = max(int(td_iters), 0)
        self.td_damping = float(np.clip(td_damping, 0.0, 1.0))
        self.risk_action = bool(risk_action)
        if self.risk_action and self.risk_target != "td":
            raise ValueError("risk_action requires risk_target='td'")
        if risk_model not in ("forest", "linear", "quadratic"):
            raise ValueError(
                "risk_model must be 'forest', 'linear', or 'quadratic', got %r"
                % (risk_model,)
            )
        self.risk_model = str(risk_model)
        self.risk_ridge = float(risk_ridge)
        if self.risk_ridge <= 0.0:
            raise ValueError("risk_ridge must be positive")
        if risk_combine not in ("fallback", "max", "rules_only", "gated"):
            raise ValueError(
                "risk_combine must be 'fallback', 'max', "
                "'rules_only', or 'gated'"
            )
        self.risk_combine = str(risk_combine)
        self.risk_forest_threshold = float(risk_forest_threshold)
        if self.risk_model != "forest" and (
            self.risk_action or self.risk_target == "td"
        ):
            raise ValueError(
                "ridge risk_model does not support risk_action/risk_target='td'"
            )
        self.effective_risk_target = (
            "discounted_pain"
            if self.risk_model != "forest"
            else self.risk_target
        )
        self._risk_weights = None
        self._risk_mean = None
        self._risk_std = None
        self._risk_bias = 0.0
        self.action_space: tuple[int, ...] = ()
        self._action_onehot = None
        self.keep_cols: list[int] | None = None
        self._rules_keep_cols: tuple[int, ...] | None = None
        self._boundary_rules = BoundaryRuleSet() if self.use_boundary_rules else None
        self._doom_rules = BoundaryRuleSet(margin_fraction=0.06) if self.use_boundary_rules else None
        self._pain_packed = None
        self._pre_packed = None
        self._val_packed = None
        self._value_rules = (
            EnsembleValueRuleSet(
                seed=self.seed,
                quality_gate=bool(value_rules_quality_gate),
                min_streak=int(value_rules_min_streak),
            )
            if self.value_model in ("rules", "boost") else None
        )
        self._snapshots: list[tuple] = []
        self.read_only = False

    def _expand(self, Z: np.ndarray) -> np.ndarray:
        parts = [Z]
        if self.augment_abs:
            parts.append(np.abs(Z))
        if self.augment_quadratic:
            for index in range(Z.shape[1]):
                parts.append((Z[:, index] ** 2)[:, None])
            for first in range(Z.shape[1]):
                for second in range(first + 1, Z.shape[1]):
                    parts.append(
                        (Z[:, first] * Z[:, second])[:, None]
                    )
        return np.concatenate(parts, axis=1)

    def _augment(self, X: np.ndarray) -> np.ndarray:
        Z = X[:, self.keep_cols] if self.keep_cols is not None else X
        return self._expand(Z)

    def _risk_design(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=float)
        if self.risk_model == "linear":
            return Z
        parts = [Z]
        for index in range(Z.shape[1]):
            parts.append((Z[:, index] ** 2)[:, None])
        for first in range(Z.shape[1]):
            for second in range(first + 1, Z.shape[1]):
                parts.append((Z[:, first] * Z[:, second])[:, None])
        return np.concatenate(parts, axis=1)

    def _predict_ridge_risk(self, states: np.ndarray) -> np.ndarray:
        Z = states[:, self.keep_cols] if self.keep_cols is not None else states
        design = self._risk_design(Z)
        if self._risk_weights is None or self._risk_mean is None:
            return np.zeros(len(states), dtype=float)
        standardized = (design - self._risk_mean) / self._risk_std
        return np.clip(
            standardized @ self._risk_weights + self._risk_bias, 0.0, 1.0,
        )

    def _build_pain_trees(
        self, X: np.ndarray, targets: np.ndarray, rng: np.random.RandomState,
    ) -> list:
        pos_idx = np.flatnonzero(targets > 0.5)
        n = len(X)
        pos_n = max(int(len(pos_idx)), 1)
        neg_n = max(int(n - len(pos_idx)), 1)
        pos_w = min(float(neg_n / pos_n), self.max_pos_weight)
        weights = np.where(targets > 0.5, pos_w, 1.0)
        trees = []
        for _ in range(self.n_trees):
            boot = rng.randint(0, n, size=n)
            idx_p = np.concatenate([boot, pos_idx]) if len(pos_idx) else boot
            trees.append(_build_flat_tree(
                X[idx_p], targets[idx_p], weights[idx_p],
                self.max_depth, self.min_leaf, rng,
                n_thresh=12, include_positive_quantiles=True,
            ))
        return trees

    @staticmethod
    def _quad_design(Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=float)
        parts = [Z]
        for index in range(Z.shape[1]):
            parts.append((Z[:, index] ** 2)[:, None])
        for first in range(Z.shape[1]):
            for second in range(first + 1, Z.shape[1]):
                parts.append((Z[:, first] * Z[:, second])[:, None])
        return np.concatenate(parts, axis=1)

    def _fit_quad_ridge(self, Z: np.ndarray, targets: np.ndarray) -> tuple:
        design = self._quad_design(Z)
        mean = design.mean(axis=0)
        std = design.std(axis=0) + 1e-8
        standardized = (design - mean) / std
        bias = float(targets.mean())
        centered = targets - bias
        gram = (
            standardized.T @ standardized
            + self.value_ridge * np.eye(standardized.shape[1])
        )
        weights = np.linalg.solve(gram, standardized.T @ centered)
        return (mean, std, weights, bias)

    @classmethod
    def _predict_quad_ridge(cls, base: tuple, Z: np.ndarray) -> np.ndarray:
        mean, std, weights, bias = base
        standardized = (cls._quad_design(Z) - mean) / std
        return standardized @ weights + bias

    def _predict_snapshot_values(
        self,
        snapshots: Sequence[tuple],
        Z_raw: np.ndarray,
        X: np.ndarray,
        X_raw: np.ndarray | None,
    ) -> np.ndarray:
        total = np.zeros(len(Z_raw), dtype=float)
        for keep_cols, _pain, _pre, val_packed in snapshots:
            if X_raw is not None and keep_cols is not None:
                Z_snap = X_raw[:, keep_cols]
                X_snap = self._expand(Z_snap)
            else:
                Z_snap, X_snap = Z_raw, X
            total += self._predict_value_packed(val_packed, Z_snap, X_snap)
        return total / float(max(len(snapshots), 1))

    @classmethod
    def _predict_value_packed(cls, val_packed, Z: np.ndarray, X: np.ndarray) -> np.ndarray:
        if val_packed is None:
            return np.zeros(len(Z), dtype=float)
        if isinstance(val_packed, dict):
            out = (
                cls._predict_quad_ridge(val_packed["base"], Z)
                if val_packed.get("base") is not None
                else np.zeros(len(Z), dtype=float)
            )
            if val_packed.get("trees") is not None:
                out = out + _predict_forest(val_packed["trees"], X)
            return out
        return _predict_forest(val_packed, X)

    def _fit_value_packed(
        self,
        X: np.ndarray,
        Z_raw: np.ndarray,
        y_v: np.ndarray,
        dops_arr: np.ndarray,
        done_arr: np.ndarray,
        has_next: np.ndarray,
        X_next: np.ndarray,
        Z_next: np.ndarray,
        val_rng: np.random.RandomState,
        X_raw: np.ndarray | None = None,
    ):
        val_min_leaf = max(self.min_leaf, 4)
        targets = y_v.copy()
        n = len(X)
        ones = np.ones(n, dtype=float)

        def _build_trees(tgt: np.ndarray) -> tuple:
            trees = []
            for _ in range(self.value_trees):
                idx_v = val_rng.randint(0, n, size=n)
                trees.append(_build_flat_tree(
                    X[idx_v], tgt[idx_v], ones,
                    self.value_depth, val_min_leaf, val_rng,
                    n_thresh=12, include_positive_quantiles=False,
                ))
            return _pack_forest(trees, self.value_depth)

        def _fit_once(tgt: np.ndarray):
            if self.value_model == "rules":
                if self._value_rules is None:
                    self._value_rules = EnsembleValueRuleSet(seed=self.seed)
                self._value_rules.fit(Z_raw, tgt)
                return None
            if self.value_model in ("forest", "boost"):
                return _build_trees(tgt)
            base = self._fit_quad_ridge(Z_raw, tgt)
            if self.value_model == "quadratic":
                return {"base": base, "trees": None}
            res = tgt - self._predict_quad_ridge(base, Z_raw)
            return {"base": base, "trees": _build_trees(res)}

        packed = _fit_once(targets)
        if self.value_target == "td" and self.value_td_iters > 0:
            reuse_leaves = bool(
                getattr(self, "value_td_refit_leaves", False)
                and self.value_model in ("forest", "boost")
                and packed is not None
            )
            leaf_idx = _leaf_node_ids(packed, X) if reuse_leaves else None
            for _ in range(self.value_td_iters):
                if self.value_model == "rules" and self._value_rules is not None:
                    next_v = np.where(
                        has_next,
                        self._value_rules.predict(Z_next),
                        self._value_rules.predict(Z_raw),
                    )
                else:
                    next_v = np.where(
                        has_next,
                        self._predict_value_packed(packed, Z_next, X_next),
                        self._predict_value_packed(packed, Z_raw, X),
                    )
                new_targets = dops_arr + self.value_gamma * (1.0 - done_arr) * next_v
                if self.value_td_truncated == "mc":
                    new_targets = np.where(has_next, new_targets, y_v)
                targets = (
                    (1.0 - self.value_td_damping) * targets
                    + self.value_td_damping * new_targets
                )
                if reuse_leaves:
                    packed = _refit_leaves(packed, leaf_idx, targets)
                else:
                    packed = _fit_once(targets)
        if self.value_model == "boost" and self._value_rules is not None:
            # The persistent rules correct the *previous* field's systematic
            # error on the current round's targets (an honest out-of-sample
            # residual), not the new forest's in-sample residual (which is
            # mostly noise).  Each snapshot keeps its own feature set, so the
            # previous prediction must be evaluated with that snapshot's
            # keep_cols.  The residual is centered: the forest already fits
            # the current target mean, so the correction must be zero-mean.
            if self._snapshots:
                previous = self._predict_snapshot_values(
                    self._snapshots, Z_raw, X, X_raw,
                )
                residual = targets - previous
                residual -= float(np.mean(residual))
                self._value_rules.fit(Z_raw, residual)
                if (
                    not bool(getattr(self._value_rules, "quality_gate", True))
                    and int(getattr(self._value_rules, "min_streak", 0)) == 0
                ):
                    new_snaps = (
                        self._snapshots + [(list(self.keep_cols), None, None, packed)]
                    )[-self.ensemble_rounds:]
                    remaining = targets - self._predict_snapshot_values(
                        new_snaps, Z_raw, X, X_raw,
                    )
                    remaining -= float(np.mean(remaining))
                    self._value_rules.refit_credits(
                        Z_raw, remaining, damping=0.3,
                    )
        return packed

    def fit(
        self,
        transitions: Sequence[StateTransition],
        imagined: Sequence[StateTransition] = (),
    ) -> None:
        rows = list(transitions) + list(imagined)
        if not rows:
            return
        self.action_space = tuple(sorted({int(row.action) for row in rows}))
        if not self.action_space:
            self.action_space = (0,)
        discounted_pain = self.risk_target == "discounted_pain"
        td_risk = self.risk_target == "td"
        if discounted_pain or td_risk:
            # A self-supervised terminal-pain target must not inherit
            # hand-authored boundary rules or a fixed pain horizon.
            self._boundary_rules = None
            self._doom_rules = None
        elif self._boundary_rules is None:
            self._boundary_rules = BoundaryRuleSet()
            self._doom_rules = BoundaryRuleSet(margin_fraction=0.06)
        width = int(rows[0].next_state.dim)
        if self.drop_drift:
            drift = _detect_monotone_drift(
                rows, width, self.drop_decreasing_drift,
            )
            keep = [col for col in range(width) if col not in drift]
            self.keep_cols = keep if keep else list(range(width))
        else:
            self.keep_cols = list(range(width))
        by_episode: dict[int, list[StateTransition]] = {}
        for row in rows:
            by_episode.setdefault(int(row.episode), []).append(row)
        xs: list[np.ndarray] = []
        current_xs: list[np.ndarray] = []
        next_xs: list[np.ndarray] = []
        actions_out: list[int] = []
        pains_out: list[float] = []
        doom_out: list[float] = []
        doom_ignore_out: list[bool] = []
        precursor_out: list[float] = []
        discounted_out: list[float] = []
        done_out: list[bool] = []
        has_next_out: list[bool] = []
        dops_out: list[float] = []
        vals_out: list[float] = []
        for ep in sorted(by_episode):
            items = sorted(by_episode[ep], key=lambda r: int(r.step))
            n = len(items)
            pains = [float(r.signal.pain) for r in items]
            dops = [float(r.signal.dopamine) for r in items]
            done_ep = [bool(r.signal.done) for r in items]
            ep_died_pain = bool(n > 0 and pains[-1] > 0.5)
            ep_doom = np.zeros(n, dtype=float)
            ep_ignore = np.zeros(n, dtype=bool)
            if ep_died_pain:
                # Confirm trailing states where planner foresaw all actions doomed
                # (do not break if an intermediate step took an epsilon-random action).
                saw_doom = False
                first_doom = n
                for idx in range(n - 1, 0, -1):
                    if bool(items[idx].state.info.get("predicted_doomed", False)):
                        ep_doom[idx - 1] = 1.0
                        first_doom = idx - 1
                        saw_doom = True
                    elif saw_doom:
                        break
                if saw_doom:
                    # Exclude narrow horizon-cutoff band right before first_doom
                    ep_ignore[max(0, first_doom - 4):first_doom] = True
                else:
                    # Dying episode without predicted_doomed: exclude last 4 steps
                    ep_ignore[max(0, n - 4):n] = True
            returns = np.zeros(n, dtype=float)
            running = 0.0
            for idx in range(n - 1, -1, -1):
                running = dops[idx] + self.value_gamma * running
                returns[idx] = running
            precursor = np.zeros(n, dtype=float)
            running_pain = 0.0
            for idx in range(n - 1, -1, -1):
                running_pain = max(pains[idx], self.pain_gamma * running_pain)
                precursor[idx] = running_pain
            discounted = np.zeros(n, dtype=float)
            running_discounted = 0.0
            for idx in range(n - 1, -1, -1):
                running_discounted = (
                    pains[idx] + self.pain_gamma * running_discounted
                )
                discounted[idx] = running_discounted
            for idx, row in enumerate(items):
                xs.append(row.next_state.as_array())
                current_xs.append(row.state.as_array())
                if idx + 1 < n:
                    next_xs.append(items[idx + 1].next_state.as_array())
                    has_next_out.append(True)
                else:
                    next_xs.append(xs[-1])
                    has_next_out.append(False)
                actions_out.append(int(row.action))
                discounted_out.append(float(discounted[idx]))
                done_out.append(bool(done_ep[idx]))
                dops_out.append(float(dops[idx]))
                if td_risk:
                    pains_out.append(float(pains[idx]))
                    doom_out.append(0.0)
                    doom_ignore_out.append(False)
                    precursor_out.append(0.0)
                elif discounted_pain:
                    pains_out.append(float(discounted[idx]))
                    doom_out.append(0.0)
                    doom_ignore_out.append(False)
                    precursor_out.append(0.0)
                else:
                    end = min(n, idx + self.pain_horizon)
                    pains_out.append(max(pains[idx:end]))
                    doom_out.append(float(ep_doom[idx]))
                    doom_ignore_out.append(bool(ep_ignore[idx]))
                    precursor_out.append(float(precursor[idx]))
                vals_out.append(float(returns[idx]))
        X_raw = np.asarray(xs, dtype=float)
        Z_raw = X_raw[:, self.keep_cols] if self.keep_cols is not None else X_raw
        X = self._augment(X_raw)
        X_state = self._augment(np.asarray(current_xs, dtype=float))
        X_next_raw = np.asarray(next_xs, dtype=float)
        Z_next = X_next_raw[:, self.keep_cols] if self.keep_cols is not None else X_next_raw
        X_next = self._augment(X_next_raw)
        y_p = np.asarray(pains_out, dtype=float)
        y_doom = np.asarray(doom_out, dtype=float)
        doom_ignore = np.asarray(doom_ignore_out, dtype=bool)
        y_pm = np.asarray(precursor_out, dtype=float)
        y_v = np.asarray(vals_out, dtype=float)
        dops_arr = np.asarray(dops_out, dtype=float)
        done_arr = np.asarray(done_out, dtype=bool).astype(float)
        has_next_arr = np.asarray(has_next_out, dtype=bool)
        if self.risk_model != "forest":
            targets = np.asarray(discounted_out, dtype=float)
            design = self._risk_design(Z_raw)
            self._risk_mean = design.mean(axis=0)
            self._risk_std = design.std(axis=0) + 1e-8
            standardized = (design - self._risk_mean) / self._risk_std
            self._risk_bias = float(targets.mean())
            centered_targets = targets - self._risk_bias
            gram = (
                standardized.T @ standardized
                + self.risk_ridge * np.eye(standardized.shape[1])
            )
            self._risk_weights = np.linalg.solve(
                gram, standardized.T @ centered_targets,
            )
            val_rng = np.random.RandomState(self.seed + 1)
            self._pain_packed = None
            self._pre_packed = None
            self._val_packed = self._fit_value_packed(
                X, Z_raw, y_v, dops_arr, done_arr, has_next_arr, X_next, Z_next, val_rng,
                X_raw,
            )
            self._snapshots.append((
                list(self.keep_cols), None, None, self._val_packed,
            ))
            if len(self._snapshots) > self.ensemble_rounds:
                self._snapshots = self._snapshots[-self.ensemble_rounds:]
            return
        if td_risk:
            targets = np.asarray(discounted_out, dtype=float)
            immediate = np.asarray(pains_out, dtype=float)
            done = np.asarray(done_out, dtype=bool).astype(float)
            has_next = np.asarray(has_next_out, dtype=bool)
            actions = np.asarray(actions_out, dtype=int)
            onehot = np.zeros(
                (len(rows), len(self.action_space)), dtype=float,
            )
            for column, action in enumerate(self.action_space):
                onehot[actions == action, column] = 1.0
            X_risk = (
                np.hstack([X_state, onehot]) if self.risk_action else X
            )
            self._action_onehot = onehot if self.risk_action else None
            rng = np.random.RandomState(self.seed)
            p_trees = []
            for _ in range(max(self.td_iters, 1)):
                p_trees = self._build_pain_trees(X_risk, targets, rng)
                packed = _pack_forest(p_trees, self.max_depth)
                if self.risk_action:
                    next_values = []
                    for action in self.action_space:
                        oh = np.zeros((len(X), len(self.action_space)), dtype=float)
                        oh[:, self.action_space.index(action)] = 1.0
                        next_values.append(_predict_forest(
                            packed, np.hstack([X, oh]),
                        ))
                    next_risk = np.clip(np.min(np.vstack(next_values), axis=0), 0.0, 1.0)
                else:
                    next_risk = np.where(
                        has_next,
                        np.clip(_predict_forest(packed, X_next), 0.0, 1.0),
                        0.0,
                    )
                new_targets = np.clip(
                    immediate
                    + self.pain_gamma * (1.0 - done) * next_risk,
                    0.0,
                    1.0,
                )
                targets = (
                    (1.0 - self.td_damping) * targets
                    + self.td_damping * new_targets
                )
            p_trees = self._build_pain_trees(X_risk, targets, rng)
            val_rng = np.random.RandomState(self.seed + 1)
            self._pain_packed = _pack_forest(p_trees, self.max_depth)
            self._pre_packed = None
            self._val_packed = self._fit_value_packed(
                X, Z_raw, y_v, dops_arr, done_arr, has_next_arr, X_next, Z_next, val_rng,
                X_raw,
            )
            self._snapshots.append((
                list(self.keep_cols), self._pain_packed,
                self._pre_packed, self._val_packed,
            ))
            if len(self._snapshots) > self.ensemble_rounds:
                self._snapshots = self._snapshots[-self.ensemble_rounds:]
            return
        if self._boundary_rules is not None:
            cur_cols = tuple(self.keep_cols) if self.keep_cols is not None else None
            if self._rules_keep_cols is not None and cur_cols != self._rules_keep_cols:
                self._boundary_rules.rules_ = []
                if self._doom_rules is not None:
                    self._doom_rules.rules_ = []
            self._rules_keep_cols = cur_cols
            self._boundary_rules.fit(Z_raw, y_p)
            if self._doom_rules is not None:
                doom_fit_mask = (y_p <= 0.5) & (~doom_ignore)
                if (
                    doom_fit_mask.any()
                    and (y_doom[doom_fit_mask] > 0.5).any()
                    and (y_doom[doom_fit_mask] <= 0.5).any()
                ):
                    self._doom_rules.fit(Z_raw[doom_fit_mask], y_doom[doom_fit_mask])
                else:
                    self._doom_rules.rules_ = []
        n = len(X)
        pos_idx = np.flatnonzero(y_p > 0.5)
        pm_hi_idx = np.flatnonzero(y_pm > 0.1)
        pm_lo_idx = np.flatnonzero(y_pm <= 0.1)
        pos_n = max(int(len(pos_idx)), 1)
        neg_n = max(int(n - len(pos_idx)), 1)
        pos_w = min(float(neg_n / pos_n), self.max_pos_weight)
        w_p = np.where(y_p > 0.5, pos_w, 1.0)
        rng = np.random.RandomState(self.seed)
        val_rng = np.random.RandomState(self.seed + 1)
        p_trees = []
        pm_trees = []
        val_min_leaf = max(self.min_leaf, 4)
        use_precursor = (
            self.precursor_weight > 0.0 and not discounted_pain
        )
        pm_lo_cap = min(len(pm_lo_idx), max(500, 4 * max(len(pm_hi_idx), 1)))
        for _ in range(self.n_trees):
            boot = rng.randint(0, n, size=n)
            idx_p = np.concatenate([boot, pos_idx]) if len(pos_idx) else boot
            p_trees.append(_build_flat_tree(
                X[idx_p], y_p[idx_p], w_p[idx_p],
                self.max_depth, self.min_leaf, rng,
                n_thresh=12, include_positive_quantiles=True,
            ))
            if use_precursor:
                lo_sub = (
                    rng.choice(pm_lo_idx, size=pm_lo_cap, replace=True)
                    if len(pm_lo_idx) else np.arange(n)
                )
                idx_pm = np.concatenate([lo_sub, pm_hi_idx]) if len(pm_hi_idx) else lo_sub
                w_pm = 1.0 + 4.0 * y_pm[idx_pm]
                pm_trees.append(_build_flat_tree(
                    X[idx_pm], y_pm[idx_pm], w_pm,
                    self.max_depth, val_min_leaf, rng,
                    n_thresh=12, include_positive_quantiles=False,
                ))
        self._pain_packed = _pack_forest(p_trees, self.max_depth) if p_trees else None
        self._pre_packed = _pack_forest(pm_trees, self.max_depth) if use_precursor else None
        self._val_packed = self._fit_value_packed(
            X, Z_raw, y_v, dops_arr, done_arr, has_next_arr, X_next, Z_next, val_rng,
            X_raw,
        )
        self._snapshots.append((
            list(self.keep_cols), self._pain_packed, self._pre_packed, self._val_packed,
        ))
        if len(self._snapshots) > self.ensemble_rounds:
            self._snapshots = self._snapshots[-self.ensemble_rounds:]

    def _rules_correction(self, states: np.ndarray) -> np.ndarray:
        if self._value_rules is None:
            return np.zeros(len(states), dtype=float)
        scale = float(getattr(self, "value_rules_scale", 1.0))
        if bool(getattr(self, "value_rules_confidence", False)):
            mean, confidence = self._value_rules.predict_with_confidence(states)
            return scale * mean * confidence
        return scale * self._value_rules.predict(states)

    def predict_batch(self, states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(pain, value)`` arrays for a batch of states."""
        states = np.asarray(states, dtype=float)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        n = len(states)
        if not self._snapshots:
            return np.zeros(n, dtype=float), np.zeros(n, dtype=float)
        if self.risk_model != "forest":
            pain = self._predict_ridge_risk(states)
            if self.value_model == "rules" and self._value_rules is not None:
                Z_val = states[:, self.keep_cols] if self.keep_cols is not None else states
                return pain, self._value_rules.predict(Z_val)
            val_total = np.zeros(n, dtype=float)
            for keep_cols, _pain, _pre, val_packed in self._snapshots:
                Z = states[:, keep_cols] if keep_cols is not None else states
                val_total += self._predict_value_packed(val_packed, Z, self._expand(Z))
            if self.value_model == "boost" and self._value_rules is not None:
                Z_val = states[:, self.keep_cols] if self.keep_cols is not None else states
                return (
                    pain,
                    val_total / float(len(self._snapshots))
                    + self._rules_correction(Z_val),
                )
            return pain, val_total / float(len(self._snapshots))
        pain_total = np.zeros(n, dtype=float)
        val_total = np.zeros(n, dtype=float)
        has_pain_rules = bool(
            self._boundary_rules is not None and self._boundary_rules.rules_
        )
        has_doom_rules = bool(
            self._doom_rules is not None and self._doom_rules.rules_
        )
        rule_p1 = None
        if has_pain_rules or has_doom_rules:
            Z_rule = states[:, self.keep_cols] if self.keep_cols is not None else states
            rule_p1 = np.zeros(n, dtype=float)
            if has_pain_rules:
                rule_p1 = np.maximum(
                    rule_p1,
                    self._boundary_rules.predict(
                        Z_rule, track_uses=not self.read_only,
                    ),
                )
            if has_doom_rules:
                rule_p1 = np.maximum(
                    rule_p1,
                    self._doom_rules.predict(
                        Z_rule, track_uses=not self.read_only,
                    ),
                )
        for keep_cols, pain_packed, pre_packed, val_packed in self._snapshots:
            Z = states[:, keep_cols] if keep_cols is not None else states
            X = self._expand(Z)
            if rule_p1 is not None and not self.risk_action:
                if self.risk_combine == "rules_only":
                    p1 = rule_p1
                else:
                    forest_p1 = (
                        np.clip(_predict_forest(pain_packed, X), 0.0, 1.0)
                        if pain_packed is not None
                        else np.zeros(n, dtype=float)
                    )
                    if self.risk_combine == "max":
                        p1 = np.maximum(rule_p1, forest_p1)
                    elif self.risk_combine == "gated":
                        p1 = np.where(
                            rule_p1 > 0.0,
                            rule_p1,
                            np.where(
                                forest_p1 >= self.risk_forest_threshold,
                                forest_p1,
                                0.0,
                            ),
                        )
                    else:
                        p1 = np.where(rule_p1 > 0.0, rule_p1, forest_p1)
            elif rule_p1 is not None:
                p1 = rule_p1
            elif pain_packed is not None and self.risk_action:
                values = []
                for column, _action in enumerate(self.action_space):
                    onehot = np.zeros(
                        (len(X), len(self.action_space)), dtype=float,
                    )
                    onehot[:, column] = 1.0
                    values.append(_predict_forest(
                        pain_packed, np.hstack([X, onehot]),
                    ))
                p1 = np.clip(np.min(np.vstack(values), axis=0), 0.0, 1.0)
            elif pain_packed is not None:
                p1 = np.clip(_predict_forest(pain_packed, X), 0.0, 1.0)
            else:
                p1 = np.zeros(n, dtype=float)
            if pre_packed is not None and self.precursor_weight > 0.0:
                pm = np.clip(_predict_forest(pre_packed, X), 0.0, 1.0)
                pains = np.clip(p1 + self.precursor_weight * pm, 0.0, 1.5)
            else:
                pains = p1
            pain_total += pains
            if self.value_model != "rules":
                val_total += self._predict_value_packed(val_packed, Z, X)
        count = float(len(self._snapshots))
        if self.value_model == "rules" and self._value_rules is not None:
            Z_val = states[:, self.keep_cols] if self.keep_cols is not None else states
            return pain_total / count, self._value_rules.predict(Z_val)
        if self.value_model == "boost" and self._value_rules is not None:
            Z_val = states[:, self.keep_cols] if self.keep_cols is not None else states
            return (
                pain_total / count,
                val_total / count + self._rules_correction(Z_val),
            )
        return pain_total / count, val_total / count

    def predict_risk_actions(self, states: np.ndarray) -> np.ndarray:
        """Return action-conditioned risk ``Q_risk(s, a)``."""
        states = np.asarray(states, dtype=float)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        n = len(states)
        output = np.zeros((n, len(self.action_space)), dtype=float)
        if not self.risk_action or not self._snapshots:
            return output
        for keep_cols, pain_packed, _pre_packed, _val_packed in self._snapshots:
            if pain_packed is None:
                continue
            Z = states[:, keep_cols] if keep_cols is not None else states
            X = self._expand(Z)
            for column, _action in enumerate(self.action_space):
                onehot = np.zeros((n, len(self.action_space)), dtype=float)
                onehot[:, column] = 1.0
                output[:, column] += _predict_forest(
                    pain_packed, np.hstack([X, onehot]),
                )
        output /= max(len(self._snapshots), 1)
        return np.clip(output, 0.0, 1.0)

    def intensities(self, state: State) -> Tuple[float, float]:
        pains, values = self.predict_batch(state.as_array()[None])
        return float(pains[0]), float(values[0])
