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
from .static_features import StaticStateFeatures
from .split_thresholds import binary_midpoint
from .targets import TargetBuilder, TransitionTargets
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


def _release_forest_gpu_cache(gpu, gpu_cache: dict) -> None:
    if gpu is None or not gpu_cache:
        gpu_cache.clear()
        return
    for entry in gpu_cache.values():
        for buf_key in ("b_offsets", "b_fs", "b_ts", "b_ls", "b_rs", "b_vs"):
            buf = entry.get(buf_key)
            if buf is not None:
                gpu.release_buffer(buf)
    gpu_cache.clear()


def _predict_forest_gpu(gpu, gpu_cache: dict, packed, X: np.ndarray) -> np.ndarray:
    offsets, fs, ts, ls, rs, vs, max_depth = packed
    key = id(packed)
    entry = gpu_cache.get(key)
    if entry is None or entry.get("packed") is not packed:
        if entry is not None:
            for buf_key in ("b_offsets", "b_fs", "b_ts", "b_ls", "b_rs", "b_vs"):
                buf = entry.get(buf_key)
                if buf is not None:
                    gpu.release_buffer(buf)
        entry = {
            "packed": packed,
            "b_offsets": gpu.create_buffer_from_array(np.ascontiguousarray(offsets, dtype=np.int32), read_only=True),
            "b_fs": gpu.create_buffer_from_array(np.ascontiguousarray(fs, dtype=np.int32), read_only=True),
            "b_ts": gpu.create_buffer_from_array(np.ascontiguousarray(ts, dtype=np.float32), read_only=True),
            "b_ls": gpu.create_buffer_from_array(np.ascontiguousarray(ls, dtype=np.int32), read_only=True),
            "b_rs": gpu.create_buffer_from_array(np.ascontiguousarray(rs, dtype=np.int32), read_only=True),
            "b_vs": gpu.create_buffer_from_array(np.ascontiguousarray(vs, dtype=np.float32), read_only=True),
        }
        gpu_cache[key] = entry
    n, d = X.shape
    Xq = np.ascontiguousarray(X, dtype=np.float32)
    b_X = gpu.create_buffer_from_array(Xq, read_only=True)
    b_out = gpu.create_empty_buffer(n * 4)
    try:
        gpu.launch_forest_traverse(
            n, len(offsets), d, int(max_depth),
            entry["b_offsets"], entry["b_fs"], entry["b_ts"],
            entry["b_ls"], entry["b_rs"], entry["b_vs"],
            b_X, b_out, sync=True,
        )
        out = np.empty(n, dtype=np.float32)
        gpu.read_buffer(b_out, out)
    finally:
        gpu.release_buffer(b_X)
        gpu.release_buffer(b_out)
    return out.astype(np.float64)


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
        feature_extractor: StaticStateFeatures | None = None,
        use_gpu: bool = False,
        gpu_min_batch: int = 1024,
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
        self.features = (
            feature_extractor
            if feature_extractor is not None
            else StaticStateFeatures(
                drop_drift=self.drop_drift,
                drop_decreasing_drift=self.drop_decreasing_drift,
                augment_abs=self.augment_abs,
                augment_quadratic=self.augment_quadratic,
            )
        )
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
        self.target_builder = TargetBuilder(
            value_gamma=self.value_gamma,
            pain_gamma=self.pain_gamma,
            pain_horizon=self.pain_horizon,
            risk_target=self.effective_risk_target,
        )
        self.read_only = False
        self.use_gpu = bool(use_gpu)
        self.gpu_min_batch = max(int(gpu_min_batch), 1)
        if self.use_gpu:
            from .node_circuit import _load_opencl_accelerator
            self.gpu = _load_opencl_accelerator()
        else:
            self.gpu = None
        self._gpu_cache: dict = {}

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["gpu"] = None
        state["_gpu_cache"] = {}
        return state

    def __del__(self) -> None:
        try:
            _release_forest_gpu_cache(
                getattr(self, "gpu", None), getattr(self, "_gpu_cache", {}),
            )
        except Exception:
            pass

    def _prune_gpu_cache(self) -> None:
        cache = getattr(self, "_gpu_cache", None)
        gpu = getattr(self, "gpu", None)
        if not cache:
            return
        active_ids = set()
        for attr in ("_pain_packed", "_pre_packed", "_val_packed"):
            obj = getattr(self, attr, None)
            if obj is not None:
                active_ids.add(id(obj))
                if isinstance(obj, dict) and obj.get("trees") is not None:
                    active_ids.add(id(obj["trees"]))
        for _kc, p_p, pre_p, v_p in getattr(self, "_snapshots", ()):
            for obj in (p_p, pre_p, v_p):
                if obj is not None:
                    active_ids.add(id(obj))
                    if isinstance(obj, dict) and obj.get("trees") is not None:
                        active_ids.add(id(obj["trees"]))
        stale = [k for k in list(cache) if k not in active_ids]
        for k in stale:
            entry = cache.pop(k)
            if gpu is not None:
                for buf_key in ("b_offsets", "b_fs", "b_ts", "b_ls", "b_rs", "b_vs"):
                    buf = entry.get(buf_key)
                    if buf is not None:
                        gpu.release_buffer(buf)

    def _predict_packed(self, packed, X: np.ndarray) -> np.ndarray:
        if getattr(self, "gpu", None) is not None and len(X) >= getattr(self, "gpu_min_batch", 1024):
            return _predict_forest_gpu(self.gpu, self._gpu_cache, packed, X)
        return _predict_forest(packed, X)

    @property
    def keep_cols(self):
        return self.features.keep_cols

    @keep_cols.setter
    def keep_cols(self, value) -> None:
        self.features.keep_cols = value

    def __setstate__(self, state) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("use_boundary_rules", self.__dict__.get("_boundary_rules") is not None)
        self.__dict__.setdefault("_rules_keep_cols", None)
        if "features" not in self.__dict__:
            features = StaticStateFeatures(
                drop_drift=bool(self.__dict__.get("drop_drift", True)),
                drop_decreasing_drift=bool(
                    self.__dict__.get("drop_decreasing_drift", False)
                ),
                augment_abs=bool(
                    self.__dict__.get("augment_abs", True)
                ),
                augment_quadratic=bool(
                    self.__dict__.get("augment_quadratic", False)
                ),
            )
            features.keep_cols = self.__dict__.get("keep_cols")
            self.__dict__["features"] = features
        if "target_builder" not in self.__dict__:
            self.__dict__["target_builder"] = TargetBuilder(
                value_gamma=float(self.__dict__.get("value_gamma", 0.98)),
                pain_gamma=float(self.__dict__.get("pain_gamma", 0.80)),
                pain_horizon=int(self.__dict__.get("pain_horizon", 1)),
                risk_target=str(
                    self.__dict__.get("effective_risk_target", "horizon")
                ),
            )
        self.__dict__.setdefault("use_gpu", False)
        self.__dict__.setdefault("gpu_min_batch", 1024)
        self.__dict__["_gpu_cache"] = {}
        if self.__dict__.get("use_gpu", False):
            from .node_circuit import _load_opencl_accelerator
            self.__dict__["gpu"] = _load_opencl_accelerator()
        else:
            self.__dict__["gpu"] = None

    def _expand(self, Z: np.ndarray) -> np.ndarray:
        return self.features.expand(Z)

    def _augment(self, X: np.ndarray) -> np.ndarray:
        return self.features.transform(X)

    def _risk_design(self, Z: np.ndarray) -> np.ndarray:
        return StaticStateFeatures.interaction_design(
            Z, quadratic=(self.risk_model != "linear"),
        )

    def _predict_ridge_risk(self, states: np.ndarray) -> np.ndarray:
        Z = self.features.select(states)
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

    def _predict_value_packed(self, val_packed, Z: np.ndarray, X: np.ndarray) -> np.ndarray:
        if val_packed is None:
            return np.zeros(len(Z), dtype=float)
        if isinstance(val_packed, dict):
            out = (
                self._predict_quad_ridge(val_packed["base"], Z)
                if val_packed.get("base") is not None
                else np.zeros(len(Z), dtype=float)
            )
            if val_packed.get("trees") is not None:
                out = out + self._predict_packed(val_packed["trees"], X)
            return out
        return self._predict_packed(val_packed, X)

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

        # Only move cuts on genuinely binary features. A continuous column
        # can look binary inside a small leaf or a bootstrap sample.
        binary_cuts = {}

        def _build_trees(tgt: np.ndarray) -> tuple:
            trees = []
            for _ in range(self.value_trees):
                idx_v = val_rng.randint(0, n, size=n)
                trees.append(_build_flat_tree(
                    X[idx_v], tgt[idx_v], ones,
                    self.value_depth, val_min_leaf, val_rng,
                    n_thresh=12, include_positive_quantiles=False,
                ))
            packed = _pack_forest(trees, self.value_depth)
            _, features, thresholds, left, right, _, _ = packed
            internal = left != right
            for col in np.unique(features[internal]):
                if col not in binary_cuts:
                    binary_cuts[col] = binary_midpoint(X[:, col])
                cut = binary_cuts[col]
                if cut is not None:
                    thresholds[internal & (features == col)] = cut
            return packed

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

    def frozen_tails(self, spans, provider=None):
        """Predict only the censored arrivals, before refitting feature maps."""
        if (self.value_target != "mc" or self.value_td_truncated != "bootstrap"
                or not self._snapshots):
            return None
        offset, tails = 0, {}
        for span in spans:
            offset += len(span)
            if not span[-1].signal.done:
                tails[offset-1] = span[-1].next_state
        if not tails:
            return None
        xs = np.stack([s.as_array() if provider is None else provider.transform(s)
                       for s in tails.values()])
        return dict(zip(tails, self.predict_batch(xs)[1]))

    def fit(
        self,
        transitions: Sequence[StateTransition],
        imagined: Sequence[StateTransition] = (),
        *,
        targets: TransitionTargets | None = None,
        fit_features: bool = True,
    ) -> None:
        rows = list(transitions) + list(imagined)
        if not rows:
            return
        self.action_space = tuple(sorted({int(row.action) for row in rows}))
        if not self.action_space:
            self.action_space = (0,)
        discounted_pain = self.risk_target == "discounted_pain"
        td_risk = self.risk_target == "td"
        if not self.use_boundary_rules or discounted_pain or td_risk:
            # A self-supervised terminal-pain target must not inherit
            # hand-authored boundary rules or a fixed pain horizon.
            self._boundary_rules = None
            self._doom_rules = None
            self._rules_keep_cols = None
        elif self._boundary_rules is None:
            self._boundary_rules = BoundaryRuleSet()
            self._doom_rules = BoundaryRuleSet(margin_fraction=0.06)
        if targets is None:
            from .targets import contiguous_spans
            prior = self.frozen_tails(contiguous_spans(rows))
        if fit_features:
            self.features.fit(rows)
        if targets is None:
            builder = getattr(self, "target_builder", None)
            if builder is None:
                builder = TargetBuilder(
                    value_gamma=self.value_gamma,
                    pain_gamma=self.pain_gamma,
                    pain_horizon=self.pain_horizon,
                    risk_target=self.effective_risk_target,
                )
                self.target_builder = builder
            built = builder.build(rows)
            if self.value_target == "mc" and self.value_td_truncated == "bootstrap":
                self.mc_tails = built.bootstrap_open_mc(self.value_gamma, prior)
        else:
            built = targets
        X_raw = built.xs
        Z_raw = self.features.select(X_raw)
        X = self._augment(X_raw)
        X_state = self._augment(built.current_xs)
        X_next_raw = built.next_xs
        Z_next = self.features.select(X_next_raw)
        X_next = self._augment(X_next_raw)
        y_p = built.pains
        y_doom = built.doom
        doom_ignore = built.doom_ignore
        y_pm = built.precursor
        y_v = built.values
        dops_arr = built.dopamines
        done_arr = built.done
        has_next_arr = built.has_next
        if self.risk_model != "forest":
            risk_targets = built.discounted
            design = self._risk_design(Z_raw)
            self._risk_mean = design.mean(axis=0)
            self._risk_std = design.std(axis=0) + 1e-8
            standardized = (design - self._risk_mean) / self._risk_std
            self._risk_bias = float(risk_targets.mean())
            centered_targets = risk_targets - self._risk_bias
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
            self._prune_gpu_cache()
            return
        if td_risk:
            risk_targets = built.discounted
            immediate = y_p
            done = done_arr
            has_next = has_next_arr
            actions = built.actions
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
                p_trees = self._build_pain_trees(X_risk, risk_targets, rng)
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
                risk_targets = (
                    (1.0 - self.td_damping) * risk_targets
                    + self.td_damping * new_targets
                )
            p_trees = self._build_pain_trees(X_risk, risk_targets, rng)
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
            self._prune_gpu_cache()
            return
        if self._boundary_rules is not None:
            cur_cols = (tuple(self.keep_cols) if self.keep_cols is not None
                        else tuple(range(X_raw.shape[1])))
            prev_cols = self._rules_keep_cols
            if prev_cols is None:
                # Older unfiltered checkpoints used identity coordinates.
                prev_cols = tuple(range(X_raw.shape[1]))
            if prev_cols != cur_cols:
                for bank in (self._boundary_rules, self._doom_rules):
                    if bank is not None:
                        bank.remap(prev_cols, cur_cols)
            self._rules_keep_cols = cur_cols
            self._boundary_rules.fit(Z_raw, y_p)
            if self._doom_rules is not None:
                doom_fit_mask = (y_p <= 0.5) & (~doom_ignore)
                if doom_fit_mask.any():
                    self._doom_rules.fit(Z_raw[doom_fit_mask], y_doom[doom_fit_mask])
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
        self._prune_gpu_cache()

    def _rules_correction(self, states: np.ndarray) -> np.ndarray:
        if self._value_rules is None:
            return np.zeros(len(states), dtype=float)
        scale = float(getattr(self, "value_rules_scale", 1.0))
        if bool(getattr(self, "value_rules_confidence", False)):
            mean, confidence = self._value_rules.predict_with_confidence(states)
            return scale * mean * confidence
        return scale * self._value_rules.predict(states)

    def _rule_pain_prediction(self, states: np.ndarray, n: int):
        if not self.use_boundary_rules:
            return None
        has_pain_rules = bool(
            self._boundary_rules is not None and self._boundary_rules.has_evidence
        )
        has_doom_rules = bool(
            self._doom_rules is not None and self._doom_rules.has_evidence
        )
        if not (has_pain_rules or has_doom_rules):
            return None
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
        return rule_p1

    def _snapshot_pain(
        self,
        pain_packed,
        pre_packed,
        X: np.ndarray,
        rule_p1,
        n: int,
    ) -> np.ndarray:
        if rule_p1 is not None and not self.risk_action:
            if self.risk_combine == "rules_only":
                p1 = rule_p1
            else:
                forest_p1 = (
                    np.clip(self._predict_packed(pain_packed, X), 0.0, 1.0)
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
            p1 = np.clip(self._predict_packed(pain_packed, X), 0.0, 1.0)
        else:
            p1 = np.zeros(n, dtype=float)
        if pre_packed is not None and self.precursor_weight > 0.0:
            pm = np.clip(_predict_forest(pre_packed, X), 0.0, 1.0)
            return np.clip(p1 + self.precursor_weight * pm, 0.0, 1.5)
        return p1

    def predict_ensemble_std(self, states: np.ndarray) -> np.ndarray:
        """Return cross-snapshot standard deviation of pain predictions."""
        states = np.asarray(states, dtype=float)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        n = len(states)
        if n == 0 or len(self._snapshots) < 2 or self.risk_model != "forest":
            return np.zeros(n, dtype=float)
        rule_p1 = self._rule_pain_prediction(states, n)
        per_snapshot = []
        for keep_cols, pain_packed, pre_packed, _val_packed in self._snapshots:
            Z = states[:, keep_cols] if keep_cols is not None else states
            X = self._expand(Z)
            per_snapshot.append(
                self._snapshot_pain(pain_packed, pre_packed, X, rule_p1, n)
            )
        return np.std(np.vstack(per_snapshot), axis=0)

    def predict_value_ensemble_std(self, states: np.ndarray) -> np.ndarray:
        """Return cross-snapshot standard deviation of value predictions."""
        states = np.asarray(states, dtype=float)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        n = len(states)
        if n == 0 or len(self._snapshots) < 2 or self.value_model == "rules":
            return np.zeros(n, dtype=float)
        per_snapshot = []
        for keep_cols, _pain_packed, _pre_packed, val_packed in self._snapshots:
            Z = states[:, keep_cols] if keep_cols is not None else states
            X = self._expand(Z)
            per_snapshot.append(self._predict_value_packed(val_packed, Z, X))
        return np.std(np.vstack(per_snapshot), axis=0)

    def predict_batch(self, states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        states = np.asarray(states, dtype=float)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        n = len(states)
        if n == 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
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
        rule_p1 = self._rule_pain_prediction(states, n)
        for keep_cols, pain_packed, pre_packed, val_packed in self._snapshots:
            Z = states[:, keep_cols] if keep_cols is not None else states
            X = self._expand(Z)
            pain_total += self._snapshot_pain(
                pain_packed, pre_packed, X, rule_p1, n,
            )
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
