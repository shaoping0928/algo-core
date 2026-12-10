"""Benchmark a Numba-compiled forest traversal against the numpy version.

Run with a Python 3.12/3.13 environment that has ``numba`` and ``numpy``:

    python probes/perf_forest_numba.py

The script builds a synthetic packed forest (same layout as
``core.arch.forest_field._pack_forest``), verifies parity, and reports
per-call timings for the numpy vectorized traversal, the Numba serial
traversal and the Numba parallel traversal.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch.forest_field import _pack_forest, _predict_forest  # noqa: E402

try:
    from numba import njit, prange, set_num_threads
except ImportError:  # pragma: no cover - only available in the perf env
    raise SystemExit("numba is required: pip install numba")


def _make_tree(rng: np.random.RandomState, depth: int, n_features: int):
    feats, thrs, lefts, rights, vals = [], [], [], [], []

    def build(nid: int, dep: int) -> int:
        while len(feats) <= nid:
            feats.append(0)
            thrs.append(0.0)
            lefts.append(0)
            rights.append(0)
            vals.append(0.0)
        if dep >= depth:
            vals[nid] = float(rng.randn())
            return nid
        feats[nid] = int(rng.randint(n_features))
        thrs[nid] = float(rng.randn() * 0.5)
        left = build(len(feats), dep + 1)
        right = build(len(feats), dep + 1)
        lefts[nid] = left
        rights[nid] = right
        return nid

    build(0, 0)
    return (
        np.asarray(feats, dtype=np.int32),
        np.asarray(thrs, dtype=np.float64),
        np.asarray(lefts, dtype=np.int32),
        np.asarray(rights, dtype=np.int32),
        np.asarray(vals, dtype=np.float64),
    )


@njit(cache=True)
def _predict_serial(offsets, fs, ts, ls, rs, vs, max_depth, X):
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


@njit(cache=True, parallel=True)
def _predict_parallel(offsets, fs, ts, ls, rs, vs, max_depth, X):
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


def _bench(fn, repeats: int = 300) -> float:
    fn()  # warm up (JIT)
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats * 1e6


def main() -> None:
    rng = np.random.RandomState(0)
    n_trees = 24
    depth = 6
    n_features = 18
    n_states = 192
    packed = _pack_forest(
        [_make_tree(rng, depth, n_features) for _ in range(n_trees)], depth,
    )
    offsets, fs, ts, ls, rs, vs, max_d = packed
    X = rng.randn(n_states, n_features)

    numpy_out = _predict_forest(packed, X)
    serial_out = _predict_serial(offsets, fs, ts, ls, rs, vs, max_d, X)
    parallel_out = _predict_parallel(offsets, fs, ts, ls, rs, vs, max_d, X)
    print("parity serial  max|diff| =", float(np.max(np.abs(numpy_out - serial_out))))
    print("parity parallel max|diff| =", float(np.max(np.abs(numpy_out - parallel_out))))

    us_numpy = _bench(lambda: _predict_forest(packed, X))
    us_serial = _bench(
        lambda: _predict_serial(offsets, fs, ts, ls, rs, vs, max_d, X),
    )
    us_parallel = _bench(
        lambda: _predict_parallel(offsets, fs, ts, ls, rs, vs, max_d, X),
    )
    print("numpy vectorized : %8.1f us/call" % us_numpy)
    print("numba serial     : %8.1f us/call (%.1fx)" % (us_serial, us_numpy / us_serial))
    print("numba parallel   : %8.1f us/call (%.1fx)" % (us_parallel, us_numpy / us_parallel))


if __name__ == "__main__":
    main()
