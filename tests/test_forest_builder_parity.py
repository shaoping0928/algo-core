"""Parity checks for the vectorized forest builder.

The split search was rewritten from a Python loop over thresholds to a
matrix evaluation.  This test keeps a reference implementation of the old
loop and asserts both builders agree on fixed data: same tree structure
when gains are unambiguous, and predictions within floating tolerance
otherwise.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch.forest_field import _build_flat_tree, _pack_forest, _predict_forest  # noqa: E402


def _reference_build(
    X, y, w, max_depth, min_leaf, rng, n_thresh=10,
    include_positive_quantiles=False,
):
    """Reference implementation of the pre-vectorization builder."""
    feats, thrs, lefts, rights, vals = [], [], [], [], []

    def build(Xm, ym, wm, depth):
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
        for f in cand_f:
            col = Xm[:, f]
            if float(col.max() - col.min()) < 1e-9:
                continue
            candidates = [np.quantile(col, np.linspace(0.05, 0.95, n_thresh))]
            if has_pos:
                pcol = col[pos_mask]
                candidates.append(
                    np.quantile(pcol, np.linspace(0.0, 1.0, min(len(pcol), 6)))
                )
                candidates.append(
                    np.asarray([float(pcol.min()) - 1e-4, float(pcol.max()) + 1e-4])
                )
            qs = np.unique(np.concatenate(candidates))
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


class ForestBuilderParityTests(unittest.TestCase):
    def test_vectorized_builder_matches_reference(self):
        rng = np.random.RandomState(0)
        X = rng.randn(400, 6)
        y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + rng.randn(400) * 0.05
        w = np.exp(rng.randn(400) * 0.2)
        old = _reference_build(
            X.copy(), y.copy(), w.copy(), 5, 4,
            np.random.RandomState(7),
        )
        new = _build_flat_tree(X.copy(), y.copy(), w.copy(), 5, 4, np.random.RandomState(7))
        for left, right in zip(old, new):
            np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
        probe = rng.randn(512, 6)
        old_pred = _predict_forest(_pack_forest([old], 5), probe)
        new_pred = _predict_forest(_pack_forest([new], 5), probe)
        np.testing.assert_array_equal(new_pred, old_pred)

    def test_vectorized_builder_matches_reference_with_positive_quantiles(self):
        rng = np.random.RandomState(2)
        X = rng.randn(300, 5)
        y = (X[:, 0] > 0.2).astype(float) * 3.0 + rng.randn(300) * 0.01
        w = np.ones(300)
        old = _reference_build(
            X.copy(), y.copy(), w.copy(), 4, 4,
            np.random.RandomState(11), include_positive_quantiles=True,
        )
        new = _build_flat_tree(
            X.copy(), y.copy(), w.copy(), 4, 4,
            np.random.RandomState(11), include_positive_quantiles=True,
        )
        for left, right in zip(old, new):
            np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
        probe = rng.randn(256, 5)
        old_pred = _predict_forest(_pack_forest([old], 4), probe)
        new_pred = _predict_forest(_pack_forest([new], 4), probe)
        np.testing.assert_array_equal(new_pred, old_pred)

    def test_c_traversal_matches_numpy_bit_identical(self):
        import core.arch.forest_field as ff

        if ff._FOREST_C is None:
            self.skipTest("C compiler not available")
        rng = np.random.RandomState(5)
        X = rng.randn(400, 6)
        y = rng.randn(400)
        w = np.ones(400)
        trees = [
            _build_flat_tree(X, y, w, 5, 4, rng, n_thresh=10)
            for _ in range(12)
        ]
        packed = _pack_forest(trees, 5)
        probe = rng.randn(128, 6)
        c_pred = _predict_forest(packed, probe)
        saved_c, saved_numba = ff._FOREST_C, ff._FOREST_NUMBA
        try:
            ff._FOREST_C = None
            ff._FOREST_NUMBA = None
            np_pred = _predict_forest(packed, probe)
        finally:
            ff._FOREST_C = saved_c
            ff._FOREST_NUMBA = saved_numba
        np.testing.assert_array_equal(c_pred, np_pred)

    def test_td_refit_leaves_preserves_structure_and_updates_values(self):
        from core.arch.forest_field import LocalForestValue
        from core.arch.types import Signal, State, StateTransition

        rng = np.random.RandomState(7)
        rows = []
        for ep in range(8):
            for step in range(25):
                x = np.asarray([float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-0.8, 0.8))])
                rows.append(StateTransition(
                    episode=ep, step=step, state=State(vector=x), action=0,
                    next_state=State(vector=x.copy()),
                    signal=Signal(pain=0.0, dopamine=1.0, done=False),
                ))
        field = LocalForestValue(
            value_model="forest", value_target="td", value_td_iters=3,
            value_td_refit_leaves=True, drop_drift=False, use_boundary_rules=False,
            seed=7,
        )
        field.fit(rows)
        _pain, val = field.predict_batch(np.array([[0.0, 0.0], [0.5, -0.5]]))
        self.assertEqual(val.shape, (2,))
        self.assertGreater(float(np.mean(val)), 10.0)


if __name__ == "__main__":
    unittest.main()
