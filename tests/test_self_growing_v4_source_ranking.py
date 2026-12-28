"""Differential checks for ranking from edit-local column statistics."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from core.self_growing.v4.edits import _corr_terms, _rank_corr, _rank_sources, _safe_corr


def _reference(columns, y, residual, active, salience, k, temporal):
    """Original scalar correlations, with no shared statistics."""
    scored = {}
    for name, v in columns.items():
        if float(np.std(v)) < 1e-9:
            continue
        scores = [_safe_corr(v, residual), _safe_corr(v, y), _safe_corr(v * v, residual),
                  _safe_corr(abs(v), residual), 0.95 * _safe_corr(abs(v), abs(residual))]
        if temporal and len(y) >= 6:
            dy = np.diff(y)
            for values in (v[1:], np.diff(v)):
                scores.extend((_safe_corr(values, dy), 0.95 * _safe_corr(abs(values), abs(dy))))
            keep = abs(v) > 0.15
            if np.sum(keep) >= 8:
                ratios = y[keep] / v[keep]
                if np.all(np.isfinite(ratios)) and np.std(ratios) > 1e-6:
                    lag = _safe_corr(ratios[:-1], ratios[1:])
                    if lag > 0.70:
                        scores.append(0.9 * lag)
        score = max(scores) + 0.12 * min(float(salience.get(name, 0)), 1.5)
        scored[name] = score + (0.15 if name in active else 0.)
    chosen = sorted(scored, key=scored.get, reverse=True)[:k]
    for name in active:
        if name in columns and name not in chosen and len(chosen) < k + 2:
            chosen.append(name)
    return chosen


class TestSourceRanking(TestCase):
    def test_matches_uncached_order_on_temporal_and_shared_targets(self):
        rng = np.random.default_rng(802)
        active = ["1", "3"]
        salience = {"2": 0.05}
        for n in (2, 4, 6, 12, 32, 64, 89):
            for scale in (1e-12, 1., 1e4):
                for temporal in (False, True):
                    for shared in (False, True):
                        for k in (1, 3, 5, 8, 12):
                            y, r = rng.standard_normal((2, n))
                            cols = {str(i): rng.standard_normal(n) * scale for i in range(12)}
                            cols["2"] = cols["1"].copy()
                            cols["5"] = np.ones(n)
                            args = (cols, y, y if shared else r, active, salience)
                            self.assertEqual(
                                _rank_sources(*args, top_k=k, temporal=temporal),
                                _reference(*args, k, temporal),
                                (n, scale, temporal, shared, k),
                            )

    def test_threshold_stable_ties_and_added_active_slots(self):
        y = np.array([1., -1., 1., -1.])
        cols = {"tiny": y * np.nextafter(1e-9, 0.), "z": y * 1e-9, "a": y * 1e-9,
                "flat": np.ones(4), "other": np.zeros(4)}
        self.assertEqual(_rank_sources(cols, y, y, [], {}), ["z", "a"])
        self.assertEqual(_rank_sources(cols, y, y, ["absent", "flat", "tiny", "other"], {},
                                       top_k=1), ["z", "flat", "tiny"])
        self.assertEqual(_rank_sources({}, y, y, ["z"], {}), [])

    def test_correlation_is_bit_exact_and_stats_are_local(self):
        y = np.array([3., -1., 0., 7., 4., -8.])
        cols = {"x": y + 1., "y": y * y, "z": -y}
        for v in cols.values():
            self.assertEqual(_rank_corr(_corr_terms(v), _corr_terms(y)), _safe_corr(v, y))
        with patch("core.self_growing.v4.edits._corr_terms", wraps=_corr_terms) as terms:
            _rank_sources(cols, y, y, [], {}, temporal=True)
            self.assertEqual(sum(c.args[0] is y for c in terms.call_args_list), 1)
        y[:] = [5., 2., 8., 0., 9., 4.]
        self.assertEqual(_rank_sources(cols, y, y, [], {}, temporal=True),
                         _reference(cols, y, y, [], {}, 8, True))
