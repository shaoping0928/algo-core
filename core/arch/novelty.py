"""Task-agnostic count-based novelty density over state vectors.

Ported from the legacy ``InputNovelty`` (``core/legacy/planning/
substrate_value.py``): an online density estimate whose score is a count
based information-gain proxy.  It feeds the decision-side curiosity term -
training-time exploration only - and never touches the hazard or value
readouts, so real feedback attribution is unaffected.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np


class InputNovelty:
    """Online density estimate over quantized state vectors.

    ``score`` returns ``1 / sqrt(1 + count)`` and never updates the
    density; ``observe`` does.  ``feature_dim`` may be left ``None`` to
    infer it from the first vector; later vectors must match.

    Quantization ``precision`` (decimal places, as in ``np.round``) trades
    resolution for reuse: coarse grids let familiar regions accumulate
    counts, which is what a curiosity potential needs on continuous
    observations.
    """

    def __init__(
        self,
        feature_dim: int | None = None,
        precision: int = 1,
        max_patterns: int = 200000,
        auto_scale: bool = False,
        mask_drift: bool = False,
        masked_cols=None,
    ):
        self.feature_dim = None if feature_dim is None else int(feature_dim)
        if self.feature_dim is not None and self.feature_dim < 1:
            raise ValueError("feature_dim must be positive when given")
        if precision < 0:
            raise ValueError("precision must be non-negative")
        self.precision = int(precision)
        if max_patterns < 1:
            raise ValueError("max_patterns must be positive")
        self.max_patterns = int(max_patterns)
        self.auto_scale = bool(auto_scale)
        self.mask_drift = bool(mask_drift)
        self.masked_cols: tuple[int, ...] = (
            tuple(sorted({int(c) for c in masked_cols}))
            if masked_cols is not None else ()
        )
        self._count = 0
        self._mean: np.ndarray | None = None
        self._m2: np.ndarray | None = None
        self.counts: OrderedDict[tuple, int] = OrderedDict()

    def _quantized(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2:
            raise ValueError("expected a feature matrix")
        if not np.isfinite(x).all():
            raise ValueError("novelty features must be finite")
        if self.feature_dim is None:
            self.feature_dim = int(x.shape[1])
        if x.shape[1] != self.feature_dim:
            raise ValueError(
                "novelty feature dimension mismatch: expected %d, got %d"
                % (self.feature_dim, x.shape[1])
            )
        if self.auto_scale and self._count >= 2 and self._mean is not None and self._m2 is not None:
            scale = np.maximum(np.sqrt(self._m2 / float(self._count)), 1e-3)
            x = (x - self._mean) / scale
        masked = getattr(self, "masked_cols", ())
        if masked:
            x = x.copy()
            for col in masked:
                if 0 <= col < x.shape[1]:
                    x[:, col] = 0.0
        return np.round(x, self.precision)

    def set_masked_cols(self, cols) -> None:
        new_masked = tuple(sorted({int(c) for c in cols}))
        if new_masked == getattr(self, "masked_cols", ()):
            return
        self.masked_cols = new_masked
        self.counts.clear()

    def score(self, features) -> float:
        """Count-based information-gain proxy; scoring does not update."""
        row = self._quantized(features)[0]
        count = self.counts.get(tuple(row), 0)
        return float(1.0 / np.sqrt(1.0 + count))

    def score_batch(self, features) -> np.ndarray:
        quantized = self._quantized(features)
        unique, inverse = np.unique(quantized, axis=0, return_inverse=True)
        scores = np.asarray(
            [
                1.0 / np.sqrt(1.0 + self.counts.get(tuple(row), 0))
                for row in unique
            ],
            dtype=float,
        )
        return scores[np.asarray(inverse, dtype=int).reshape(-1)]

    def observe(self, features) -> float:
        """Update the density with one vector and return its pre-update score."""
        arr = self._quantized(features)
        if self.auto_scale:
            vec = np.asarray(features, dtype=float).reshape(-1)
            if self._mean is None or self._m2 is None:
                self._mean = np.zeros_like(vec)
                self._m2 = np.zeros_like(vec)
            self._count += 1
            delta = vec - self._mean
            self._mean += delta / float(self._count)
            delta2 = vec - self._mean
            self._m2 += delta * delta2
            arr = self._quantized(features)
        row = arr[0]
        key = tuple(row)
        score = float(1.0 / np.sqrt(1.0 + self.counts.get(key, 0)))
        if key not in self.counts and len(self.counts) >= self.max_patterns:
            self.counts.popitem(last=False)
        self.counts[key] = self.counts.get(key, 0) + 1
        self.counts.move_to_end(key)
        return score
