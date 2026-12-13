"""Task-agnostic count-based novelty density over state vectors.

Ported from the legacy ``InputNovelty`` (``core/legacy/planning/
substrate_value.py``): an online density estimate whose score is a count
based information-gain proxy.  It feeds the decision-side curiosity term -
training-time exploration only - and never touches the hazard or value
readouts, so real feedback attribution is unaffected.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, deque

import numpy as np


class InputNovelty:
    """Online density estimate over quantized state vectors.

    ``score`` returns ``1 / sqrt(1 + count)`` and never updates the
    density; ``observe`` does.  ``feature_dim`` may be left ``None`` to
    infer it from the first vector; later vectors must match.

    Quantization ``precision`` (decimal places, as in ``np.round``) trades
    resolution for reuse: coarse grids let familiar regions accumulate
    counts, which is what a curiosity potential needs on continuous
    observations. Adaptive tables retain the last `max_patterns` real
    observations so a new scale or mask can re-index exactly that window.
    The active coordinate system stays fixed between rebuilds.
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
        self._scale: np.ndarray | None = None
        self._history = deque(maxlen=self.max_patterns)
        self._indexed_at = 0
        self._managed = False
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
        scale = getattr(self, "_scale", None)
        if scale is not None:
            x = (x - self._mean) / scale
        masked = getattr(self, "masked_cols", ())
        if masked:
            x = x.copy()
            for col in masked:
                if 0 <= col < x.shape[1]:
                    x[:, col] = 0.0
        return np.round(x, self.precision)

    def _rebuild(self) -> None:
        if not self._history:
            self.counts.clear()
            return
        rows = np.asarray(self._history)
        if self.auto_scale and len(rows) >= 2:
            self._mean = rows.mean(axis=0)
            self._scale = np.maximum(rows.std(axis=0), 1e-3)
        self.counts = OrderedDict(Counter(map(tuple, self._quantized(rows))))
        self._indexed_at = self._count

    def refresh_scale(self) -> None:
        """Use fit boundaries for calibration instead of standalone doubling."""
        self._managed = True
        if self.auto_scale and self._indexed_at != self._count:
            self._rebuild()

    def set_masked_cols(self, cols) -> None:
        new_masked = tuple(sorted({int(c) for c in cols}))
        if new_masked == getattr(self, "masked_cols", ()):
            return
        self.masked_cols = new_masked
        self._rebuild()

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
        vec = np.asarray(features, dtype=float)
        if vec.ndim == 2 and len(vec) == 1:
            vec = vec[0]
        if vec.ndim != 1:
            raise ValueError("observe expects one feature vector")
        key = tuple(self._quantized(vec)[0])
        score = float(1.0 / np.sqrt(1.0 + self.counts.get(key, 0)))
        self._count += 1
        if self.auto_scale or self.mask_drift:
            if len(self._history) == self.max_patterns:
                old = tuple(self._quantized(self._history[0])[0])
                self.counts[old] -= 1
                if not self.counts[old]:
                    del self.counts[old]
            self._history.append(vec.copy())
            # Geometric calibration bounds standalone rebuild work to O(N).
            if self.auto_scale and not self._managed and self._count >= max(2, 2*self._indexed_at):
                self._rebuild()
                return score
        elif key not in self.counts and len(self.counts) >= self.max_patterns:
            self.counts.popitem(last=False)
        self.counts[key] = self.counts.get(key, 0) + 1
        self.counts.move_to_end(key)
        return score
