"""Feature maps over the shared state.

The value field regresses on a design matrix, not directly on ``φ``.  The
default basis in :class:`FittedQ` is the global quadratic; this module adds a
local alternative.  ``RBFFeatureMap`` places Gaussian bumps at centers selected
from the observed states.  A state far from every center therefore falls back to
the bias instead of being extrapolated by a high-order polynomial.
"""
from __future__ import annotations

import numpy as np


class RBFFeatureMap:
    """Gaussian RBF features with centers selected from the observed states."""

    def __init__(self, n_centers: int = 64, seed: int = 0,
                 min_width: float = 1e-3):
        self.n_centers = max(int(n_centers), 1)
        self.seed = int(seed)
        self.min_width = float(min_width)
        self.centers = None
        self.width = 1.0
        self.state_dim = None

    @property
    def dim(self) -> int:
        if self.centers is None:
            return 0
        return int(len(self.centers) + 1)

    def fit(self, states: np.ndarray) -> None:
        states = np.asarray(states, dtype=float).reshape(len(states), -1)
        if len(states) == 0:
            return
        self.state_dim = int(states.shape[1])
        n = min(self.n_centers, len(states))
        if n >= len(states):
            centers = states.copy()
        else:
            rng = np.random.RandomState(self.seed)
            index = rng.choice(len(states), size=n, replace=False)
            centers = states[index].copy()
            for _ in range(20):
                distances = (
                    (states[:, None, :] - centers[None, :, :]) ** 2
                ).sum(axis=-1)
                assignment = np.argmin(distances, axis=1)
                updated = centers.copy()
                for center in range(n):
                    members = states[assignment == center]
                    if len(members):
                        updated[center] = members.mean(axis=0)
                if np.allclose(updated, centers):
                    break
                centers = updated
        self.centers = centers
        if len(centers) > 1:
            distances = (
                (centers[:, None, :] - centers[None, :, :]) ** 2
            ).sum(axis=-1)
            values = distances[np.triu_indices(len(centers), k=1)]
            width = float(np.sqrt(np.median(values)))
        else:
            width = 1.0
        self.width = max(width, self.min_width)

    def transform(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float).reshape(len(states), -1)
        if self.centers is None:
            raise RuntimeError("RBFFeatureMap.transform called before fit")
        distances = (
            (states[:, None, :] - self.centers[None, :, :]) ** 2
        ).sum(axis=-1)
        features = np.exp(-distances / (2.0 * self.width ** 2))
        return np.concatenate(
            [features, np.ones((len(states), 1))], axis=1,
        )
