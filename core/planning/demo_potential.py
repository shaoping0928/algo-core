"""Return-to-go potential fitted from a small demonstration stream.

The demo supplies only realized rows: ``obs``, ``signals`` (dopamine/pain) and
the episode id.  The potential at a state is the discounted future valence
from that point, read by k-nearest neighbours over the observation.  It is a
task adapter around the demo data, not a task-specific distance function:
monotone clock dimensions are dropped, the remaining dimensions are
standardized, and nothing reads Flappy/MountainCar geometry.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

UNKNOWN = "unknown"


class DemoPotential:
    """Discounted return-to-go potential over realized demonstration rows."""

    def __init__(
        self,
        states: np.ndarray,
        values: np.ndarray,
        keep_dims: Sequence[int],
        mean: np.ndarray,
        std: np.ndarray,
        k: int = 5,
        gamma: float = 0.99,
        distance_floor: float = 1e-6,
    ):
        self.states = np.asarray(states, dtype=float)
        self.values = np.asarray(values, dtype=float)
        self.keep_dims = tuple(int(value) for value in keep_dims)
        self.mean = np.asarray(mean, dtype=float)
        self.std = np.asarray(std, dtype=float)
        self.k = max(int(k), 1)
        self.gamma = float(gamma)
        self.distance_floor = float(distance_floor)

    @classmethod
    def fit_rows(
        cls,
        rows: Iterable[Mapping],
        gamma: float = 0.99,
        k: int = 5,
        max_reference: int = 2000,
    ):
        episodes: dict = defaultdict(list)
        for row in rows:
            episodes[row.get("episode", 0)].append(row)
        if not episodes:
            raise ValueError("demo potential needs at least one row")

        states = []
        values = []
        monotone_counts: Optional[np.ndarray] = None
        episode_count = 0
        for episode in episodes.values():
            episode = list(episode)
            if not episode:
                continue
            observations = np.asarray(
                [np.asarray(row["obs"], dtype=float).reshape(-1)
                 for row in episode],
                dtype=float,
            )
            if observations.ndim != 2:
                continue
            if monotone_counts is None:
                monotone_counts = np.zeros(observations.shape[1], dtype=int)
            if observations.shape[1] != monotone_counts.size:
                continue
            if len(observations) > 1:
                differences = np.diff(observations, axis=0)
                monotone = (
                    np.all(differences >= 0.0, axis=0)
                    | np.all(differences <= 0.0, axis=0)
                )
                monotone_counts += monotone.astype(int)
                episode_count += 1
            returns = [0.0] * len(episode)
            future = 0.0
            for index in reversed(range(len(episode))):
                signals = np.asarray(
                    episode[index].get("signals", (0.0, 0.0)), dtype=float,
                ).reshape(-1)
                reward = (
                    float(signals[0]) - float(signals[1])
                    if signals.size >= 2 else 0.0
                )
                future = reward + float(gamma) * future
                returns[index] = future
            states.extend(observations)
            values.extend(returns)

        if not states:
            raise ValueError("demo potential found no usable states")
        states = np.asarray(states, dtype=float)
        values = np.asarray(values, dtype=float)

        if monotone_counts is not None and episode_count > 0:
            keep = np.where(
                monotone_counts < max(1, int(0.9 * episode_count))
            )[0]
            if keep.size == 0:
                keep = np.arange(states.shape[1])
        else:
            keep = np.arange(states.shape[1])
        selected = states[:, keep]
        mean = selected.mean(axis=0)
        std = selected.std(axis=0)
        std = np.where(std > 1e-6, std, 1.0)

        if len(states) > int(max_reference):
            index = np.linspace(
                0, len(states) - 1, int(max_reference),
            ).astype(int)
            states = states[index]
            values = values[index]

        return cls(
            states=states,
            values=values,
            keep_dims=keep,
            mean=mean,
            std=std,
            k=k,
            gamma=gamma,
        )

    def _normalized(self, states) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states[None, :]
        selected = states[:, self.keep_dims]
        return (selected - self.mean) / self.std

    def __call__(self, states) -> np.ndarray:
        normalized = self._normalized(states)
        if normalized.size == 0:
            return np.zeros(len(normalized), dtype=float)
        reference = (
            self.states[:, self.keep_dims] - self.mean
        ) / self.std
        distances = np.linalg.norm(
            normalized[:, None, :] - reference[None, :, :], axis=2,
        )
        k = min(self.k, reference.shape[0])
        indices = np.argsort(distances, axis=1)[:, :k]
        nearest = np.take_along_axis(distances, indices, axis=1)
        weights = 1.0 / (nearest + self.distance_floor)
        values = self.values[indices]
        return (weights * values).sum(axis=1) / weights.sum(axis=1)

    def penalty(self, states, sequences=None) -> np.ndarray:
        del sequences
        return -self(states)

    def snapshot(self) -> dict:
        return dict(
            rows=int(len(self.values)),
            keep_dims=list(self.keep_dims),
            k=int(self.k),
            gamma=float(self.gamma),
            value_min=float(np.min(self.values)),
            value_max=float(np.max(self.values)),
            value_mean=float(np.mean(self.values)),
        )
