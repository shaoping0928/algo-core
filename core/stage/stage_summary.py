"""Causal state summaries and a support-shrunk first-exit readout."""

from dataclasses import dataclass

import numpy as np

from multiscale_stage_model import StageEncoder, stage_descriptors
from stage_exit_kernel import CENSORED, EXIT, STAY, TERMINAL


SUMMARY_FIELDS = ("leaf", "nearest_pair", "entry_and_age", "older_state")
AGE_CUTS = (1, 2, 3, 5, 9)


@dataclass(frozen=True)
class StageSummaries:
    ends: np.ndarray
    leaf: np.ndarray
    nearby: np.ndarray
    previous: np.ndarray
    age: np.ndarray
    older: np.ndarray

    def keys(self, n_leaves, n_older):
        # A zero age code represents an entry before the visible history.
        age = np.where(self.age < 0, 0, 1 + np.searchsorted(AGE_CUTS, self.age, side="right"))
        path = (self.leaf * (len(AGE_CUTS) + 2) + age) * (n_leaves + 1) + self.previous + 1
        return np.stack((self.leaf, self.leaf * n_leaves + self.nearby, path,
                         self.leaf * (n_older + 1) + self.older + 1), axis=-1)


class StageSummarizer:
    """Use the same bounded, causal state history offline and at query time."""

    def __init__(self, encoder, *, window=32, recent=8, stride=8, older_window=64, n_older=16):
        if not 2 * recent <= window or min(recent, stride, older_window, n_older) < 1:
            raise ValueError("invalid causal summary windows")
        self.encoder = encoder
        self.window = window
        self.recent = recent
        self.stride = stride
        self.older_window = older_window
        self.history_size = window + ((older_window + stride - 1) // stride) * stride
        self.n_leaves = len(encoder.centers)
        self.n_older = n_older

    def _older_means(self, observations, ends):
        cumulative = np.concatenate(
            (np.zeros_like(observations[:, :1]), np.cumsum(observations, axis=1)), axis=1,
        )
        stop = ends + 1 - self.window
        return (cumulative[:, stop] - cumulative[:, stop - self.older_window]) / self.older_window

    def fit_older(self, observations):
        observations = np.asarray(observations, dtype=np.float32)
        ends = np.arange(self.window - 1, observations.shape[1], self.stride)
        means = self._older_means(observations, ends[ends + 1 >= self.history_size])
        if not means.size:
            raise ValueError("training rows must contain a complete older window")
        self.older_encoder = StageEncoder().fit(means.reshape(-1, means.shape[-1]), self.n_older)
        return self

    def summarize(self, observations):
        observations = np.asarray(observations, dtype=np.float32)
        ends, _, desc = stage_descriptors(
            observations, window=self.window, recent=self.recent, stride=self.stride,
        )
        leaves, nearby = np.moveaxis(self.encoder.nearest_pair(desc), -1, 0)
        older = np.full_like(leaves, -1)
        previous = np.full_like(leaves, -1)
        age = np.full_like(leaves, -1)
        complete = ends + 1 >= self.history_size
        if complete.any():
            older[:, complete] = self.older_encoder.encode(self._older_means(observations, ends[complete]))
        if len(ends):
            steps = np.arange(len(ends))
            changed = np.column_stack((np.zeros(len(leaves), dtype=bool), leaves[:, 1:] != leaves[:, :-1]))
            last = np.maximum.accumulate(np.where(changed, steps, 0), axis=1)
            visible = last > np.maximum(0, steps - (self.history_size - self.window) // self.stride)
            previous = np.where(visible, np.take_along_axis(leaves, np.maximum(last - 1, 0), axis=1), -1)
            age = np.where(visible, steps - last, -1)
        return StageSummaries(ends, leaves, nearby, previous, age, older)

    def latest(self, observations):
        """Align the last visible observation to the current planning origin."""
        observations = np.asarray(observations, dtype=np.float32)
        length = len(observations)
        if length < self.window:
            return None
        length = min(length, self.history_size)
        length -= (length - self.window) % self.stride
        return self.summarize(observations[None, -length:])


class StageSummaryExitReadout:
    """Estimate exit distributions by observation summary, separately from action support.

    Outcomes are destination stages, terminal, stay through the window, and unknown.
    A censored trajectory contributes unknown when it ends before the window.
    Refined summaries back off to the current leaf when evidence is sparse.
    """

    def __init__(self, n_destinations, horizons):
        self.n_destinations = n_destinations
        self.horizons = tuple(horizons)
        self.terminal = n_destinations
        self.stay = n_destinations + 1
        self.unknown = n_destinations + 2

    def outcome(self, destination, duration, event, horizon):
        return np.where(duration > horizon, self.stay,
                        np.where(event == EXIT, destination,
                                 np.where(event == TERMINAL, self.terminal,
                                          np.where((event == CENSORED) & (duration == horizon),
                                                   self.stay, self.unknown))))

    def fit(self, keys, destination, duration, event):
        self.counts = {}
        width = self.unknown + 1
        for horizon in self.horizons:
            observed = self.outcome(destination, duration, event, horizon)
            self.counts[horizon] = [
                np.bincount(key * width + observed, minlength=(int(key.max()) + 1) * width).reshape(-1, width)
                for key in keys.T
            ]
        return self

    def probabilities(self, keys, horizon, *, fields=(1, 2, 3), strength=32.0):
        tables = self.counts[horizon]

        def counts_for(field):
            table, indexes = tables[field], keys[:, field]
            valid = (indexes >= 0) & (indexes < len(table))
            return np.where(valid[:, None], table[np.where(valid, indexes, 0)], 0)

        # Smooth known outcomes while keeping unknown mass empirical.
        base = counts_for(0).astype(float)
        seen = base.sum(axis=-1) > 0
        base[seen, :self.unknown] += 0.5
        base[~seen, self.unknown] = 1.0
        base /= base.sum(axis=-1, keepdims=True)
        if not fields:
            return base
        predictions = []
        for field in fields:
            counts = counts_for(field)
            predictions.append((counts + strength * base) / (counts.sum(axis=-1, keepdims=True) + strength))
        return np.mean(predictions, axis=0)

    def with_action(self, estimate, prior, *, strength=32.0):
        """Return a shrunk estimate only when the action kernel has evidence."""
        if not estimate.episodes:
            return None
        action = np.zeros_like(prior)
        for destination, probability in estimate.destination.items():
            action[self.stay if destination == STAY else destination] = probability
        action[self.terminal] = estimate.terminal
        action[self.unknown] = estimate.unknown
        weight = estimate.episodes / (estimate.episodes + strength)
        return weight * action + (1.0 - weight) * prior
