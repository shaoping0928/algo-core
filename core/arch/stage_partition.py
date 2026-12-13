"""Compare frozen stage partitions on the same subsequent real transitions."""
from collections import defaultdict
from copy import copy
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Partition:
    schema: str
    width: int
    gap: int
    admitted: dict
    cuts: tuple
    jumps: np.ndarray
    regime: tuple | None
    projection: np.ndarray | None

    @classmethod
    def capture(cls, b):
        regime = b._regime_pred if any(k.startswith("regime_") for k in b.admitted) else None
        return cls(b.cut_schema(), b._obs_dim, b.min_cut_gap, dict(b.admitted),
                   b.cuts, b._jump_thresholds.copy(), regime,
                   None if b._lead_proj is None else b._lead_proj.copy())

    def needs_projection(self):
        return self.regime is not None and self.regime[0] >= self.width

    def install(self, b):
        # Freeze the coordinates that define the boundary, not unrelated
        # projected columns used to generate new conditional rules.
        b.admitted, b.cuts = dict(self.admitted), self.cuts
        b._regime_pred = self.regime
        b._jump_thresholds = b._jump_thresholds.copy()
        for i in range(self.width):
            if f"jump_{i}" in self.admitted:
                b._jump_thresholds[i] = self.jumps[i]
        if self.needs_projection():
            j = self.regime[0] - self.width
            b._lead_proj = (self.projection if b._lead_proj is None else b._lead_proj).copy()
            b._lead_proj[:, j] = self.projection[:, j]
        if b.cut_schema() != self.schema:
            raise ValueError("stage partition did not restore its original definition")

    def labels(self, bridge, rows):
        detector = copy(bridge)
        self.install(detector)
        source, last, episode = "start", None, None
        labels = []
        for r in rows:
            if r.episode != episode:
                source, last, episode = "start", None, r.episode
            # A crossing on this transition can affect only later predictions.
            labels.append((int(r.action), source))
            tags = detector._detect_signals(r.obs, r.next_obs, r.signal)
            hits = detector._gate_cut_signals(tags, r.step, last)
            if hits:
                source, last = hits[0], r.step
        return labels


def samples(grouped, after=None):
    result = []
    for ep in sorted(grouped):
        if after is not None and ep <= after:
            continue
        rows = sorted(grouped[ep], key=lambda r: r.step)
        # A replay head missing its opening frames has an unknown stage.
        if any(r.step != i for i, r in enumerate(rows)):
            continue
        for row in rows:
            if row.signal.done:
                break
            result.append(row)
    return result


def delta(rows):
    return np.asarray([np.asarray(r.next_obs, float) - r.obs for r in rows])


def corrections(keys, residual, minimum):
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    return {key: residual[ix].sum(axis=0) / (len(ix) + minimum)
            for key, ix in groups.items() if len(ix) >= minimum}


class StagePartitionMemory:
    """Hold a detector fixed while a challenger waits for out-of-fit evidence."""
    def __init__(self):
        self.live = self.candidate = None
        self.last_episode = None
        self.forecasts = None
        self.report = {}
        self._reset_evidence()

    def _reset_evidence(self):
        self._episodes = []
        self._squared = 0.
        self._samples = 0

    def _train(self, bridge, rows):
        if self.candidate is None or len(rows) < bridge.min_support:
            return None
        y = delta(rows)
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[int(row.action)].append(i)
        means = {a: y[ix].mean(axis=0) for a, ix in groups.items()}
        error = y - np.stack([means[int(r.action)] for r in rows])
        scale = error.std(axis=0)
        varying = scale > 1e-8
        if not varying.any():
            return None
        scale = np.where(varying, scale, np.inf)
        fits = [corrections(p.labels(bridge, rows), error / scale, bridge.min_support)
                for p in (self.live, self.candidate)]
        return means, scale, fits

    def _compare(self, bridge, rows):
        if self.forecasts is None:
            return "no_trial"
        means, scale, fits = self.forecasts
        # Unseen actions cannot be scored, but their physical transitions
        # can cross a boundary and determine the next scored source.
        history = rows
        scored = [i for i, r in enumerate(history) if r.action in means]
        rows = [history[i] for i in scored]
        if not rows:
            return "insufficient"
        y = (delta(rows) - np.stack([means[r.action] for r in rows])) / scale
        # A nearly constant training coordinate may start moving. Cap its
        # influence using the common action-only error on this batch. This
        # rescales the paired loss only; neither forecast sees these outcomes.
        self._squared = self._squared + (y * y).sum(axis=0)
        self._samples += len(rows)
        weight = 1. / np.maximum(1., self._squared / self._samples)
        gains = []
        for model, partition in zip(fits, (self.live, self.candidate)):
            labels = partition.labels(bridge, history)
            diff = y.copy()
            for i, j in enumerate(scored):
                key = labels[j]
                if key in model:
                    diff[i] -= model[key]
            gains.append(y * y - diff * diff)
        # Adjacent steps are correlated. Compare paired mean reductions in
        # standardized squared error per episode, not independent frame votes.
        starts = np.flatnonzero(np.r_[True, np.diff([r.episode for r in rows]) != 0])
        counts = np.diff(np.r_[starts, len(rows)])
        # Keep per-coordinate statistics only until this frozen pair can be
        # judged. A single long episode is still just one paired observation.
        by_episode = np.add.reduceat(np.stack(gains, axis=1), starts, axis=0)
        self._episodes.extend(by_episode / counts[:, None, None])
        left, right = (np.stack(self._episodes) @ weight).T
        gap = right - left
        self.report.update(samples=self._samples, episodes=len(left),
                           live_gain=float(left.mean()), candidate_gain=float(right.mean()))
        if len(left) < 2 or self._samples < bridge.min_support:
            return "insufficient"
        se = float(gap.std(ddof=1) / np.sqrt(len(gap)))
        self.report["paired_se"] = se
        if right.mean() > 0. and gap.mean() > max(se, 1e-12):
            self.live = self.candidate
            return "promoted"
        return "retained"

    def update(self, bridge, grouped):
        proposed = Partition.capture(bridge)
        self.report = dict(proposed=proposed.schema,
                           incumbent=self.live.schema if self.live else None,
                           tested=self.candidate.schema if self.candidate else None)
        if (self.live is None or proposed.width != self.live.width
                or proposed.gap != self.live.gap):
            self.live = proposed
            status = "initialized"
        else:
            status = self._compare(bridge, samples(grouped, self.last_episode))
        self.last_episode = max(grouped)
        # Neither the challenger nor its forecasts may be refitted on evidence
        # that is still being accumulated for the comparison.
        pending = status == "insufficient" and self.forecasts is not None
        if not pending:
            self._reset_evidence()
            self.candidate = proposed if proposed.schema != self.live.schema else None
        self.live.install(bridge)
        if not pending:
            self.forecasts = self._train(bridge, samples(grouped))
        self.report.update(status=status, selected=self.live.schema)
        return self.live.schema != proposed.schema
