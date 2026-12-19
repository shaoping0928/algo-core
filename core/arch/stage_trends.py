"""Sustained changes of predictive features, independent of reward and control."""
from dataclasses import dataclass, field

import numpy as np

from .conditional_transition import observable_concepts
from .predictive_stages import Split, _fit_map, prediction_plane
from .stage_entry import ExitSplit, _splits
from .stage_memory import StageStep, Trajectory, build_passage_memory
from .stage_partition import intact_episodes


def _inputs(x, previous, graph):
    change = x - previous
    parts = [x, change, x * change]
    if graph is not None:
        parts.append(graph.columns(x))
    return np.column_stack(parts)


@dataclass
class TrendCursor:
    """Cross only after two consecutive observations beyond the opposite band."""
    side: int | None = None
    pending: bool = False

    def observe(self, split, score):
        if self.side is None:
            self.side = int(score > split.threshold)
        else:
            opposite = (score < split.threshold - split.band if self.side else
                        score > split.threshold + split.band)
            if opposite and self.pending:
                self.side = 1 - self.side
                self.pending = False
            else:
                self.pending = bool(opposite)
        return self.side


@dataclass
class _Stream:
    x: np.ndarray
    prior: np.ndarray
    offsets: np.ndarray
    terminal: np.ndarray
    after: np.ndarray

    @classmethod
    def read(cls, episodes):
        rows = [r for ep in episodes.values() for r in ep]
        x = np.stack([r.obs for r in rows]).astype(float)
        prior = np.roll(x, 1, axis=0)
        offsets = np.cumsum([0] + [len(ep) for ep in episodes.values()])
        prior[offsets[:-1]] = x[offsets[:-1]]
        return cls(x, prior, offsets, np.array([r.signal.done for r in rows], bool),
                   np.stack([r.next_obs for r in rows]).astype(float))

    def targets(self, h):
        # No coordinate from a terminal reset, no stitching of adjacent episodes.
        lengths = np.diff(self.offsets)
        end = np.repeat(self.offsets[1:], lengths)
        i = np.flatnonzero(np.arange(len(self.x)) + h <= end)
        i = i[~self.terminal[i+h-1]]
        return i, self.after[i+h-1] - self.x[i]


@dataclass(frozen=True)
class TrendModel:
    fitted: int
    split: Split
    graph: object
    scale: np.ndarray
    mean: np.ndarray
    simple: ExitSplit
    instantaneous: np.ndarray
    changes: np.ndarray

    def path(self, stream):
        scores = _inputs(stream.x, stream.prior, self.graph) @ self.split.axis
        return _sides(scores, self.split, stream.offsets)

    def describe(self):
        return dict(fitted=self.fitted, threshold=self.split.threshold, band=self.split.band,
                    coefficients=self.split.axis.tolist(), simple_column=self.simple.column,
                    simple_threshold=self.simple.threshold, changes=self.changes.tolist(),
                    instantaneous=self.instantaneous.tolist(),
                    concepts=self.graph.snapshot(self.graph.roots) if self.graph else None)


def _sides(scores, split, offsets):
    sides = np.empty(len(scores), dtype=int)
    for start, stop in zip(offsets, offsets[1:]):
        cursor = TrendCursor()
        for j in range(start, stop):
            sides[j] = cursor.observe(split, scores[j])
    return sides


def _fit(stream, features, graph, h, minimum, fitted):
    i, delta = stream.targets(h)
    if len(i) < 2*minimum:
        return None
    scale = delta.std(axis=0)
    scale = np.where(scale > 1e-7, scale, np.inf)
    y = delta / scale
    x = features[i]
    plane = prediction_plane(x, _fit_map(x, y, .1), minimum, .25)
    if plane is None:
        return None
    split, immediate = plane
    side = _sides(features @ split.axis, split, stream.offsets)[i]
    if min(np.bincount(side, minlength=2)) < minimum:
        return None
    # Same number of branches, but the baseline can only split one raw input.
    # Fit on standardized changes and keep forecasts in observation units.
    simple, = _splits(stream.x[i], y, (stream.x.shape[1],), minimum)
    branch = simple.branch(stream.x[i])
    simple = ExitSplit(simple.column, simple.threshold,
                       np.stack([delta[branch == a].mean(axis=0) for a in range(len(simple.rates))]))
    changes = np.stack([delta[side == k].mean(axis=0) for k in (0, 1)])
    # Distinguish a useful projection from a useful persistent partition.
    # Both get their own fitted forecasts on exactly the same positions.
    instantaneous = np.stack([delta[immediate == k].mean(axis=0) for k in (0, 1)])
    return TrendModel(fitted, split, graph, scale, delta.mean(axis=0), simple,
                      instantaneous, changes)


def _review(stream, h, model, incumbent=None, *, evidence=None, minimum=3):
    """Pair within episodes and accumulate independent episode votes only."""
    if evidence is None:
        evidence = {}
    i, delta = stream.targets(h)
    if not len(i):
        return dict(samples=0, episodes=0, fitted=model.fitted, status="insufficient")
    scores = _inputs(stream.x, stream.prior, model.graph) @ model.split.axis
    side = _sides(scores, model.split, stream.offsets)[i]
    immediate = (scores[i] > model.split.threshold).astype(int)
    branch = model.simple.branch(stream.x[i])

    def loss(prediction):
        return np.mean(((prediction - delta) / model.scale)**2, axis=1)

    candidate = loss(model.changes[side])
    gains = dict(mean=loss(model.mean)-candidate,
                 single=loss(model.simple.rates[branch])-candidate,
                 instantaneous=loss(model.instantaneous[immediate])-candidate)
    if incumbent is not None:
        gains["live"] = loss(incumbent.changes[incumbent.path(stream)[i]])-candidate
    episode = np.searchsorted(stream.offsets[1:], i, side="right")
    _, starts, sizes = np.unique(episode, return_index=True, return_counts=True)
    crossed = np.flatnonzero((np.diff(side) != 0) & (np.diff(episode) == 0))
    for name, n in (("samples", len(i)), ("episodes", len(starts)),
                    ("changed_episodes", len(np.unique(episode[crossed])))):
        evidence[name] = evidence.get(name, 0) + n
    report = dict(samples=evidence["samples"], episodes=evidence["episodes"],
                  changed_episodes=evidence["changed_episodes"], fitted=model.fitted, gains={})
    count = report["episodes"]
    better = True
    for name, values in gains.items():
        scores = np.add.reduceat(values, starts) / sizes
        total, sq = evidence.get(name, (0., 0.))
        total += float(scores.sum())
        sq += float(scores @ scores)
        evidence[name] = total, sq
        mean = total / count
        se = (max(0., sq/count - mean**2)/(count-1))**.5 if count >= 2 else None
        report["gains"][name] = dict(mean=mean, stderr=se)
        better &= se is not None and mean > max(1e-12, 2.*se)
    report["status"] = ("insufficient" if count < max(minimum, 2) else
                        "no_switch_support" if report["changed_episodes"] < 2 else
                        "promoted" if better else "retained")
    return report


def _memory(episodes, stream, model):
    """The transition that confirms a switch closes the old passage."""
    sides = model.path(stream)
    ids = tuple(range(stream.x.shape[1]))
    paths = []
    for start, rows in zip(stream.offsets, episodes.values()):
        steps = []
        for j, row in enumerate(rows):
            i = start + j
            if row.signal.done:
                tags = ("done",)
            elif j+1 < len(rows):
                tags = _cut(sides[i], sides[i+1])
            else:
                # The open tail can still confirm a boundary on its last action.
                # Reconstruct the pending side from this same prefix only.
                cursor = TrendCursor()
                before = _inputs(stream.x[start:i+1], stream.prior[start:i+1], model.graph)
                for score in before @ model.split.axis:
                    cursor.observe(model.split, score)
                final = _inputs(stream.after[i:i+1], stream.x[i:i+1], model.graph)
                tags = _cut(sides[i], cursor.observe(model.split, (final @ model.split.axis)[0]))
            steps.append(StageStep(tuple(zip(ids, stream.x[i])), tags,
                                   role="terminal" if row.signal.done else "commit",
                                   dopamine=float(row.signal.dopamine), pain=float(row.signal.pain),
                                   next_readings=tuple(zip(ids, stream.after[i])) if tags else ()))
        paths.append(Trajectory(tuple(steps), (rows[0].episode, 0)))
    return build_passage_memory(tuple(paths), {"high": 1., "low": 1., "done": 1.}, ids)


def _cut(before, after):
    if before == after:
        return ()
    return ("high",) if after else ("low",)


@dataclass
class StageTrends:
    horizons: tuple
    through: int | None = None
    minimum: int = 3
    pending: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    live: dict = field(default_factory=dict)
    live_evidence: dict = field(default_factory=dict)
    memories: dict = field(default_factory=dict)
    cursors: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)

    def _recheck(self, h, fresh, minimum):
        """A live partition can lose support even without a replacement."""
        if h not in self.live:
            return {}
        result = _review(fresh, h, self.live[h], minimum=minimum,
                         evidence=self.live_evidence.setdefault(h, {}))
        if result["status"] == "insufficient":
            return result
        del self.live_evidence[h]
        if result["status"] == "no_switch_support":
            return result
        # Silence or an ambiguous comparison is not evidence against a rule.
        worse = [key for key, stat in result["gains"].items()
                 if stat["mean"] < -max(1e-12, 2*stat["stderr"])]
        if worse:
            result.update(status="withdrawn", worse_than=worse)
            del self.live[h]
            del self.memories[h]
        else:
            result["status"] = "confirmed" if result["status"] == "promoted" else "inconclusive"
        return result

    def update(self, episodes, fresh, concepts, minimum, *, drift=()):
        self.through = max(episodes)
        self.minimum = minimum
        new = _Stream.read(fresh)
        stream = _Stream.read(episodes)
        width = stream.x.shape[1]
        graph = observable_concepts(concepts, width, excluded=drift)
        features = _inputs(stream.x, stream.prior, graph)
        # Match the bridge's clock exclusion. Zero columns give exactly zero
        # coefficients, keeping the live projection in the original layout.
        # Leave the raw single-column competitor unrestricted.
        for col in drift:
            features[:, [col, width+col, 2*width+col]] = 0.
        self.report = {}
        for h in self.horizons:
            # Do not use a promotion batch to recheck its own winner.
            recheck = self._recheck(h, new, minimum)
            trial = self.pending.get(h)
            result = {}
            if trial is not None:
                result = _review(new, h, trial, self.live.get(h),
                                 evidence=self.evidence.setdefault(h, {}), minimum=minimum)
                if result["status"] == "promoted":
                    self.live[h] = trial
                    self.live_evidence.pop(h, None)
                if result["status"] != "insufficient":
                    del self.pending[h]
                    del self.evidence[h]
            if h not in self.pending:
                proposal = _fit(stream, features, graph, h, minimum, max(episodes))
                if proposal is not None:
                    self.pending[h] = proposal
            if h in self.live:
                self.memories[h] = _memory(episodes, stream, self.live[h])
            self.report[h] = dict(review=result, recheck=recheck, excluded_drift=sorted(drift),
                                  proposed=self.pending[h].describe() if h in self.pending else None,
                                  active=self.live[h].describe() if h in self.live else None,
                                  segments=len(self.memories[h].segments) if h in self.memories else 0)

    def review(self, episodes):
        """Test the already selected models without promoting or replacing them."""
        episodes = intact_episodes(episodes, self.through)
        if not episodes or not self.live:
            return {}
        stream = _Stream.read(episodes)
        result = {}
        for h, model in self.live.items():
            item = _review(stream, h, model, minimum=self.minimum)
            item["confirmed"] = item.pop("status") == "promoted"
            result[h] = item
        return result

    def begin_episode(self):
        self.cursors = {h: TrendCursor() for h in self.live}

    def forecast(self, observation):
        """Only verified partitions expose a forecast. A read never advances a cursor."""
        x = np.asarray(observation, float).reshape(1, -1)
        result = {}
        for h, model in self.live.items():
            side = self.cursors[h].side
            if side is None:
                score = (_inputs(x, x, model.graph) @ model.split.axis)[0]
                side = int(score > model.split.threshold)
            result[h] = (side, model.changes[side].copy())
        return result

    def advance(self, before, after):
        x, z = np.asarray(before, float)[None], np.asarray(after, float)[None]
        for h, model in self.live.items():
            cursor = self.cursors[h]
            if cursor.side is None:
                cursor.observe(model.split, (_inputs(x, x, model.graph) @ model.split.axis)[0])
            cursor.observe(model.split, (_inputs(z, x, model.graph) @ model.split.axis)[0])
