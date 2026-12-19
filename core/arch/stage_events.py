"""Concurrent motion and event partitions of one factual transition stream.

The active planner keeps its own cut, value and credit. These views compete
only on predicting the same future observations on later episodes.
"""
from dataclasses import dataclass

import numpy as np

from .stage_entry import ExitSplit, _splits
from .stage_memory import Trajectory, admit_signals, build_passage_memory
from .stage_partition import intact_episodes
from .stage_trends import StageTrends
from .stage_outcomes import OutcomeModel


OUTCOMES = ("quiet", "terminal", "event")
VIEWS = ("motion", "event")


def _detector(bridge, regime, jumps):
    # A fresh detector must not point back to this learner, its graph or its
    # credit tables. Only the fitted observation coordinates are needed.
    from .stage_bridge import StageBridge
    b = StageBridge(min_cut_gap=bridge.min_cut_gap)
    b._obs_dim = b._ext_dim = bridge._obs_dim
    b._regime_pred = regime
    if regime and regime[0] >= b._obs_dim:
        b._lead_proj = bridge._lead_proj.copy()
    if jumps:
        b._jump_thresholds = bridge._jump_thresholds.copy()
    return b


def _proposals(bridge, episodes, regime, drift=()):
    """Require nonterminal evidence on both sides of a split by episode."""
    if len(episodes) < 2:
        return {}
    detector = _detector(bridge, regime, True)
    ids = tuple(range(bridge._obs_dim))
    visible = tuple(i for i in ids if i not in drift)
    if not visible:
        return {}
    paths = detector._build_trajectories(episodes, ids)
    # A terminal reset can be a large displacement. It is its own outcome.
    paths = tuple(Trajectory(t.steps[:-1] if t.steps[-1].role == "terminal" else t.steps)
                  for t in paths)
    cut = max(1, int(.7 * len(paths)))
    cuts = admit_signals(paths[:cut], paths[cut:], visible, min_separation=bridge.min_separation)
    proposals = {}
    for name, prefix in (("motion", "regime_"), ("event", "jump_")):
        selected = tuple(c for c in cuts if c.key_signal.startswith(prefix) and c.admitted
                         and min(c.train_separation, c.holdout_separation) > 0.)
        if selected:
            b = _detector(bridge, regime if name == "motion" else None, name == "event")
            b.cuts = selected
            b.admitted = {"done": 1., **{c.key_signal: c.holdout_separation for c in selected}}
            proposals[name] = b
    return proposals


@dataclass
class _Cursor:
    source: str = "start"
    entry: np.ndarray | None = None
    previous: np.ndarray | None = None
    last: int | None = None

    def columns(self, x, names):
        # x is a block within one passage. Its last row is never used to
        # summarize that passage until the cut has actually occurred.
        movement = x - (self.entry if self.entry is not None else x[0])
        previous = np.zeros_like(x) if self.previous is None else np.broadcast_to(self.previous, x.shape)
        source = np.broadcast_to([self.source == name for name in names], (len(x), len(names)))
        return np.column_stack((x, movement, previous, source))

    def advance(self, detector, step, before, after, signal):
        if self.entry is None:
            self.entry = before.copy()
        hits = detector._gate_cut_signals(detector._detect_signals(before, after, signal),
                                          step, self.last)
        if hits:
            self.previous = before - self.entry
            self.source, self.entry, self.last = hits[0], after.copy(), step


def _sources(detector):
    return sorted(set(detector.admitted) - {"done"})


@dataclass
class _Batch:
    columns: dict
    episodes: np.ndarray
    remaining: np.ndarray
    outcome: np.ndarray
    first: np.ndarray

    def targets(self, horizon):
        # remaining includes the transition about to be taken. A known
        # event or terminal settles early. An open short tail stays unknown.
        y = np.where(self.remaining <= horizon, self.outcome, 0)
        y[(self.outcome < 0) & (self.remaining >= horizon)] = 0
        return y


def _batch(views, episodes):
    """Compile prefix columns from real frame spans, not from their future medians."""
    episodes = dict(sorted(episodes.items()))
    ids = tuple(range(views["event"]._obs_dim))
    lengths = [len(rows) for rows in episodes.values()]
    offsets = np.cumsum([0, *lengths])
    ep = np.repeat(list(episodes), lengths)
    x = np.stack([r.obs for rows in episodes.values() for r in rows]).astype(float)
    columns = {"current": x}
    remaining = np.repeat(offsets[1:], lengths) - np.arange(len(x))
    outcome = np.full(len(x), -1, dtype=int)
    first = np.zeros(len(x), dtype=bool)
    memories = {}
    for name, detector in views.items():
        paths = detector._gated_trajectories(detector._build_trajectories(episodes, ids))
        memory = build_passage_memory(paths, detector.admitted, ids)
        memories[name] = memory
        names = _sources(detector)
        features = np.empty((len(x), 3*len(ids) + len(names)))
        columns[name] = features
        segments = iter(memory.segments)
        segment = next(segments, None)
        for i, (start, stop) in enumerate(zip(offsets, offsets[1:])):
            cursor = _Cursor()
            pos = start
            while pos < stop:
                closed = segment is not None and segment.trajectory_index == i
                end = start + segment.stop if closed else stop
                features[pos:end] = cursor.columns(x[pos:end], names)
                if name == "event":
                    first[pos:end] = cursor.source == "start"
                    if closed:
                        remaining[pos:end] = end - np.arange(pos, end)
                        outcome[pos:end] = 1 if segment.key_signal == "done" else 2
                if not closed:
                    break
                cursor = _Cursor(segment.key_signal, previous=np.asarray(segment.displacement))
                segment = next(segments, None)
                pos = end
    return _Batch(columns, ep, remaining, outcome, first), memories


def _feature(rule, detector, width):
    if rule.column < 0:
        return "prior"
    block, col = divmod(rule.column, width)
    if block < 3:
        return ("x", "change", "previous_change")[block] + str(col)
    return "source=" + _sources(detector)[rule.column - 3*width]


def _scores(models, columns):
    return {name: rule.rates[rule.branch(columns.get(name, columns["current"]))]
            for name, rule in models.items()}


def _review(models, batch, horizon):
    target = batch.targets(horizon)
    valid = target >= 0
    y = np.eye(len(OUTCOMES))[target[valid]]
    predictions = _scores(models, batch.columns)
    losses = {name: (p[valid]-y)**2 for name, p in predictions.items()}
    rows = []
    episodes, starts, sizes = np.unique(batch.episodes[valid], return_index=True, return_counts=True)
    first = batch.first[valid]
    for ep, start, size in zip(episodes, starts, sizes):
        section = slice(start, start+size)
        before = first[section]
        scores = {name: error[section].mean(axis=0).tolist() for name, error in losses.items()}
        initial = {name: float(error[section][before, 2].mean()) for name, error in losses.items()
                   if before.any()}
        rows.append(dict(episode=int(ep), count=int(size), counts=y[section].sum(axis=0).astype(int).tolist(),
                         scores=scores, first_count=int(before.sum()), first_event=initial))
    return dict(samples=int(valid.sum()), censored=int((~valid).sum()), episodes=rows,
                positive_episodes=sum(r["counts"][2] > 0 for r in rows))


@dataclass
class EventTrial:
    """Both views and their shared targets are fixed for an entire trial."""
    views: dict
    models: dict
    memories: dict
    training: dict
    through: int

    @classmethod
    def fit(cls, views, episodes, horizons, minimum, drift=()):
        batch, memories = _batch(views, episodes)
        models, training = {}, {}
        width = views["event"]._obs_dim
        for h in horizons:
            target = batch.targets(h)
            valid = target >= 0
            if not valid.any():
                continue
            y = np.eye(len(OUTCOMES))[target[valid]]
            rules = {"prior": ExitSplit(-1, 0., y.mean(axis=0, keepdims=True))}
            for name, x in batch.columns.items():
                visible = x[valid]
                for col in drift:
                    for offset in ((0,) if name == "current" else (0, width, 2*width)):
                        visible[:, col+offset] = 0.
                rules[name], = _splits(visible, y, (x.shape[1],), minimum)
            models[h] = rules
            training[h] = dict(samples=len(y), counts=y.sum(axis=0).astype(int).tolist(),
                               positive_episodes=len(np.unique(batch.episodes[target == 2])),
                               features={name: dict(feature=_feature(rule, views.get(name), width),
                                                    threshold=rule.threshold, rates=rule.rates.tolist())
                                         for name, rule in rules.items()})
        return cls(dict(views), models, memories, training, max(episodes))

    def review(self, grouped):
        """Read-only evaluation, including on independently collected worlds."""
        episodes = intact_episodes(grouped, self.through)
        if not episodes:
            return None
        batch, _ = _batch(self.views, episodes)
        return dict(schemas={name: b.cut_schema() for name, b in self.views.items()},
                    episodes=len(episodes), events=int(np.sum((batch.remaining == 1) & (batch.outcome == 2))),
                    horizons={h: _review(models, batch, h) for h, models in self.models.items()})


class StageEventMemory:
    """Retain the two latest admissible views separately from control credit."""

    def __init__(self, horizons):
        if (not isinstance(horizons, tuple) or not horizons or
                any(type(h) is not int or h < 1 for h in horizons) or
                tuple(sorted(set(horizons))) != horizons):
            raise ValueError("event horizons must be strictly increasing positive integers")
        self.horizons = horizons
        self.reset()

    def reset(self):
        self.views = {}
        self._excluded = set()
        self.outcomes = {}
        self.trends = StageTrends(self.horizons)
        self.last_episode = self.trial = None
        self.report = {}
        self.begin_episode()

    def begin_episode(self):
        self.cursors = {name: _Cursor() for name in self.views}
        self.trends.begin_episode()

    def update(self, bridge, grouped, regime, concepts=None, *, drift=(), corroborated=()):
        if self.last_episode is not None and max(grouped) <= self.last_episode:
            return
        episodes = intact_episodes(grouped)
        layout = (bridge._obs_dim, bridge.min_cut_gap)
        # Even a single linear fragment is masked for new fits. Require
        # corroboration before revoking a previously validated partition.
        revoke = bool(set(corroborated) - self._excluded)
        if self.last_episode is not None and (self.layout != layout or revoke):
            watermark = self.last_episode
            self.reset()
            self.last_episode = watermark
        if self.last_episode is None or revoke:
            self._excluded = set(drift)
        else:
            self._excluded.intersection_update(drift)
        self.layout = layout
        fresh = {k: rows for k, rows in episodes.items()
                 if self.last_episode is None or k > self.last_episode}
        review = self.trial.review(fresh) if self.trial and fresh else None
        outcomes = {h: model.review(fresh) for h, model in self.outcomes.items()} if fresh else {}
        self.last_episode = max(grouped)
        if fresh:
            self.trends.update(episodes, fresh, concepts, bridge.min_support, drift=drift)
            previous = self.outcomes
            self.outcomes = {}
            for h in self.horizons:
                model = OutcomeModel.fit(episodes, h, self.trends.live.get(h), bridge.min_support)
                if model is not None:
                    self.outcomes[h] = model
                elif h in previous and previous[h].partition is self.trends.live.get(h):
                    self.outcomes[h] = previous[h]
            views = {**self.views, **_proposals(bridge, episodes, regime, drift)}
            if all(name in views for name in VIEWS):
                new = EventTrial.fit(views, episodes, self.horizons, bridge.min_support, drift)
                # A clipped window cannot disprove a longer-horizon model.
                # Do not attach an old readout to different cut definitions.
                missing = self.trial.models.keys() - new.models.keys() if self.trial else set()
                if missing and any(views[k].cut_schema() != self.views[k].cut_schema() for k in VIEWS):
                    views, new = self.views, self.trial
                else:
                    for h in missing:
                        new.models[h] = self.trial.models[h]
                        new.training[h] = self.trial.training[h]
                self.trial = new
            self.views = views
        self.begin_episode()
        self.report = dict(through=self.last_episode, review=review, outcomes=OUTCOMES,
                           outcome_review=outcomes,
                           trends=self.trends.report if fresh else {},
                           views={name: dict(schema=b.cut_schema(), signals=_sources(b))
                                  for name, b in self.views.items()},
                           training=self.trial.training if self.trial else {})

    def preview(self, observation, actions):
        """Read all stage views at the same root, without advancing any cursor."""
        trends = self.trends.forecast(observation)
        return dict(events=self.forecast(observation), through=self.last_episode,
                    outcomes={h: m.preview(trends.get(h), actions) for h, m in self.outcomes.items()})

    def forecast(self, observation):
        """Return fresh probability vectors in OUTCOMES order before the next action."""
        if self.trial is None:
            return {}
        x = np.asarray(observation, float).reshape(1, -1)
        columns = {"current": x}
        for name, detector in self.trial.views.items():
            columns[name] = self.cursors[name].columns(x, _sources(detector))
        return {h: {k: v[0].copy() for k, v in _scores(rules, columns).items()}
                for h, rules in self.trial.models.items()}

    def advance(self, step, before, after, signal):
        if self.trends.live:
            self.trends.advance(before, after)
        if self.trial is not None:
            for name, b in self.trial.views.items():
                self.cursors[name].advance(b, step, np.asarray(before, float), np.asarray(after, float), signal)
