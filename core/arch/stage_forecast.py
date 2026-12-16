"""Prequential, read-only comparisons of stage forecasts on committed experience.

An open-loop forecast stops earning evidence on the first action mismatch.
The separate policy forecast conditions on the first action only. Neither
forecast changes the rollout, the value model or the selected action.
"""
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from math import isfinite

import numpy as np

from .rule_features import RuleFeatureConfig, RuleFeatures


@dataclass(frozen=True)
class StageForecastConfig:
    horizons: tuple[int, ...] = (1, 2, 4, 8, 12)
    frames: int = 32
    neighbors: int = 3
    radius: float = 1.
    min_episodes: int = 2
    capacity: int = 512
    feature_search: RuleFeatureConfig | None = None

    def __post_init__(self):
        if not isinstance(self.horizons, tuple) or not self.horizons:
            raise ValueError("expected a nonempty tuple of horizons")
        for n in (*self.horizons, self.frames, self.neighbors, self.min_episodes, self.capacity):
            if type(n) is not int or n < 1:
                raise ValueError("positive integer budgets required")
        if tuple(sorted(set(self.horizons))) != self.horizons:
            raise ValueError("horizons must be strictly increasing")
        if not isfinite(self.radius) or self.radius <= 0:
            raise ValueError("positive finite radius required")


def distances(history, query):
    """RMS distance in historical standard deviations. Never fit on the query.

    A constant historical coordinate can only match exactly. Constant matches
    do not dilute the distance of the remaining coordinates.
    """
    x = np.asarray(history, dtype=float)
    q = np.asarray(query, dtype=float)
    if not len(x):
        return np.empty(0)
    scale = x.std(axis=0)
    varying = np.ptp(x, axis=0) > 0
    if np.any(x[0, ~varying] != q[~varying]):
        return np.full(len(x), np.inf)
    if not varying.any():
        return np.zeros(len(x))
    z = (x[:, varying] - q[varying]) / scale[varying]
    return np.sqrt(np.mean(z*z, axis=1))


def _margin(bridge, demand, rows):
    if demand.condition is not None:
        return demand.condition.margin(bridge._condition_inputs(rows))
    values = bridge.factor_values(rows, demand=demand)
    if values is None:
        raise ValueError("stage condition references an unavailable coordinate")
    return (values - demand.threshold) * (1 if demand.above else -1)


def _targets(start, path):
    """First change of side, endpoint and uninterrupted hold after first attainment."""
    initial = start >= 0
    changes = np.flatnonzero((path >= 0) != initial)
    attained = np.flatnonzero(path >= 0)
    held = bool(initial or len(attained)) and bool(np.all(path[0 if initial else attained[0]:] >= 0))
    return dict(change=float(path[-1] - start), met=float(path[-1] >= 0),
                flip=int(changes[0] + 1) if len(changes) else 0, held=float(held))


def _distribution(labels):
    return {k: v / len(labels) for k, v in Counter(labels).items()}


def _binary(prob):
    return {False: 1. - prob, True: prob}


def _loss(pred, truth):
    if isinstance(pred, dict):
        return sum(v*v for v in pred.values()) + 1 - 2 * pred.get(truth, 0.)
    return (pred - truth) ** 2


@dataclass
class _Forecast:
    episode: int
    step: int
    route: object
    demand: object
    controls: tuple
    initial: float
    forecasts: dict
    features: dict = field(default_factory=dict)
    observed: list = field(default_factory=list)
    aligned: bool = True


class StageForecasts:
    """Only closed episodes update the decision to trust a retrieval rule."""
    def __init__(self, config):
        self.config = config
        self.path = ()
        self.pending = []
        self.exit = None
        self.counts = Counter()
        self.scores = defaultdict(Counter)
        self.evidence = OrderedDict()
        self._episode = defaultdict(Counter)
        self.examples = deque(maxlen=16)
        self.exit_examples = deque(maxlen=32)
        self.version = 0
        self.collecting = False
        self.selector = (RuleFeatures(config.feature_search, config.neighbors, config.radius,
                                      config.min_episodes) if config.feature_search else None)
        self.exit_trial = None

    def _nearest(self, eligible, distance):
        ranked = sorted((distance[i], i) for i in eligible if distance[i] <= self.config.radius)
        # Tied candidates at the budget boundary cannot be disambiguated by age.
        k = self.config.neighbors
        if len(ranked) > k and ranked[k-1][0] == ranked[k][0]:
            return ()
        return tuple(i for _, i in ranked[:k])

    def _score(self, mode, h, target, route, base, near, truth, sources, anchor):
        name = (mode, h, target)
        key = (route, *name)
        stats = self.scores[name]
        baseline = _loss(base, truth)
        stats["n"] += 1
        stats["base"] += baseline
        if near is None:
            return
        gain = baseline - _loss(near, truth)
        stats["covered"] += 1
        stats["gain"] += gain
        stats["better"] += int(gain > 0)
        stats["worse"] += int(gain < 0)
        # The admission decision was fixed before this episode. Repeated
        # frames in a single episode cannot validate each other.
        history = self.evidence.get(key)
        active = bool(history and history["votes"] >= self.config.min_episodes
                      and history["gain"] > 0)
        if active:
            stats["adopted"] += 1
            stats["validated_gain"] += gain
        trial = self._episode[key]
        trial["n"] += 1
        trial["gain"] += gain
        if gain and target != "change":
            self.examples.append(dict(anchor=anchor, sources=sources, mode=mode, h=h,
                                      target=target, base=base, near=near, actual=truth,
                                      active=active))

    def _stage(self, tree, bridge, step, before, episode):
        """One prediction at passage entry, even if there is no active demand."""
        if step and tree.frames[-1].cut is None:
            return
        source = bridge._current_stage
        prior = bridge.exit_distribution(source, before)
        if not prior:
            return
        schema = bridge.cut_schema()
        candidates = []
        for p in reversed(tree.passages):
            if p.episode != episode or p.first < len(tree.frames) - self.config.frames:
                break
            if p.schema == schema and p.source == source and p.end == "cut":
                candidates.append(p)
        ids = self._nearest(range(len(candidates)), distances(
            [tree.frames[p.first].before for p in candidates], before))
        sources = tuple(candidates[i].first for i in ids)
        near = _distribution([candidates[i].target for i in ids]) if ids else None
        latest = candidates[0].target if candidates else None
        self.exit = ((schema, source, self.version), prior, near, sources, (episode, step), latest)
        if self.selector:
            past = candidates[::-1]
            self.exit_trial = self.selector.issue(
                ("stage", 0, (schema, source, self.version)), (episode, step),
                [f"x{i}" for i in range(len(before))],
                np.asarray([tree.frames[p.first].before for p in past] + [before]),
                list(range(len(past))), [p.target for p in past],
                [p.first for p in past], prior, near)

    def issue(self, tree, bridge, episode, step, before, action):
        """Called before stepping the environment. No pending object retains the tree."""
        path, self.path = self.path, ()
        view = tree.latest(episode)
        if step != (view.whole.stop - view.whole.first if view else 0) or (
                view and (view.whole.end or tuple(before) != view.after)):
            raise ValueError("forecast must use the current committed prefix")
        self._stage(tree, bridge, step, before, episode)
        d = bridge.demand
        if d is None or not path or path[0][0] != action:
            return
        horizons = [h for h in self.config.horizons if h <= len(path)]
        if not horizons:
            return
        path = path[:horizons[-1]]
        controls = tuple(a for a, _, _ in path)
        addresses = view.addresses(self.config.frames, include_previous=True) if view else ()
        frames = [tree.frames[i] for i in addresses]
        x = np.asarray([f.before for f in frames] + [before])
        margins = _margin(bridge, d, x)
        initial = float(margins[-1])
        plan = _margin(bridge, d, np.asarray([s[:len(before)] for _, s, _ in path]))
        # A source needs a visible preceding frame for the direction feature.
        dist = np.full(len(frames), np.inf)
        if self.selector:
            cache = {}
            names = [f"x{i}" for i in range(len(before))] + ["margin", "delta"]
            margin_dist = np.full(len(frames), np.inf)
        if self.selector or len(frames) >= 2:
            features = np.column_stack((x[1:], margins[1:], np.diff(margins)))
        if len(frames) >= 2:
            dist[1:] = distances(features[:-1], features[-1])
            if self.selector:
                margin_dist[1:] = distances(features[:-1, -2:], features[-1, -2:])
        starts = [i for i, f in enumerate(frames) if f.action == action
                  and i > 0 and (margins[i] >= 0) == (initial >= 0)
                  and (self.selector or dist[i] <= self.config.radius)]
        past_actions = tuple(f.action for f in frames)
        forecasts = {}
        trials = {}
        route = bridge.return_key(d)
        for h in horizons:
            base = _targets(initial, plan[:h])
            complete = [j for j in starts if j + h <= len(frames)]
            for mode in ("fixed", "policy"):
                indices = complete if mode == "policy" else [
                    j for j in complete if past_actions[j:j+h] == controls[:h]]
                ids = self._nearest(indices, dist)
                samples = [_targets(margins[j], margins[j+1:j+h+1]) for j in ids]
                near = {}
                if samples:
                    for key in base:
                        values = [s[key] for s in samples]
                        near[key] = (_distribution(values) if key == "flip"
                                     else sum(values) / len(values))
                forecasts[mode, h] = base, near, tuple(addresses[j] for j in ids)
                if self.selector and h in self.config.feature_search.horizons:
                    mids = self._nearest(indices, margin_dist)
                    md = _distribution([bool(margins[j+h] >= 0) for j in mids]) if mids else None
                    scope = route if mode == "fixed" else (self.version, route)
                    trials[mode, h] = self.selector.issue(
                        (mode, h, scope), (episode, step), names, features, [j-1 for j in indices],
                        [bool(margins[j+h] >= 0) for j in indices],
                        [addresses[j] for j in indices], _binary(base["met"]),
                        _binary(near["met"]) if near else None, md, distance_cache=cache)
        self.pending.append(_Forecast(episode, step, route, d, controls, initial, forecasts, trials))
        self.counts["issued"] += 1

    def observe(self, tree, bridge):
        """Consume exactly one real commit, including when no new plan was issued."""
        f = tree.frames[-1]
        if any(f.episode != p.episode or f.step != p.step + len(p.observed) for p in self.pending):
            raise ValueError("non-contiguous forecast settlement")
        if self.exit and (f.cut is not None or f.done):
            route, base, near, sources, anchor, latest = self.exit
            actual = f.cut if f.cut is not None else "terminal"
            self._score("stage", 0, "exit", route, base, near, actual, sources, anchor)
            if self.exit_trial is not None:
                self.selector.settle(self.exit_trial, actual)
                self.exit_trial = None
            if near is not None:
                self.exit_examples.append(dict(
                    anchor=anchor, stop=f.step, source=route[1], sources=sources,
                    base=base, near=near, recent=latest, actual=actual))
                stats = self.scores["stage", 0, "exit"]
                stats["vs_recent"] += _loss({latest: 1.}, actual) - _loss(near, actual)
            self.exit = None
        remaining = []
        for p in self.pending:
            k = len(p.observed)
            p.aligned &= f.action == p.controls[k]
            p.observed.append(float(_margin(bridge, p.demand, np.asarray([f.after]))[0]))
            h = k + 1
            if ("fixed", h) in p.forecasts:
                actual = _targets(p.initial, np.asarray(p.observed))
                for mode in ("fixed", "policy"):
                    if mode == "fixed" and not p.aligned:
                        self.counts["diverged"] += 1
                        continue
                    base, near, sources = p.forecasts[mode, h]
                    if (mode, h) in p.features:
                        self.selector.settle(p.features[mode, h], bool(actual["met"]))
                    route = p.route if mode == "fixed" else (self.version, p.route)
                    for target, truth in actual.items():
                        pred = {base[target]: 1.} if target == "flip" else base[target]
                        self._score(mode, h, target, route, pred, near.get(target), truth,
                                    sources, (p.episode, p.step))
            if h < len(p.controls):
                remaining.append(p)
        self.pending = remaining

    def close(self, *, commit=True):
        """A cutoff supplies no missing labels. Only settled trials can vote."""
        self.counts["censored"] += sum(
            h > len(p.observed) for p in self.pending for mode, h in p.forecasts if mode == "fixed")
        self.counts["exit_censored"] += int(self.exit is not None)
        if commit:
            for key, trial in self._episode.items():
                entry = self.evidence.setdefault(key, Counter())
                entry["gain"] += trial["gain"] / trial["n"]
                entry["votes"] += int(trial["gain"] > 0) - int(trial["gain"] < 0)
                self.evidence.move_to_end(key)
            while len(self.evidence) > self.config.capacity:
                self.evidence.popitem(last=False)
        self._episode.clear()
        if self.selector:
            self.selector.close(commit)
        self.exit_trial = None
        self.path = ()
        self.exit = None
        self.pending.clear()
