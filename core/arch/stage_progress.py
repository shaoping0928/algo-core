"""Validate a predicted approach on subsequent executed decisions.

An approach is a forecast under replanning. It never supplies a hit, a
transition label or the return of an unexecuted action. Control of the
frozen planner requires a separate two-window review.
"""
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from math import isfinite

import numpy as np

from .stage_returns import ReturnEstimate


def deficits(bridge, demand, states):
    """Unsatisfied distances, keeping unlike units in separate columns."""
    if demand.condition is None:
        values = bridge.factor_values(states, demand=demand).astype(float)
        delta = demand.threshold - values if demand.above else values - demand.threshold
        return np.maximum(delta[:, None], 0.)
    x = bridge._condition_inputs(states)
    gaps = []
    for col, above, magnitude, threshold in demand.condition.terms:
        values = np.abs(x[:, col]) if magnitude else x[:, col]
        gaps.append(threshold - values if above else values - threshold)
    return np.maximum(np.column_stack(gaps), 0.)


def approach(initial, remaining):
    """Fraction of each initial gap closed, limited by the weakest term."""
    active = initial > 0.
    if not active.any():
        return np.zeros(len(remaining))
    fraction = 1. - (remaining[:, active] / initial[active]).max(axis=1)
    lost = (remaining[:, ~active] > 0.).any(axis=1)
    return np.where(lost, 0., np.clip(fraction, 0., 1.))


@dataclass(frozen=True)
class ProgressForecast:
    route: tuple
    demand: object
    action: int
    baseline: float
    gamma: float
    horizon: int
    initial: np.ndarray
    fraction: float
    kind: str

    @property
    def key(self):
        return self.route, self.horizon, self.gamma


class ProgressFrontier:
    """Carry eligibility through the beam, without affecting pruning or hits."""

    def __init__(self, bridge, root, gamma):
        self.bridge = bridge
        self.route = bridge.return_key()
        self.initial = deficits(bridge, bridge.demand, root)[0]
        self.gamma = gamma
        self.closed = np.zeros(1, dtype=bool)
        self.any_hit = False
        self.weight = 0.
        self.changed = False

    def advance(self, before, after, actions, values, frame, reached):
        if frame == 0:
            self.values = dict(zip(actions, map(float, values)))
        self.any_hit |= bool(reached.any())
        crossed, _ = self.bridge.predicted_crossings(before, after, frame)
        self.closed |= crossed

    def finish(self, states, horizon, stopped=None):
        self.horizon = horizon
        self.remaining = deficits(self.bridge, self.bridge.demand, states)
        self.fraction = approach(self.initial, self.remaining)
        if stopped is not None:
            self.closed |= stopped > 0
        self.fraction[self.closed] = 0.
        if not self.any_hit:
            self.weight = self.bridge.progress.price(
                self.route, horizon, self.gamma, self.bridge.min_support, self.bridge.demand_price())

    def adjustment(self, best, max_pain, sum_pain, scale, guard, risk, action_risk=None, *, risk_floor=None):
        if not self.bridge.progress.enabled or self.weight <= 0. or scale <= 0.:
            return None
        eligible = (~self.closed & (max_pain < .99) & (max_pain <= max_pain[best])
                    & (sum_pain <= sum_pain[best]))
        if guard > 0.:
            eligible &= risk - (risk.min() if risk_floor is None else risk_floor) <= guard
        if action_risk is not None:
            eligible &= action_risk <= action_risk[best]
        if not eligible[best] or not np.any(self.fraction[eligible] > self.fraction[best]):
            return None
        return scale * self.weight * np.where(eligible, self.fraction, 0.)

    def forecast(self, index, action, hit):
        if hit:
            kind = "hit_at_end" if not self.remaining[index].any() else "hit"
        elif self.any_hit or self.closed[index]:
            kind = "other"
        else:
            kind = "approach"
        return ProgressForecast(self.route, self.bridge.demand, action, self.values[action],
                                self.gamma, self.horizon, self.initial,
                                float(self.fraction[index]), kind)


@dataclass
class ProgressEvidence:
    """One high-minus-low action contrast per complete episode and route."""
    realized: ReturnEstimate = field(default_factory=ReturnEstimate)
    residual: ReturnEstimate = field(default_factory=ReturnEstimate)
    net: ReturnEstimate = field(default_factory=ReturnEstimate)

    def observe(self, by_action):
        if len(by_action) < 2:
            return
        means = np.array([np.mean(rows, axis=0) for rows in by_action.values()])
        x = means[:, 0]
        if x.max() - x.min() <= 1e-8:
            return
        delta = means[x == x.max()].mean(axis=0) - means[x == x.min()].mean(axis=0)
        for score, difference in zip((self.realized, self.residual, self.net), delta[1:]):
            score.update(float(difference))

    def price(self, minimum, ceiling):
        if self.realized.count < max(2, minimum):
            return 0.
        movement, residual, net = (e.mean - 2. * e.stderr
                                   for e in (self.realized, self.residual, self.net))
        # No exchange of higher hazard for a more predictable destination.
        return max(0., min(ceiling, residual, net)) if movement > 0. else 0.


class StageProgress:
    """Keep only pending episode data and a bounded set of route statistics."""
    def __init__(self, capacity=512):
        self.capacity = capacity
        self.evidence = OrderedDict()
        self.outcomes = defaultdict(Counter)
        self.censored = 0
        self.control = False
        self.review = self.trial = None
        self.pending = None
        self._episode = []

    @property
    def enabled(self):
        return self.control if self.trial is None else self.trial

    def refit(self):
        self.reset_episode()
        self.control = False
        self.review = self.trial = None

    def reset_episode(self):
        self.censored += sum(row[0] is not None for row in self._episode)
        self._episode.clear()
        self.pending = None

    def price(self, route, horizon, gamma, minimum, ceiling):
        score = self.evidence.get((route, horizon, gamma))
        return score.price(minimum, ceiling) if score else 0.

    def observe(self, bridge, action, after, signal, cut, done):
        forecast, self.pending = self.pending, None
        if forecast and (forecast.action != action or forecast.route != bridge.return_key()):
            forecast = None
        if forecast or self._episode:
            done = bool(done or signal.done)
            # A final reward is factual, a reset state is not evidence that a
            # previously satisfied condition remained true for another step.
            self._episode.append((forecast, None if done else np.asarray(after, float).copy(), cut,
                                  float(signal.dopamine), float(signal.pain)))
            if done:
                self._finish(bridge)
                self._episode.clear()

    def _actual(self, bridge, start, f):
        rows = self._episode[start:start + f.horizon]
        terminal = len(self._episode) - 1 - start
        end = next((i for i, row in enumerate(rows) if row[2] or i == terminal), len(rows))
        observed = [row[1] for row in rows if row[1] is not None]
        if not observed:
            return "closed", 0.
        states = np.stack(observed)
        gaps = deficits(bridge, f.demand, states)
        # A competing exit or a failed terminal can never satisfy a request
        # with the state it creates. Pre-exit features are strictly earlier.
        target = (end < len(observed) and rows[end][2] == f.demand.stage_signal
                  and rows[end][4] <= .5)
        stop = end + int(target and not f.demand.pre_exit)
        met = (gaps == 0.).all(axis=1)
        hit = np.flatnonzero(met[:stop])
        if len(hit):
            through = stop if f.demand.pre_exit else len(rows)
            held = (len(observed) == f.horizon and through > hit[0] + 1
                    and met[hit[0]:through].all())
            return ("held" if held else "hit"), 1.
        if end < len(rows):
            return "closed", 0.
        progress = float(approach(f.initial, gaps[-1:])[0])
        return ("closer" if progress > 0. else "flat"), progress

    def _finish(self, bridge):
        groups = defaultdict(lambda: defaultdict(list))
        discounts = {f.gamma for f, *_ in self._episode if f}
        returns = {gamma: (0., 0.) for gamma in discounts}
        for i in reversed(range(len(self._episode))):
            f, _, _, reward, pain = self._episode[i]
            for gamma, (value, net) in returns.items():
                returns[gamma] = reward + gamma * value, reward - pain + gamma * net
            if f is None:
                continue
            # The value head at the first predicted child includes the
            # incoming reward. Pain belongs to the independent net check.
            value, net = returns[f.gamma]
            residual = value - f.baseline
            actual, observed = self._actual(bridge, i, f)
            if not all(map(isfinite, (residual, net, observed, f.fraction))):
                continue
            row = self.outcomes[f.kind, actual]
            row.update(count=1, residual=residual, net=net)
            if f.kind == "approach":
                groups[f.key][f.action].append((f.fraction, observed, residual, net))
        for key, actions in groups.items():
            item = self.evidence.setdefault(key, ProgressEvidence())
            self.evidence.move_to_end(key)
            item.observe(actions)
            if len(self.evidence) > self.capacity:
                self.evidence.popitem(last=False)

    def diagnostics(self):
        return dict(control=self.control, censored=self.censored,
                    outcomes=[dict(predicted=k, actual=y, count=c["count"],
                                   residual=c["residual"] / c["count"], net=c["net"] / c["count"])
                              for (k, y), c in self.outcomes.items()],
                    routes=[dict(route=tuple(key[0]), horizon=key[1], gamma=key[2],
                                 episodes=v.realized.count, realized=v.realized.mean,
                                 residual=v.residual.mean, net=v.net.mean,
                                 stderr=v.residual.stderr if v.residual.count >= 2 else None)
                            for key, v in self.evidence.items()])
