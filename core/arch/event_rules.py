"""Shadow rules for observed signals, independent of the physical/world readout.

Discovery can inspect arrivals in the experience tree.  A prospective trial can
only score its pre-action forecast.  An actual-arrival replay is kept separately
to tell a poor rule from a poor forecast of its inputs.
"""
from collections import Counter, deque
from dataclasses import dataclass, field
from math import isfinite

import numpy as np

from .rule_quick_screen import band, priority


_TARGETS = ("done", "pain", "dopamine")


def _features(before, arrival, action, previous):
    """Same transform for fitted matrices and individual pending predictions."""
    return np.concatenate((np.abs(arrival), arrival, np.abs(before), before,
                           np.abs(arrival-before), arrival-before, action, previous), axis=-1)


def _feature_names(width):
    names = []
    for source in ("arrival", "before", "delta"):
        cols = [f"{source}.x{i}" for i in range(width)]
        names.extend(f"abs({c})" for c in cols)
        names.extend(cols)
    return names + ["action", "previous_action"]


@dataclass(frozen=True)
class _Test:
    col: int
    threshold: float
    above: bool

    def match(self, x):
        return (x[..., self.col] > self.threshold) == self.above

    def describe(self, names):
        return f"{names[self.col]} {'>' if self.above else '<='} {self.threshold:.10g}"


def _rate(y, prior):
    # A half observation at the source mean shrinks tiny branches without
    # introducing reward units or assuming the signal is binary.
    return float((y.sum() + .5 * prior) / (len(y) + .5))


def _splits(x, y):
    """One least-squares stump per column. Tiny leaves can propose rules."""
    order = x.argsort(axis=0, kind="stable")
    v = np.take_along_axis(x, order, axis=0)
    left = np.arange(1, len(y), dtype=float)[:, None]
    residual = (y[order] - y.mean()).cumsum(axis=0)[:-1]
    gain = residual**2 * len(y) / (left * (len(y) - left))
    gain[v[:-1] == v[1:]] = -1.
    cols = np.arange(x.shape[1])
    rows = gain.argmax(axis=0)
    for j in np.argsort(-gain[rows, cols], kind="stable"):
        i = rows[j]
        if gain[i, j] < 0:
            break
        lo, hi = v[i, j], v[i + 1, j]
        mid = .5 * lo + .5 * hi
        yield _Test(int(j), float(mid if lo <= mid < hi else lo), True)


def _guards(x, y):
    """Keep complementary thresholds, including bounds around rare residuals."""
    tests = {}
    # The mean can round exactly to the upper endpoint on nearly flat data.
    minority = y > min(y.mean(), np.nextafter(y.max(), -np.inf))
    if minority.sum() > len(y) // 2:
        minority = ~minority
    for test in _splits(x, y):
        j = test.col
        col = x[:, j]
        for above in (True, False):
            tests[_Test(j, test.threshold, above)] = None
            # A marginally weak guard can eliminate counterexamples in a pair.
            edge = col[minority].min() if above else col[minority].max()
            outside = col[col < edge] if above else col[col > edge]
            if len(outside):
                lo, hi = (outside.max(), edge) if above else (edge, outside.min())
                mid = .5 * lo + .5 * hi
                tests[_Test(j, float(mid if lo <= mid < hi else lo), above)] = None
        if len(tests) >= 128:
            break
    return list(tests)


def _refinements(x, y):
    """Rank single cuts and conjunctions on the same mixed parent branch."""
    if len(y) < 2 or np.ptp(y) == 0:
        return
    tests = _guards(x, y)
    if not tests:
        return
    masks = np.asarray([t.match(x) for t in tests], dtype=float)
    # All pairwise sufficient statistics, including one-test diagonal entries.
    count = masks @ masks.T
    delta = (masks * (y - y.mean())) @ masks.T
    valid = np.triu((count > 0) & (count < len(y)))
    gain = np.zeros_like(count)
    gain[valid] = delta[valid]**2 * len(y) / (count[valid] * (len(y) - count[valid]))
    # Keep short guards when the same facts also admit a longer description.
    choices = np.flatnonzero(gain > 0)
    choices = sorted(choices, key=lambda k: (-gain.flat[k], k // len(tests) != k % len(tests)))
    distinct = set()
    for k in choices:
        i, j = divmod(k, len(tests))
        guard = (tests[i],) if i == j else (tests[i], tests[j])
        # Preserve alternative formulas with identical evidence, but prevent
        # a pile of near-identical guards using the same inputs.
        identity = tuple(sorted(t.col for t in guard))
        if identity in distinct:
            continue
        distinct.add(identity)
        yield guard, (masks[i] * masks[j]).astype(bool), float(gain.flat[k])
        if len(distinct) >= 12:
            break


@dataclass(frozen=True)
class _Rule:
    prior: float
    root: _Test | None = None
    rates: tuple = ()
    side: bool = False
    tests: tuple = ()
    refined: tuple = ()
    quick: str = "unavailable"
    hits: tuple = ()
    contrasts: tuple = ()

    def read(self, x):
        if self.root is None:
            return self.prior, self.prior, False
        side = bool(self.root.match(x))
        single = self.rates[side]
        if not self.tests:
            return single, single, side == self.side
        if side != self.side:
            return single, single, False
        hit = all(t.match(x) for t in self.tests)
        return single, self.refined[hit], hit

    def describe(self, names):
        return dict(prior=self.prior,
                    single=self.root.describe(names) if self.root else None,
                    single_false_true=self.rates, branch=self.side,
                    refinement=" AND ".join(t.describe(names) for t in self.tests),
                    refined_false_true=self.refined, quick=self.quick,
                    discovery_hits=self.hits, discovery_contrasts=self.contrasts)


def _forecast_support(available, rejected=None):
    # A reset or a feedback-coded observation can split historical labels
    # perfectly yet never be predicted on the relevant side. Only discard
    # a cut if a repeatedly observed branch was never reproduced.
    # Missing forecasts are unknown; they cannot refute a rare condition.
    def supported(tests, parent=None):
        if available is None:
            return True
        actual, estimated = available
        observed_branch = np.logical_and.reduce([test.match(actual) for test in tests])
        predicted_branch = np.logical_and.reduce([test.match(estimated) for test in tests])
        for side in (False, True):
            here = observed_branch == side
            predicted = predicted_branch == side
            if parent is not None:
                # Off-parent observations cannot validate a negative child.
                here &= parent.match(actual)
                predicted &= parent.match(estimated)
            if here.sum() >= 2 and not (here & predicted).any():
                if rejected is not None and len(rejected) < 4:
                    rejected.append(tests if parent is None else (parent, *tests))
                return False
        return True

    return supported


def _discover(x, y, addresses, screen, observed, available=None, rejected=None):
    """Propose on recent facts. Earlier disjoint episodes only schedule trials."""
    prior = float(y.mean())
    if np.ptp(y) == 0:
        return _Rule(prior)
    supported = _forecast_support(available, rejected)
    root = next((t for t in _splits(x, y) if supported((t,))), None)
    if root is None:
        return _Rule(prior)
    branch = root.match(x)
    rates = tuple(_rate(y[branch == side], prior) for side in (False, True))
    rare = bool(branch.sum() <= len(y) // 2)
    winner = _Rule(prior, root, rates, rare,
                   hits=tuple(addresses[i] for i in np.flatnonzero(branch == rare)[:3]),
                   contrasts=tuple(addresses[i] for i in np.flatnonzero(branch != rare)[:3]))
    best = None
    for side in (False, True):
        subset = branch == side
        indices = np.flatnonzero(subset)
        relevant = root.match(screen) == side
        target = observed[relevant]
        values = y[subset]
        for guard, hit, gain in _refinements(x[subset], values):
            parent = _Test(root.col, root.threshold, root.above == side)
            if not supported(guard, parent):
                continue
            refined = tuple(_rate(values[hit == flag], rates[side]) for flag in (False, True))
            active = np.logical_and.reduce([t.match(screen[relevant]) for t in guard])
            predictions = np.where(active, refined[1], refined[0])
            loss = (predictions-target)**2
            check = band(list(zip((prior-target)**2-loss, (rates[side]-target)**2-loss,
                                  predictions != rates[side])))
            rank = priority(check), gain, -len(guard)
            if best is not None and rank <= best:
                continue
            best = rank
            hits = tuple(addresses[i] for i in indices[hit][:3])
            # The strongest contrasts satisfy one component but not the other.
            other = ~hit
            if len(guard) == 2:
                other &= guard[0].match(x[subset]) | guard[1].match(x[subset])
            contrasts = tuple(addresses[i] for i in indices[other][:3])
            winner = _Rule(prior, root, rates, side, guard, refined, check, hits, contrasts)
    return winner


@dataclass
class _Trial:
    version: int
    through: int
    rule: _Rule
    windows: list = field(default_factory=list)
    episodes: int = 0
    counts: Counter = field(default_factory=Counter)
    status: str = "pending"
    scored: bool = False

    def score(self, single, combined, hit, y):
        self.scored = True
        changed = combined != (single if self.rule.tests else self.rule.prior)
        self.counts.update(n=1, hits=int(hit), changed=int(changed),
                           contrasts=int(not hit and changed),
                           baseline=(self.rule.prior-y)**2, single=(single-y)**2,
                           combined=(combined-y)**2)

    def close(self):
        c = self.counts
        if self.status != "pending" or not self.scored:
            return
        self.scored = False
        self.episodes += 1
        if self.episodes < 2 or not c["hits"] or not c["contrasts"]:
            return
        # No observation at a non-trigger can substitute for a positive
        # opportunity. Every opportunity is compared with all ordinary rows.
        reference = min(c["baseline"], c["single"]) if self.rule.tests else c["baseline"]
        self.windows.append(dict(c, episodes=self.episodes, passed=c["combined"] < reference))
        self.episodes = 0
        self.counts.clear()
        if len(self.windows) == 2:
            self.status = "verified" if all(w["passed"] for w in self.windows) else "rejected"

    def report(self, names):
        return dict(version=self.version, through=self.through,
                    formula=self.rule.describe(names), windows=[dict(w) for w in self.windows],
                    pending=dict(self.counts, episodes=self.episodes), status=self.status)


class EventRuleMonitor:
    """Issue once after action selection and settle once at a committed address.

    Predictions are always read-only shadow proposals, including after a
    successful two-window trial. No result here authorizes intervention.
    """

    def __init__(self, *, capacity=4, frame_limit=4096, use_previous=True):
        if type(capacity) is not int or capacity < 1 or type(frame_limit) is not int or frame_limit < 2:
            raise ValueError("positive capacity and at least two frames required")
        self.capacity = capacity
        self.frame_limit = frame_limit
        self.use_previous = use_previous
        self.unavailable = {}
        self.names = []
        self.version = 0
        self.rules = {}
        self.trials = {name: [] for name in _TARGETS}
        self.closed = {name: deque(maxlen=capacity) for name in _TARGETS}
        self.examples = {name: deque(maxlen=16) for name in _TARGETS}
        self.scores = {name: {head: Counter() for head in (
            "baseline", "single", "combined", "explained")} for name in _TARGETS}
        for head in ("risk", "combined_on_risk", "single_on_risk"):
            self.scores["pain"][head] = Counter()
        self.counts = Counter()
        self.pending = self._last = self._open = None
        self._through = -1
        self._frozen = False

    def frozen(self):
        """Share immutable rules, with fresh addressing, scores and no credit."""
        view = type(self)(capacity=self.capacity, frame_limit=self.frame_limit,
                          use_previous=self.use_previous)
        view.unavailable = self.unavailable.copy()
        view.version = self.version
        view.names = list(self.names)
        view.rules = self.rules.copy()
        view._frozen = True
        return view

    def fit(self, tree, *, inquiry=None, scenes=None):
        if self._frozen:
            raise RuntimeError("frozen event model")
        if self.pending is not None or self._open is not None:
            raise RuntimeError("close the event stream before fitting")
        frames = tree.frames
        if not frames or frames[-1].episode <= self._through:
            return False
        start = max(0, len(frames) - self.frame_limit)
        rows = frames[start:]
        x = np.asarray([f.before for f in rows], dtype=float)
        after = np.asarray([f.after for f in rows], dtype=float)
        actions = np.array([[f.action] for f in rows], dtype=float)
        previous = np.zeros_like(actions)
        previous[1:] = actions[:-1]
        if start and rows[0].step:
            previous[0] = frames[start-1].action
        previous[[i for i, f in enumerate(rows) if not f.step]] = 0.
        if not self.use_previous:
            previous.fill(0.)
        features = _features(x, after, actions, previous)
        targets = np.array([(f.done, f.pain, f.reward) for f in rows], dtype=float)
        if not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise ValueError("non-finite training frame")
        # A small disjoint older prefix is only used for inexpensive scheduling.
        # If the old forecast is unavailable it cannot stand in as a success.
        cut = len(rows) // 5
        while cut and rows[cut-1].episode == rows[cut].episode:
            cut -= 1
        keys = [(int(f.episode), int(f.step)) for f in rows[cut:]]
        ix = np.array([i for i in range(cut) if rows[i].prediction is not None], dtype=int)
        predicted = np.asarray([rows[i].prediction for i in ix], dtype=float).reshape(len(ix), x.shape[1])
        screen = _features(x[ix], predicted, actions[ix], previous[ix])
        if not np.isfinite(screen).all():
            raise ValueError("non-finite stored forecast")
        valid = np.array([i for i in range(cut, len(rows)) if rows[i].prediction is not None], dtype=int)
        projected = np.array([rows[i].prediction for i in valid], dtype=float).reshape(len(valid), x.shape[1])
        available = features[valid], _features(x[valid], projected, actions[valid], previous[valid])
        if not np.isfinite(available[1]).all():
            raise ValueError("non-finite stored forecast")
        self.names = _feature_names(x.shape[1])
        self.rules = {}
        for i, name in enumerate(_TARGETS):
            rejected = []
            self.rules[name] = _discover(features[cut:], targets[cut:, i], keys, screen,
                                         targets[ix, i], available, rejected)
            self.unavailable[name] = tuple(" AND ".join(t.describe(self.names) for t in tests)
                                           for tests in rejected)
        self.version += 1
        self._through = int(rows[-1].episode)
        if inquiry is not None:
            inquiry.fit(self.version, self._through, self.names, features[cut:],
                        targets[cut:], keys, self.rules["done"], available=available)
        if scenes is not None:
            scenes.fit(self.version, self._through, self.names, features[cut:],
                       targets[cut:, 0], keys, self.rules["done"], available=available)
        for name, rule in self.rules.items():
            active = self.trials[name]
            if rule.root is None or any(t.rule == rule for t in active):
                continue
            if len(active) >= self.capacity:
                old = active.pop(0)
                old.status = "capacity"
                self.closed[name].append(old)
            active.append(_Trial(self.version, self._through, rule))
        return True

    def _inputs(self, before, history, action, forecast):
        if forecast is None or not self.rules:
            return None
        before = np.asarray(before, dtype=float).reshape(-1)
        arrival = np.asarray(forecast, dtype=float).reshape(-1)
        if arrival.shape != before.shape or len(self.names) != len(before) * 6 + 2:
            raise ValueError("event observation width changed")
        prev = history[0] if self.use_previous and history is not None and len(history) else 0.
        x = _features(before, arrival, [action], [prev])
        if not np.isfinite(x).all():
            raise ValueError("non-finite event input")
        return x

    def predict(self, before, history, action, forecast):
        """Shadow output only. None explicitly denotes missing evidence."""
        x = self._inputs(before, history, action, forecast)
        if x is None:
            return None
        return {name: rule.read(x)[1] for name, rule in self.rules.items()}

    def issue(self, episode, step, before, history, action, forecast, risk=None):
        if self.pending is not None:
            raise RuntimeError("unsettled event forecast")
        if self._open is not None and self._open != episode:
            raise RuntimeError("previous event episode still open")
        address = int(episode), int(step)
        if episode <= self._through or (self._last is not None and (
                address <= self._last or (self._open is None and episode == self._last[0]))):
            raise ValueError("duplicate event address or closed episode")
        if risk is not None and not isfinite(float(risk)):
            raise ValueError("non-finite risk")
        x = self._inputs(before, history, action, forecast)
        predictions = {}
        trials = []
        if x is not None:
            for name, rule in self.rules.items():
                predictions[name] = rule.read(x)
                for t in self.trials[name]:
                    if episode > t.through:
                        trials.append((name, t, t.rule.read(x)))
        prev = float(history[0]) if self.use_previous and history is not None and len(history) else 0.
        self.pending = (address, np.array(before, dtype=float).reshape(-1), prev, int(action),
                        predictions, trials, None if risk is None else float(risk))
        return x

    def observe(self, frame):
        address = int(frame.episode), int(frame.step)
        if self._last is not None and address <= self._last:
            return False
        if self.pending is None:
            raise RuntimeError("missing event forecast")
        key, before, previous, action, predictions, trials, risk = self.pending
        self.pending = None
        if key != address or frame.action != action or not np.array_equal(before, frame.before):
            raise ValueError("event forecast and committed frame differ")
        y = dict(done=float(frame.done), pain=float(frame.pain), dopamine=float(frame.reward))
        if not all(isfinite(v) for v in y.values()):
            raise ValueError("non-finite event target")
        actual = self._inputs(before, (previous,), action, frame.after)
        self._open, self._last = address[0], address
        self.counts["committed"] += 1
        if not predictions:
            self.counts["no_forecast"] += 1
            return True
        self.counts["scored"] += 1
        for name, (single, combined, hit) in predictions.items():
            rule = self.rules[name]
            explained = rule.read(actual)[1]
            outputs = dict(baseline=rule.prior, single=single, combined=combined, explained=explained)
            if name == "pain" and risk is not None:
                outputs.update(risk=risk, combined_on_risk=combined, single_on_risk=single)
            for head, pred in outputs.items():
                stats = self.scores[name][head]
                stats["n"] += 1
                stats["loss"] += (pred - y[name])**2
                if name == "done":
                    stats["fp"] += int(pred >= .5 and not frame.done)
                    stats["fn"] += int(pred < .5 and frame.done)
                    stats["positive"] += int(frame.done)
            if hit or frame.done or (name == "done" and max(single, combined) >= .5):
                self.examples[name].append(dict(position=address, version=self.version, hit=hit,
                                                actual=y[name], **outputs))
        for name, trial, prediction in trials:
            trial.score(*prediction, y[name])
        return True

    def close(self):
        """Only a closed, distinct episode can advance a verification window."""
        self.cancel()
        if self._open is None:
            return
        for name, active in self.trials.items():
            for trial in active[:]:
                if self._open > trial.through:
                    trial.close()
                if trial.status != "pending":
                    self.closed[name].append(trial)
                    active.remove(trial)
        self._open = None

    def cancel(self):
        self.pending = None

    def report(self):
        targets = {}
        for name, scores in self.scores.items():
            rule = self.rules.get(name)
            targets[name] = dict(
                scores={head: dict(c, n=c["n"], mse=c["loss"]/c["n"] if c["n"] else None)
                        for head, c in scores.items()},
                formula=rule.describe(self.names) if rule else None,
                unsupported_cuts=self.unavailable.get(name, ()),
                trials=[t.report(self.names) for t in (*self.closed[name], *self.trials[name])],
                examples=[dict(row) for row in self.examples[name]])
        return dict(version=self.version, frozen=self._frozen, counts=dict(self.counts), targets=targets)

