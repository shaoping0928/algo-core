"""Ask which forecast can be distinguished and which condition can be avoided.

This observer sees the actual planner's retained alternatives, never the
environment. Only the committed action has a label. Alternative suffixes are
predictions, even when they reach the same apparent destination.
"""
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from .event_rules import _Test, _Trial, _features


@dataclass(frozen=True)
class _Contrast:
    """Hold one condition fixed while changing the other in the same branch."""
    common: _Test
    avoid: _Test
    support: dict

    def describe(self, names):
        return dict(common=self.common.describe(names), avoid=self.avoid.describe(names),
                    support=self.support)


def _contrasts(rule, x, outcomes, addresses):
    """Only the preference layer consults valence. Termination has no fixed sign."""
    if not rule.root or len(rule.tests) != 2 or not rule.refined[0] < .5 <= rule.refined[1]:
        return ()
    parent = rule.root.match(x) == rule.side
    done, pain, reward = outcomes.T
    net = reward - pain
    episodes = np.array([a[0] for a in addresses])
    result = []
    for common, avoid in (rule.tests, rule.tests[::-1]):
        held = parent & common.match(x)
        hit = held & avoid.match(x)
        other = held & ~hit
        # Require actual instances from separate episodes, on BOTH sides.
        counts = [len(np.unique(episodes[mask])) for mask in (hit, other)]
        if min(counts) < 2:
            continue
        if not (done[hit].mean() > done[other].mean()
                and net[hit].mean() < net[other].mean()
                and pain[other].mean() <= pain[hit].mean()):
            continue
        support = {}
        for name, mask, n in zip(("joint", "contrast"), (hit, other), counts):
            support[name] = dict(n=int(mask.sum()), episodes=n,
                                 done=float(done[mask].mean()), net=float(net[mask].mean()),
                                 pain=float(pain[mask].mean()),
                                 examples=[addresses[j] for j in np.flatnonzero(mask)[:3]])
        result.append(_Contrast(common, avoid, support))
    return tuple(result)


def _probabilities(rule, x):
    """Vectorized equivalent of _Rule.read(x)[1] on a matrix of branch steps."""
    if rule.root is None:
        return np.full(len(x), rule.prior)
    side = rule.root.match(x)
    base = np.where(side, rule.rates[1], rule.rates[0])
    if not rule.tests:
        return base
    hit = np.logical_and.reduce([t.match(x) for t in rule.tests])
    return np.where(side == rule.side, np.where(hit, rule.refined[1], rule.refined[0]), base)


@dataclass
class _Challenge:
    """Compare a rival with its frozen incumbent on subsequent real episodes."""
    current: Counter = field(default_factory=Counter)
    window: Counter = field(default_factory=Counter)
    completed: deque = field(default_factory=lambda: deque(maxlen=2))

    def score(self, ref, p, done):
        disputed = (p >= .5) != (ref >= .5)
        self.current.update(n=1, gain=(ref-done)**2 - (p-done)**2,
                            margin=(1 if (p >= .5) == done else -1) if disputed else 0,
                            disagreements=int(disputed))

    def close(self):
        c = self.current
        if not c:
            return
        self.window.update(c)
        self.window.update(episodes=1, informative=int(c["disagreements"] > 0),
                           votes=int(np.sign(c["margin"])))
        c.clear()
        if self.window["informative"] >= 2:
            self.completed.append(dict(self.window))
            self.window.clear()

    @property
    def status(self):
        if len(self.completed) < 2:
            return "pending"
        if all(w["gain"] > 0 and w["votes"] > 0 for w in self.completed):
            return "preferred"
        if all(w["gain"] < 0 and w["votes"] < 0 for w in self.completed):
            return "disfavored"
        return "mixed"

    def report(self):
        return dict(status=self.status, windows=[dict(w) for w in self.completed],
                    pending=dict(self.window))


@dataclass
class _Panel:
    version: int
    trials: list
    contrasts: list
    history: dict
    scores: list = field(default_factory=list)
    challenges: list = field(init=False)

    def __post_init__(self):
        self.scores = [Counter() for _ in self.trials]
        self.challenges = [_Challenge() for _ in self.trials]

    def report(self, names):
        return dict(version=self.version, historical=self.history, rules=[
            dict(**trial.report(names), prospective=dict(stats),
                 versus_incumbent=self.challenges[i].report() if i else None,
                 contrasts=[item.describe(names) for item in conditions])
            for i, (trial, conditions, stats) in enumerate(
                zip(self.trials, self.contrasts, self.scores))])


class EventInquiry:
    """Bounded competing descriptions, factual tests and read-only proposals."""

    def __init__(self, *, use_previous, capacity=4):
        self.use_previous = use_previous
        self.panels = deque(maxlen=capacity)
        self.names = ()
        self.counts = Counter()
        self.examples = {}
        self._pending = None
        self._follow = []
        self._frozen = False

    def fit(self, version, through, names, x, outcomes, addresses, rule, *, available=None):
        from .event_alternatives import discover_alternatives, evidence
        if self._frozen or self._pending is not None:
            raise RuntimeError("cannot refit a frozen or unsettled inquiry")
        self.names = tuple(names)
        y = outcomes[:, 0]
        alternatives = discover_alternatives(x, y, addresses, rule, available=available)
        hypotheses = (rule, *alternatives)
        history = evidence(rule, alternatives, x, y, addresses)
        panel = _Panel(version, [_Trial(version, through, r) for r in hypotheses],
                       [_contrasts(r, x, outcomes, addresses) for r in hypotheses], history)
        if len(self.panels) == self.panels.maxlen:
            self.counts["expired_pending"] += sum(
                t.status == "pending" for t in self.panels[0].trials)
        self.panels.append(panel)

    def frozen(self):
        view = EventInquiry(use_previous=self.use_previous, capacity=self.panels.maxlen)
        view._frozen = True
        view.names = self.names
        view.panels = deepcopy(self.panels)
        for panel in view.panels:
            panel.scores = [Counter() for _ in panel.trials]
        return view

    def issue(self, root, x, branches):
        if x is None or not self.panels:
            return
        if self._pending is not None:
            raise RuntimeError("unsettled inquiry")
        self._pending = [(p, [t.rule.read(x) for t in p.trials]) for p in self.panels]
        self.counts["issued"] += 1
        if not branches or not branches[0] or branches[0][0][0] != root.action:
            self.counts["no_matched_plan"] += 1
            return
        if len(branches) < 2:
            self.counts["one_first_action"] += 1
            return
        self.counts["comparable"] += 1
        self._preview(root, branches)

    def _preview(self, root, branches):
        # Compare each retained first action to the actual winner at equal depth.
        # Do not extend a shortened plan by inventing a continuation.
        offsets = [0]
        steps, risk, actions = [], [], []
        width = len(root.before)
        for path in branches:
            before = root.before
            previous = root.history[0] if len(root.history) and self.use_previous else 0.
            for action, state, r in path:
                after = np.asarray(state)[:width]
                steps.append(_features(before, after, [action], [previous]))
                risk.append(r)
                actions.append(action)
                previous = action if self.use_previous else 0.
                before = after
            offsets.append(len(steps))
        x = np.stack(steps)
        risk = np.asarray(risk)
        if not np.isfinite(x).all() or not np.isfinite(risk).all():
            self.counts["invalid_branch"] += 1
            return
        # Prospective tests can use a novel proposal. A preference also needs
        # a previously verified forecast and independent factual contrasts.
        latest = self.panels[-1]
        indices = [i for i, t in enumerate(latest.trials)
                   if not i or (t.status != "rejected"
                                and latest.challenges[i].status != "disfavored")]
        probs = np.stack([_probabilities(latest.trials[i].rule, x) for i in indices])
        spread = np.ptp(probs, axis=0)
        disputed = (probs.min(axis=0) < .5) & (probs.max(axis=0) >= .5)
        guides = []
        for panel in reversed(self.panels):
            for i, (t, conditions) in enumerate(zip(panel.trials, panel.contrasts)):
                if t.status == "verified" and conditions:
                    p = _probabilities(t.rule, x)
                    parent = t.rule.root.match(x) == t.rule.side
                    for condition in conditions:
                        held = parent & condition.common.match(x)
                        eligible = not i or panel.challenges[i].status == "preferred"
                        guides.append((panel.version, i, eligible, condition, p, held,
                                       condition.avoid.match(x)))
        self.counts["has_verified_contrast"] += int(any(g[2] for g in guides))
        seen = set()
        for j in range(1, len(branches)):
            start, stop = offsets[j:j+2]
            h = min(offsets[1], stop - start)
            if not h:
                continue
            a, b = slice(0, h), slice(start, start+h)
            # Do not request a test that increases the planner's forecast risk.
            guarded = (risk[b].max() <= risk[a].max() and risk[b].sum() <= risk[a].sum())
            informative = disputed[b] & (spread[b] > spread[a])
            if "test" not in seen and informative.any() and guarded:
                k = int(np.argmax(np.where(informative, spread[b] - spread[a], -np.inf)))
                seen.add("test")
                self._record(root, "test", actions, start, k, latest.version,
                             dict(rules=indices, chosen_probabilities=probs[:, k].tolist(),
                                  alternative_probabilities=probs[:, start+k].tolist()))
            elif informative.any() and not guarded:
                seen.add("blocked")
            for version, index, eligible, condition, p, held, avoid in guides:
                if "demand" in seen:
                    break
                crossed = held[a] & held[b] & avoid[a] & ~avoid[b]
                if not crossed.any():
                    continue
                seen.add("contrast")
                # Reject moving a comparable event to another step of the word.
                if not guarded or p[b].max() >= p[a].max() or p[b].sum() >= p[a].sum():
                    continue
                k = int(np.argmax(crossed))
                kind = "demand" if eligible else "unconfirmed"
                if kind in seen:
                    continue
                self._record(root, kind, actions, start, k, version,
                             dict(rule=index, condition=condition.describe(self.names),
                                  chosen_probability=float(p[k]),
                                  alternative_probability=float(p[start+k])))
                seen.add(kind)
        self.counts["reachable_contrast"] += int("contrast" in seen)
        if "blocked" in seen and "test" not in seen:
            self.counts["test_risk_blocked"] += 1

    def _record(self, root, kind, actions, start, k, version, detail):
        self.counts[kind] += 1
        word = tuple(actions[:k+1])
        entry = dict(episode=root.episode, step=root.step, horizon=k+1, version=version,
                     chosen=word, alternative=tuple(actions[start:start+k+1]), **detail)
        self.examples.setdefault(kind, entry)
        # Only the real suffix can be checked. No label for the alternative.
        self._follow.append((kind, entry, 0))

    def observe(self, frame):
        if self._pending is not None:
            for panel, predictions in self._pending:
                ref = predictions[0][1]
                for i, (trial, stats, pred) in enumerate(zip(panel.trials, panel.scores, predictions)):
                    if not self._frozen and trial.status == "pending":
                        trial.score(*pred, float(frame.done))
                    p = pred[1]
                    if i and not self._frozen:
                        panel.challenges[i].score(ref, p, float(frame.done))
                    stats.update(n=1, loss=(p-frame.done)**2, reference=(ref-frame.done)**2)
                    if (p >= .5) != (ref >= .5):
                        better = bool((p >= .5) == frame.done)
                        stats.update(disputed=1, wins=int(better), losses=int(not better))
                        if panel is self.panels[-1]:
                            key = "alternative_correct" if better else "current_correct"
                            self.examples.setdefault(key, dict(
                                episode=frame.episode, step=frame.step, version=panel.version,
                                rule=i, current=ref, alternative=p, done=bool(frame.done)))
            self._pending = None
        keep = []
        for kind, entry, offset in self._follow:
            if entry["chosen"][offset] != frame.action:
                result = "diverged"
            elif offset + 1 == entry["horizon"]:
                result = "terminal" if frame.done else "continued"
            elif frame.done:
                result = "early_terminal"
            else:
                keep.append((kind, entry, offset+1))
                continue
            entry["actual"] = result
            self.counts[kind+"_"+result] += 1
            self.examples.setdefault(kind+"_"+result, entry)
        self._follow = keep

    def close(self):
        self._pending = None
        for kind, entry, _ in self._follow:
            entry["actual"] = "censored"
            self.counts[kind+"_censored"] += 1
        self._follow.clear()
        if not self._frozen:
            for panel in self.panels:
                for trial in panel.trials:
                    trial.close()
                for challenge in panel.challenges:
                    challenge.close()

    def report(self):
        return dict(control=False, counts=dict(self.counts), examples=deepcopy(self.examples),
                    panels=[panel.report(self.names) for panel in self.panels])
