"""Experimental planner reader. The learner never sees a simulated label."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
import numpy as np

from .entry_credit import EntryCreditBook, INITIAL_CREDIT


def exploration_bonus(expanded, history, visits, branch, values):
    """Reward testing a disputed forecast on a rarely observed branch.

    Total variation is unsigned. Use the value range for units only, so
    reversing all payoffs cannot reverse the incentive to gather evidence.
    """
    disagreement = .5 * np.abs(expanded - history).sum(axis=1)
    return disagreement * np.ptp(values) / np.sqrt(1. + np.asarray(visits)[branch])


def exit_values(memory, tree, gamma):
    """Value only. Estimate realized discounted feedback at each exit, including failures."""
    values = defaultdict(list)
    future, last = 0., None
    complete = False
    for i in reversed(range(len(memory.segments))):
        p = memory.segments[i]
        span = memory.frame_indices(tree, i)
        if last != span.stop or tree.frames[span.stop-1].done:
            complete = tree.frames[span.stop-1].done
            future = 0.
        last = span.start
        if not complete or tree.frames[span.start].step != p.start:
            continue
        for j in reversed(span):
            f = tree.frames[j]
            future = f.reward - f.pain + gamma*future
            if j == span.stop-1:
                values[p.source, p.key_signal].append(future)
    return {k: float(np.mean(v)) for k, v in values.items()}


class EntryAdvisor:
    def __init__(self, system, mode, *, trace=True):
        if mode not in ("validated", "all", "quarter", "adaptive", "explore"):
            raise ValueError("unknown stage entry mode")
        self.trace = trace
        self.system = system
        self.planner = system.planner
        self.mode = mode
        self.active = False
        self.stats = Counter()
        self.changes = []
        self.values = {}
        self.rules = {}
        self.trial = None
        self.book = EntryCreditBook() if mode in ("adaptive", "explore") else None
        self._exploration = None
        self.updates = []
        self.trail = []
        self.previous = None

    @contextmanager
    def evaluation(self):
        """Keep a frozen evaluation episode separate from outstanding training predictions."""
        trial, trail, previous = self.trial, self.trail, self.previous
        if trial is not None:
            self.trial = replace(trial, detector=copy(trial.detector))
        self.trail, self.previous = [], None
        try:
            yield
        finally:
            self.trial, self.trail, self.previous = trial, trail, previous

    def probabilities(self, model, segment, arrival):
        """Use identical feature semantics for simulated and real entries."""
        trial = self.trial
        graph = trial.graph
        k = len(graph.roots)
        d = trial.detector._obs_dim
        x = np.zeros((len(arrival), 4*d+2*k))
        x[:, :d] = arrival
        x[:, d:2*d] = segment[-1]
        x[:, 2*d:3*d] = np.median(segment, axis=0)
        x[:, 3*d:4*d] = segment[-1]-segment[0]
        depth = int(trial.lag)
        if depth:
            # Prior closed passages are common to all branches. The open
            # passage already contains both its real prefix and imagined suffix.
            prior = np.zeros((depth, d)) if self.previous is None else self.previous.reshape(depth, d)
            past = np.broadcast_to(prior[:, None, :], (depth, len(arrival), d))
        if model.expanded.column < 4*d+k:
            inp = arrival
            if depth:
                recent = segment[-depth:]
                if len(recent) < depth:
                    recent = np.concatenate((past[len(recent):], recent))
                inp = np.column_stack((arrival, *recent[::-1]))
            x[:, 4*d:4*d+k] = graph.columns(inp)
        else:
            inp = segment
            if depth:
                history = np.concatenate((past, segment))
                inp = np.concatenate([history[i:i+len(segment)]
                                      for i in range(depth, -1, -1)], axis=2)
            columns = graph.columns(inp.reshape(-1, inp.shape[2]))
            x[:, 4*d+k:] = np.median(columns.reshape(len(segment), len(arrival), k), axis=0)
        a, h = model.expanded, model.history
        branch = a.branch(x)
        return a.rates[branch], h.rates[h.branch(x)], branch

    def begin(self):
        if self.book is not None and not self.system.stage_bridge.read_only:
            self.book.cancel()
        self.trail = []
        self.previous = None
        if self.active:
            self.trial.detector.begin_episode()

    def observe(self, obs, after, signal, done):
        if not self.active:
            return
        b = self.trial.detector
        if done and not signal.done:
            signal = replace(signal, done=True)
        hits = b._gate_cut_signals(b._detect_signals(obs, after, signal),
                                   b._step_index, b._last_cut_step)
        self.trail.append(np.asarray(obs).copy())
        if self.book is not None and not self.system.stage_bridge.read_only and (hits or done or signal.done):
            outcome = hits[0] if hits else "terminal"
            update = self.book.settle(outcome)
            if update is not None and self.trace:
                update["index"] = len(self.system.experience_tree.frames)
                self.updates.append(update)
            if not (done or signal.done) and outcome in self.rules:
                model, _ = self.rules[outcome]
                a, h, branch = self.probabilities(model, np.asarray(self.trail)[:, None, :],
                                                  np.asarray(after)[None, :])
                self.book.issue(outcome, model.labels, a[0], h[0], branch=int(branch[0]))
        if hits:
            b._last_cut_step = b._step_index
            depth = int(self.trial.lag)
            if depth:
                tail = np.asarray(self.trail[-depth:])
                if len(tail) < depth:
                    prior = (np.zeros((depth, tail.shape[1])) if self.previous is None
                             else self.previous)
                    tail = np.vstack((prior[len(tail):], tail))
                self.previous = tail
            self.trail = []
        b._step_index += 1

    def refresh(self):
        s = self.system
        shadow = s.stage_entry_shadow
        trial = shadow.checking if self.mode == "validated" else shadow.pending
        evidence = self.values
        self.values = exit_values(s.stage_bridge.memory, s.experience_tree, s.stage_bridge.stage_gamma)
        if self.mode != "validated":
            evidence = self.values
        self.trial = trial
        self.rules = {}
        if trial:
            for src, model in trial.forecasts.items():
                if self.mode == "validated" and src not in shadow.qualified:
                    continue
                if src not in trial.detector.admitted or model.expanded.column < 4*trial.detector._obs_dim:
                    continue
                if not all((src, dst) in evidence for dst in model.labels):
                    continue
                self.rules[src] = (model, np.array([evidence[src, dst] for dst in model.labels]))
        self.active = bool(self.rules)
        if self.book is not None:
            self.book.bind(trial, self.rules)

    def finish(self):
        result = dict(stats=dict(self.stats), rules=list(self.rules), changes=self.changes)
        if self.book is not None:
            result.update(updates=self.updates, credit={src: vars(c).copy()
                                                       for src, c in self.book.rules.items()})
            self.updates = []
        self.stats = Counter()
        self.changes = []
        return result

    def score(self, root, ancestry, actions, n_actions):
        self.stats["plans"] += 1
        trial = self.trial
        b = trial.detector
        d = b._obs_dim
        index = np.arange(len(actions))
        reverse = []
        for kept, _, snapshots in reversed(ancestry):
            child = index if isinstance(kept, slice) else kept[index]
            reverse.extend(x[child, :d] for x, _ in reversed(snapshots))
            index = child // n_actions
        path = [np.broadcast_to(root[:d], (len(actions), d)), *reversed(reverse)]
        before = np.stack(path[:-1])
        after = np.stack(path[1:])
        found = False
        delta = np.zeros(len(actions))
        claimed = np.zeros(len(actions), dtype=bool)
        explore = self.mode == "explore" and self.planner.exploring and not self.system.stage_bridge.read_only
        self._exploration = np.zeros_like(delta) if explore else None
        for src, (model, values) in self.rules.items():
            if b.min_cut_gap == 1:
                crossing, target = b.predicted_crossings(before.reshape(-1, d), after.reshape(-1, d),
                                                          0, target_signal=src)
                crossing, target = crossing.reshape(len(before), -1), target.reshape(len(before), -1)
            else:
                masks = [b.predicted_crossings(x, y, i, target_signal=src)
                         for i, (x, y) in enumerate(zip(before, after))]
                crossing, target = map(np.stack, zip(*masks))
            first = crossing.argmax(axis=0)
            hit = target[first, np.arange(len(actions))] & ~claimed
            if not hit.any():
                continue
            found = True
            for t in np.unique(first[hit]):
                ix = np.flatnonzero(hit & (first == t))
                claimed[ix] = True
                segment = before[:t+1, ix]
                if self.trail:
                    past = np.broadcast_to(np.asarray(self.trail)[:, None], (len(self.trail), len(ix), d))
                    segment = np.concatenate([past, segment])
                a, h, branch = self.probabilities(model, segment, after[t, ix])
                change = (a - h) @ values
                if self.book is not None:
                    change *= self.book.rules[src].weight
                elif self.mode == "quarter":
                    change *= INITIAL_CREDIT
                delta[ix] = change * self.planner.gamma**(t+1)
                if explore:
                    bonus = exploration_bonus(a, h, self.book.rules[src].visits, branch, values)
                    self._exploration[ix] = bonus * self.planner.gamma**(t+1)
        if not found:
            return None
        self.stats["crossed"] += 1
        planner = self.planner
        delta *= planner.stage_bonus_weight
        delta *= planner.value_weight
        if explore:
            self._exploration *= planner.stage_bonus_weight * planner.value_weight
            delta += self._exploration
        return delta

    def record(self, rank, update, actions, best, *, blocked=None):
        if self._exploration is not None:
            bonus = self._exploration
            if blocked is not None:
                bonus[blocked] = 0.
            if np.ptp(bonus) > 1e-12:
                self.stats["exploration_distinct"] += 1
                other = int(np.argmin(rank + bonus))
                self.stats["exploration_changes"] += int(actions[other] != actions[best])
        if np.ptp(update) <= 1e-12:
            return
        self.stats["distinct"] += 1
        old = int((rank+update).argmin())
        self.stats["reranked"] += int(old != best)
        if self.trace and actions[old] != actions[best]:
            self.changes.append(dict(index=len(self.system.experience_tree.frames),
                                     before=int(actions[old]), after=int(actions[best]),
                                     cost_gap=float((rank+update)[best]-(rank+update)[old]),
                                     delta=float(update[best]-update[old])))
