"""Factual audit of event rules and action-conditioned transitions.

Nothing from this module is a planner input. Fixed plans are sealed before
the environment call. Retrospective words have separate counters and never
create trials or receive control credit.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .experience_tree import Frame
from .types import advance_action_history


@dataclass(frozen=True)
class _Origin:
    episode: int
    step: int
    before: np.ndarray
    history: np.ndarray
    action: int


@dataclass
class _Trial:
    origin: _Origin
    track: str
    actions: tuple
    endpoints: dict
    # Cumulative termination forecast and first crossing of 0.5.
    event: tuple[float, int | None] | None


class _Scores:
    """Keep both pooled errors and one equally weighted vote per episode."""

    def __init__(self):
        self.counts = Counter()
        self.sums = Counter()
        self.ns = Counter()
        self.peaks = {}
        self.local = Counter()
        self.local_n = Counter()
        self.episodes = Counter()
        self.by_episode = Counter()
        self.examples = {}

    def add(self, name, loss):
        loss = float(loss)
        if not np.isfinite(loss):
            self.counts["invalid_" + name] += 1
            return
        self.ns[name] += 1
        self.sums[name] += loss
        self.local[name] += loss
        self.local_n[name] += 1
        self.peaks[name] = max(loss, self.peaks.get(name, 0.))

    def close(self):
        for name, total in self.local.items():
            self.episodes[name] += 1
            self.by_episode[name] += total / self.local_n[name]
        self.local.clear()
        self.local_n.clear()

    def settle(self, trial, frame):
        elapsed = frame.step - trial.origin.step + 1
        reason = "complete"
        if frame.done:
            reason = "early_terminal" if elapsed < len(trial.actions) else "terminal_at_end"
        self.counts[reason] += 1
        # An environment can return a reset observation at termination.
        if not frame.done:
            if not trial.endpoints:
                self.counts["unsupported"] += 1
            for method, prediction in trial.endpoints.items():
                error = prediction - frame.after
                self.add(method + "_mse", np.mean(error**2))
                self.add(method + "_max_abs", np.max(np.abs(error)))
                if method != "step" and "step" in trial.endpoints:
                    base = trial.endpoints["step"] - frame.after
                    self.add(method + "_gain_vs_step", np.mean(base**2 - error**2))
            for left, right in (("direct", "halves"), ("composed", "step")):
                if left in trial.endpoints and right in trial.endpoints:
                    gap = trial.endpoints[left] - trial.endpoints[right]
                    self.add(left + "_vs_" + right, np.max(np.abs(gap)))
        if trial.event is None:
            self.counts["unknown_event"] += 1
            return
        p, first = trial.event
        self.add("done_brier", (p - float(frame.done))**2)
        outcome = ("tp" if p >= .5 else "fn") if frame.done else ("fp" if p >= .5 else "tn")
        self.counts[outcome] += 1
        if frame.done and first is not None:
            self.add("first_terminal_abs_error", abs(first - elapsed))
        if outcome not in self.examples:
            self.examples[outcome] = dict(
                episode=frame.episode, start=trial.origin.step, observed_steps=elapsed,
                actions=trial.actions, probability=p, predicted_first=first, end=reason)

    def report(self):
        errors = {
            name: dict(n=n, mean=self.sums[name] / n, max=self.peaks[name],
                       episodes=self.episodes[name],
                       episode_mean=(self.by_episode[name] / self.episodes[name]
                                     if self.episodes[name] else None))
            for name, n in self.ns.items()
        }
        return dict(counts=dict(self.counts), errors=errors, examples=dict(self.examples))


class JumpAudit:
    """Independent limits for the time index, model, and unresolved words."""

    def __init__(self, history_size, *, sample_every=4):
        from .dyadic_transition import DyadicTransition
        from .experience_spans import ExperienceSpans
        self.model = DyadicTransition(history_size=history_size)
        self.spans = ExperienceSpans(max_span=max(self.model.horizons))
        self.sample_every = sample_every
        self.pending = []
        self.replay = []
        self.recent = {}
        self.scores = defaultdict(_Scores)
        self.sampled = 0

    def frozen(self):
        view = JumpAudit(self.model.history_size, sample_every=self.sample_every)
        view.model = self.model.frozen()
        view.spans = self.spans  # suggest() reads only the training index.
        return view

    def _events(self, events, root, actions):
        """Stepwise hazard reference. Only simulated states enter later steps.

        This product of conditional survival estimates is a diagnostic.
        It cannot certify any skipped interval as safe.
        """
        if events is None:
            return {}
        path = self.model.prefix(root.before, root.history, actions)
        before, history = root.before, root.history
        survival, first = 1., None
        forecasts = {}
        for j, (action, after) in enumerate(zip(actions, path), 1):
            item = events.predict(before, history, action, after)
            if item is None:
                break
            survival *= 1. - float(item["done"])
            if first is None and survival <= .5:
                first = j
            forecasts[j] = (1. - survival, first)
            before = after
            history = advance_action_history(history, action, self.model.history_size)
        return forecasts

    def issue(self, tree, events, root, plan):
        if not self.model.version or (root.episode + root.step) % self.sample_every:
            return
        self.sampled += 1
        horizons = self.model.horizons
        # The first physical action has already been selected. A planner
        # suffix is a hypothesis, even if its risk estimate looks certain.
        words = {"planned": plan or (root.action,)}
        for h in reversed(horizons):
            if h <= len(words["planned"]):
                break
            suggestion = self.spans.suggest(tree, root.before, root.action, h)
            if suggestion:
                words["recalled"] = suggestion
                break
        for track, word in words.items():
            levels = [h for h in horizons if h <= len(word)
                      and (track == "planned" or h > len(words["planned"]))]
            if not levels:
                continue
            risks = self._events(events, root, word[:levels[-1]])
            for h in levels:
                candidate = tuple(word[:h])
                forecasts = self.model.predict(root.before, root.history, candidate)
                self.pending.append(_Trial(root, track, candidate, forecasts, risks.get(h)))
                self.scores[track, h].counts["issued"] += 1
        self.replay.append((root, []))

    def observe(self, frame, events):
        self.recent[frame.step] = frame
        self.recent.pop(frame.step - self.model.horizons[-1], None)
        live = []
        for trial in self.pending:
            h = len(trial.actions)
            offset = frame.step - trial.origin.step
            scores = self.scores[trial.track, h]
            if trial.actions[offset] != frame.action:
                scores.counts["action_mismatch"] += 1
            elif frame.done or offset + 1 == h:
                scores.settle(trial, frame)
            else:
                live.append(trial)
        self.pending = live

        # Retrospective diagnostic only. Input consists of the original
        # prefix and the realized word. Never fill in an unobserved suffix.
        for root, actions in self.replay:
            actions.append(frame.action)
        if frame.done or (self.replay and len(self.replay[0][1]) == self.model.horizons[-1]):
            self._flush(events, terminal=frame.done)

    def _flush(self, events, *, terminal=False, cutoff=False):
        retained = []
        for root, actions in self.replay:
            n = len(actions)
            if not (terminal or cutoff or n == self.model.horizons[-1]):
                retained.append((root, actions))
                continue
            if not n:
                continue
            risks = self._events(events, root, actions)
            for h in self.model.horizons:
                scores = self.scores["replay", h]
                scores.counts["starts"] += 1
                if h > n:
                    scores.counts["early_terminal" if terminal else "truncated"] += 1
                    # A death is observable at n. The absent controls after
                    # it cannot support a retrospective h-step probability.
                    if terminal and n in risks:
                        scores.add("early_terminal_prefix_miss", float(risks[n][0] < .5))
                    continue
                word = tuple(actions[:h])
                out = self.model.predict(root.before, root.history, word)
                trial = _Trial(root, "replay", word, out, risks.get(h))
                scores.settle(trial, self.recent[root.step + h - 1])
        self.replay = retained

    def close(self, events):
        for trial in self.pending:
            self.scores[trial.track, len(trial.actions)].counts["truncated"] += 1
        self.pending.clear()
        self._flush(events, cutoff=True)
        self.cancel()

    def cancel(self):
        for trial in self.pending:
            self.scores[trial.track, len(trial.actions)].counts["cancelled"] += 1
        for scores in self.scores.values():
            scores.close()
        self.pending.clear()
        self.replay.clear()
        self.recent.clear()

    def report(self):
        tracks = defaultdict(dict)
        for (track, h), scores in sorted(self.scores.items()):
            tracks[track][str(h)] = scores.report()
        return dict(sample_every=self.sample_every, sampled=self.sampled,
                    model=self.model.report(), spans=self.spans.report(), tracks=dict(tracks),
                    pending=len(self.pending), control=False,
                    replay_event_scope="complete_words_only")


class TransitionShadow:
    """Issue before env.step, consume only committed frames, never select actions."""

    def __init__(self, *, events, jumps, history_size, inquiry=False, scenes=False):
        self.events = self.jumps = self.inquiry = self.scenes = None
        if events or inquiry or scenes:
            from .event_rules import EventRuleMonitor
            self.events = EventRuleMonitor(use_previous=history_size > 0)
        if scenes:
            from .event_scenes import EventScenes
            self.scenes = EventScenes(use_previous=history_size > 0)
        if inquiry:
            from .event_inquiry import EventInquiry
            self.inquiry = EventInquiry(use_previous=history_size > 0)
        if jumps:
            self.jumps = JumpAudit(history_size)
        self._pending = None
        self._last = None
        self._fit_stop = 0
        self._frozen = False
        self._timing = Counter()
        self.event_guard = None

    def frozen(self):
        view = TransitionShadow(events=False, jumps=False, history_size=0)
        view.events = self.events.frozen() if self.events else None
        view.inquiry = self.inquiry.frozen() if self.inquiry else None
        view.scenes = self.scenes.frozen() if self.scenes else None
        view.jumps = self.jumps.frozen() if self.jumps else None
        view._frozen = True
        return view

    def fit(self, tree):
        if self._frozen or self._pending is not None:
            raise RuntimeError("cannot fit a frozen or unfinished forecast")
        if len(tree.frames) <= self._fit_stop:
            return
        start = perf_counter()
        if self.events:
            self.events.fit(tree, inquiry=self.inquiry, scenes=self.scenes)
        if self.jumps:
            self.jumps.model.fit(tree)
        self._fit_stop = len(tree.frames)
        if getattr(self, "event_guard", None) is not None:
            self.event_guard.advance_version()
            if getattr(self.event_guard, "dyadic_preview", False) and self.jumps is not None:
                self.event_guard.refresh_primitives(tree.frames)
        self._timing["fit"] += perf_counter() - start

    def suggest_inquiry_action(self, before, history, plan, *,
                               require_open_rivals: bool = False) -> int | None:
        """Read-only controlled-variable exploration action suggestion, if safe."""
        if self._frozen or self.scenes is None or plan is None:
            return None
        branches = getattr(plan, "shadow_branches", ())
        found = self.scenes.propose_query(before, history, branches)
        if found is None or not found.get("alternative"):
            return None
        if require_open_rivals and not found.get("open_rivals"):
            return None
        return int(found["alternative"][0])

    def issue(self, tree, episode, step, before, history, action, forecast, plan):
        if self._pending is not None:
            raise RuntimeError("previous prediction is still pending")
        if self._last is not None and (episode, step) <= self._last:
            raise ValueError("duplicate forecast address")
        start = perf_counter()
        path = getattr(plan, "shadow_path", ())
        if path and path[0][0] != action:
            path = ()
        root = _Origin(episode, step, np.array(before, dtype=float, copy=True),
                       np.array(history, dtype=float, copy=True), action)
        if self.events:
            risk = path[0][1] if path and forecast is not None else None
            x = self.events.issue(episode, step, root.before, root.history, action, forecast, risk=risk)
            if self.inquiry:
                self.inquiry.issue(root, x, getattr(plan, "shadow_branches", ()))
            if self.scenes:
                self.scenes.issue(root, x, getattr(plan, "shadow_branches", ()))
        self._pending = root
        if self.jumps:
            self.jumps.issue(tree, self.events, root, tuple(a for a, _ in path))
        self._timing["issue"] += perf_counter() - start

    def observe_frozen(self, after, signal):
        if not self._frozen or self._pending is None:
            raise RuntimeError("no evaluation forecast")
        root = self._pending
        frame = Frame(root.episode, root.step, root.action, root.before.tolist(),
                      np.asarray(after).tolist(), float(signal.dopamine), float(signal.pain),
                      None, None, None, None, None, None, bool(signal.done))
        self.observe(frame, None)

    def observe(self, frame, tree):
        start = perf_counter()
        key = frame.episode, frame.step
        if self._last is not None and key <= self._last:
            return False
        root = self._pending
        if (root is None or key != (root.episode, root.step) or frame.action != root.action
                or not np.array_equal(root.before, frame.before)
                or (not self._frozen and (tree is None or tree.frames[-1] != frame))):
            raise ValueError("mismatched shadow observation")
        if self.events:
            self.events.observe(frame)
        if self.inquiry:
            self.inquiry.observe(frame)
        if self.scenes:
            actual = self.events._inputs(root.before, root.history, root.action, frame.after)
            self.scenes.observe(frame, actual)
        if self.jumps:
            if not self._frozen:
                self.jumps.spans.observe(tree, self.jumps.model.version)
            self.jumps.observe(frame, self.events)
        self._last = key
        self._pending = None
        self._timing["observe"] += perf_counter() - start
        return True

    def close(self):
        start = perf_counter()
        if self.jumps:
            self.jumps.close(self.events)
        if self.events:
            self.events.close()
        if self.inquiry:
            self.inquiry.close()
        if self.scenes:
            self.scenes.close()
        self._pending = None
        self._timing["close"] += perf_counter() - start

    def cancel(self):
        """Abort the uncommitted forecast and close any factual prefix."""
        self._pending = None
        if self.events:
            self.events.close()
        if self.inquiry:
            self.inquiry.close()
        if self.scenes:
            self.scenes.close()
        if self.jumps:
            self.jumps.cancel()

    def report(self):
        return dict(frozen=self._frozen, seconds=dict(self._timing),
                    **({"scenes": self.scenes.report()} if self.scenes else {}),
                    **({"inquiry": self.inquiry.report()} if self.inquiry else {}),
                    events=self.events.report() if self.events else None,
                    jumps=self.jumps.report() if self.jumps else None)
