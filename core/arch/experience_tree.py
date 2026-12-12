"""Append-only experience from real actions. Independent of replay and planning."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .passage_detail import close_trials, forecast_trial, predict_detail
from .passage_growth import close_growth, forecast_growth
from .types import Transition


@dataclass(frozen=True, slots=True)
class Frame:
    episode: int
    step: int
    action: int
    before: list[float]
    after: list[float]
    reward: float
    pain: float
    prediction: list[float] | None
    error: float | None
    local_action: int | None
    demand: str | None
    factor: int | None
    cut: str | None
    done: bool


@dataclass(slots=True)
class Summary:
    """Children occupy [first, stop) in the level below. Means weight frames."""
    episode: int
    first: int
    stop: int
    count: int = 0
    mean: list[float] | None = None
    motion: list[float] | None = None
    net: float = 0.
    end: str | None = None

    def update(self, before, movement, net):
        self.count += 1
        if self.count == 1:
            self.mean = before.tolist()
            self.motion = movement.tolist()
        else:
            self.mean = (self.mean + (before - self.mean) / self.count).tolist()
            self.motion = (self.motion + (movement - self.motion) / self.count).tolist()
        self.net += net


@dataclass(slots=True)
class Passage(Summary):
    source: str = "start"
    schema: str = ""
    forecast: str | None = None
    forecast_support: int = 0
    target: str | None = None
    expected_tail: float | None = None
    tail_steps: int = 0
    tail_net: float = 0.
    tail_end: str | None = None
    detail: dict | None = None
    trial: dict | None = None
    growth: dict | None = None


class ExperienceTree:
    """One stream, indexed by episode and step. No environment or model calls.

    Episode -> passage -> frame. A stage boundary belongs to the closing
    passage. Only subsequent real rewards enter its continuation estimate.
    """

    def __init__(self, horizon=16):
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        self.horizon = horizon
        self.frames: list[Frame] = []
        self.passages: list[Passage] = []
        self.episodes: list[Summary] = []
        self.transitions = {}
        self.outcomes = {}
        self.action_deltas = {}
        self.progress = {}
        self.detail_routes = {}
        self.detail_credit = {}
        self.trial_routes = {}
        self.trials = []
        self.growth = []
        self.concept_rounds = []
        self._pending = []

    @property
    def next_episode(self):
        return self.episodes[-1].episode + 1 if self.episodes else 0

    def concept_input(self, idx, lag):
        frame = self.frames[idx]
        if not lag:
            return frame.before
        previous = self.frames[idx - 1].before if frame.step else [0.] * len(frame.before)
        return frame.before + previous

    def concept_values(self, frame_index):
        """Reconstruct the inputs active when this frame was predicted."""
        from .concepts import ConceptGraph
        if frame_index < 0 or frame_index >= len(self.frames):
            raise IndexError(frame_index)
        for batch in reversed(self.concept_rounds):
            if batch["stop"] <= frame_index:
                graph = ConceptGraph.restore(batch["graph"])
                values = graph.evaluate([self.concept_input(frame_index, batch["lag"])],
                                        [self.frames[frame_index].action])
                return {key: float(values[key][0]) for key in graph.roots}
        return {}

    def _advance_tails(self, net, terminal):
        pending = []
        for idx in self._pending:
            p = self.passages[idx]
            p.tail_steps += 1
            p.tail_net += net
            if terminal or p.tail_steps >= self.horizon:
                p.tail_end = "terminal" if terminal else "horizon"
                table = self.outcomes.setdefault(p.schema, {}).setdefault(p.source, {})
                stat = table.setdefault(p.target, [0, 0.])
                stat[0] += 1
                stat[1] += (p.tail_net - stat[1]) / stat[0]
            else:
                pending.append(idx)
        settled = len(pending) != len(self._pending)
        self._pending = pending
        return settled

    def _new_passage(self, episode, schema):
        source = "start" if not episode.count else self.passages[-1].target
        counts = self.transitions.get(schema, {}).get(source, {})
        # Snapshot before observing any new exits, including a one-step passage.
        pos = len(self.frames)
        self.passages.append(Passage(
            episode.episode, pos, pos, source=source, schema=schema,
            forecast=max(counts, key=counts.get) if counts else None,
            forecast_support=sum(counts.values()),
        ))
        episode.stop += 1

    def append(self, row: Transition, *, cut=None, schema="", prediction=None,
               local_action=None, demand=None, factor=None):
        """Return False for an already processed position. Reject gaps."""
        ep, step = int(row.episode), int(row.step)
        if ep < 0 or step < 0:
            raise ValueError("negative position")
        last = self.episodes[-1] if self.episodes else None
        if last and (ep < last.episode or (ep == last.episode and step < last.count)):
            return False
        new = last is None or last.episode != ep
        if new and (step or (last and last.end is None)):
            raise ValueError("close the prior episode and start at step zero")
        if not new and (last.end is not None or last.count != step):
            raise ValueError("non-contiguous step or closed episode")
        if not new and self.passages[-1].schema != schema:
            raise ValueError("stage definitions changed within an episode")
        before, after = (np.asarray(v, dtype=float).reshape(-1) for v in (row.obs, row.next_obs))
        if before.shape != after.shape or (self.frames and before.size != len(self.frames[0].before)):
            raise ValueError("observation width changed")
        pred = None if prediction is None else np.asarray(prediction, dtype=float).reshape(-1)
        if pred is not None and pred.shape != after.shape:
            raise ValueError("prediction width changed")
        frame = Frame(
            ep, step, int(row.action), before.tolist(), after.tolist(),
            float(row.signal.dopamine), float(row.signal.pain),
            pred.tolist() if pred is not None else None,
            float(np.linalg.norm(after - pred)) if pred is not None else None,
            local_action, demand, factor, cut, bool(row.signal.done),
        )
        if new:
            start = len(self.passages)
            self.episodes.append(Summary(ep, start, start))
        episode = self.episodes[-1]
        if new or self.passages[-1].end:
            self._new_passage(episode, schema)
        p = self.passages[-1]
        self.frames.append(frame)
        net = frame.reward - frame.pain
        delta = after - before
        movement = np.abs(delta)
        p.stop += 1
        p.update(before, movement, net)
        episode.update(before, movement, net)
        # Descriptive observations only, never an intervention estimate.
        stat = self.action_deltas.setdefault(str(frame.action), [0, delta.tolist()])
        stat[0] += 1
        stat[1] = (stat[1] + (delta - stat[1]) / stat[0]).tolist()
        settled = self._advance_tails(net, frame.done)
        if cut is not None or frame.done:
            p.end = "terminal" if frame.done else "cut"
            p.target = cut if cut is not None else "terminal"
            counts = self.transitions.setdefault(schema, {}).setdefault(p.source, {})
            counts[p.target] = counts.get(p.target, 0) + 1
            if frame.done:
                episode.end = "terminal"
            else:
                prior = self.outcomes.get(schema, {}).get(p.source, {}).get(p.target)
                p.expected_tail = prior[1] if prior else None
                self._pending.append(len(self.passages) - 1)
        if settled or p.end:
            self.learn_details()
        if p.end == "cut":
            forecast_trial(self, p)
            forecast_growth(self, p)
        return True

    def learn_details(self):
        """Consume each closed boundary once, including old checkpoints."""
        def on_boundary(idx, p):
            if p.end != "cut":
                return
            routes = self.detail_routes.setdefault(p.schema, {}).setdefault(p.source, {})
            history = routes.setdefault(p.target, [])
            p.detail = predict_detail(self, p, history)
            history.append(idx)
            del history[:-64]

        def on_outcome(idx, p):
            if p.tail_end not in ("terminal", "horizon") or p.expected_tail is None:
                return
            # Credit only the original proposal. Decisions have already
            # been made and its threshold must not be re-fit to this return.
            for kind in ("single", "pair"):
                proposal = p.detail[kind]
                if proposal is None:
                    continue
                gain = abs(p.expected_tail - p.tail_net) - abs(proposal["prediction"] - p.tail_net)
                routes = self.detail_credit.setdefault(p.schema, {}).setdefault(p.source, {})
                features = routes.setdefault(p.target, {})
                stat = features.setdefault(proposal["feature"], dict(
                    count=0, episodes=0, last_episode=None, mean_gain=0.,
                ))
                stat["count"] += 1
                stat["mean_gain"] += (gain - stat["mean_gain"]) / stat["count"]
                if stat["last_episode"] != p.episode:
                    stat["episodes"] += 1
                    stat["last_episode"] = p.episode

        added = self.consume("_detail_v1", "boundary", on_boundary)
        self.consume("_detail_v1", "passage", on_outcome)
        self.consume("_trial_v1", "episode", lambda i, ep: close_trials(self, i, ep))
        self.consume("_growth_v3", "episode", lambda _, ep: close_growth(self, ep))
        return added

    def truncate(self):
        """A collection limit is neither an exit label nor a zero future reward."""
        if not self.episodes or self.episodes[-1].end:
            return
        self.episodes[-1].end = "truncated"
        if not self.passages[-1].end:
            self.passages[-1].end = "truncated"
        for idx in self._pending:
            self.passages[idx].tail_end = "truncated"
        self._pending.clear()
        self.learn_details()

    def consume(self, learner, level, process):
        """Advance a cursor only after each successful callback.

        A boundary consumer sees the closed summary immediately. A passage
        consumer also waits for its future return or censoring. Treat records
        as read-only. Use a new learner/version for newly discovered features.
        """
        nodes = {"frame": self.frames, "boundary": self.passages,
                 "passage": self.passages, "episode": self.episodes}[level]
        cursors = self.progress.setdefault(learner, {})
        start = i = cursors.get(level, 0)
        while i < len(nodes):
            item = nodes[i]
            if level != "frame" and item.end is None:
                break
            if level == "passage" and item.end == "cut" and item.tail_end is None:
                break
            process(i, item)
            i += 1
            cursors[level] = i
        return i - start

    def save(self, path):
        """Explicit atomic checkpoint, including open predictions and cursors."""
        path = Path(path)
        state = dict(vars(self), version=1)
        f = NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False)
        tmp = Path(f.name)
        try:
            with f:
                json.dump(state, f, default=asdict, allow_nan=False)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text(encoding="utf8"))
        if state.pop("version") != 1:
            raise ValueError("unsupported experience checkpoint")
        tree = cls(state["horizon"])
        for name, record in (("frames", Frame), ("passages", Passage), ("episodes", Summary)):
            setattr(tree, name, [record(**item) for item in state[name]])
        for name in ("progress", "transitions", "outcomes", "action_deltas", "_pending"):
            setattr(tree, name, state[name])
        tree.detail_routes = state.get("detail_routes", {})
        tree.detail_credit = state.get("detail_credit", {})
        tree.concept_rounds = state.get("concept_rounds", [])
        tree.trial_routes = state.get("trial_routes", {})
        tree.trials = state.get("trials", [])
        if "_growth_v3" in tree.progress:
            tree.growth = state["growth"]
        elif "_growth_v1" in tree.progress or "_growth_v2" in tree.progress:
            tree.progress.pop("_growth_v1", None)
            tree.progress.pop("_growth_v2", None)
            for p in tree.passages:
                p.growth = None
        if "detail_credit" not in state:
            tree.progress.get("_detail_v1", {}).pop("passage", None)
        return tree
