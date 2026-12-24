"""Append-only experience from real actions, with optional windowed replay."""
from __future__ import annotations

from bisect import bisect_left
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from numbers import Integral
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .passage_detail import close_trials, forecast_trial, predict_detail
from .passage_growth import close_growth, forecast_growth
from .passage_feedback import forecast_feedback, settle_feedback
from .stage_dynamics import forecast_duration
from . import trajectory_feedback
from .types import Transition
from .frame_store import FrameStore, TreeReplay
from .node_history import NodeHistory, NodeEvidence
from .provenance import ProvenanceLog
from .rule_history import RuleHistory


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
    search_feedback: dict | None = None
    rule_uses: list[dict] | None = None
    stage_outcomes: list[dict] | None = None


@dataclass(frozen=True, slots=True)
class LevelView:
    """Immutable aggregates with absolute half-open frame addresses."""
    first: int
    stop: int
    mean: tuple[float, ...]
    motion: tuple[float, ...]
    end: str | None


@dataclass(frozen=True, slots=True)
class ExperienceView:
    episode: int
    frame: LevelView
    passage: LevelView
    whole: LevelView
    previous: LevelView | None
    after: tuple[float, ...]
    action: int

    def addresses(self, limit: int, *, include_previous=False):
        if type(limit) is not int or limit < 1:
            raise ValueError("positive frame limit required")
        first = self.previous if include_previous and self.previous else self.passage
        return range(max(first.first, self.frame.stop-limit), self.frame.stop)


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
    # Episode-relative witness and immutable-at-close demand definition.
    settlement: dict | None = None
    feedback: list[dict] | None = None
    duration_forecast: dict | None = None
    transfer_forecast: dict | None = None


class ExperienceTree:
    """One stream, indexed by episode and step. No environment or model calls.

    Episode -> passage -> frame. A stage boundary belongs to the closing
    passage. Only subsequent real rewards enter its continuation estimate.
    """

    node_history: NodeHistory | None = None
    provenance: ProvenanceLog | None = None

    def __init__(self, horizon=16, *, duration_probe=False, frame_window=0, trajectory=False):
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        self.horizon = horizon
        self.duration_probe = duration_probe
        if not isinstance(frame_window, int) or frame_window < 0:
            raise ValueError("frame_window must be a non-negative integer")
        self.frame_window = frame_window
        self.frames = FrameStore(Frame, frame_window) if frame_window else []
        self._rule_index = RuleHistory()
        self.passages: list[Passage] = []
        self.episodes: list[Summary] = []
        self.transitions = {}
        self.outcomes = {}
        self.action_deltas = {}
        self.progress = {}
        self.detail_routes = {}
        self.duration_schema = None
        self.duration_spans = {}
        self.detail_credit = {}
        self.continuation_credit = {}
        self.conditional_tails = {}
        self.trial_routes = {}
        self.trials = []
        self.growth = []
        self.concept_rounds = []
        self._pending = []
        self.trajectory = {} if trajectory else None

    @property
    def next_episode(self):
        return self.episodes[-1].episode + 1 if self.episodes else 0

    def replay_window(self, limit):
        return TreeReplay(self, limit)

    def _record_frame(self, frame):
        self.frames.append(frame)
        if frame.rule_uses:
            self._rule_index.add(len(self.frames) - 1, frame.rule_uses)
        if self.node_history is not None:
            self.node_history.add(len(self.frames) - 1, frame)

    def enable_provenance(self, stream, *, capacity=256):
        log = ProvenanceLog(stream, capacity)
        if self.provenance is None:
            self.provenance = log
        elif (self.provenance.stream, self.provenance.capacity) != (stream, capacity):
            raise ValueError("cannot replace the active provenance stream")
        return self.provenance

    def enable_node_history(self, node_ids, *, capacity=256):
        """Bind stable coordinate owners and index the latest committed predictions."""
        history = NodeHistory(node_ids, capacity)
        if self.node_history is not None and self.node_history.node_ids != history.node_ids:
            raise ValueError("cannot reassign observation coordinates to different nodes")
        recent = []
        for index in range(len(self.frames) - 1, -1, -1):
            frame = self.frames[index]
            history.validate(frame)
            if frame.prediction is not None:
                recent.append((index, frame))
                if len(recent) == history.capacity:
                    break
        for index, frame in reversed(recent):
            history.add(index, frame)
        self.node_history = history
        return history

    def node_evidence(self, index, coord) -> NodeEvidence | None:
        """Read one original forecast even after its posting leaves the index."""
        if self.node_history is None:
            raise RuntimeError("enable node history before reading node evidence")
        if not isinstance(index, Integral) or isinstance(index, bool) or not 0 <= index < len(self.frames):
            raise IndexError(index)
        return self.node_history.evidence(index, coord, self.frames[index])

    def rule_frames(self, coord, rule_id, version, *, as_source=False, before=None, limit=32):
        """Newest absolute addresses of a selected rule or its direct derivations.

        The exclusive bound refers to a frame index across all episodes.
        """
        return self._rule_index.addresses((coord, rule_id, version), as_source, before, limit)

    def property_frames(self, key, *, concept=False, before=None, limit=32):
        """Selected factual forecasts by property link or exact concept revision."""
        return self._rule_index.addresses(("concept" if concept else "key", key),
                                          False, before, limit, properties=True)

    def recent_rule_uses(self, *, before=None, limit=32, exclude=(), issued_before=None):
        """Newest detached formulas before the frame and issuance bounds.

        Both bounds are exclusive. A bank clock requires a recorded issue step.
        Exclude (coordinate, rule id, version) keys before counting the limit
        or loading archived frames.
        """
        return self._rule_index.recent(self.frames, before, limit, exclude, issued_before)

    def latest(self, episode: int) -> ExperienceView | None:
        """Current prefix only. Never fall through to another episode at reset."""
        if not self.episodes or self.episodes[-1].episode != episode:
            return None
        e, p, f = self.episodes[-1], self.passages[-1], self.frames[-1]
        stop = len(self.frames)

        def level(summary):
            return LevelView(summary.first, summary.stop, tuple(summary.mean),
                             tuple(summary.motion), summary.end)

        frame = LevelView(stop-1, stop, tuple(f.before),
                          tuple(abs(a-b) for a, b in zip(f.after, f.before)), p.end)
        whole = LevelView(self.passages[e.first].first, stop, tuple(e.mean),
                          tuple(e.motion), e.end)
        previous = level(self.passages[-2]) if e.stop - e.first > 1 else None
        return ExperienceView(episode, frame, level(p), whole, previous,
                              tuple(f.after), f.action)

    def frame_range(self, episode: int, start: int, stop: int) -> range:
        """Translate a nonempty episode-local interval into real frame indices.

        Episode IDs may skip values. A refitted boundary need not coincide
        with any historical passage, so do not look it up by its stage name.
        """
        pos = bisect_left(self.episodes, episode, key=lambda e: e.episode)
        if pos == len(self.episodes) or self.episodes[pos].episode != episode:
            raise KeyError(episode)
        record = self.episodes[pos]
        if not 0 <= start < stop <= record.count:
            raise ValueError("frame range outside recorded episode")
        origin = self.passages[record.first].first
        for step in (start, stop - 1):
            f = self.frames[origin + step]
            if (f.episode, f.step) != (episode, step):
                raise ValueError("experience index disagrees with recorded frames")
        return range(origin + start, origin + stop)

    def concept_input(self, idx, lag):
        frame = self.frames[idx]
        if not lag:
            return frame.before
        # Old records use False/True for zero/one previous frame. The
        # stream is contiguous inside each episode, including archived frames.
        depth = int(lag)
        if depth < 0 or depth != lag:
            raise ValueError("invalid concept history depth")
        available = min(frame.step, depth)
        values = frame.before.copy()
        for offset in range(1, available + 1):
            values.extend(self.frames[idx - offset].before)
        values.extend([0.] * ((depth - available) * len(frame.before)))
        return values

    def concept_values(self, frame_index):
        """Reconstruct the inputs active when this frame was predicted."""
        from .concepts import ConceptGraph
        if frame_index < 0 or frame_index >= len(self.frames):
            raise IndexError(frame_index)
        for batch in reversed(self.concept_rounds):
            if batch["stop"] <= frame_index:
                graph = ConceptGraph.restore(batch["graph"])
                if "retained_graph" in batch:
                    from .concepts import merge_roots
                    merge_roots(graph, ConceptGraph.restore(batch["retained_graph"]))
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
               local_action=None, demand=None, factor=None, settlement=None, transfer_forecast=None):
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
        if settlement is not None:
            w = settlement["witness_step"]
            observed = settlement["observed_step"]
            prior = None if new else self.passages[-1]
            first = step if prior is None or prior.end else step - prior.count
            source = "start" if prior is None else (prior.target if prior.end else prior.source)
            if (not (cut is not None or row.signal.done) or settlement["schema"] != schema
                    or settlement["source"] != source or w is None
                    or not first <= w <= step or (observed is not None and not w <= observed <= step)):
                raise ValueError("settlement outside its closing passage")
            witness = self.frames[w - step] if w < step else None
            actual = ((witness.action, witness.demand, witness.factor) if witness else
                      (row.action, demand, factor))
            if actual != (settlement["action"], settlement["target"], settlement["factor"]):
                raise ValueError("settlement does not match committed demand")
        before, after = (np.asarray(v, dtype=float).reshape(-1) for v in (row.obs, row.next_obs))
        if before.shape != after.shape or (self.frames and before.size != len(self.frames[0].before)):
            raise ValueError("observation width changed")
        pred = None if prediction is None else np.asarray(prediction, dtype=float).reshape(-1)
        if pred is not None and pred.shape != after.shape:
            raise ValueError("prediction width changed")
        info = getattr(row, "info", {})
        feedback = info.get("rule_feedback", {})
        selected = feedback.get("selected", {})
        # Preserve the target coordinate across JSON and SQLite round trips.
        uses = [dict(coord=i, **deepcopy(use)) for i, use in selected.items()]
        if self.node_history is not None:
            # A group has no individual winner. Keep only voter identities
            # and never register the group as a single-rule use.
            for i, group in feedback.get("ensembles", {}).items():
                uses.append(dict(coord=i, applied=group.get("applied"), votes=[
                    dict(rule_id=v["rule_id"], version=v["version"]) for v in group["votes"]]))
        frame = Frame(
            ep, step, int(row.action), before.tolist(), after.tolist(),
            float(row.signal.dopamine), float(row.signal.pain),
            pred.tolist() if pred is not None else None,
            float(np.linalg.norm(after - pred)) if pred is not None else None,
            local_action, demand, factor, cut, bool(row.signal.done),
            deepcopy(info.get("search_feedback")),
            uses or None,
            deepcopy(info.get("stage_outcomes")),
        )
        if self.node_history is not None:
            self.node_history.validate(frame)
        if new:
            start = len(self.passages)
            self.episodes.append(Summary(ep, start, start))
        episode = self.episodes[-1]
        if new or self.passages[-1].end:
            self._new_passage(episode, schema)
        p = self.passages[-1]
        self._record_frame(frame)
        if self.trajectory is not None:
            trajectory_feedback.observe(self.trajectory, before, after, cut=cut is not None,
                                        done=frame.done, schema=schema, horizon=self.horizon)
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
            p.settlement = dict(settlement) if settlement is not None else None
            p.end = "terminal" if frame.done else "cut"
            if p.end == "cut" and transfer_forecast is not None:
                p.transfer_forecast = dict(transfer_forecast)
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
            forecast_feedback(self, len(self.passages) - 1)
            forecast_trial(self, p)
            forecast_growth(self, p)
        return True

    def index_duration_spans(self, schema, segments, rows, *, episode_ids=None):
        """Index adjacent passages re-cut by the current bridge, without
        rewriting historical predictions, exit counts or decision credit.
        Only frame offsets are cached, never returns or planning labels.
        """
        self.duration_schema = schema
        self.duration_spans = {}
        by_episode = {}
        for row in rows:
            by_episode.setdefault(row.episode, []).append(row.step)
        ids = sorted(by_episode)
        sources = ids if episode_ids is None else episode_ids
        starts = {}
        for ep in reversed(self.episodes):
            if not ids or ep.episode < ids[0]:
                break
            steps = by_episode.get(ep.episode)
            if steps and sorted(steps) == list(range(len(steps))) and len(steps) <= ep.count:
                starts[ep.episode] = self.passages[ep.first].first
        for p, nxt in zip(segments, segments[1:]):
            if p.trajectory_index != nxt.trajectory_index or p.stop != nxt.start:
                continue
            if not 0 <= p.trajectory_index < len(sources):
                continue
            ep = sources[p.trajectory_index]
            if ep not in starts or nxt.stop > len(by_episode[ep]):
                continue
            offset = starts[ep]
            route = self.duration_spans.setdefault(p.source, {}).setdefault(p.key_signal, [])
            route.append((offset + p.start, offset + p.stop, offset + nxt.stop))
            del route[:-64]

    def _duration_examples(self, current):
        if current.schema != self.duration_schema:
            return
        spans = self.duration_spans.get(current.source, {}).get(current.target, ())
        for start, stop, end in spans:
            if end > current.first:
                continue
            frames = self.frames[start:stop]
            before = np.array([f.before for f in frames])
            motion = np.abs(np.array([f.after for f in frames]) - before)
            summary = Summary(frames[0].episode, start, stop, stop - start,
                              before.mean(axis=0).tolist(), motion.mean(axis=0).tolist())
            yield summary, end - stop, end

    def learn_details(self):
        """Consume each closed boundary once, including old checkpoints."""
        def on_boundary(idx, p):
            if idx and p.end in ("cut", "terminal"):
                previous = self.passages[idx - 1]
                forecast = previous.duration_forecast
                if previous.episode == p.episode and forecast is not None:
                    forecast.update(observed=p.count, error=p.count - forecast["prediction"])
                if previous.episode == p.episode and previous.transfer_forecast is not None:
                    previous.transfer_forecast.update(observed=p.target, duration=p.count)
            if p.end != "cut":
                return
            routes = self.detail_routes.setdefault(p.schema, {}).setdefault(p.source, {})
            history = routes.setdefault(p.target, [])
            if self.duration_probe:
                p.duration_forecast = forecast_duration(
                    self.passages, history, p, self._duration_examples(p))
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
        self.consume("_continuation_v1", "passage", lambda i, p: settle_feedback(self, i, p))
        self.consume("_trial_v1", "episode", lambda i, ep: close_trials(self, i, ep))
        self.consume("_growth_v3", "episode", lambda _, ep: close_growth(self, ep))
        return added

    def truncate(self):
        """A collection limit is neither an exit label nor a zero future reward."""
        if not self.episodes or self.episodes[-1].end:
            return
        self.episodes[-1].end = "truncated"
        if self.trajectory is not None:
            trajectory_feedback.censor(self.trajectory)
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
        state.pop("_rule_index")  # Reconstructed from committed frames on load.
        if self.provenance is not None:
            state["provenance"] = self.provenance.dump()
        if self.node_history is not None:
            state["node_history"] = dict(node_ids=self.node_history.node_ids,
                                         capacity=self.node_history.capacity)
        f = NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False)
        tmp = Path(f.name)
        try:
            with f:
                # Stream the archive instead of materializing the entire log.
                frames = state.pop("frames")
                f.write('{"frames":[')
                for i, frame in enumerate(frames):
                    if i:
                        f.write(",")
                    json.dump(frame, f, default=asdict, allow_nan=False)
                f.write("]")
                for key, value in state.items():
                    f.write("," + json.dumps(key) + ":")
                    json.dump(value, f, default=asdict, allow_nan=False)
                f.write("}")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text(encoding="utf8"))
        if state.pop("version") != 1:
            raise ValueError("unsupported experience checkpoint")
        tree = cls(state["horizon"], duration_probe=state.get("duration_probe", False),
                   frame_window=state.get("frame_window", 0))
        if state.get("node_history") is not None:
            tree.enable_node_history(**state["node_history"])
        for item in state.pop("frames"):
            frame = Frame(**item)
            if tree.node_history is not None:
                tree.node_history.validate(frame)
            tree._record_frame(frame)
        if state.get("provenance") is not None:
            tree.provenance = ProvenanceLog.restore(state["provenance"], stop=len(tree.frames))
        for name, record in (("passages", Passage), ("episodes", Summary)):
            setattr(tree, name, [record(**item) for item in state[name]])
        for name in ("progress", "transitions", "outcomes", "action_deltas", "_pending"):
            setattr(tree, name, state[name])
        tree.detail_routes = state.get("detail_routes", {})
        tree.duration_schema = state.get("duration_schema")
        tree.duration_spans = state.get("duration_spans", {})
        tree.detail_credit = state.get("detail_credit", {})
        tree.continuation_credit = state.get("continuation_credit", {})
        tree.trajectory = state.get("trajectory")
        tree.conditional_tails = state.get("conditional_tails", {})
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
