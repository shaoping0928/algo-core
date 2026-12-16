"""An optional, demand-triggered pointer read for the first planning step."""
from dataclasses import dataclass, field

import numpy as np

from .feature_relay import FeaturePoint
from .pointer_search import PointerSearch, PointerSearchConfig
from .reference_memory import ReferenceTreeMemory
from .stage_forecast import distances


@dataclass(frozen=True)
class StageRecallConfig:
    frames: int = 32
    rules: int = 16
    search: PointerSearchConfig = field(default_factory=PointerSearchConfig)
    target: str = "condition"
    near_radius: float | None = None
    shadow_only: bool = False

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.frames, self.rules)):
            raise ValueError("positive history and rule budgets required")
        if self.target not in ("condition", "observation"):
            raise ValueError("unknown recall target")
        if self.near_radius is not None and (
                not np.isfinite(self.near_radius) or self.near_radius <= 0):
            raise ValueError("expected a positive finite recall radius")


@dataclass(frozen=True)
class _Successor:
    value: bool | tuple[float, ...]


# This key is relative to the visible query, never an absolute record ID.
_NEAREST = "nearest_observation"


def _keys(values, condition):
    # Feature positions express identity, never a distance. Only FeaturePoint
    # exposes observed values to numeric relays.
    return (*enumerate(values), FeaturePoint(values), condition)


def _content(node):
    if node.kind == "summary":
        return ()
    return node.value["tokens"]


class StageRecall:
    """Persist rules only. The selected frames and working slots live for one decision."""
    def __init__(self, config, width, bridge):
        if config.search.relay_width not in (0, width):
            raise ValueError("relay width must equal the observation width")
        self.config = config
        self.width = width
        self.bridge = bridge
        self.rules = PointerSearch(config.search, window=width+2+int(config.near_radius is not None),
                                   max_rules=config.rules)

    def prepare(self, tree, episode, state, demand):
        state.info.pop("stage_query", None)
        latest = tree.latest(episode)
        state.info["experience_view"] = latest
        if latest is None or latest.whole.end or demand is None:
            return None
        mask = state.observed_mask
        axes = np.flatnonzero(mask) if mask.size else np.arange(self.width)
        if len(axes) != self.width:
            raise ValueError("inconsistent observed axes for stage recall")
        obs = tuple(state.as_array()[axes])
        if obs != latest.after:
            raise ValueError("recall prefix disagrees with current observation")
        query = _Query(self, tree, latest, axes, obs, demand)
        state.info["stage_query"] = query
        return query


class _Query:
    def __init__(self, owner, tree, view, axes, obs, demand):
        self.owner, self.tree, self.view = owner, tree, view
        self.axes, self.demand = axes, demand
        self.context = _keys(obs, self._conditions([obs])[0])
        if owner.config.near_radius is not None:
            self.context += (_NEAREST,)
        self.focus = None
        self.pending = None
        self.trace = {}
        self.audit = {}

    def _conditions(self, rows):
        if self.owner.config.target == "observation":
            return [None] * len(rows)
        return self.owner.bridge.test_demand(self.demand, np.asarray(rows)).tolist()

    def _target(self, obs):
        condition = self._conditions([obs])[0]
        return _Successor(tuple(obs) if condition is None else condition)

    def _load(self):
        # One bounded scan shared by the entire root beam. The temporary
        # graph references committed frames, with no reward or address tokens.
        self.focus = {}
        children = {}
        addresses = self.view.addresses(self.owner.config.frames, include_previous=True)
        frames = [self.tree.frames[i] for i in addresses]
        before = self._conditions([f.before for f in frames])
        after = self._conditions([f.after for f in frames])
        nearest = set()
        radius = self.owner.config.near_radius
        if radius is not None:
            dist = distances([f.before for f in frames], self.view.after)
            by_action = {}
            for addr, f, src, delta in zip(addresses, frames, before, dist):
                if src == self.context[-2] and delta <= radius:
                    by_action.setdefault(f.action, []).append((delta, addr))
            for choices in by_action.values():
                choices.sort()
                if len(choices) == 1 or choices[0][0] < choices[1][0]:
                    nearest.add(choices[0][1])
        for addr, f, src, dst in zip(addresses, frames, before, after):
            if f.episode != self.view.episode or f.step != addr - self.view.whole.first:
                raise ValueError("invalid experience address")
            if f.action not in self.focus:
                self.focus[f.action] = ReferenceTreeMemory(content=_content)
            tree = self.focus[f.action]
            target = _Successor(tuple(f.after) if dst is None else dst)
            tokens = (*_keys(tuple(f.before), src), target)
            if radius is not None:
                tokens += (_NEAREST if addr in nearest else None,)
            idx = tree.runtime.remember("leaf", value={
                "frame": f, "address": addr, "tokens": tokens}).record
            children.setdefault(f.action, []).append(idx)
        for action, ids in children.items():
            tree = self.focus[action]
            tree.focus(tree.group(ids))

    def _predict(self, action, baseline, learn):
        if self.focus is None:
            self._load()
        tree = self.focus.get(action)
        if tree is None:
            return None
        base = self._target(baseline) if baseline is not None else None
        return self.owner.rules.forecast(tree, self.context, baseline=base, learn=learn)

    def stage_states(self, states, actions):
        """Only stage-factor evaluation sees the proposed successor."""
        rules = self.owner.rules
        if self.owner.config.shadow_only or not any(rules.verified(p) for p in rules.evidence):
            return states
        out = states.copy()
        for i, action in enumerate(actions):
            action = int(action)
            hit = self._predict(action, states[i, self.axes], False)
            if hit is None or not hit.path or not isinstance(hit.value, _Successor):
                continue
            graph = self.focus[action].graph
            # Use the witness only for the same predicate that earned credit.
            witness = graph.get(hit.trace[-1].record).value["frame"]
            out[i, self.axes] = witness.after
            self.trace[action] = tuple(graph.get(h.record).value["address"] for h in hit.trace)
        return out

    def begin(self, action, baseline):
        """Freeze the executed action's prediction before env.step."""
        if len(self.tree.frames) != self.view.frame.stop:
            raise ValueError("cannot start from a stale prefix")
        if baseline is None:
            return  # No factual forecast to improve on yet.
        if self._predict(action, baseline, True) is not None:
            self.pending = action

    def settle(self, frame):
        if self.pending is None:
            return
        if (len(self.tree.frames) != self.view.frame.stop + 1 or self.tree.frames[-1] != frame
                or frame.episode != self.view.episode or frame.action != self.pending
                or frame.step != self.view.whole.stop - self.view.whole.first
                or tuple(frame.before) != self.view.after):
            raise ValueError("outcome does not match pending stage query")
        actual = self._target(frame.after)
        snapshot, baseline, result, trials = self.owner.rules.pending
        self.audit = dict(visible=actual in snapshot.index, baseline_hit=actual == baseline,
                          tested=len(trials), applied=bool(result.path), correct=result.value == actual)
        if self.owner.config.near_radius is not None:
            self.audit["nearest"] = bool(snapshot.index.get(_NEAREST))
            self.audit["near_used"] = bool(result.path and result.path.query_offset == -1)
        if self.audit["visible"] and not self.audit["baseline_hit"]:
            self.audit["opportunity"] = dict(
                matching_targets=len(snapshot.index[actual]),
                source_counts=[len(snapshot.index.get(key, ())) for key in self.context],
                action=int(frame.action), episode=int(frame.episode), step=int(frame.step),
                factor=int(self.demand.factor_id))
        self.audit["proposed"] = len(self.owner.rules.settle(self.context, actual))
        self.pending = None
