"""An optional, demand-triggered pointer read for the first planning step."""
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

from .feature_relay import FeaturePoint
from .fuzzy_pointer import (
    default_loss,
    FuzzyPointerConfig,
    FuzzyReferenceController,
    PROFILE_METADATA_KEY,
)
from .pointer_search import PointerSearch, PointerSearchConfig
from .rationality import ContextProfile, RationalityScorer, aggregate_profiles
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
    fuzzy: FuzzyPointerConfig | None = None

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.frames, self.rules)):
            raise ValueError("positive history and rule budgets required")
        if self.target not in ("condition", "observation"):
            raise ValueError("unknown recall target")
        if self.near_radius is not None and (
                not np.isfinite(self.near_radius) or self.near_radius <= 0):
            raise ValueError("expected a positive finite recall radius")
        if self.fuzzy is not None and not isinstance(
            self.fuzzy, FuzzyPointerConfig
        ):
            raise TypeError("fuzzy must be a FuzzyPointerConfig or None")


@dataclass(frozen=True)
class _Successor:
    value: bool | tuple[float, ...]


def _stage_symbol(value):
    from .pointer_search import _symbol
    if isinstance(value, _Successor):
        value = value.value
    if isinstance(value, tuple):
        return [_stage_symbol(v) for v in value]
    return _symbol(value.item() if isinstance(value, np.generic) else value)


def _successor_loss(prediction, actual):
    if isinstance(prediction, _Successor) and isinstance(actual, _Successor):
        if isinstance(actual.value, tuple) and isinstance(prediction.value, tuple):
            return default_loss(np.asarray(prediction.value), np.asarray(actual.value))
    return default_loss(prediction, actual)


@dataclass(frozen=True)
class _QueryHit:
    value: object
    source: str
    exact_forecast: object | None = None
    fuzzy_forecast: object | None = None
    candidate_node: int | None = None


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
        if not isinstance(config.search, PointerSearchConfig):
            raise TypeError("search must be a PointerSearchConfig")
        if config.search.relay_width not in (0, width):
            raise ValueError("relay width must equal the observation width")
        self.config = config
        self.width = width
        self.bridge = bridge
        window = width + 2 + int(config.near_radius is not None)
        if config.search.window is not None and config.search.window != window:
            raise ValueError("stage recall query window is derived from observation width")
        self.rules = PointerSearch(config.search, max_rules=config.rules, window=window)
        self.fuzzy_config = None
        self.fuzzy_scorer = None
        if config.fuzzy is not None:
            self.fuzzy_config = replace(
                config.fuzzy,
                use_exact=False, use_node_experience=False,
            )
            self.fuzzy_scorer = RationalityScorer(
                bins=self.fuzzy_config.score_bins,
                use_experience=self.fuzzy_config.use_experience,
                use_node_experience=False,
                capacity=self.fuzzy_config.table_capacity,
                node_capacity=self.fuzzy_config.node_capacity,
                prior_strength=self.fuzzy_config.prior_strength,
            )
        self.skips = Counter()

    def _skip(self, state, reason, **details):
        self.skips[reason] += 1
        state.info["stage_query_skip"] = {"reason": reason, **details}
        return None

    def prepare(self, tree, episode, state, demand):
        state.info.pop("stage_query", None)
        state.info.pop("stage_query_skip", None)
        latest = tree.latest(episode)
        state.info["experience_view"] = latest
        if latest is None or latest.whole.end or demand is None:
            return None
        mask = state.observed_mask
        axes = np.flatnonzero(mask) if mask.size else np.arange(self.width)
        if len(axes) != self.width:
            return self._skip(
                state, "observed_mask_mismatch",
                expected=self.width, actual=len(axes),
            )
        vector = np.asarray(state.as_array(), dtype=float)
        if axes.size and int(axes.max()) >= vector.size:
            return self._skip(
                state, "observation_width_mismatch",
                expected=self.width, available=int(vector.size),
            )
        obs = tuple(vector[axes])
        if obs != latest.after:
            return self._skip(
                state, "prefix_mismatch",
                episode=int(episode), width=self.width,
            )
        query = _Query(self, tree, latest, axes, obs, demand)
        state.info["stage_query"] = query
        return query


class _Query:
    def __init__(self, owner, tree, view, axes, obs, demand):
        self.owner, self.tree, self.view = owner, tree, view
        self.axes, self.demand, self.obs = axes, demand, tuple(obs)
        condition = self._conditions([obs])[0]
        self.context = _keys(obs, condition)
        if owner.config.near_radius is not None:
            self.context += (_NEAREST,)
        self.fuzzy_profile = None
        if owner.fuzzy_config is not None:
            context = {"state": self.obs}
            if condition is not None:
                context["condition"] = condition
            self.fuzzy_profile = ContextProfile(context=context)
        self.focus = None
        self.addresses = {} if getattr(tree, "provenance", None) is not None else None
        self.plans = {}
        self.fuzzy_controllers = {}
        self.pending = None
        self.pending_source = None
        self.pending_hit = None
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
        self.fuzzy_controllers = {}
        children = {}
        leaf_profiles = {}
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
        fuzzy = self.owner.fuzzy_config is not None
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
            value = {"frame": f, "address": addr, "tokens": tokens}
            metadata = None
            if fuzzy:
                value["content"] = target
                fields = {"state": tuple(f.before)}
                if src is not None:
                    fields["condition"] = src
                profile = ContextProfile(context=fields)
                metadata = {PROFILE_METADATA_KEY: profile}
                leaf_profiles.setdefault(f.action, []).append(profile)
            idx = tree.runtime.remember(
                "leaf", value=value, metadata=metadata,
            ).record
            children.setdefault(f.action, []).append(idx)
            if self.addresses is not None:
                self.addresses.setdefault(f.action, {})[idx] = addr
        for action, ids in children.items():
            tree = self.focus[action]
            metadata = None
            if fuzzy:
                profile = aggregate_profiles(leaf_profiles.get(action, ()))
                if profile is not None:
                    metadata = {PROFILE_METADATA_KEY: profile}
            tree.focus(tree.group(ids, metadata=metadata))
            if fuzzy:
                self.fuzzy_controllers[action] = FuzzyReferenceController(
                    tree=tree,
                    scorer=self.owner.fuzzy_scorer,
                    config=self.owner.fuzzy_config, loss=_successor_loss,
                )

    def _predict(self, action, baseline, learn):
        if self.focus is None:
            self._load()
        tree = self.focus.get(action)
        if tree is None:
            return None
        base = self._target(baseline) if baseline is not None else None
        exact = self.owner.rules.forecast(
            tree, self.context, baseline=base, learn=learn,
            record_reads=learn and self.addresses is not None,
        )
        fuzzy = None
        controller = self.fuzzy_controllers.get(action)
        if controller is not None:
            fuzzy = controller.forecast(
                context=None, profile=self.fuzzy_profile,
                baseline=base, learn=learn,
            )
        if exact.path is not None:
            return _QueryHit(
                exact.value, "exact", exact_forecast=exact,
                fuzzy_forecast=fuzzy,
            )
        if fuzzy is not None and fuzzy.candidate is not None:
            return _QueryHit(
                fuzzy.value, "fuzzy", exact_forecast=exact,
                fuzzy_forecast=fuzzy,
                candidate_node=fuzzy.candidate.node_id,
            )
        return _QueryHit(
            base, "baseline", exact_forecast=exact,
            fuzzy_forecast=fuzzy,
        )

    def stage_states(self, states, actions):
        """Only stage-factor evaluation sees the proposed successor."""
        if self.owner.config.shadow_only:
            return states
        rules = self.owner.rules
        if (self.owner.fuzzy_config is None
                and not any(rules.verified(p) for p in rules.evidence)):
            return states
        out = states.copy()
        for i, action in enumerate(actions):
            action = int(action)
            hit = self._predict(action, states[i, self.axes], False)
            if hit is None or not isinstance(hit.value, _Successor):
                continue
            graph = self.focus[action].graph
            if hit.source == "exact":
                forecast = hit.exact_forecast
                if not forecast.path or not forecast.trace:
                    continue
                # Use the witness only for the same predicate that earned credit.
                witness = graph.get(forecast.trace[-1].record).value["frame"]
                out[i, self.axes] = witness.after
                self.trace[action] = tuple(
                    graph.get(h.record).value["address"]
                    for h in forecast.trace
                )
            elif hit.source == "fuzzy":
                candidate = hit.fuzzy_forecast.candidate
                if candidate is None or candidate.node_id is None:
                    continue
                witness = graph.get(candidate.node_id).value["frame"]
                out[i, self.axes] = witness.after
                path = candidate.path or (candidate.node_id,)
                self.trace[action] = tuple(
                    graph.get(int(node_id)).value["address"]
                    for node_id in path
                    if 0 <= int(node_id) < len(graph)
                    and "address" in graph.get(int(node_id)).value
                )
            if self.addresses is not None and hit.source in ("exact", "fuzzy"):
                # Freeze the actual planner input. begin() later issues a
                # separate factual forecast, potentially with another path.
                path = hit.exact_forecast.path if hit.source == "exact" else None
                control = rules.internal_control
                roots = control.sources.get(path) if path and control else None
                self.plans[action] = (hit.source, hit.value, path, roots)
        return out

    def begin(self, action, baseline):
        """Freeze the executed action's prediction before env.step."""
        if len(self.tree.frames) != self.view.frame.stop:
            self.audit = {
                "skipped": "stale_prefix",
                "expected": self.view.frame.stop,
                "actual": len(self.tree.frames),
            }
            self.pending = None
            return
        if baseline is None:
            return  # No factual forecast to improve on yet.
        hit = self._predict(action, baseline, True)
        if hit is not None:
            self.pending = action
            self.pending_source = hit.source
            self.pending_hit = hit

    def settle(self, frame, *, internal_frame=None, provenance=None):
        if self.pending is None:
            return
        reason = None
        if len(self.tree.frames) != self.view.frame.stop + 1:
            reason = "prefix_length_mismatch"
        elif frame.episode != self.view.episode:
            reason = "episode_mismatch"
        elif frame.action != self.pending:
            reason = "action_mismatch"
        elif frame.step != self.view.whole.stop - self.view.whole.first:
            reason = "step_mismatch"
        elif tuple(frame.before) != self.view.after:
            reason = "prefix_mismatch"
        elif self.tree.frames[-1] != frame:
            reason = "frame_mismatch"
        if reason is not None:
            self.audit = {"skipped": reason}
            controller = self.fuzzy_controllers.get(self.pending)
            if controller is not None:
                controller.pending = None
            self.pending = None
            self.pending_source = None
            self.pending_hit = None
            self.owner.rules.pending = None
            return
        actual = self._target(frame.after)
        snapshot, baseline, result, trials = self.owner.rules.pending
        hit = self.pending_hit
        self.audit = dict(visible=actual in snapshot.index, baseline_hit=actual == baseline,
                          tested=len(trials), applied=hit.source != "baseline" and not self.owner.config.shadow_only,
                          correct=hit.value == actual,
                          baseline_loss=_successor_loss(baseline, actual),
                          prediction_loss=_successor_loss(hit.value, actual))
        if self.owner.config.near_radius is not None:
            self.audit["nearest"] = bool(snapshot.index.get(_NEAREST))
            self.audit["near_used"] = bool(result.path and result.path.query_offset == -1)
        if self.audit["visible"] and not self.audit["baseline_hit"]:
            self.audit["opportunity"] = dict(
                matching_targets=len(snapshot.index[actual]),
                source_counts=[len(snapshot.index.get(key, ())) for key in self.context],
                action=int(frame.action), episode=int(frame.episode), step=int(frame.step),
                factor=int(self.demand.factor_id))
        if provenance is not None:
            provenance.addresses.update(self.addresses[self.pending])
            provenance.symbol = _stage_symbol
            previous = self.owner.rules.retention
        self.audit["proposed"] = len(self.owner.rules.settle(
            self.context, actual, internal_frame=internal_frame, provenance=provenance))
        controller = self.fuzzy_controllers.get(self.pending)
        if self.owner.fuzzy_config is not None:
            self.audit["source"] = self.pending_source or "baseline"
            if controller is not None and controller.pending is not None:
                fuzzy_observation = controller.settle(actual)
                self.audit["fuzzy"] = dict(
                    settled=fuzzy_observation.settled,
                    updated=fuzzy_observation.updated,
                    reason=fuzzy_observation.reason,
                )
        if provenance is not None:
            from .host_provenance import record_pool, record_stage
            record_stage(provenance, self, frame, baseline, hit, actual)
            record_pool(provenance, previous, self.owner.rules.retention, internal_frame)
        self.pending = None
        self.pending_source = None
        self.pending_hit = None
