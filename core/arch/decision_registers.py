"""Bounded internal operations for the fitted-Q path.

Only a committed read changes the external decision features. Writes take
effect for subsequent observations. The physical state and action history
are unchanged, including during replay.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from .memory_nodes import MemoryContext, MemoryNode, NodeContext
from .memory_runtime import MemoryRuntime, OperationCandidate
from .register_feedback import DelayedCredit, RegisterFeedback, _episodes, support_index
from .register_policy import SelfObservedOperationPolicy
from .register_redundancy import matched_redundancy
from .self_observation import Components, observed_components


@dataclass(frozen=True)
class RegisterConfig:
    slots: int = 2
    budget: int = 2
    placement: str = "learned"
    scope: str = "node"
    backoff: bool = True
    exploration: float = 0.1
    min_effect: float = .01
    second: str = "disabled"
    reinterpret: bool = False
    feedback: str = "off"
    concept_lag: int = 0
    value_concepts: int = 0
    recursive_value: bool = False
    explore_pairs: bool = False
    accumulate: bool = False
    self_observed_control: bool = False
    self_observation_axes: tuple[tuple[int, int], ...] = ()
    validate_accumulation: bool = False
    rolling_validation: bool = False
    eviction_min_episodes: int = 0
    eviction_min_contexts: int = 0
    predictive_pairs: bool = False

    def __post_init__(self):
        if self.predictive_pairs and not self.explore_pairs:
            raise ValueError("pair forecasts require factual pair exploration")
        if type(self.eviction_min_contexts) is not int or (
                self.eviction_min_contexts != 0 and (
                    self.eviction_min_contexts < 2 or not self.eviction_min_episodes)):
            raise ValueError("matched eviction requires eviction and at least two contexts")
        if type(self.eviction_min_episodes) is not int or (
                self.eviction_min_episodes != 0 and self.eviction_min_episodes < 2):
            raise ValueError("redundancy eviction requires zero or at least two episodes")
        if self.eviction_min_episodes and (
                self.placement != "learned" or self.feedback not in ("history", "joint")):
            raise ValueError("redundancy eviction requires learned placement and prefix credit")
        if self.rolling_validation and not self.validate_accumulation:
            raise ValueError("rolling validation requires accumulation validation")
        if self.validate_accumulation and not (self.accumulate and self.reinterpret):
            raise ValueError("accumulation validation requires accumulation and reinterpretation")
        if not isinstance(self.slots, int) or self.slots < 1:
            raise ValueError("positive register capacity required")
        if not isinstance(self.budget, int) or self.budget not in (0, 1, 2):
            raise ValueError("at most two internal operations")
        if self.second not in ("disabled", "always", "spare", "adaptive"):
            raise ValueError("unknown second read policy")
        if self.feedback not in ("off", "observe", "read", "write", "both", "paired", "pooled",
                                  "delayed_write", "delayed", "history", "joint"):
            raise ValueError("unknown register feedback mode")
        if self.placement not in ("learned", "fifo", "first"):
            raise ValueError("unknown register placement")
        if self.explore_pairs or self.accumulate:
            if (self.budget != 2 or self.placement != "learned" or self.second != "adaptive"
                    or self.slots != 2 or self.feedback not in ("history", "joint")):
                raise ValueError("pair and sum trials require two adaptive learned slots and prefix credit")
        if self.scope not in ("node", "record", "adaptive"):
            raise ValueError("unknown evidence scope")
        if any(type(n) is not int or n < 0 for n in (self.concept_lag, self.value_concepts)):
            raise ValueError("concept lag and capacity must be nonnegative integers")
        if self.value_concepts and not self.reinterpret:
            raise ValueError("value concepts require separate factual and decision heads")
        if self.recursive_value and not self.value_concepts:
            raise ValueError("recursive value proposals require a value concept budget")
        if not 0 <= self.exploration <= 1 or not 0 <= self.min_effect < np.inf:
            raise ValueError("invalid exploration or effect threshold")
        if self.self_observed_control and (
                self.second != "disabled" or self.feedback != "off"
                or self.explore_pairs or self.accumulate or self.reinterpret):
            raise ValueError(
                "self-observed control requires the isolated factual register path"
            )


@dataclass(frozen=True)
class RegisterStep:
    before: tuple[int, int]
    query: Components
    read: Components
    source: int | None
    written: bool
    evicted: int | None
    retained: tuple[int, ...]
    read_effect: float
    write_effect: float
    exploring: bool
    second_read: Components = ()
    second_source: int | None = None
    second_effect: float = 0.
    write_gain: float = 0.
    version: int = 0
    policy: RegisterConfig | None = None
    proposed_victim: int | None = None
    replacement_delta: float = 0.
    matched_support: int = 0
    derived: Components = ()
    pair_effect: float = 0.
    operation_trace: tuple[OperationCandidate, ...] = ()
    redundant_input: bool = False
    evicted_redundant: bool = False
    pair_forecast: float = 0.
    forecast_support: int = 0

    @property
    def payload(self):
        return self.derived or self.query

    @property
    def operations(self):
        return int(bool(self.read)) + int(bool(self.second_read)) + int(self.written)


class DecisionRegisters:
    """FittedQ state map plus a lookup of its observed action contrasts.

    The lookup is rebuilt from real reads. Neither record ids, timestamps,
    slot addresses nor unexecuted reads are features. A shared change in
    all action values conveys no preference information.
    """

    def __init__(self, config, axes, quadratic=True, *, action_space=()):
        self.config = config
        self.axes = tuple(axes)
        self.quadratic = quadratic
        self.action_space = tuple(int(action) for action in action_space)
        # Fix the Q layout at construction, even when ablating reads later.
        self.paired = config.second != "disabled"
        self.self_observed_policy = (
            SelfObservedOperationPolicy(
                exploration=config.exploration,
                axes=config.self_observation_axes,
            )
            if config.self_observed_control else None
        )
        self.observation_weight = None
        self.observation_target_dim = None
        self.second_effects = {}
        self.relevance = {}
        self.retention = {}
        self.marginal = {}
        self.queries = set()
        self.fitted = False
        self.version = 0
        self.feedback = RegisterFeedback()
        self.delayed = DelayedCredit()
        self.feedback_support = set()
        self.value_graph = None
        self.value_report = {}
        self.accumulation_report = None
        self.active_policy = None
        self.pending_policy = None
        self.support = {}
        self.query_axes = None
        self.common = None
        self.redundant_at = {}
        self.matched_evidence = {}
        self.summary_offset = 1 + max((n for n, _ in self.axes), default=0)

    def observe_episode(self, steps):
        """Training only. Keep the intersection, never a growing episode log."""
        present = {event.query for event in steps}
        if self.common is None:
            self.common = present
        else:
            self.common.intersection_update(present)

    def varying(self, binding):
        return self.common is None or binding not in self.common

    def _protected(self):
        used = {b for (_, b), stat in self.delayed.storage.items() if stat.correction > 0}
        return used | {b for b, score in self.delayed.potential.items() if score > 0}

    def redundant(self, t, binding):
        if self.redundant_at.get(t) == binding:
            return True
        if self.config.eviction_min_contexts:
            evidence = self.matched_evidence.get(t)
            return bool(evidence and not evidence.protected and binding in evidence.variants)
        return False

    def _find_redundant(self, rows):
        """Only invariant observations with invariant occurrence times compete last.

        Retain the intersection of one episode's positions, never the history.
        A shift, omission or extra occurrence invalidates the whole binding.
        """
        reference = None
        stable = set()
        count = 0
        diverse = False
        for _, episode in _episodes(rows):
            if not episode or any("register_step" not in r.state.info for r in episode):
                continue
            positions = defaultdict(list)
            for row in episode:
                positions[row.state.info["register_step"].query].append(row.step)
            count += 1
            if reference is None:
                reference = positions
                stable = set(positions)
            else:
                diverse |= positions != reference
                stable = {b for b in stable if positions.get(b) == reference[b]}
                if not stable:
                    return {}
        if not diverse or count < self.config.eviction_min_episodes:
            return {}
        # Preserve even a specialized use that was masked by a larger loss
        # elsewhere. Raw and derived records have disjoint namespaces.
        stable.difference_update(self._protected())
        return {t: b for b in stable if b for t in reference[b]}

    @property
    def accumulation_enabled(self):
        if not self.config.validate_accumulation:
            return self.config.accumulate
        return self.accumulation_report is not None and self.accumulation_report.accepted

    def reduce(self, binding, query):
        # A disjoint namespace distinguishes a sum from an equally valued
        # observation. No operands or trajectory are carried in the slot.
        offset = self.summary_offset
        old = {(n-offset if n >= offset else n, i): x for n, i, x in binding}
        if len(old) != len(query) or any((n, i) not in old for n, i, _ in query):
            return ()
        result = tuple((n+offset, i, old[n, i]+x) for n, i, x in query)
        return result if all(np.isfinite(x) for _, _, x in result) else ()

    @property
    def evidence_width(self):
        return len(self.axes) if self.config.concept_lag else None

    def fit(self, rows):
        # Only the external selection step can replace the concept basis.
        pass

    def _self_supervised_features(self, state, action=None):
        """Stable observation features for the auxiliary self-supervised head."""
        raw = state.as_array()
        if self.config.concept_lag:
            raw = raw[:len(self.axes)]
        parts = [raw, self._vector(state.info.get("register_read", ()))]
        if self.paired:
            parts.append(self._vector(state.info.get("register_second_read", ())))
        features = np.concatenate(parts)
        if action is not None and self.action_space:
            onehot = np.zeros(len(self.action_space), dtype=float)
            if action in self.action_space:
                onehot[self.action_space.index(action)] = 1.0
            features = np.concatenate((features, onehot))
        return np.concatenate((features, [1.0]))

    def _fit_self_supervised(self, rows, value):
        if not self.config.self_observed_control or not rows:
            return
        selected = list(rows[-2048:])
        designs, targets = [], []
        for row in selected:
            target = np.asarray(row.next_state.as_array(), dtype=float)
            if not np.isfinite(target).all():
                continue
            actual = row.state
            baseline = replace(actual, info={
                **actual.info, "register_read": (), "register_second_read": (),
            })
            x_actual = self._self_supervised_features(actual, row.action)
            x_base = self._self_supervised_features(baseline, row.action)
            if not (np.isfinite(x_actual).all() and np.isfinite(x_base).all()):
                continue
            designs.extend((x_actual, x_base))
            targets.extend((target, target))
        if not designs:
            return
        x = np.stack(designs)
        y = np.stack(targets)
        ridge = max(float(getattr(value, "ridge", 1e-4)), 1e-8)
        gram = x.T @ x + ridge * np.eye(x.shape[1])
        rhs = x.T @ y
        try:
            weight = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            weight = np.linalg.lstsq(x, y, rcond=None)[0]
        if not np.isfinite(weight).all():
            return
        self.observation_weight = weight
        self.observation_target_dim = int(weight.shape[1])

    def self_supervised_prediction(self, state, action=None):
        if self.observation_weight is None:
            return None
        features = self._self_supervised_features(state, action)
        if features.shape != (self.observation_weight.shape[0],):
            return None
        prediction = features @ self.observation_weight
        return prediction if np.isfinite(prediction).all() else None

    def self_supervised_loss(self, state, action, target):
        prediction = self.self_supervised_prediction(state, action)
        if prediction is None:
            return None
        target = np.asarray(target, dtype=float).reshape(-1)
        if target.shape != prediction.shape or not np.isfinite(target).all():
            return None
        difference = target - prediction
        loss = float(np.mean(difference * difference))
        return loss if np.isfinite(loss) else None

    def self_supervised_gain(self, state, action, target):
        if self.observation_weight is None:
            return None
        baseline = replace(state, info={
            **state.info, "register_read": (), "register_second_read": (),
        })
        loss_base = self.self_supervised_loss(baseline, action, target)
        loss_assisted = self.self_supervised_loss(state, action, target)
        if loss_base is None or loss_assisted is None:
            return None
        return loss_base - loss_assisted

    def _vector(self, binding):
        # Both register policies encode derived values in the same disjoint
        # namespace. Decode the record by its origin, independent of policy.
        if binding and binding[0][0] >= self.summary_offset:
            values = {(n-self.summary_offset, i): x for n, i, x in binding}
        else:
            values = {(n, i): x for n, i, x in binding}
        parts = [float(bool(binding)), *(values.get(axis, 0.) for axis in self.axes)]
        if self.paired:
            parts.extend(float(axis in values) for axis in self.axes)
        return np.asarray(parts)

    @staticmethod
    def _products(x):
        return np.concatenate([v*x[i:] for i, v in enumerate(x)])

    def transform(self, state):
        first = self._vector(state.info.get("register_read", ()))
        if self.paired:
            # Sum and outer product of the difference identify an unordered
            # pair. Swapping reads negates the difference, leaving all products
            # unchanged. Reordering input axes only permutes feature columns.
            second = self._vector(state.info.get("register_second_read", ()))
        raw = state.as_array()
        if self.config.concept_lag:
            # The auxiliary window is private to the two concept consumers.
            # Never expose its raw history to either regression head.
            raw = raw[:len(self.axes)]
        x = np.concatenate((raw, first + second if self.paired else first))
        parts = [x]
        if self.quadratic:
            parts.append(self._products(x))
            if self.paired:
                parts.append(self._products(first - second))
        graph = getattr(self, "value_graph", None)
        if graph is not None:
            values = state.as_array()
            if self.config.concept_lag:
                d = len(self.axes)
                values = np.concatenate((raw, values[2*d:]))
            parts.append(graph.columns(values[None])[0])
        return np.concatenate([*parts, [1.]])

    def _keys(self, binding):
        if self.config.scope == "adaptive":
            return (*binding, *(("pair", a, b) for a, b in combinations(self._recurring(binding), 2)),
                    ("record", binding))
        return binding if self.config.scope == "node" else (binding,)

    def _recurring(self, binding):
        if self.query_axes is None:
            return binding
        return tuple(atom for atom in binding if atom[:2] in self.query_axes)

    def effect(self, binding, query=None):
        score = self._contrast(binding, query)
        if self.config.feedback in ("delayed_write", "delayed", "history", "joint"):
            if query is None:
                credit = self.delayed.writes.get(binding, 0.)
                if self.config.explore_pairs and binding in self.delayed.potential:
                    credit = max(credit, self.delayed.potential[binding])
                return score + credit
            if self.config.feedback != "delayed_write":
                stat = self.delayed.access.get((query, binding))
                return score + (stat.correction if stat else 0.)
            return score
        if query is None and self.config.feedback in ("write", "both"):
            stats = self.feedback.writes.get(binding)
        elif query is not None and self.config.feedback in ("read", "both"):
            stats = self.feedback.first.get((query, binding))
        else:
            return score
        return score + (stats.correction if stats else 0.)

    def second_effect(self, query, first):
        # The decision contrast uses the same projected query and content
        # axes as relevance. Factual feedback keys below stay raw.
        key = (self._recurring(query), self._recurring(first))
        score = self.second_effects.get(key, 0.)
        if self.config.feedback in ("read", "both"):
            stats = self.feedback.second.get((query, first))
            if stats:
                score += stats.correction
        return score

    def _feedback_ready(self):
        mode = self.config.feedback
        if mode in ("read", "both", "write"):
            tables = []
            if mode in ("read", "both"):
                tables.extend((self.feedback.first, self.feedback.second))
            if mode in ("write", "both"):
                tables.append(self.feedback.writes)
            return any(
                stat.correction != 0. for table in tables for stat in table.values()
            )
        if mode in ("paired", "pooled"):
            table = (self.feedback.conditioned if mode == "paired"
                     else self.feedback.pooled)
            return any(
                stat.correction != 0.
                for groups in table.values() for stat in groups.values()
            )
        return False

    def choose_replacement(self, query, items):
        """Evaluate each possible eviction with its own surviving contents."""
        mode = self.config.feedback
        if mode not in ("paired", "pooled") or len(items) == 1:
            return min(items, key=lambda b: (self.effect(b.content), -b.age)), 0., 0
        best, best_gain = None, None
        for item in items:
            peers = (b.content for b in items if b.slot != item.slot)
            delta, support = self.feedback.replacement(
                query, item.content, peers, pooled=mode == "pooled")
            gain = (delta - self.effect(item.content), item.age)
            if best_gain is None or gain > best_gain:
                best, best_gain = (item, delta, support), gain
        return best

    def _contrast(self, binding, query):
        if self.config.scope == "adaptive":
            if query is not None:
                query = self._recurring(query)
            unseen = query is not None and self.config.backoff and query not in self.queries

            def lookup(k):
                if query is None or unseen:
                    table = self.marginal if unseen else self.retention
                    return table.get(k, 0.), self.support.get(k, 0)
                return self.relevance.get((query, k), 0.), self.support.get((query, k), 0)
            score, n = lookup(("record", binding))
            if n >= 2:
                return score
            pairs = [lookup(("pair", a, b)) for a, b in combinations(self._recurring(binding), 2)]
            supported = [score for score, n in pairs if n >= 2]
            if supported:
                return max(supported)
            return max((lookup(k)[0] for k in binding), default=0.)
        if query is None:
            return max((self.retention.get(k, 0.) for k in self._keys(binding)), default=0.)
        # A new query is missing evidence, not evidence for abstaining.
        # An observed query with little action contrast can still abstain.
        if self.config.backoff and query not in self.queries:
            return max((self.marginal.get(k, 0.) for k in self._keys(binding)), default=0.)
        return max((self.relevance.get((query, k), 0.) for k in self._keys(binding)), default=0.)

    def review(self, value, rows, *, fitted_rows=None):
        if self.config.validate_accumulation and not self.config.rolling_validation:
            from .register_validation import validate_accumulation
            self.accumulation_report = validate_accumulation(self, value, rows)
        mode = self.config.feedback
        if self.config.explore_pairs or self.config.accumulate:
            observed = None
            for _, episode in _episodes(rows):
                if episode and all("register_step" in r.state.info for r in episode):
                    present = {r.state.info["register_step"].query for r in episode}
                    observed = present if observed is None else observed & present
            if observed is not None:
                self.common = (observed if self.common is None
                               else self.common & observed)
        if mode in ("history", "joint"):
            self.delayed = DelayedCredit.review(rows, value, conditioning=mode,
                                                explore_pairs=self.config.explore_pairs,
                                                predictive_pairs=self.config.predictive_pairs)
        elif mode in ("delayed_write", "delayed"):
            self.delayed = DelayedCredit.review(rows, value)
        else:
            self.delayed = DelayedCredit()
        if self.config.eviction_min_episodes:
            self.redundant_at = self._find_redundant(rows)
        if self.config.eviction_min_contexts:
            self.matched_evidence = matched_redundancy(
                rows, self.config.eviction_min_contexts, self._protected(),
                self.config.eviction_min_episodes)
        if self.config.feedback != "off":
            self.feedback = RegisterFeedback.review(rows, value)
            self.feedback_support = support_index(rows if fitted_rows is None else fitted_rows,
                                                  width=self.evidence_width)
        else:
            self.feedback = RegisterFeedback()
            self.feedback_support = set()
        # Estimate the effect of changing the binding at a fixed query.
        # Balance distinct contents so one popular binding cannot suppress
        # its own measured effect. Repeated episodes provide support only.
        samples = defaultdict(dict)
        pairs = defaultdict(dict)
        seen = set()
        self.query_axes = None
        if self.config.scope == "adaptive":
            # A completely unique coordinate makes every query a singleton.
            # Project only the contrast lookup, never the stored observation,
            # factual credit key, or feature input.
            first_seen = {}
            self.query_axes = set()
            for row in rows:
                if row.state.info.get("register_read"):
                    for atom in observed_components(row.state):
                        if first_seen.setdefault(atom, row.episode) != row.episode:
                            self.query_axes.add(atom[:2])
        for row in rows:
            if "register_view" in row.state.info:
                raise ValueError("reconstructed reads cannot earn operation credit")
            key = (row.episode, row.step)
            binding = row.state.info.get("register_read")
            if not binding or key in seen:
                continue
            seen.add(key)
            query = observed_components(row.state)
            q = value.q_values(row.state)
            second = row.state.info.get("register_second_read")
            if self.paired and second:
                # The pair representation is symmetric. Either binding can
                # serve as the known first item, once per real observation.
                pair_query = self._recurring(query)
                first_key, second_key = (self._recurring(binding),
                                         self._recurring(second))
                for known, other in {(first_key, second_key),
                                     (second_key, first_key)}:
                    entries = pairs[pair_query, known]
                    total, count = entries.get(other, (0., 0))
                    entries[other] = (total + q, count + 1)
                continue
            entries = samples[self._recurring(query)]
            if binding in entries:
                old, count = entries[binding]
                entries[binding] = (old + (q - old) / (count + 1), count + 1)
            else:
                entries[binding] = (q, 1)
        self.relevance = {}
        self.retention = {}
        self.support = {}
        self.queries = set()
        effects = defaultdict(list)
        for query, entries in samples.items():
            if len(entries) < 2:
                continue
            self.queries.add(query)
            mean = np.mean([q for q, _ in entries.values()], axis=0)
            groups = defaultdict(list)
            for binding, evidence in entries.items():
                for key in self._keys(binding):
                    groups[key].append(evidence)
            for key, items in groups.items():
                if len(items) == len(entries):
                    continue
                q = np.mean([v for v, _ in items], axis=0)
                count = sum(n for _, n in items)
                effect = float(np.ptp(q - mean)) * count / (count + 1)
                self.relevance[query, key] = effect
                if self.config.scope == "adaptive":
                    self.support[query, key] = count
                    if key not in self.retention or effect > self.retention[key]:
                        self.support[key] = count
                effects[key].append(effect)
                # A binding can matter at a later query even when reading it
                # now would be useless. Preserve the best supported context.
                self.retention[key] = max(effect, self.retention.get(key, 0.))
        self.marginal = {k: float(np.mean(v)) for k, v in effects.items()}
        self.second_effects = {}
        for key, choices in pairs.items():
            # Expected value of choosing after the extra observation versus
            # choosing one action for all observed completions of this read.
            # Common shifts and changes preserving the argmax cancel out.
            if len(choices) > 1:
                totals = [total for total, _ in choices.values()]
                n = sum(count for _, count in choices.values())
                gain = np.max(totals, axis=1).sum() - np.max(np.sum(totals, axis=0))
                self.second_effects[key] = max(0., float(gain)) / (n + 1)
        # Double reads can provide delayed evidence even if there is no
        # contrast between single reads yet. End compulsory exploration once
        # any configured decision signal has nonzero evidence.
        self.fitted = bool(
            self.relevance
            or self.delayed.writes
            or self.delayed.potential
            or any(s.correction > self.config.min_effect
                   for s in self.delayed.pair_forecast.values())
            or any(score > 0. for score in self.second_effects.values())
            or self._feedback_ready()
        )
        if self.config.self_observed_control:
            self._fit_self_supervised(rows, value)
        self.version += 1
        if self.config.rolling_validation:
            from .register_validation import review_rolling
            review_rolling(self, value, rows)

    def reinterpret(self, rows):
        """Recompute decision features, keeping the real trajectory intact.

        Each prefix is visited once with the current policy and no exploration.
        A replay tail missing its initial context keeps its factual reads.
        The absence of register_view identifies such rows. No counterfactual
        external action, signal, transition or extra training row is created.
        """
        result = []
        by_episode = defaultdict(list)
        for i, row in enumerate(rows):
            if "register_view" in row.state.info:
                raise ValueError("expected factual register history")
            by_episode[row.episode].append(i)
            result.append(row)
        for episode, indices in by_episode.items():
            indices.sort(key=lambda i: result[i].step)
            steps = [result[i].step for i in indices]
            if len(set(steps)) != len(steps):
                raise ValueError("duplicate register history position")
            if any(result[i].signal.done for i in indices[:-1]):
                raise ValueError("register history continues after terminal")
            if steps[0] != 0 or steps[-1] != len(indices) - 1:
                continue
            session = self.episode(episode)
            views = []
            for i in indices:
                state = result[i].state
                _, event = session.decide(state)
                views.append(event)
            last = result[indices[-1]]
            # A truncated rollout still bootstraps from the observed successor.
            views.append(None if last.signal.done else session.decide(last.next_state)[1])
            for j, i in enumerate(indices):
                row = result[i]
                result[i] = replace(
                    row, state=self._view(row.state, views[j]),
                    next_state=self._view(row.next_state, views[j+1]))
        return result

    @staticmethod
    def _view(state, event):
        if event is not None and observed_components(state) != event.query:
            raise ValueError("register history disagrees with observed successor")
        return replace(state, info={
            **state.info, "register_view": event,
            "register_read": event.read if event else (),
            "register_second_read": event.second_read if event else (),
        })

    def episode(self, episode, *, seed=None):
        policy = self.active_policy if self.config.rolling_validation else None
        return RegisterSession(policy or self, episode, seed)


class RegisterSession:
    """Ephemeral operating state. Evaluation has no RNG or learning writes."""

    def __init__(self, model, episode, seed):
        self.model = model
        self.runtime = MemoryRuntime(
            model.config.slots, policy="lru", schema="observed-state-v1",
        )
        self.bank = self.runtime.bank
        self.episode = episode
        self.step = 0
        self.rng = None if seed is None else np.random.default_rng(seed)
        # Interleave ordinary exploration episodes so that raw and single
        # reads remain represented in factual training data.
        self.pair_trial = model.config.explore_pairs and seed is not None and self.rng.random() < .5
        self.sum_trial = model.config.accumulate and (seed is None or self.rng.random() < .5)
        self.arrivals = 0
        self.last_source = None
        self.write_ops = {}

    def _decide_self_observed(self, state, query, pos, schema, view):
        cfg = self.model.config
        policy = self.model.self_observed_policy
        if policy is None:
            raise ValueError("self-observed control policy is missing")
        self.last_source = None
        candidates = [OperationCandidate.bypass()]
        if cfg.budget >= 1:
            for binding in view.bindings:
                candidates.append(OperationCandidate.read(binding.slot))
        if cfg.budget >= 2 and query:
            for binding in view.bindings:
                if self.model.reduce(binding.content, query):
                    candidates.append(OperationCandidate.merge(binding.slot))
        if cfg.budget >= 1 and query:
            if len(view.bindings) < cfg.slots:
                candidates.append(OperationCandidate.write())
            else:
                for binding in view.bindings:
                    if binding.content != query:
                        candidates.append(OperationCandidate.write(binding.slot))
        candidate = policy.choose(view, candidates)
        features = (None if policy.last_features is None
                    else policy.last_features.copy())
        read = ()
        source = None
        written = False
        evicted = None
        derived = ()
        write_record = None
        if candidate.kind == "read":
            outcome = self.runtime.execute(candidate)
            read = outcome.content
            source = outcome.origin[1] if outcome.origin is not None else None
        elif candidate.kind == "merge":
            binding = next(
                item for item in view.bindings if item.slot == candidate.slots[0]
            )
            read = binding.content
            source = binding.source[1] if binding.source else None
            derived = self.model.reduce(read, query)
            node = MemoryNode(
                self.step, "observation", context=MemoryContext(
                    episode=self.episode, step=self.step, schema=schema,
                    nodes=NodeContext(observed=derived)),
                stats={"count": 1, "support": 1.})
            outcome = self.runtime.execute(candidate, node=node)
            written = outcome.written
            evicted = outcome.evicted
            if written:
                write_record = (candidate, features)
        elif candidate.kind == "write":
            node = MemoryNode(
                self.step, "observation", context=MemoryContext(
                    episode=self.episode, step=self.step, schema=schema,
                    nodes=NodeContext(observed=query)),
                stats={"count": 1, "support": 1.})
            outcome = self.runtime.execute(candidate, node=node)
            written = outcome.written
            evicted = outcome.evicted
            if written:
                write_record = (candidate, features)
        else:
            outcome = self.runtime.note(candidate)
        if write_record is not None:
            self.write_ops[self.step] = write_record
        self.last_source = source
        trace = RegisterStep(
            pos, query, read, source, written, evicted,
            self.runtime.retained(), 0., 0., False, (), None, 0., 0.,
            self.model.version, cfg, evicted, 0., 0., derived, 0.,
            operation_trace=(candidate,))
        self.step += 1
        return replace(state, info={
            **state.info, "register_read": read, "register_second_read": (),
        }), trace

    def settle_self_supervised(self, state, action, target, *, discount=1.0):
        """Settle the chosen operation from the auxiliary prediction objective."""
        if not self.model.config.self_observed_control:
            return None
        policy = self.model.self_observed_policy
        if policy is None or policy.pending is None:
            return None
        candidate = policy.pending[0]
        if candidate.kind in ("bypass", "write"):
            policy.settle_gain(None)
            return 0.0
        gain = self.model.self_supervised_gain(state, action, target)
        policy.settle_gain(gain)
        if (gain is not None and gain != 0. and self.last_source is not None
                and self.last_source in self.write_ops):
            source_candidate, source_features = self.write_ops[self.last_source]
            lag = max(self.step - 1 - self.last_source, 0)
            policy.update(
                source_candidate, source_features,
                gain * (float(discount) ** lag),
            )
        return gain

    def decide(self, state, observer=None):
        cfg = self.model.config
        if cfg.second != "disabled" and not self.model.paired:
            raise ValueError("second reads require a paired Q layout at construction")
        query = observed_components(state)
        pos = (self.episode, self.step)
        schema = "observed-state-v1"
        self.runtime.tick()
        view = self.runtime.observe(query, before=pos)
        if observer is not None:
            observer(view)
        if cfg.self_observed_control:
            return self._decide_self_observed(state, query, pos, schema, view)
        items = view.bindings
        explore = self.rng is not None and (
            not self.model.fitted or self.rng.random() < cfg.exploration)
        remaining = cfg.budget
        varied = (cfg.accumulate or cfg.explore_pairs) and self.model.varying(query)
        self.arrivals += int(varied)
        pair_trial = self.pair_trial and explore
        redundant_input = False
        expendable = ()
        if cfg.eviction_min_episodes and not explore and len(items) == cfg.slots:
            redundant_input = self.model.redundant(self.step, query)
            expendable = tuple(b for b in items
                               if self.model.redundant(b.source[1], b.content))
        pair_effect = 0.
        forecast = None
        forecast_effect = 0.
        if cfg.explore_pairs and len(items) == 2 and not explore:
            pair = tuple(sorted(b.content for b in items))
            evidence = self.model.delayed.pair_access.get((query, pair))
            if evidence:
                pair_effect = evidence.correction
            if cfg.predictive_pairs:
                forecast = self.model.delayed.pair_forecast.get((query, pair))
                if forecast:
                    forecast_effect = forecast.correction
        # A reduction is an explicit read followed by an in-place write.
        # Prefer continuing a reduction over losing another raw observation.
        merge = None
        accumulate = self.sum_trial if explore else self.model.accumulation_enabled
        # An in-place reduction needs no extra slot. Reclamation must not
        # turn a valid merge into an unrelated raw write.
        if (accumulate and varied and query and len(items) == cfg.slots
                and not redundant_input):
            if explore or pair_effect <= cfg.min_effect:
                candidates = [b for b in items if b not in expendable
                              and self.model.varying(b.content)]
                if candidates:
                    summaries = [b for b in candidates if b.content[0][0] >= self.model.summary_offset]
                    choices = summaries or candidates
                    if explore:
                        merge = choices[int(self.rng.integers(len(choices)))]
                    else:
                        merge = min(choices, key=lambda b: (self.model.effect(b.content), -b.age))
        read, source, effect = (), None, 0.
        read_slot = second_slot = write_slot = None
        if items and remaining:
            if merge is not None:
                selected = merge
                effect = self.model.effect(selected.content, query)
            elif explore:
                # No-read samples also anchor the immediate prediction.
                idx = int(self.rng.integers(len(items) + int(not pair_trial and cfg.second != "always")))
                selected = items[idx] if idx < len(items) else None
            else:
                selected = max(items, key=lambda b: (self.model.effect(b.content, query), b.age))
                effect = self.model.effect(selected.content, query)
                if max(effect, pair_effect) <= cfg.min_effect and cfg.second != "always":
                    selected = None
            if selected is not None:
                outcome = self.runtime.read(
                    selected.slot, operation=OperationCandidate.read(selected.slot),
                )
                read = outcome.content
                source = outcome.origin[1] if outcome.origin is not None else None
                read_slot = int(selected.slot)
                remaining -= 1

        # Decide whether to admit the current observation for future reads.
        # A read never implicitly pins, refreshes or releases its slot.
        derived = self.model.reduce(read, query) if merge is not None else ()
        payload = derived or query
        score = self.model.effect(payload)
        victim = None
        proposed, delta, support = None, 0., 0
        write = bool(remaining and query and not redundant_input)
        if write and len(items) == cfg.slots:
            if derived:
                victim = merge
            elif cfg.placement == "fifo":
                victim = max(items, key=lambda b: b.age)
            elif cfg.placement == "first":
                victim = min(items, key=lambda b: b.age) if len(items) > 1 else None
            elif pair_trial:
                if varied:
                    stale = [b for b in items if not self.model.varying(b.content)]
                    index = int(self.rng.integers(max(self.arrivals, len(items))))
                    if stale:
                        victim = stale[int(self.rng.integers(len(stale)))]
                    elif index < len(items):
                        victim = items[index]
            elif explore:
                # Reservoir sampling gives every observed position a chance
                # to survive until a distant query during cold start.
                index = int(self.rng.integers(self.step + 1))
                victim = items[index] if index < len(items) else None
            elif all(b.content != query for b in items):
                candidate, delta, support = self.model.choose_replacement(query, expendable or items)
                proposed = candidate.record
                if expendable or score + delta > self.model.effect(candidate.content) + cfg.min_effect:
                    victim = candidate
            write = victim is not None
        reclaim = bool(victim and victim in expendable)
        cost = self.model.effect(victim.content) if victim and not reclaim else 0.
        gain = (score - cost + delta) if write else 0.
        # A pair can be informative even when neither member earned a solo
        # read. Start that pair only after admission has left both ops free.
        if not write and not read and remaining == 2 and forecast_effect > cfg.min_effect:
            selected = max(items, key=lambda b: (self.model.effect(b.content, query), b.age))
            effect = self.model.effect(selected.content, query)
            outcome = self.runtime.read(selected.slot, operation=OperationCandidate.read(selected.slot))
            read, source, read_slot = outcome.content, outcome.origin[1], int(selected.slot)
            remaining -= 1
        second, second_source, second_effect = (), None, 0.
        if not derived and read and remaining and len(items) > 1 and cfg.second != "disabled":
            others = [b for b in items if b.slot != selected.slot]
            second_effect = self.model.second_effect(query, read)
            if cfg.second == "spare":
                again = not write
            elif cfg.second == "always":
                again = True
            elif pair_trial:
                again = not write
            elif explore:
                again = self.rng.random() < .5
            else:
                again = max(second_effect, pair_effect) > max(cfg.min_effect, gain)
                # A forecast may spend spare capacity, never cancel a
                # chosen write or claim its own storage credit.
                if not write and forecast_effect > cfg.min_effect:
                    again = True
            if again:
                if explore:
                    other = others[int(self.rng.integers(len(others)))]
                else:
                    rank = (self.model.effect if cfg.feedback in ("delayed", "history", "joint")
                            else self.model._contrast)
                    other = max(others, key=lambda b: (rank(b.content, query), b.age))
                outcome = self.runtime.read(
                    other.slot, operation=OperationCandidate.read(other.slot),
                )
                second = outcome.content
                second_source = outcome.origin[1] if outcome.origin is not None else None
                second_slot = int(other.slot)
                write, victim = False, None
        if write:
            operation = (
                OperationCandidate.merge(victim.slot if victim is not None else read_slot)
                if derived else
                OperationCandidate.write(victim.slot if victim is not None else None)
            )
            outcome = self.runtime.write(
                MemoryNode(
                    self.step, "observation", context=MemoryContext(
                        episode=self.episode, step=self.step, schema=schema,
                        nodes=NodeContext(observed=payload)),
                    stats={"count": 1, "support": 1.}),
                slot=victim.slot if victim is not None else None,
                operation=operation,
            )
            if outcome.written:
                write_slot = outcome.slot
            else:
                write = False
        if derived and write and write_slot is not None:
            operation_trace = (OperationCandidate.merge(write_slot),)
        else:
            operations = []
            if read_slot is not None:
                operations.append(OperationCandidate.read(read_slot))
            if second_slot is not None:
                operations.append(OperationCandidate.read(second_slot))
            if write and write_slot is not None:
                operations.append(OperationCandidate.write(write_slot))
            operation_trace = tuple(operations)
        trace = RegisterStep(
            pos, query, read, source, write, victim.record if victim else None,
            self.runtime.retained(), effect, score, explore,
            second, second_source, second_effect, gain, self.model.version, cfg,
            proposed, delta, support, derived, pair_effect,
            operation_trace=operation_trace, redundant_input=redundant_input,
            evicted_redundant=write and reclaim, pair_forecast=forecast_effect,
            forecast_support=forecast.support if forecast else 0)
        self.step += 1
        return replace(state, info={**state.info, "register_read": read,
                                    "register_second_read": second}), trace
