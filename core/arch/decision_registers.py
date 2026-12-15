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
from .memory_registers import MemoryRegisterBank
from .register_feedback import DelayedCredit, RegisterFeedback, _episodes, support_index
from .self_observation import Components, RegisterObservation, observed_components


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

    def __post_init__(self):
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

    def __init__(self, config, axes, quadratic=True):
        self.config = config
        self.axes = tuple(axes)
        self.quadratic = quadratic
        # Fix the Q layout at construction, even when ablating reads later.
        self.paired = config.second != "disabled"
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
        self.support = {}
        self.query_axes = None
        self.common = None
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

    def _vector(self, binding):
        if self.config.accumulate and binding and binding[0][0] >= self.summary_offset:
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
        score = self.second_effects.get((query, first), 0.)
        if self.config.feedback in ("read", "both"):
            stats = self.feedback.second.get((query, first))
            if stats:
                score += stats.correction
        return score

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
        mode = self.config.feedback
        if self.config.explore_pairs or self.config.accumulate:
            self.common = None
            for _, episode in _episodes(rows):
                if episode and all("register_step" in r.state.info for r in episode):
                    self.observe_episode(r.state.info["register_step"] for r in episode)
        if mode in ("history", "joint"):
            self.delayed = DelayedCredit.review(rows, value, conditioning=mode,
                                                explore_pairs=self.config.explore_pairs)
        elif mode in ("delayed_write", "delayed"):
            self.delayed = DelayedCredit.review(rows, value)
        else:
            self.delayed = DelayedCredit()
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
                for known, other in {(binding, second), (second, binding)}:
                    entries = pairs[query, known]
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
        # contrast between single reads yet. End compulsory exploration.
        self.fitted = bool(self.relevance or self.delayed.writes or self.delayed.potential)
        self.version += 1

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
        return RegisterSession(self, episode, seed)


class RegisterSession:
    """Ephemeral operating state. Evaluation has no RNG or learning writes."""

    def __init__(self, model, episode, seed):
        self.model = model
        self.bank = MemoryRegisterBank(model.config.slots)
        self.episode = episode
        self.step = 0
        self.rng = None if seed is None else np.random.default_rng(seed)
        # Interleave ordinary exploration episodes so that raw and single
        # reads remain represented in factual training data.
        self.pair_trial = model.config.explore_pairs and seed is not None and self.rng.random() < .5
        self.sum_trial = model.config.accumulate and (seed is None or self.rng.random() < .5)
        self.arrivals = 0

    def decide(self, state, observer=None):
        cfg = self.model.config
        if cfg.second != "disabled" and not self.model.paired:
            raise ValueError("second reads require a paired Q layout at construction")
        query = observed_components(state)
        pos = (self.episode, self.step)
        schema = "observed-state-v1"
        self.bank.tick()
        view = RegisterObservation.capture(self.bank, query, before=pos, schema=schema)
        if observer is not None:
            observer(view)
        items = view.bindings
        explore = self.rng is not None and (
            not self.model.fitted or self.rng.random() < cfg.exploration)
        remaining = cfg.budget
        varied = (cfg.accumulate or cfg.explore_pairs) and self.model.varying(query)
        self.arrivals += int(varied)
        pair_trial = self.pair_trial and explore
        pair_effect = 0.
        if cfg.explore_pairs and len(items) == 2 and not explore:
            pair = tuple(sorted(b.content for b in items))
            evidence = self.model.delayed.pair_access.get((query, pair))
            if evidence:
                pair_effect = evidence.correction
        # A reduction is an explicit read followed by an in-place write.
        # Prefer continuing a reduction over losing another raw observation.
        merge = None
        if (cfg.accumulate and (not explore or self.sum_trial) and varied
                and query and len(items) == cfg.slots):
            if explore or pair_effect <= cfg.min_effect:
                candidates = [b for b in items if self.model.varying(b.content)]
                if candidates:
                    summaries = [b for b in candidates if b.content[0][0] >= self.model.summary_offset]
                    choices = summaries or candidates
                    if explore:
                        merge = choices[int(self.rng.integers(len(choices)))]
                    else:
                        merge = min(choices, key=lambda b: (self.model.effect(b.content), -b.age))
        read, source, effect = (), None, 0.
        if items and remaining:
            if merge is not None:
                selected = merge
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
                node = self.bank.read(selected.slot)
                read, source = node.context.nodes.observed, node.context.step
                remaining -= 1

        # Decide whether to admit the current observation for future reads.
        # A read never implicitly pins, refreshes or releases its slot.
        derived = self.model.reduce(read, query) if merge is not None else ()
        payload = derived or query
        score = self.model.effect(payload)
        victim = None
        proposed, delta, support = None, 0., 0
        write = bool(remaining and query)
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
                candidate, delta, support = self.model.choose_replacement(query, items)
                proposed = candidate.record
                if score + delta > self.model.effect(candidate.content) + cfg.min_effect:
                    victim = candidate
            write = victim is not None
        gain = (score - (self.model.effect(victim.content) if victim else 0.) + delta) if write else 0.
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
            if again:
                if explore:
                    other = others[int(self.rng.integers(len(others)))]
                else:
                    rank = (self.model.effect if cfg.feedback in ("delayed", "history", "joint")
                            else self.model._contrast)
                    other = max(others, key=lambda b: (rank(b.content, query), b.age))
                node = self.bank.read(other.slot)
                second, second_source = node.context.nodes.observed, node.context.step
                write, victim = False, None
        if write:
            if victim is not None:
                self.bank.invalidate(victim.slot)
            self.bank.write(MemoryNode(
                self.step, "observation", context=MemoryContext(
                    episode=self.episode, step=self.step, schema=schema,
                    nodes=NodeContext(observed=payload)),
                stats={"count": 1, "support": 1.}))
        trace = RegisterStep(
            pos, query, read, source, write, victim.record if victim else None,
            tuple(n.id for n in self.bank.read()), effect, score, explore,
            second, second_source, second_effect, gain, self.model.version, cfg,
            proposed, delta, support, derived, pair_effect)
        self.step += 1
        return replace(state, info={**state.info, "register_read": read,
                                    "register_second_read": second}), trace
