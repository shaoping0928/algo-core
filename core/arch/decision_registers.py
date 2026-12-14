"""Bounded internal operations for the fitted-Q path.

Only a committed read changes the external decision features. Writes take
effect for subsequent observations. The physical state and action history
are unchanged, including during replay.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .memory_nodes import MemoryContext, MemoryNode, NodeContext
from .memory_registers import MemoryRegisterBank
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

    def __post_init__(self):
        if not isinstance(self.slots, int) or self.slots < 1:
            raise ValueError("positive register capacity required")
        if not isinstance(self.budget, int) or self.budget not in (0, 1, 2):
            raise ValueError("at most two internal operations")
        if self.second not in ("disabled", "always", "spare", "adaptive"):
            raise ValueError("unknown second read policy")
        if self.placement not in ("learned", "fifo", "first"):
            raise ValueError("unknown register placement")
        if self.scope not in ("node", "record"):
            raise ValueError("unknown evidence scope")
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

    def fit(self, rows):
        # The layout is fixed, even on rounds with no reads.
        pass

    def _vector(self, binding):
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
        x = np.concatenate((state.as_array(), first + second if self.paired else first))
        parts = [x]
        if self.quadratic:
            parts.append(self._products(x))
            if self.paired:
                parts.append(self._products(first - second))
        return np.concatenate([*parts, [1.]])

    def _keys(self, binding):
        return binding if self.config.scope == "node" else (binding,)

    def effect(self, binding, query=None):
        if query is None:
            return max((self.retention.get(k, 0.) for k in self._keys(binding)), default=0.)
        # A new query is missing evidence, not evidence for abstaining.
        # An observed query with little action contrast can still abstain.
        if self.config.backoff and query not in self.queries:
            return max((self.marginal.get(k, 0.) for k in self._keys(binding)), default=0.)
        return max((self.relevance.get((query, k), 0.) for k in self._keys(binding)), default=0.)

    def review(self, value, rows):
        # Estimate the effect of changing the binding at a fixed query.
        # Balance distinct contents so one popular binding cannot suppress
        # its own measured effect. Repeated episodes provide support only.
        samples = defaultdict(dict)
        pairs = defaultdict(dict)
        seen = set()
        for row in rows:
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
            entries = samples[query]
            if binding in entries:
                old, count = entries[binding]
                entries[binding] = (old + (q - old) / (count + 1), count + 1)
            else:
                entries[binding] = (q, 1)
        self.relevance = {}
        self.retention = {}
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
        self.fitted = bool(self.relevance)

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
        read, source, effect = (), None, 0.
        if items and remaining:
            if explore:
                # No-read samples also anchor the immediate prediction.
                idx = int(self.rng.integers(len(items) + int(cfg.second != "always")))
                selected = items[idx] if idx < len(items) else None
            else:
                selected = max(items, key=lambda b: (self.model.effect(b.content, query), b.age))
                effect = self.model.effect(selected.content, query)
                if effect <= cfg.min_effect and cfg.second != "always":
                    selected = None
            if selected is not None:
                node = self.bank.read(selected.slot)
                read, source = node.context.nodes.observed, node.context.step
                remaining -= 1

        # Decide whether to admit the current observation for future reads.
        # A read never implicitly pins, refreshes or releases its slot.
        score = self.model.effect(query)
        victim = None
        write = bool(remaining and query)
        if write and len(items) == cfg.slots:
            if cfg.placement == "fifo":
                victim = max(items, key=lambda b: b.age)
            elif cfg.placement == "first":
                victim = min(items, key=lambda b: b.age) if len(items) > 1 else None
            elif explore:
                # Reservoir sampling gives every observed position a chance
                # to survive until a distant query during cold start.
                index = int(self.rng.integers(self.step + 1))
                victim = items[index] if index < len(items) else None
            elif all(b.content != query for b in items):
                candidate = min(items, key=lambda b: (self.model.effect(b.content), -b.age))
                if score > self.model.effect(candidate.content) + cfg.min_effect:
                    victim = candidate
            write = victim is not None
        gain = (score - (self.model.effect(victim.content) if victim else 0.)) if write else 0.
        second, second_source, second_effect = (), None, 0.
        if read and remaining and len(items) > 1 and cfg.second != "disabled":
            others = [b for b in items if b.slot != selected.slot]
            second_effect = self.model.second_effects.get((query, read), 0.)
            if cfg.second == "spare":
                again = not write
            elif cfg.second == "always":
                again = True
            elif explore:
                again = self.rng.random() < .5
            else:
                again = second_effect > max(cfg.min_effect, gain)
            if again:
                if explore:
                    other = others[int(self.rng.integers(len(others)))]
                else:
                    other = max(others, key=lambda b: (self.model.effect(b.content, query), b.age))
                node = self.bank.read(other.slot)
                second, second_source = node.context.nodes.observed, node.context.step
                write, victim = False, None
        if write:
            if victim is not None:
                self.bank.invalidate(victim.slot)
            self.bank.write(MemoryNode(
                self.step, "observation", context=MemoryContext(
                    episode=self.episode, step=self.step, schema=schema,
                    nodes=NodeContext(observed=query)),
                stats={"count": 1, "support": 1.}))
        trace = RegisterStep(
            pos, query, read, source, write, victim.record if victim else None,
            tuple(n.id for n in self.bank.read()), effect, score, explore,
            second, second_source, second_effect, gain)
        self.step += 1
        return replace(state, info={**state.info, "register_read": read,
                                    "register_second_read": second}), trace
