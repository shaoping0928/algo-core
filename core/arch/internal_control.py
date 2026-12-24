"""Budgeted internal decisions. Only a committed factual step changes the policy."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from math import isfinite, sqrt


@dataclass(frozen=True)
class InternalControlConfig:
    budget: int = 8
    cost: float = 0.
    exploration: float = 0.05
    delayed: bool = True
    log_capacity: int = 256
    separate_read_value: bool = False
    observe_facts: bool = False
    reflection: bool = False
    # Optional standalone audit stream. Never enables observations for learning.
    provenance: str | None = None

    def __post_init__(self):
        if type(self.budget) is not int or self.budget < 0:
            raise ValueError("budget must be a nonnegative integer")
        if type(self.log_capacity) is not int or self.log_capacity < 1:
            raise ValueError("log_capacity must be a positive integer")
        if type(self.delayed) is not bool:
            raise ValueError("delayed must be a boolean")
        if type(self.separate_read_value) is not bool:
            raise ValueError("separate_read_value must be a boolean")
        if type(self.observe_facts) is not bool or type(self.reflection) is not bool:
            raise ValueError("internal observation flags must be boolean")
        if self.provenance is not None and (
                not isinstance(self.provenance, str) or not self.provenance.strip()):
            raise ValueError("expected a named provenance stream")
        for value in (self.cost, self.exploration):
            if type(value) not in (float, int) or not isfinite(value) or value < 0:
                raise ValueError("expected finite nonnegative cost and exploration")

    @property
    def records_facts(self):
        return self.observe_facts or self.reflection


@dataclass(frozen=True)
class ForecastFact:
    """One observation per issued forecast. No unobserved alternatives."""
    step: int
    loss: int
    baseline_loss: int
    skipped: bool
    overflow: bool
    forecast_events: int
    trials: int
    stop_reason: str | None


@dataclass(frozen=True)
class Operation:
    index: int
    action: str
    context: tuple[int, ...]
    expected: float
    scores: tuple[tuple[str, float], ...]
    reason: str
    work: int = 0
    cost: float = 0.
    gain: float = 0.
    objects: tuple[str, ...] = ()
    # Full factual difference, recorded only on the issuing read.
    # Its share of the conserved learning credit is still in gain.
    prediction_gain: float | None = None


@dataclass(frozen=True)
class Source:
    step: int
    index: int
    action: str
    context: tuple[int, ...]


@dataclass(frozen=True)
class Credit:
    step: int
    index: int
    action: str
    gain: float


@dataclass(frozen=True)
class _Outcome:
    count: int = 0
    gain: float = 0.
    cost: float = 0.
    last: int = 0
    prediction_gain: float = 0.

    def estimate(self, config, clock, learning, prior):
        # Compare doing more work to stopping now. Exploration is available
        # only with future feedback. A skipped operation can be tried again.
        value = ((self.gain + prior) / (self.count + 1)
                 if prior is not None else self.gain / max(1, self.count))
        cost = self.cost / self.count if self.count else config.cost
        uncertainty = (config.exploration * sqrt((1 + clock - self.last) / (1 + self.count))
                       if learning else 0.)
        return value, value - cost + uncertainty


class Plan:
    """Per-forecast scratch space. No reference to the mutable policy or tree."""
    review_start = None  # Pre-upgrade checkpoints may include an in-flight plan.

    def __init__(self, config, clock, learning):
        self.config = config
        self.step = clock + 1
        self.learning = learning
        self.remaining = config.budget
        self.events = []
        self.producers = {}
        self.review_start = None

    def fork(self):
        # Settlement may be retried. Do not modify the frozen forecast trace.
        other = Plan(self.config, self.step - 1, self.learning)
        other.events = list(self.events)
        other.remaining = self.remaining
        other.producers = dict(self.producers)
        other.review_start = self.review_start
        return other

    @property
    def stopped(self):
        return (len(self.events) > (self.review_start or 0)
                and self.events[-1].action == "stop")

    def begin_review(self):
        """End the forecast phase once, without replenishing the work budget."""
        if not self.learning or self.review_start is not None:
            raise RuntimeError("expected a single post-forecast review")
        if self.config.reflection and (self.remaining or not self.stopped):
            self.review_start = len(self.events)

    def choose(self, control, actions, context, *, prior=None):
        if self.stopped:
            return None
        if self.config.reflection and self.review_start is None:
            # Cross-request observation. Use only the preceding committed
            # outcome, never an estimate of what a skipped read would return.
            # No action is mandated. Each context earns its own delayed gains.
            fact = control.last_fact if self.learning else None
            residual = fact.loss if fact and fact.stop_reason == "yield" else 0
            context = (*context, residual)
        values = [(a, *control.estimate(a, context, self.learning, prior)) for a in actions]
        if not values:
            return None
        action, expected, score = max(values, key=lambda row: row[2])
        scores = tuple((a, s) for a, _, s in values) + (("stop", 0.),)
        if self.remaining == 0 or score <= 0.:
            reason = "budget" if not self.remaining else "yield"
            self.events.append(Operation(len(self.events), "stop", context, 0., scores, reason))
            return None
        self.remaining -= 1
        self.events.append(Operation(len(self.events), action, context, expected, scores,
                                     "explore" if expected <= 0. else "estimate"))
        return action

    def finish(self, work, capacity, paths=()):
        # One operation plus its measured fraction of the local work budget.
        # Units are reads, generated paths or retained paths, not wall time.
        op = self.events[-1]
        cost = self.config.cost * (1. + work / max(1, capacity))
        self.events[-1] = replace(op, work=work, cost=cost,
                                  objects=tuple(repr(p) for p in paths[:6]))

    def origin(self, action):
        for event in self.events:
            if event.action == action:
                return Source(self.step, event.index, action, event.context)
        return None


class InternalControl:
    """Learn the signed return and measured cost of each executed operation.

    Context keys are bounded structural observations, never raw symbols, task
    IDs, episode numbers or the current unobserved target. All accounting is
    staged, including the transition log and pending provenance.
    """
    def __init__(self, config):
        from .internal_ledger import InternalLedger
        from .provenance import ProvenanceLog
        self.config = config
        self.clock = 0
        self.stats = Counter()
        self.effects = {}
        self.sources = {}
        # Preorder (operand, frozen sources) for each live formula.
        # The child's current validation history may describe another use.
        self.lineage = {}
        # An expired or rediscovered path may no longer have the same sources.
        # Keep only the versions held by the bounded operand memory.
        self.retained_lineage = {}
        self.last = self.credits = ()
        self.ledger = InternalLedger(config.log_capacity)
        self.provenance = (ProvenanceLog(config.provenance, capacity=config.log_capacity)
                           if config.provenance is not None else None)

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault("lineage", {})
        self.__dict__.setdefault("retained_lineage", {})
        self.__dict__.setdefault("provenance", None)

    def operand_lineage(self, operand, parent):
        """Lock the specific supporting version, even after child eviction."""
        from .derived_pointer import nested_operands

        if parent is None:
            return ((operand, self.sources.get(operand, ())), *self.lineage.get(operand, ()))
        inherited = self.lineage.get(parent, ())
        for i, (key, _) in enumerate(inherited):
            if key == operand:
                # A suffix would also include the right sibling when the
                # left branch is reused. Keep occurrences, not a set of keys.
                size = 1 + sum(1 for _ in nested_operands(operand))
                return inherited[i:i + size]
        return ()

    def bind_operands(self, path, origin, built, known, parents):
        """Pin each subtree to its version before this fact changed the pools."""
        from .derived_pointer import child_paths, nested_operands

        def visit(root):
            for part in child_paths(root.formula):
                if part in built:
                    yield part, origin
                    yield from visit(part)
                    continue
                owner = parents.get(part)
                if owner is not None or part in known:
                    frozen = self.operand_lineage(part, owner)
                else:
                    frozen = self.retained_lineage.get(part, ())
                if frozen:
                    yield from frozen
                else:
                    # Older checkpoints can lack provenance. Keep the shape
                    # intact without fabricating a source for missing nodes.
                    yield part, ()
                    for child in nested_operands(part):
                        yield child, ()

        return tuple(visit(path))

    def path_sources(self, path):
        refs = self.sources.get(path, ())
        for _, earlier in self.lineage.get(path, ()):
            refs += earlier
        return refs

    def plan(self, learning):
        return Plan(self.config, self.clock, learning)

    @property
    def last_fact(self):
        return self.ledger.facts[-1] if self.ledger.facts else None

    def estimate(self, action, context, learning, prior=None):
        outcome = self.effects.get((action, context), _Outcome())
        if action == "recall" and not learning and prior is None:
            # The only possible gain here was producing later knowledge.
            # Frozen inference has no validation or discovery opportunities.
            return 0., -self.config.cost
        if action == "recall" and self.config.separate_read_value:
            outcome = replace(outcome, gain=outcome.prediction_gain)
        return outcome.estimate(self.config, self.clock, learning, prior)

    def settle(self, plan, gain, contributors, sources, *, fact=None):
        from copy import copy
        if plan.step != self.clock + 1 or not plan.learning:
            raise ValueError("expected the next factual operation plan")
        if fact is not None and (fact.step != plan.step or fact.baseline_loss - fact.loss != gain
                                 or not 0 < fact.forecast_events <= len(plan.events)):
            raise ValueError("forecast fact does not match issued operation plan")
        updated = copy(self)
        updated.clock = plan.step
        updated.sources = sources
        updated.stats = self.stats.copy()
        updated.effects = self.effects.copy()
        events = list(plan.events)
        # A single signed top-1 difference, shared by this read and the
        # actual earlier operations on which the decision depended.
        earlier = tuple(dict.fromkeys(contributors)) if self.config.delayed and gain else ()
        share = gain / (1 + len(earlier))
        read = plan.origin("recall")
        if read is not None:
            events[read.index] = replace(events[read.index], gain=share, prediction_gain=gain)
        elif gain:
            raise ValueError("a prediction change requires an issued read")
        for op in events:
            updated.stats[op.action] += 1
            if op.action == "stop":
                updated.stats["stop_" + op.reason] += 1
                continue
            key = (op.action, op.context)
            old = updated.effects.get(key, _Outcome())
            updated.effects[key] = _Outcome(old.count + 1, old.gain + op.gain,
                                            old.cost + op.cost, plan.step,
                                            old.prediction_gain + (op.prediction_gain or 0.))
        for ref in earlier:
            key = (ref.action, ref.context)
            old = updated.effects[key]
            updated.effects[key] = replace(old, gain=old.gain + share)
            updated.stats["delayed_" + ref.action] += 1
        updated.stats["gain"] += gain
        updated.stats["cost"] += sum(op.cost for op in events)
        updated.last = tuple(events)
        updated.credits = tuple(Credit(ref.step, ref.index, ref.action, share) for ref in earlier)
        updated.ledger = self.ledger.append(plan.step, updated.last, updated.credits, fact=fact)
        return updated
