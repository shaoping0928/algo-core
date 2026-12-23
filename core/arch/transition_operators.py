"""Rebind frequent, useful state transitions as operators in future searches.

The source earns credit only on subsequent factual uses. Rebound expressions
enter the ordinary discovery competition and start with no outcome credit.
"""
from collections import Counter, deque
from dataclasses import dataclass
from math import fsum, isfinite


def bindings_for(term, bindings):
    """Keep only the source snapshots referenced by a particular proposal."""
    if not bindings:
        return ()
    found = {}

    def visit(node):
        if isinstance(node, tuple):
            if node in bindings:
                found[node] = bindings[node]
            for child in node[1:]:
                visit(child)

    visit(term)
    return tuple(found.items())


@dataclass(frozen=True)
class TransitionOperatorConfig:
    window: int = 32
    min_uses: int = 8
    min_positive_rate: float = 0.8
    min_mean_gain: float = 0.
    capacity: int = 8
    proposals: int = 16

    def __post_init__(self):
        for n in (self.window, self.min_uses, self.capacity, self.proposals):
            if type(n) is not int or n <= 0:
                raise ValueError("positive operator budgets required")
        if self.min_uses > self.window:
            raise ValueError("operator evidence window too short")
        for x in (self.min_positive_rate, self.min_mean_gain):
            if type(x) not in (float, int) or not isfinite(x) or x < 0:
                raise ValueError("invalid operator threshold")
        if self.min_positive_rate > 1:
            raise ValueError("invalid operator positive rate")

    def qualifies(self, gains):
        """Zero gains consume support but never count as a positive observation."""
        n = len(gains)
        return (self.min_uses <= n <= self.window
                and all(map(isfinite, gains))
                and sum(g > 0 for g in gains) / n >= self.min_positive_rate
                and fsum(g / n for g in gains) > self.min_mean_gain)


@dataclass(frozen=True)
class TransitionExpression:
    """Immutable definition, typed arguments and provenance, never recorded answers."""
    source: tuple
    revision: int
    term: tuple
    slots: tuple
    output_kind: type
    since: int
    uses: int
    positive_rate: float
    mean_gain: float

    def bind(self, arguments):
        """Simultaneous substitution. Repeated occurrences share one argument."""
        mapping = dict(zip((key for key, _ in self.slots), arguments, strict=True))

        def substitute(term):
            if isinstance(term, tuple):
                return (term[0], *(substitute(arg) for arg in term[1:]))
            return mapping.get(term, term)

        return substitute(self.term)


class TransitionOperatorBank:
    """One target's recent, real uses. Unselected trials never enter the window."""

    def __init__(self, config):
        if not isinstance(config, TransitionOperatorConfig):
            raise TypeError("expected TransitionOperatorConfig")
        self.config = config
        self.stats = Counter()
        self.clear()

    def clear(self):
        # Retention is bounded by factual steps below. A step may have
        # several real contributors, each with a separate observed gain.
        self._facts = deque()
        self._operators = ()
        self._turn = 0

    def operators(self):
        return self._operators

    def observe(self, step, revision, fact, use, term):
        self.observe_many(step, revision, fact, () if use is None else ((use, term),))

    def observe_many(self, step, revision, fact, uses):
        from .rule_archive import _kind, _slots

        if self._facts.maxlen is not None:  # Older single-contributor checkpoints.
            self._facts = deque(self._facts)
        if self._facts and self._facts[-1][1][0] != revision:
            self.clear()
        while self._facts and step - self._facts[0][0] >= self.config.window:
            self._facts.popleft()
        for use, term in uses:
            if use.rule.condition is not None:
                continue
            slots = tuple((k, _kind(fact.inputs[k])) for k in dict.fromkeys(_slots(term)))
            if slots:
                source = (use.rule.rule_id, use.rule.version)
                key = (revision, source, term, slots, _kind(fact.actual))
                self._facts.append((step, key, use.gain))
                self.stats["uses"] += 1

        groups = {}
        for _, key, gain in self._facts:
            groups.setdefault(key, []).append(gain)
        prior = {(op.revision, op.source, op.term, op.slots, op.output_kind): op.since
                 for op in self._operators}
        qualified = []
        for key, gains in groups.items():
            if self.config.qualifies(gains):
                rev, source, term, slots, kind = key
                n = len(gains)
                qualified.append(TransitionExpression(
                    source, rev, term, slots, kind, prior.get(key, step), n,
                    sum(g > 0 for g in gains) / n, fsum(g / n for g in gains)))
        qualified.sort(key=lambda op: (-op.positive_rate, -op.uses, -op.mean_gain, op.source))
        self._operators = tuple(qualified[:self.config.capacity])
        added = sum(op.since == step for op in self._operators)
        self.stats["promoted"] += added
        self.stats["withdrawn"] += len(prior) + added - len(self._operators)

    def bindings(self, step, columns, memory_hops):
        """Round-robin a bounded sample of the typed argument product.

        Prefer moving all arguments together before varying their relative
        offsets. No observation targets are consulted to choose a binding.
        """
        from .rule_archive import _kind
        from .rule_budget import fits_rule_budget

        ready = [op for op in self._operators if op.since < step]
        if not ready:
            return
        choices = {}
        for key, values in columns.items():
            kinds = {_kind(v) for v in values}
            if len(kinds) == 1 and None not in values:
                choices.setdefault(next(iter(kinds)), []).append(key)
        # Keep raw arguments in physical order despite different frontier rankings.
        for pool in choices.values():
            pool.sort(key=lambda k: (0, int(k[1:])) if isinstance(k, str) else (1, 0))
        for n in range(self.config.proposals):
            turn = self._turn + n
            op = ready[turn % len(ready)]
            index = turn // len(ready) + 1
            self.stats["binding_attempts"] += 1
            args = []
            shift = 0
            for i, (name, kind) in enumerate(op.slots):
                pool = choices.get(kind)
                if not pool:
                    break
                index, digit = divmod(index, len(pool))
                base = pool.index(name) if name in pool else 0
                args.append(pool[(base + digit + shift) % len(pool)])
                if i == 0:
                    shift = digit
            else:
                args = tuple(args)
                term = op.bind(args)
                if term != op.term and fits_rule_budget(term, memory_hops):
                    yield term, (op, args)
        self._turn += self.config.proposals
