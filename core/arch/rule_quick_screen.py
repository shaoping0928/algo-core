"""Bounded, pre-credit scheduling for scalar rule discovery.

Tickets contain immutable syntax, never a macro ID or execution authority.
The caller reserves one ordinary trial while a short comparison is pending.
"""
from collections import Counter, deque
from dataclasses import dataclass, field
from math import fsum, isfinite


def guarded(term):
    return term[0] == "select" and (term[2] == "baseline") != (term[3] == "baseline")


def band(outcomes):
    """Require improvement over both the baseline and the incumbent.

    When outcomes carry episode identifiers as a fourth element, average
    within each episode first so correlated frames from one episode get
    one equal-weighted vote.
    """
    if not outcomes:
        return "unavailable"
    if any(x is None for x in outcomes):
        return "unresolved"
    has_episodes = len(outcomes[0]) >= 4 and any(x[3] is not None for x in outcomes)
    if has_episodes:
        by_ep = {}
        changed = False
        for delta, extra, ch, ep in outcomes:
            changed = changed or bool(ch)
            key = ("ep", ep) if ep is not None else ("idx", len(by_ep))
            bucket = by_ep.setdefault(key, [[], []])
            bucket[0].append(delta)
            bucket[1].append(extra)
        if not changed:
            return "inactive"
        try:
            ep_gains = [fsum(g) / len(g) for g, _ in by_ep.values()]
            ep_incs = [fsum(e) / len(e) for _, e in by_ep.values()]
            margin = min(fsum(ep_gains), fsum(ep_incs))
        except OverflowError:
            return "unresolved"
        return "positive" if margin > 0 else "negative" if margin < 0 else "tie"
    gains, increments, changes = zip(*((x[0], x[1], x[2]) for x in outcomes))
    if not any(changes):
        return "inactive"
    try:
        margin = min(fsum(gains), fsum(increments))
    except OverflowError:
        return "unresolved"
    return "positive" if margin > 0 else "negative" if margin < 0 else "tie"


def priority(label):
    return {"positive": 1, "negative": -1, "unresolved": -1}.get(label, 0)


@dataclass
class Ticket:
    term: tuple
    born: int
    gain: float
    past: str
    outcomes: list = field(default_factory=list)
    operator_bindings: tuple = ()

    def rank(self):
        return priority(band(self.outcomes)), priority(self.past), self.gain


class RuleQuickScreen:
    def __init__(self, window, interval, capacity):
        self.window = window
        self.steps = min(8, window, interval)
        self.limit = min(4, capacity)
        self.ttl = 2 * window * self.limit
        self.history = deque(maxlen=2 * window)
        self.batch = []
        self.waiting = {}
        self.pending = ()
        self.revision = 0
        self.stats = Counter()
        self.events = deque(maxlen=128)

    def refit(self, *, carry_terms=(), clock: int = 0):
        """Reset all pre-refit evidence; optionally carry pure guarded syntax with zero credit."""
        carried = []
        if carry_terms:
            seen = set()
            for term, gain in carry_terms:
                if guarded(term) and term not in seen:
                    seen.add(term)
                    carried.append((term, float(gain)))
                    if len(carried) >= self.limit:
                        break
        expired = max(0, len(self.waiting) + len(self.batch) - len(carried))
        self.stats["refit_expired"] += expired
        self.history.clear()
        self.waiting.clear()
        self.batch.clear()
        self.pending = ()
        self.revision += 1
        for term, gain in carried:
            self.waiting[term] = Ticket(term, int(clock), gain, "unavailable")
            self.stats["refit_carried"] += 1
            self.events.append((int(clock), "refit_carry", term))

    def ticket(self, learner, term, gain, *, operator_bindings=()):
        # Never use the proposal-building window as an independent check.
        prior = []
        if len(self.history) == 2 * self.window:
            n = min(8, self.window)
            for i in range(n):
                row = self.history[i*(self.window-1)//max(1, n-1)]
                value = learner._evaluate(term, row)
                if value is None:
                    prior.append(None)
                    continue
                loss = learner.loss(value, row.actual)
                delta = learner.loss(row.baseline, row.actual) - loss
                extra = row.error - loss
                ep = getattr(row, "episode", None)
                if isfinite(delta) and isfinite(extra):
                    prior.append((delta, extra, value != row.baseline) if ep is None
                                 else (delta, extra, value != row.baseline, ep))
                else:
                    prior.append(None)
        label = band(prior)
        self.stats["past_"+label] += 1
        return Ticket(term, learner.clock, gain, label, operator_bindings=operator_bindings)

    def park(self, ticket, clock):
        if (not guarded(ticket.term) or ticket.term in self.waiting
                or clock-ticket.born >= self.ttl):
            return False
        if len(self.waiting) == self.limit:
            worst = min(self.waiting.values(), key=Ticket.rank)
            if worst.rank() > ticket.rank():
                self.stats["limited"] += 1
                return False
            del self.waiting[worst.term]
            self.stats["evicted"] += 1
        self.waiting[ticket.term] = ticket
        self.stats["parked"] += 1
        self.events.append((clock, "park", ticket.term))
        return True

    def track(self, rule, term, clock, gain, *, operator_bindings=()):
        if guarded(term):
            rule.metadata["screen_guard"] = (self.revision, clock, gain)
            if operator_bindings:
                rule.metadata["screen_bindings"] = operator_bindings

    def return_unseen(self, rule, term, clock):
        """An unused guard gets its remaining lifetime, never another full TTL."""
        origin = rule.metadata.get("screen_guard")
        if not origin or origin[0] != self.revision or rule.metadata.get("screen_observed"):
            return
        ticket = Ticket(term, origin[1], origin[2], "unavailable",
                        operator_bindings=rule.metadata.get("screen_bindings", ()))
        if self.park(ticket, clock):
            rule.metadata["screen_returned"] = True
            self.stats["returned"] += 1

    def preview(self, learner, row):
        """Only called for a factual issue, before its successor is observed."""
        pending = [(t, learner._evaluate(t.term, row), False) for t in self.batch]
        for t in self.waiting.values():
            # While dormant, only compute the predicate. Re-evaluate the
            # complete expression on a hit, including unresolved operands.
            condition = learner._evaluate(t.term[1], row)
            if isinstance(condition, bool) and t.term[2 if condition else 3] != "baseline":
                pending.append((t, learner._evaluate(t.term, row), True))
        self.pending = tuple(pending)

    def prepare(self, baseline, base_loss, incumbent_loss, checked_loss, *, episode=None):
        checks = []
        for ticket, value, asleep in self.pending:
            outcome = None
            if value is not None:
                loss = checked_loss(value)
                delta, extra = base_loss - loss, incumbent_loss - loss
                if not isfinite(delta) or not isfinite(extra):
                    raise ValueError("non-finite quick check")
                outcome = ((delta, extra, value != baseline) if episode is None
                           else (delta, extra, value != baseline, episode))
            checks.append((ticket, outcome, asleep))
        return checks

    def observe(self, clock, row, checks):
        self.pending = ()
        self.history.append(row)
        self.stats["guard_checks"] += len(self.waiting)
        for t, outcome, asleep in checks:
            if asleep:
                self.stats["guard_hits"] += 1
                if outcome is None or not outcome[2]:
                    continue
                self.stats["guard_improved" if outcome[0] > 0 else
                           "guard_worsened" if outcome[0] < 0 else "guard_tied"] += 1
                self.events.append((clock, "match", t.term, outcome[0]))
            t.outcomes.append(outcome)
            if len(t.outcomes) > self.steps:
                del t.outcomes[0]
        for term, t in tuple(self.waiting.items()):
            if clock-t.born >= self.ttl:
                del self.waiting[term]
                self.stats["expired"] += 1
            elif len(t.outcomes) == self.steps and band(t.outcomes) == "negative":
                # Release only the speculative slot. Ordinary rediscovery
                # remains possible. An unmatched frame never advances this.
                del self.waiting[term]
                self.stats["released"] += 1
        if not self.batch or len(self.batch[0].outcomes) < self.steps:
            return None
        options = []
        for t in self.batch:
            label = band(t.outcomes)
            self.stats["quick_"+label] += 1
            if label == "inactive" and guarded(t.term):
                t.outcomes.clear()
                self.park(t, clock)
            elif label != "unresolved":
                options.append(t)
        first = self.batch[0]
        self.batch.clear()
        if not options:
            return None
        winner = max(options, key=Ticket.rank)
        self.stats["reranked"] += int(winner is not first)
        return winner

    def ready(self):
        return [t for t in self.waiting.values() if band(t.outcomes) == "positive"]
