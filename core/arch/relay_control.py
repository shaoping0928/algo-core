"""Internal decisions during induction. No environment actions or rewards."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import combinations
from math import atanh, isfinite, sqrt

import numpy as np

from .edges import EdgeBank


@dataclass(frozen=True)
class RelayControlConfig:
    batch: int = 16
    cost: float = 0.005
    explore_every: int = 8
    learn: bool = True
    allow_stop: bool = True
    recover: bool = False
    probe_terms: int = 0
    goal_limit: int = 1
    goal_order: str = "progress"
    pairing: str = "off"

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.batch, self.explore_every)):
            raise ValueError("positive integer batch and exploration period required")
        if not isfinite(self.cost) or self.cost < 0:
            raise ValueError("invalid computation cost")
        if type(self.recover) is not bool:
            raise ValueError("recover must be a boolean")
        if type(self.probe_terms) is not int or not 0 <= self.probe_terms <= self.batch:
            raise ValueError("probe must fit in one batch")
        if type(self.goal_limit) is not int or self.goal_limit < 1:
            raise ValueError("goal_limit must be a positive integer")
        if self.goal_order not in ("progress", "round_robin", "initial"):
            raise ValueError("invalid goal schedule")
        if self.pairing not in ("off", "retain", "schedule"):
            raise ValueError("invalid complement search")


class _Innovation:
    """Compare current evidence with earlier searches, never with sibling batches."""

    def __init__(self):
        self.history = {}

    def observe(self, batches, association):
        # One sample per operation group and search. Residuals are computed
        # against the estimates published *before* each batch executed.
        errors = defaultdict(list)
        for batch in batches:
            key = batch["action"]
            for k, name in enumerate(("gap", "ambiguity")):
                errors[key + (name,)].append(batch["observed"][k] - batch["expected"][k])
        if association is not None:
            # A bounded Fisher transform preserves changes near saturation.
            errors[batches[0]["action"][:2] + ("association",)].append(
                atanh(min(association, 1. - 1e-9)))
        strongest = None
        for key, samples in errors.items():
            history = self.history.setdefault(key, deque(maxlen=32))
            value = sum(samples) / len(samples)
            if len(history) >= 10:
                readings = list(history)
                # Leave the two preceding readings out of the reference
                # window when checking for a sustained shift.
                for span in (1, 3):
                    prior = readings[:len(readings) + 1 - span]
                    mean = sum(prior) / len(prior)
                    variance = sum((x - mean)**2 for x in prior) / (len(prior) - 1)
                    recent = (value + sum(readings[len(prior):])) / span
                    # A single unit of prior scatter limits the response to
                    # a rare collision after a short all-zero history.
                    scale = sqrt((variance + 1 / len(prior)) * (1 / span + 1 / len(prior)))
                    score = abs(recent - mean) / scale
                    if strongest is None or score > strongest["score"]:
                        strongest = dict(key=key, span=span, reference=mean,
                                         observed=recent, score=score)
            history.append(value)
        return strongest


@dataclass
class _Outcomes:
    count: int = 0
    searches: int = 0
    last_search: int = 0
    gap: float = 0.
    ambiguity: float = 0.
    unique: int = 0

    def predict(self):
        # One neutral prior observation. Never substitute a desired outcome.
        n = self.count + 1
        return ((self.gap + .5) / n, (self.ambiguity + .5) / n,
                (self.unique + .5) / n)

    def observe(self, search, gap, ambiguity, unique):
        if search != self.last_search:
            self.searches += 1
            self.last_search = search
        self.count += 1
        self.gap += gap
        self.ambiguity += ambiguity
        self.unique += int(unique)


class InternalSearch:
    """Learn effects of batches. Factual rule confirmation lives in PointerSearch."""

    def __init__(self, config):
        self.config = config
        self.effects = {}
        self.trace = []
        self.searches = 0
        self.binding = None
        self.innovation = _Innovation() if config.recover and config.learn else None

    def bind(self, bank, ids, width):
        ids = tuple(ids)
        if (not isinstance(bank, EdgeBank) or len(ids) != width
                or not all(type(i) is int for i in ids) or len(set(ids)) != width):
            raise ValueError("expected an EdgeBank and one distinct node id per coordinate")
        self.binding = bank, ids

    def associations(self):
        if self.binding is None:
            return {}
        bank, ids = self.binding
        positions = {node: i for i, node in enumerate(ids)}
        return {frozenset((positions[e.source], positions[e.target])): e.weight
                for e in bank.edges_of(kind="association")
                if e.source in positions and e.target in positions and e.support}


def _probe(groups, graph, fresh, limit):
    """Interleave untried operations on distinct, newly derived operands."""
    queues = []
    for group, queue in groups.items():
        if group[1] == "single":
            continue
        options = []
        for expr in queue:
            _, a, b = expr
            if a in fresh and b in fresh:
                parents = graph.nodes[a]["children"]
                if parents and set(parents).isdisjoint(graph.nodes[b]["children"]):
                    options.append(expr)
                    if len(options) == limit:
                        break
        if options:
            queues.append(deque(options))
    batch = []
    while any(queues):
        for queue in queues:
            if queue:
                batch.append(queue.popleft())
                if len(batch) == limit:
                    return batch
    return batch


def _measure(column, pair):
    """Gap and fraction of other points no farther away than the target."""
    i, j = pair
    with np.errstate(invalid="ignore", over="ignore"):
        span = np.ptp(column)
        if not np.isfinite(span) or not span:
            return 1., 1.
        distances = abs(column - column[i])
        competitors = int(np.count_nonzero(distances <= distances[j])) - 2
        return float(distances[j] / span), competitors / max(1, len(column) - 2)


def _actions(operands, fresh, edges, limit):
    """Describe batches without evaluating any proposed expression."""
    groups = defaultdict(list)
    new = [k for k in operands if k in fresh]
    for key in new[:limit]:
        groups["abs", "single"].append(("abs", key))
        groups["mul", "single"].append(("mul", key, key))

    def pairs():
        yield from combinations(new, 2)
        for a in new:
            for b in operands:
                if b not in fresh:
                    yield a, b

    def enqueue(a, b, kind):
        for op in ("add", "sub", "mul"):
            groups[op, kind].append((op, a, b))
        groups["sub", kind].append(("sub", b, a))

    # Traverse sparse edges directly before capping the generic pair pool.
    # A late input column must have the same opportunity to use an edge.
    admitted = 0
    for pair in sorted(edges, key=edges.get, reverse=True):
        if pair & fresh and pair <= operands.keys():
            enqueue(*sorted(pair), "associated")
            admitted += 1
            if admitted == limit:
                break
    for index, (a, b) in enumerate(pairs()):
        if index >= limit:
            break
        if frozenset((a, b)) not in edges:
            enqueue(a, b, "pair")
    return groups


def _identity(expr):
    if expr[0] in ("add", "mul"):
        return (expr[0], *sorted(expr[1:]))
    return expr


def _prioritize(groups, hint):
    """Move a pair already admitted by the beam to a one-term trial."""
    expected = _identity(hint)
    for group in tuple(groups):
        queue = groups[group]
        for idx, expr in enumerate(queue):
            if _identity(expr) == expected:
                trial = queue.pop(idx)
                groups["complement", trial[0]] = [trial]
                return


class _Goals:
    """Snapshot-local priorities. Row numbers never become learned features."""

    def __init__(self, pairs, seeds, order):
        self.order = order
        self.best = {p: min(_measure(c, p) for c in seeds.values()) for p in pairs}
        self.stalls = defaultdict(int)
        self.visits = defaultdict(int)
        self.progress = dict.fromkeys(pairs, 0.)
        self.initial = {}

    @staticmethod
    def distance(reading):
        gap, ambiguity = reading
        return sqrt(gap) + ambiguity

    def priority(self, p):
        if self.order == "round_robin":
            return -self.visits[p]
        if self.order == "initial":
            return -self.distance(self.initial.get(p, self.best[p]))
        # A stalled goal has to be proportionally closer to earn another
        # batch. An exact column still in play failed path re-execution.
        gap = self.distance(self.best[p]) or 1.
        return self.progress[p] - gap * (1 + self.stalls[p])

    def update(self, active, columns, shared):
        if not shared:
            if not self.initial:
                self.initial = self.best.copy()
            self.visits[active] += 1
        for p, old in self.best.items():
            measured = min((_measure(c, p) for c in columns.values()), default=(1., 1.))
            if p == active:
                result = measured
            new = min(old, measured)
            self.best[p] = new
            self.progress[p] = self.distance(old) - self.distance(new)
            if self.progress[p] > 0:
                self.stalls[p] = 0
            elif not shared and p == active:
                self.stalls[p] += 1
        return result


class SearchSession:
    """One shared computation budget for all meetings in a factual snapshot."""

    def __init__(self, control, config, associations):
        self.control = control
        self.config = config
        self.associations = associations
        self.remaining = config.relay_terms
        self.solved = False
        self.resolved_pair = None
        self.columns = {}
        self.shift = None
        self.reopened = False

    def _choose(self, groups, level, reused, best):
        options = []
        settings = self.control.config
        for group, queue in groups.items():
            if not queue:
                continue
            size = min(len(queue), settings.batch, self.remaining)
            key = (level, reused, *group)
            stats = self.control.effects.get(key, _Outcomes())
            gap, ambiguity, unique = stats.predict()
            # Evidence of a useful intermediate and an endpoint match are
            # distinct. A new operand may temporarily increase the gap.
            progress = max(0., best[0] - gap) + max(0., best[1] - ambiguity)
            value = unique + progress / 2 + (group[1] == "associated") / (stats.count + 1)
            # Within a search many batches can share one misleading context.
            # Decay the optimism bonus by independent search occasions.
            bonus = sqrt(unique * (1 - unique) / (stats.searches + 2))
            net = value + bonus - settings.cost * size
            options.append((net, -stats.count, key, size, (gap, ambiguity, unique), bonus))
        def preference(option):
            net, least_used, key, *_ = option
            return key[2] == "complement" and net > 0, net, least_used

        return max(options, key=preference)

    def _schedule(self, goals, queues, scores, level, reused):
        # Keep the highest-priority target for the optional final probe,
        # but never stop while another frontier predicts positive benefit.
        settings = self.control.config
        first = None

        def priority(p):
            pending = self.control.config.pairing == "schedule" and any(
                k[0] == "complement" and q for k, q in queues[p].items())
            return pending, scores[p]

        for p in sorted(scores, key=priority, reverse=True):
            choice = self._choose(queues[p], level, reused, goals.best[p])
            if choice[0] > 0 or not settings.allow_stop or level + 1 < self.config.relay_depth:
                return p, choice
            if first is None:
                first = p, choice
        return first

    def expand(self, graph, x, values, policy, pair, alternatives=()):
        """Yield computed columns incrementally for exact path re-execution."""
        control = self.control
        settings = control.config
        control.searches += 1
        inputs = [graph.add("input", value=i) for i in range(x.shape[1])]
        edges = {frozenset(inputs[i] for i in ids): w for ids, w in self.associations.items()}
        seeds = {k: x[:, i] for i, k in enumerate(inputs)}
        seeds.update((k, values[k]) for k in graph.roots)
        self.columns.update(seeds)
        for key, column in seeds.items():
            yield key, column
        targets = (pair, *alternatives)
        goals = _Goals(targets, seeds, settings.goal_order)
        fronts = {pair: seeds}
        hints = {}
        spent = set()
        reason = "depth"
        for level in range(self.config.relay_depth):
            if self.solved or not self.remaining:
                break
            queues = {}
            for p, operands in fronts.items():
                fresh = set(operands) - seeds.keys() if level else set(seeds)
                queues[p] = _actions(operands, fresh, edges, self.config.relay_terms)
                if alternatives and spent:
                    for queue in queues[p].values():
                        queue[:] = [e for e in queue if _identity(e) not in spent]
                if p in hints:
                    _prioritize(queues[p], hints[p])
            additions = {}
            start = len(control.trace)
            while self.remaining and not self.solved:
                scores = {p: goals.priority(p) for p, q in queues.items() if any(q.values())}
                if not scores:
                    break
                pair, choice = self._schedule(goals, queues, scores, level, bool(graph.roots))
                net, _, key, size, expected, bonus = choice
                groups = queues[pair]
                operands = fronts[pair]
                best = goals.best[pair]
                # Preserve exploration and intermediate steps before the last
                # layer, even when none of them predicts an immediate join.
                if (settings.allow_stop and net <= 0 and level + 1 == self.config.relay_depth
                        and control.searches % settings.explore_every):
                    if self.shift is not None and self.shift["score"] >= 4.:
                        self.reopened = True
                    else:
                        reason = "cost"
                        control.trace.append(dict(declined=key, expected=expected,
                                                  bonus=bonus, net=net, remaining=self.remaining))
                        sample = (_probe(groups, graph, set(operands) - seeds.keys(), settings.probe_terms)
                                  if level and settings.probe_terms else [])
                        if not sample:
                            break
                        groups = {("probe", "diverse"): sample}
                        net, _, key, size, expected, bonus = self._choose(
                            groups, level, bool(graph.roots), best)
                queue = groups[key[2:]]
                batch = queue[:size]
                del queue[:size]
                if alternatives:
                    spent.update(map(_identity, batch))
                    for other, pool in queues.items():
                        if other != pair:
                            for q in pool.values():
                                q[:] = [e for e in q if _identity(e) not in spent]
                self.remaining -= size
                policy.evaluations += size
                computed = {}
                with np.errstate(invalid="ignore", over="ignore"):
                    for expr in batch:
                        column = graph.apply_numeric(expr, operands)
                        if np.isfinite(column).all():
                            computed[graph.add(*expr)] = column
                gap, ambiguity = goals.update(pair, computed, shared=not level)
                observed = gap, ambiguity, gap == 0. and ambiguity == 0.
                if settings.learn:
                    control.effects.setdefault(key, _Outcomes()).observe(control.searches, *observed)
                control.trace.append(dict(action=key, terms=size, remaining=self.remaining,
                                          before=best, expected=expected, observed=observed,
                                          bonus=bonus, net=net, roots=list(computed)))
                if alternatives:
                    control.trace[-1].update(goal=pair if level else None,
                                            priorities=list(scores.items()),
                                            distances=list(goals.best.items()))
                self.columns.update(computed)
                additions.update(computed)
                yield from computed.items()
                if reason == "cost":
                    break
            if (self.solved or not self.remaining or reason == "cost" or not additions
                    or level + 1 == self.config.relay_depth):
                break
            fronts = {}
            hints = {}
            cache = {"cache": {}} if alternatives else {}
            with np.errstate(invalid="ignore", over="ignore"):
                for p in targets:
                    chosen = policy.select(graph, self.columns, additions, p,
                                           self.config.relay_beam, self.remaining, edges, **cache)
                    if alternatives:
                        policy.trace[-1]["goal"] = p
                    hint = policy.trace[-1].get("complement")
                    if settings.pairing == "schedule" and hint is not None:
                        hints[p] = hint
                    if chosen.keys() - seeds.keys():
                        fronts[p] = {**seeds, **chosen}
            if control.innovation:
                shift = control.innovation.observe(control.trace[start:],
                                                   policy.trace[-1]["peak_association"])
                if shift and (self.shift is None or shift["score"] > self.shift["score"]):
                    self.shift = shift
            if not fronts:
                reason = "empty"
                break
        control.trace.append(dict(stop="resolved" if self.solved else
                                  "budget" if not self.remaining else reason,
                                  remaining=self.remaining, shift=self.shift, reopened=self.reopened))
        if alternatives:
            control.trace[-1].update(goals=targets, resolved_pair=self.resolved_pair)
