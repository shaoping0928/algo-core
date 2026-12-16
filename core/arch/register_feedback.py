"""Delayed, factual error attribution for register operations."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from math import copysign, sqrt


def evidence_key(state, action, first=(), second=(), *, width=None):
    return tuple(state.vector[:width]), action, tuple(sorted((first, second)))


def support_index(rows, *, width=None):
    # The holding policy uses an unordered pair for its external readout.
    # Check support for the executed action, not just the observed query.
    return {evidence_key(r.state, r.action, r.state.info.get("register_read", ()),
                         r.state.info.get("register_second_read", ()), width=width) for r in rows}


def prediction_support(index, state, event, action, *, width=None):
    prefixes = [((), ())]
    if event.read:
        prefixes.append((event.read, ()))
    if event.second_read:
        prefixes.append((event.read, event.second_read))
    return tuple(evidence_key(state, action, *p, width=width) in index for p in prefixes)


def operation_predictions(value, state, event, final_q, action):
    """Record the executed action's estimates along the actual read prefix.

    Called before env.step. The no-read and first-read estimates use the same
    physical state, parameters and action as the final estimate.
    """
    index = value.action_space.index(action)
    predictions = []
    if event.read:
        info = dict(state.info, register_read=(), register_second_read=())
        predictions.append(float(value.q_values(replace(state, info=info))[index]))
        if event.second_read:
            info["register_read"] = event.read
            predictions.append(float(value.q_values(replace(state, info=info))[index]))
    return (*predictions, final_q[index])


@dataclass
class ResidualStats:
    support: int = 0
    gain: float = 0.
    improved: int = 0
    worsened: int = 0

    def add(self, gain):
        self.support += 1
        self.gain += gain
        self.improved += int(gain > 0.)
        self.worsened += int(gain < 0.)

    @property
    def correction(self):
        # One neutral observation attenuates singleton estimates.
        return self.gain / (self.support + 1)


def _episodes(rows):
    episodes = defaultdict(dict)
    for row in rows:
        if "register_view" in row.state.info:
            raise ValueError("only factual operations can receive feedback")
        prior = episodes[row.episode].setdefault(row.step, row)
        if prior is not row and (prior.action != row.action or prior.signal != row.signal
                or prior.state.info.get("register_step") != row.state.info.get("register_step")):
            raise ValueError("conflicting register history position")
    for episode in sorted(episodes):
        steps = episodes[episode]
        ordered = [steps[k] for k in sorted(steps)]
        complete = (ordered[-1].signal.done and ordered[0].step == 0
                    and ordered[-1].step == len(ordered)-1
                    and not any(r.signal.done for r in ordered[:-1]))
        yield episode, ordered if complete else None


def _sources(ordered, row, event):
    reads = [(event.source, event.read)] if event.read else []
    if event.second_read:
        reads.append((event.second_source, event.second_read))
    if (event.before != (row.episode, row.step) or (event.second_read and not event.read)
            or len({s for s, _ in reads}) != len(reads)):
        raise ValueError("invalid register prediction trace")
    for source, binding in reads:
        if source is None or not 0 <= source < row.step:
            raise ValueError("invalid register read source")
        origin = ordered[source].state.info.get("register_step")
        prior = ordered[row.step-1].state.info.get("register_step")
        if (origin is None or not origin.written or origin.payload != binding
                or origin.before != (row.episode, source) or origin.version != event.version
                or prior is None or source not in prior.retained):
            raise ValueError("unconfirmed register write")
    return reads


@dataclass
class ReadGain(ResidualStats):
    squares: float = 0.

    def add(self, gain):
        super().add(gain)
        self.squares += gain * gain

    @property
    def correction(self):
        # One isolated gain cannot trigger a policy change. No requirement
        # for counterexamples when all observed gains have the same sign.
        return copysign(max(0., abs(self.gain) - sqrt(self.squares)), self.gain) / (self.support + 1)


class _ReadOutcomes:
    """Marginal forecast fitted only on actual reads of each binding."""

    def __init__(self):
        self.total = 0.
        self.count = 0
        self.by_content = {}

    def add(self, reads, y):
        self.total += y
        self.count += 1
        for binding in {b for _, b in reads}:
            total, n = self.by_content.get(binding, (0., 0))
            self.by_content[binding] = total + y, n + 1

    def gain(self, y, binding):
        total, n = self.by_content.get(binding, (0., 0))
        if not n:
            return None
        expected = self.total / self.count
        predicted = (total + expected) / (n + 1)
        return abs(y - expected) - abs(y - predicted)


class _PrefixOutcomes:
    """Earlier real outcomes at one query and executed action. Fit-time only."""

    def __init__(self):
        self.rows = []
        self.total = 0.
        self.cache = {}

    def add(self, first, step, y):
        # All positions of an episode share its first-arrival map. Membership
        # is tested strictly before the action, including for repeated queries.
        self.rows.append((first, step, y))
        self.total += y

    def _match(self, binding, peer):
        # Each observed condition scans only rows added since its last
        # lookup. No prefix copies or enumeration of unobserved pairs.
        key = binding, peer
        cursor, total, n = self.cache.get(key, (0, 0., 0))
        for i in range(cursor, len(self.rows)):
            first, step, y = self.rows[i]
            if first.get(binding, step) >= step:
                continue
            if peer is not None and first.get(peer, step) >= step:
                continue
            total += y
            n += 1
        self.cache[key] = len(self.rows), total, n
        return total, n

    def gain(self, y, binding, peer=None):
        total, n = self._match(binding, peer)
        if not n:
            return None
        base, count = ((self.total, len(self.rows)) if peer is None
                       else self._match(peer, None))
        if n == count:
            return 0.
        expected = base / count
        predicted = (total + expected) / (n + 1)
        return abs(y - expected) - abs(y - predicted)


@dataclass
class DelayedCredit:
    """Forecast immediate feedback from earlier episodes, including cold start.

    Access is evaluated at consumption. Storage receives the discounted
    share of that gain at the actual source, not at intervening frames.
    This does not require a fitted Q head or predicted unexecuted actions.
    """
    access: dict = field(default_factory=dict)
    storage: dict = field(default_factory=dict)
    writes: dict = field(default_factory=dict)
    incomplete: int = 0
    unseen: int = 0
    paired: int = 0
    missing_pair: int = 0
    pair_change: dict = field(default_factory=dict)
    pair_access: dict = field(default_factory=dict)
    potential: dict = field(default_factory=dict)
    pair_forecast: dict = field(default_factory=dict)

    @classmethod
    def review(cls, rows, value, *, conditioning="reads", explore_pairs=False,
               predictive_pairs=False):
        if conditioning not in ("reads", "history", "joint"):
            raise ValueError("unknown register credit conditioning")
        result = cls()
        use_prefix = conditioning != "reads"
        outcomes = defaultdict(_PrefixOutcomes if use_prefix else _ReadOutcomes)
        potential = {}
        proposals = defaultdict(set)
        for _, ordered in _episodes(rows):
            if ordered is None:
                result.incomplete += 1
                continue
            pending = []
            delayed = defaultdict(float)
            pair_storage = defaultdict(float)
            resident = set()
            first = {}
            forecast_gains = {}
            proposed = set()
            for row in ordered:
                event = row.state.info.get("register_step")
                if event is None:
                    resident.clear()
                    continue
                reads = _sources(ordered, row, event)
                if (row.state.info.get("register_read", ()) != event.read
                        or row.state.info.get("register_second_read", ()) != event.second_read):
                    raise ValueError("register trace disagrees with actual read")
                if any(s not in resident for s, _ in reads):
                    raise ValueError("interrupted register write")
                resident.intersection_update(event.retained)
                if event.written and row.step in event.retained:
                    resident.add(row.step)
                forecast = outcomes[event.query, row.action]
                y = value._reward(row.signal)
                if use_prefix:
                    first.setdefault(event.query, row.step)
                    if event.derived:
                        if (not event.written or event.evicted != event.source or not event.read
                                or event.second_read or row.step not in event.retained
                                or event.source in event.retained
                                or value.state_map.reduce(event.read, event.query) != event.derived):
                            raise ValueError("invalid register reduction")
                        first.setdefault(event.derived, row.step)
                pending.append((forecast, row.step if use_prefix else reads, y))
                if predictive_pairs and use_prefix:
                    # An earlier real double read proposes a hypothesis.
                    # Test it on later prefixes, even when the pair wasn't
                    # read. This predicts information, never operation credit.
                    for pair in proposals.get(event.query, ()):
                        a, b = pair
                        if (a == b or first.get(a, row.step) >= row.step
                                or first.get(b, row.step) >= row.step):
                            continue
                        gains = forecast.gain(y, a, b), forecast.gain(y, b, a)
                        if None not in gains:
                            key = event.query, pair
                            total, count = forecast_gains.get(key, (0., 0))
                            forecast_gains[key] = total + min(gains) / 2, count + 1
                if explore_pairs and use_prefix and len(reads) == 2:
                    # The pair must predict better than either member alone.
                    # No credit for a merely redundant second read.
                    a, b = event.read, event.second_read
                    if predictive_pairs:
                        proposed.add((event.query, tuple(sorted((a, b)))))
                    gains = forecast.gain(y, a, b), forecast.gain(y, b, a)
                    if None not in gains:
                        key = event.query, tuple(sorted((a, b)))
                        extra = min(gains) / 2
                        result.pair_access.setdefault(key, ReadGain()).add(extra)
                        for source, binding in reads:
                            pair_storage[key, source] += extra * .5 * value.gamma ** (row.step-source)
                for i, (source, binding) in enumerate(reads):
                    marginal = forecast.gain(y, binding)
                    if marginal is None:
                        result.unseen += 1
                        continue
                    # First access knows no peer. Only storage can use
                    # the extra information from a factual double read.
                    share = 1. / (2 * len(reads))
                    key = event.query, binding
                    result.access.setdefault(key, ReadGain()).add(marginal * share)
                    credit = marginal
                    if conditioning == "joint" and len(reads) == 2:
                        extra = forecast.gain(y, binding, reads[1-i][1])
                        if extra is None:
                            result.missing_pair += 1
                        else:
                            result.paired += 1
                            credit = extra
                            result.pair_change.setdefault(key, ReadGain()).add((extra - marginal) * share)
                    delayed[source, event.query] += credit * share * value.gamma ** (row.step-source)
            # Never learn the outcome from another frame of this episode
            # before scoring the episode. Count a reused write once per query.
            for query, pair in proposed:
                proposals[query].add(pair)
            for key, (total, count) in forecast_gains.items():
                result.pair_forecast.setdefault(key, ReadGain()).add(total / count)
            for forecast, context, y in pending:
                if use_prefix:
                    forecast.add(first, context, y)
                else:
                    forecast.add(context, y)
            for (key, source), gain in pair_storage.items():
                binding = ordered[source].state.info["register_step"].payload
                potential.setdefault((key, binding), ReadGain()).add(gain)
            for (source, query), gain in delayed.items():
                binding = ordered[source].state.info["register_step"].payload
                result.storage.setdefault((query, binding), ReadGain()).add(gain)
        # Retain the strongest reproducible use. Unrelated queries with no
        # predictive information should not dilute a rare delayed use.
        for (_, binding), stat in result.storage.items():
            score = stat.correction
            if abs(score) > abs(result.writes.get(binding, 0.)):
                result.writes[binding] = score
        for (_, binding), stat in potential.items():
            if stat.correction > result.potential.get(binding, 0.):
                result.potential[binding] = stat.correction
        return result


@dataclass
class RegisterFeedback:
    first: dict = field(default_factory=dict)
    second: dict = field(default_factory=dict)
    writes: dict = field(default_factory=dict)
    # Alternate groupings of the *same* storage share for a second read.
    # Neither is added to the unconditional write correction.
    conditioned: dict = field(default_factory=dict)
    pooled: dict = field(default_factory=dict)
    settled: int = 0
    incomplete: int = 0
    final_abs_error: float = 0.
    missing_first: int = 0
    missing_second: int = 0
    # Observed error by depth is diagnostic only. Stopping is not proof
    # that another read would have led to a better action.
    depth_counts: list = field(default_factory=lambda: [0, 0, 0])
    depth_abs_error: list = field(default_factory=lambda: [0., 0., 0.])

    def replacement(self, incoming, outgoing, peers, *, pooled=False):
        """Compare observed second reads with a common query and action.

        Only survivors are eligible first reads. A supported stratum gets
        at most the smaller of the two sample counts. No overlap yields
        exactly the original contrast policy.
        """
        table = self.pooled if pooled else self.conditioned
        total, support = 0., 0
        for peer in ((None,) if pooled else set(peers)):
            new = table.get((peer, incoming), {})
            old = table.get((peer, outgoing), {})
            for key, a in new.items():
                b = old.get(key)
                if b is None:
                    continue
                n = min(a.support, b.support)
                total += n * (a.gain / a.support - b.gain / b.support)
                support += n
        return total / (support + 1), support

    @classmethod
    def review(cls, rows, value):
        """Rebuild once per replay window. Do not accumulate replay duplicates."""
        result = cls()
        for _, ordered in _episodes(rows):
            if ordered is None:
                result.incomplete += 1
                continue
            # Only reads tracing to a real, still-resident write are eligible.
            # Each write has one support count, even if consumed repeatedly.
            delayed = defaultdict(float)
            conditional = defaultdict(float)
            target = 0.
            for row in reversed(ordered):
                target = value._reward(row.signal) + value.gamma * target
                event = row.state.info.get("register_step")
                estimates = row.state.info.get("register_predictions")
                if event is None or not estimates:
                    continue
                supported = row.state.info.get("register_supported", ())
                reads = _sources(ordered, row, event)
                if len(estimates) != len(reads)+1 or len(supported) != len(estimates):
                    raise ValueError("invalid register prediction trace")
                errors = [abs(target-q) for q in estimates]
                result.settled += 1
                result.final_abs_error += errors[-1]
                result.depth_counts[len(reads)] += 1
                result.depth_abs_error[len(reads)] += errors[-1]
                for k, (source, binding) in enumerate(reads):
                    if not (supported[k] and supported[k+1]):
                        if k == 0:
                            result.missing_first += 1
                        else:
                            result.missing_second += 1
                        continue
                    # Telescoping reduction in absolute error. Split the same
                    # gain between access and storage, preserving its sign.
                    half = .5 * (errors[k] - errors[k+1])
                    if k == 0:
                        table, key = result.first, (event.query, binding)
                    else:
                        table, key = result.second, (event.query, event.read)
                    table.setdefault(key, ResidualStats()).add(half)
                    storage = half * value.gamma ** (row.step-source)
                    delayed[source] += storage
                    if k == 1:
                        conditional[source, event.read, event.query, row.action] += storage
            for source, gain in delayed.items():
                binding = ordered[source].state.info["register_step"].payload
                result.writes.setdefault(binding, ResidualStats()).add(gain)
            pooled = defaultdict(float)
            for (source, peer, query, action), gain in conditional.items():
                binding = ordered[source].state.info["register_step"].payload
                groups = result.conditioned.setdefault((peer, binding), {})
                groups.setdefault((query, action), ResidualStats()).add(gain)
                pooled[source, query, action] += gain
            for (source, query, action), gain in pooled.items():
                binding = ordered[source].state.info["register_step"].payload
                groups = result.pooled.setdefault((None, binding), {})
                groups.setdefault((query, action), ResidualStats()).add(gain)
        return result
