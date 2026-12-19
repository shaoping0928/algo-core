"""Value evidence aligned to the crossing step, independent of factor credit."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import fsum, isfinite
from typing import Sequence

from .stage_memory import StageMemory, Trajectory


@dataclass(frozen=True)
class MatchedArrival:
    """Observational return gap, with distinct episode counts on both sides."""

    gain: float
    support: int
    peers: int
    eligible: bool


def matched_arrivals(
    memory: StageMemory,
    trajectories: tuple[Trajectory, ...],
    returns: Sequence[Sequence[float]],
    minimum: int,
) -> dict[tuple[str, str], MatchedArrival]:
    """Compare crossing now to safe alternatives at the same source and step.

    Compare the return from this step onward, including the crossing reward.
    Another passage can still be in the source, even if it reaches this target
    later. At each elapsed step, an episode reaching the target is excluded
    from its entire reference group. Repeated visits cannot add extra votes.
    This evidence is for pricing only, never a label for an unexecuted action.
    """
    if len(trajectories) != len(returns):
        raise ValueError("one return series is required per trajectory")
    minimum = max(1, int(minimum))
    complete = set()
    for i, episode in enumerate(trajectories):
        steps = episode.steps
        if len(steps) != len(returns[i]):
            raise ValueError("return series must align with trajectory steps")
        if steps and steps[-1].role == "terminal" and all(s.role == "commit" for s in steps[:-1]):
            complete.add(i)

    # Keep the original episode identity across views. Synthetic trajectories
    # with no origin each define their own episode in a separate namespace.
    pool = defaultdict(lambda: defaultdict(list))
    hits = defaultdict(lambda: defaultdict(list))
    for seg in memory.segments:
        i = seg.trajectory_index
        if i not in complete:
            continue
        origin = trajectories[i].origin
        if origin is not None and origin[1] and seg.start == 0:
            continue  # The age and source of a clipped first passage are unknown.
        episode_id = (None, i) if origin is None else (origin[0], None)
        for t in range(seg.start, seg.stop):
            crossing = t == seg.stop - 1
            if crossing and not seg.reached:
                continue  # A failure is not a competing safe choice.
            value = float(returns[i][t])
            if not isfinite(value):
                raise ValueError("matched arrival returns must be finite")
            age = t - seg.start
            pool[seg.source, age][episode_id].append(value)
            if crossing:
                hits[seg.source, seg.key_signal, age][episode_id].append(value)

    def mean(xs):
        return fsum(xs) / len(xs)

    votes = defaultdict(lambda: defaultdict(list))
    peers = defaultdict(set)
    for (source, target, age), reached in hits.items():
        route = (source, target)
        by_episode = votes[route]
        eligible = pool[source, age]
        other = eligible.keys() - reached.keys()
        if not other:
            continue
        peers[route].update(other)
        reference = mean([mean(eligible[k]) for k in other])
        for key, values in reached.items():
            by_episode[key].append(mean(values) - reference)

    result = {}
    for route, by_episode in votes.items():
        support, controls = len(by_episode), len(peers[route])
        gain = mean([mean(v) for v in by_episode.values()]) if support else 0.
        result[route] = MatchedArrival(
            gain, support, controls, min(support, controls) >= minimum and gain > 0.,
        )
    return result


@dataclass(frozen=True)
class ArrivalValue:
    """Crossing return and two observational contrasts from the same source.

    A zero within_safe with no alternative_support means there is no comparison.
    The extra evidence does not change equality or hashing of legacy estimates.
    """

    support: int
    value: float
    advantage: float
    survival: float = field(default=0., compare=False)
    within_safe: float = field(default=0., compare=False)
    safe_support: int = field(default=0, compare=False)
    failed_support: int = field(default=0, compare=False)
    alternative_support: int = field(default=0, compare=False)


def arrival_values(memory: StageMemory, trajectories: tuple[Trajectory, ...], gamma: float):
    """Estimate crossing reward + discounted future, relative to all source exits.

    The original advantage includes failures in its baseline. Survival compares
    all safe exits to that baseline. Within-safe compares this destination to
    all safe exits. A truncated path can witness a cut but has no complete return.
    """
    samples = defaultdict(list)
    for segment in memory.segments:
        samples[segment.trajectory_index].append(segment)
    baseline = defaultdict(list)
    safe = defaultdict(list)
    hits = defaultdict(list)
    for index, segments in samples.items():
        steps = trajectories[index].steps
        if not steps or steps[-1].role != "terminal":
            continue
        future = [0.] * len(steps)
        total = 0.
        for i in reversed(range(len(steps))):
            total = steps[i].dopamine - steps[i].pain + gamma * total
            future[i] = total
        for segment in segments:
            value = future[segment.stop - 1]
            baseline[segment.source].append(value)
            if segment.reached:
                safe[segment.source].append(value)
                hits[segment.source, segment.key_signal].append(value)

    means = {src: fsum(values) / len(values) for src, values in baseline.items()}
    safe_means = {src: fsum(values) / len(values) for src, values in safe.items()}
    edges = {}
    pooled = defaultdict(list)
    for (src, dst), values in hits.items():
        mean = fsum(values) / len(values)
        estimate = ArrivalValue(
            len(values), mean, mean - means[src],
            survival=safe_means[src] - means[src],
            within_safe=mean - safe_means[src],
            safe_support=len(safe[src]),
            failed_support=len(baseline[src]) - len(safe[src]),
            alternative_support=len(safe[src]) - len(values),
        )
        edges[src, dst] = estimate
        pooled[dst].append((src, estimate))
        if dst not in ("terminal", "done", "pass"):
            pooled["pass"].append((src, estimate))

    # Synthetic fallback demands have no specific starting stage. Average
    # within-source contrasts, never compare returns across unrelated sources.
    defaults = {}
    for name, group in pooled.items():
        estimates = [item for _, item in group]
        n = sum(item.support for item in estimates)
        # Count each observed passage once. When two different destinations
        # from a source participate in "pass", every safe row from that
        # source is an alternative to at least one constituent destination.
        sources = Counter(src for src, _ in group)
        safe_support = sum(len(safe[src]) for src in sources)
        without_peer = sum(item.support for src, item in group if sources[src] == 1)
        defaults[name] = ArrivalValue(
            n, fsum(item.value * item.support for item in estimates) / n,
            fsum(item.advantage * item.support for item in estimates) / n,
            survival=fsum(item.survival * item.support for item in estimates) / n,
            within_safe=fsum(item.within_safe * item.support for item in estimates) / n,
            safe_support=safe_support,
            failed_support=sum(len(baseline[src]) - len(safe[src]) for src in sources),
            alternative_support=safe_support - without_peer,
        )
    return edges, defaults
