"""Value evidence aligned to the crossing step, independent of factor credit."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import fsum

from .stage_memory import StageMemory, Trajectory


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
