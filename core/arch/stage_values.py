"""Value evidence aligned to the crossing step, independent of factor credit."""
from collections import defaultdict
from dataclasses import dataclass
from math import fsum

from .stage_memory import StageMemory, Trajectory


@dataclass(frozen=True)
class ArrivalValue:
    support: int
    value: float
    advantage: float


def arrival_values(memory: StageMemory, trajectories: tuple[Trajectory, ...], gamma: float):
    """Estimate crossing reward + discounted future, relative to all source exits.

    Include failed exits in the baseline. A truncated path can witness a cut
    but has no complete return. The advantage is observational, not causal.
    """
    samples = defaultdict(list)
    for segment in memory.segments:
        samples[segment.trajectory_index].append(segment)
    baseline = defaultdict(list)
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
                hits[segment.source, segment.key_signal].append(value)

    means = {src: fsum(values) / len(values) for src, values in baseline.items()}
    edges = {}
    pooled = defaultdict(list)
    for (src, dst), values in hits.items():
        mean = fsum(values) / len(values)
        estimate = ArrivalValue(len(values), mean, mean - means[src])
        edges[src, dst] = estimate
        pooled[dst].append(estimate)
        if dst != "terminal":
            pooled["pass"].append(estimate)

    # Synthetic fallback demands have no specific starting stage. Average
    # within-source contrasts, never compare returns across unrelated sources.
    defaults = {}
    for name, estimates in pooled.items():
        n = sum(item.support for item in estimates)
        defaults[name] = ArrivalValue(
            n, fsum(item.value * item.support for item in estimates) / n,
            fsum(item.advantage * item.support for item in estimates) / n,
        )
    return edges, defaults
