"""Address-independent observations of one committed Tape transaction."""
from __future__ import annotations

from collections.abc import Iterable

from .tape import ALWAYS, PC, Run


TRACE_NAMES: tuple[str, ...] = (
    "trace_reads", "trace_sources", "trace_reused_reads", "trace_writes",
    "trace_guards", "trace_skipped", "trace_pc_writes", "trace_code_writes", "trace_ops",
)


def trace_features(phases: Run | Iterable[Run]) -> tuple[float, ...]:
    """Count actual accesses, including skipped guards and cross-phase data flow.

    An empty tuple means no observation. A traced, successful identity program
    has a real observation of all zeroes. Addresses and values never escape.
    """
    runs = (phases,) if isinstance(phases, Run) else tuple(phases)
    if not runs or any(r.status != "end" or (r.cost and not r.steps) for r in runs):
        return ()
    sources, written, ops = set(), set(), set()
    reads = reused = writes = guards = skipped = pc_writes = code_writes = 0
    for run in runs:
        for step in run.steps:
            guards += step.word[-1] != ALWAYS
            for src, _ in step.reads:
                reads += 1
                sources.add(src)
                reused += src in written
            if step.target is None:
                skipped += 1
                continue
            writes += 1
            ops.add(step.word[0])
            if step.target == PC:
                # Each fetch refreshes PC, so this is control, not a stored operand.
                pc_writes += 1
            else:
                written.add(step.target)
                code_writes += step.target >= run.image.base
    return tuple(map(float, (reads, len(sources), reused, writes, guards, skipped,
                             pc_writes, code_writes, len(ops))))
