"""Grow temporal references by composing ordinary guarded Tape copies.

Each extra write reads the previous value of its source. The editor can
therefore try a delayed dependency without prescribing a time scale or
requiring a separate training target for each intermediate cell.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Mapping
from math import isfinite

import numpy as np

from ..program import RuleProgram
from ..tape import ALWAYS, Tape, instruction


def compile_registers(
    source: str, gates: tuple[str | None, ...], scale: float = 1., bias: float = 0.,
) -> RuleProgram:
    """Compile a pre-outcome read and simultaneous post-outcome writes."""
    if not gates or not isfinite(scale) or not isfinite(bias):
        raise ValueError("registers require at least one write and a finite readout")
    names = dict.fromkeys((source, *(g for g in gates if g is not None)))
    if "feedback.actual" in names:
        raise ValueError("register sources must be available before feedback")
    ports = {name: index for index, name in enumerate(names, 2)}
    first = 2 + len(ports)
    last = first + len(gates) - 1
    output = last + 1
    data = [0.] * (output - 1) + [float(scale), float(bias)]
    words = [instruction("mul", output, last, output + 1),
             instruction("add", output, output, output + 2)]
    split = len(words)
    # Write downstream cells first so simultaneous enables never allow a
    # newly observed value to travel across two edges in the same tick.
    for i in reversed(range(len(gates))):
        src = first + i - 1 if i else ports[source]
        gate = ALWAYS if gates[i] is None else ports[gates[i]]
        words.append(instruction("copy", first + i, src, when=gate))
    return RuleProgram(Tape.assemble(data, words), tuple(ports.items()), output,
                       split, limit=max(split, len(gates)))


def register_traces(
    columns: Mapping[str, np.ndarray], budget: int,
) -> Iterator[tuple[str, tuple[str | None, ...], np.ndarray]]:
    """Enumerate training traces in order of program length, without labels.

    Index 0 denotes the initial cell value. For each row only the last
    *earlier* enabled row is visible. This is the vector equivalent of Tape
    feedback. The winning program is replayed on Tape before validation.
    """
    if budget <= 0:
        return
    sources = {k: x for k, x in columns.items() if k != "feedback.actual"
               and np.all(np.abs(x) <= 1e12)}
    if not sources:
        return
    n = len(next(iter(sources.values())))
    if not n:
        return
    ticks = np.arange(n)
    reads = {None: ticks}
    masks = set()
    for name, x in sources.items():
        enabled = x != 0
        mask = enabled.tobytes()
        if enabled.any() and not enabled.all() and mask not in masks:
            masks.add(mask)
            reads[name] = np.maximum.accumulate(ticks * np.r_[False, enabled[:-1]])
    queue = deque((name, (), values) for name, values in sources.items())
    seen = set()
    while queue and budget:
        name, prefix, values = queue.popleft()
        padded = np.r_[0., values]
        for gate, indices in reads.items():
            path = (*prefix, gate)
            trace = padded[indices]
            # Identical fit traces also give identical extensions under any
            # of these guards. Spend a fit only on the shortest representative.
            # The equivalence is local to this call, never a live alias.
            key = trace.tobytes()
            if key in seen:
                continue
            seen.add(key)
            yield name, path, trace
            budget -= 1
            if not budget:
                return
            # An all-zero intermediate cannot yield any nonzero descendants.
            if len(path) < n and np.any(trace):
                queue.append((name, path, trace))
