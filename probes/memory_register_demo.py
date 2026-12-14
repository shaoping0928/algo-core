"""Small demonstration of the fixed-capacity memory register bank.

This does not train a model.  It builds a graph of focus-keyed preference
nodes, loads selected records into a fixed register bank, and shows:

* normal load -> readout;
* capacity pressure -> LRU eviction;
* a missing register -> empty readout.

Usage:
    python probes/memory_register_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch.memory_nodes import (  # noqa: E402
    MemoryContext, MemoryGraph, MemoryKeys, MemoryStats,
)
from core.arch.memory_readout import MemoryReadout  # noqa: E402
from core.arch.memory_registers import MemoryRegisterBank  # noqa: E402


COLOURS = ("red", "blue", "green")


def focus(colour):
    return [1.0 if colour == item else 0.0 for item in COLOURS]


def build_graph(per_colour=4):
    graph = MemoryGraph()
    for colour in COLOURS:
        for index in range(per_colour):
            graph.add(
                "preference",
                keys=MemoryKeys(extra={"focus": focus(colour)}),
                value={"target": colour, "net": 1.0, "pain": 0.0},
                context=MemoryContext(level=0, step=index),
                stats=MemoryStats(count=1, support=1.0),
            )
    return graph


def main() -> None:
    graph = build_graph()
    readout = MemoryReadout(
        graph, space="focus", k=4, label_field="target",
    )
    graph_result = readout.read(focus("red"))
    print("graph active nodes=%d labels=%s gate=%.3f" % (
        len(graph), graph_result.labels, graph_result.gate,
    ))

    bank = MemoryRegisterBank(slots=4)
    loaded = bank.load(graph, focus("red"), space="focus", k=4)
    register_readout = MemoryReadout(
        bank, space="focus", k=4, label_field="target",
    )
    result = register_readout.read(focus("red"))
    print("register slots=%d loaded=%d active=%d labels=%s gate=%.3f" % (
        len(bank.slots), len(loaded), len(bank),
        result.labels, result.gate,
    ))
    print("register summary", bank.summary())

    tight = MemoryRegisterBank(slots=2)
    tight.load(graph, focus("red"), space="focus", k=2)
    tight.load(graph, focus("blue"), space="focus", k=2)
    tight.load(graph, focus("green"), space="focus", k=2)
    print("\ntight bank slots=2 summary", tight.summary())
    missing = MemoryReadout(
        tight, space="focus", k=2, label_field="target",
    ).read(focus("red"))
    present = MemoryReadout(
        tight, space="focus", k=2, label_field="target",
    ).read(focus("green"))
    print("query red   labels=%s gate=%.3f" % (
        missing.labels, missing.gate,
    ))
    print("query green labels=%s gate=%.3f" % (
        present.labels, present.gate,
    ))


if __name__ == "__main__":
    main()
