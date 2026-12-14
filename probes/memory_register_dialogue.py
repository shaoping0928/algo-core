"""Graph-only vs register-bank memory readout on longer dialogue turns.

The graph contains all preference memories.  For each query we:

* read directly from the graph (one graph query per read);
* load the focus memories into a 4-slot register bank, then read repeatedly
  from the bank (one graph query per load, register-only reads afterwards).

Accuracy, per-read latency and amortised load latency are reported.

Usage:
    python probes/memory_register_dialogue.py
    python probes/memory_register_dialogue.py --seeds 7 --queries 10
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dialogue_long_turns import (  # noqa: E402
    FEELINGS, NAMES, build_memory, mixed_dialogue, prompt, train_stream,
)
from memory_node_retrieval import (  # noqa: E402
    COLORS, VOCAB, build_symbol_world, encode, focus_key,
)
from memory_readout_dialogue import (  # noqa: E402
    colour_distribution, colour_logits,
)
from core.arch.memory_readout import MemoryReadout  # noqa: E402
from core.arch.memory_registers import MemoryRegisterBank  # noqa: E402


CONDITIONS = {
    "turns4": dict(distractors=0, filler=4, profile=True),
    "turns8": dict(distractors=0, filler=8, profile=True),
    "turns16": dict(distractors=0, filler=16, profile=True),
    "facts8_turns16": dict(distractors=8, filler=16, profile=True),
}


def elapsed_us(start: int, repeats: int) -> float:
    return (time.perf_counter_ns() - start) / 1000.0 / max(repeats, 1)


def run_condition(
    model, graph, condition, seed, count=20, repeats=100, alpha=6.0,
):
    rng = np.random.default_rng(seed)
    graph_readout = MemoryReadout(
        graph, space="focus", k=4, label_field="target",
    )
    baseline = graph_correct = register_correct = 0
    graph_us = register_us = load_us = 0.0
    evictions = 0
    for _ in range(count):
        target = str(rng.choice(COLORS))
        name = str(rng.choice(NAMES))
        feeling = str(rng.choice(FEELINGS))
        distractors = tuple(
            str(colour) for colour in rng.choice(
                COLORS, size=condition.get("distractors", 0),
                replace=True,
            )
        )
        turns = mixed_dialogue(
            target, name=name, feeling=feeling, distractors=distractors,
            target_slot=int(rng.integers(len(distractors) + 1)),
            filler=condition.get("filler", 0),
            profile=condition.get("profile", False),
        )
        tokens = prompt(turns) + ["i", "like"]
        key = focus_key(tokens)
        logits = colour_logits(model, tokens)
        baseline += int(COLORS[int(np.argmax(logits))] == target)

        started = time.perf_counter_ns()
        for _ in range(repeats):
            graph_result = graph_readout.read(key)
        graph_us += elapsed_us(started, repeats)

        bank = MemoryRegisterBank(slots=4)
        started = time.perf_counter_ns()
        bank.load(graph, key, space="focus", k=4)
        load_us += (time.perf_counter_ns() - started) / 1000.0
        evictions += int(bank.summary()["evictions"])
        register_readout = MemoryReadout(
            bank, space="focus", k=4, label_field="target",
        )
        started = time.perf_counter_ns()
        for _ in range(repeats):
            register_result = register_readout.read(key)
        register_us += elapsed_us(started, repeats)

        graph_dist = colour_distribution(graph, graph_result)
        register_dist = colour_distribution(bank, register_result)
        graph_correct += int(COLORS[int(np.argmax(
            logits + alpha * graph_result.gate * graph_dist,
        ))] == target)
        register_correct += int(COLORS[int(np.argmax(
            logits + alpha * register_result.gate * register_dist,
        ))] == target)

    graph_us /= count
    register_us /= count
    load_us /= count
    return {
        "baseline": baseline / count,
        "graph": graph_correct / count,
        "register": register_correct / count,
        "graph_us": graph_us,
        "register_us": register_us,
        "load_us": load_us,
        "speedup": (
            graph_us * repeats / max(load_us + register_us * repeats, 1e-9)
        ),
        "evictions": evictions / count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17])
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=6.0)
    args = parser.parse_args()

    print("%-15s %-4s %-6s %-6s %-6s %-8s %-8s %-8s %-7s" % (
        "condition", "seed", "base", "graph", "reg", "graph_us",
        "reg_us", "load_us", "speedup",
    ))
    for seed in args.seeds:
        model = build_symbol_world(
            VOCAB, hidden_dim=128, batch_size=64, seed=seed,
            propagation="conditional",
        )
        stream = encode(model.encoder, train_stream(seed))
        for _ in range(2):
            model.fit_stream(
                stream, epochs=1, stream_chunks=16, window_steps=64,
            )
        graph = build_memory(model, seed + 100)
        for name, condition in CONDITIONS.items():
            stats = run_condition(
                model, graph, condition, seed + 200,
                count=args.queries, repeats=args.repeats,
                alpha=args.alpha,
            )
            print("%-15s %-4d %-6.3f %-6.3f %-6.3f %-8.1f %-8.1f "
                  "%-8.1f %-7.2f" % (
                      name, seed, stats["baseline"], stats["graph"],
                      stats["register"], stats["graph_us"],
                      stats["register_us"], stats["load_us"],
                      stats["speedup"],
                  ))


if __name__ == "__main__":
    main()
