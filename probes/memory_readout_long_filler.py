"""Long-filler memory-readout probe on the simple dialogue task.

The model has a finite window.  Once the target ``i like <colour>`` turn falls
outside it, the answer logits stop carrying the colour.  This probe writes
preference memories from seen conditions, then queries the same dialogue at
filler lengths from f0 to f64.  Focus/content retrieval should recover the
target even when the hidden state cannot.

Usage:
    python probes/memory_readout_long_filler.py
    python probes/memory_readout_long_filler.py --seeds 7 17 --queries 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_node_retrieval import (  # noqa: E402
    VOCAB, build_memory, build_symbol_world, encode, train_stream,
)
from memory_readout_dialogue import run_space  # noqa: E402


CONDITIONS = {
    "f0": dict(filler=0),
    "f4": dict(filler=4),
    "f8": dict(filler=8),
    "f16": dict(filler=16),
    "f32": dict(filler=32),
    "f64": dict(filler=64),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27, 37, 47])
    parser.add_argument("--memory", type=int, default=40)
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument("--spaces", nargs="+", default=["focus", "content"])
    args = parser.parse_args()

    for space in args.spaces:
        print("\nspace", space)
        print("%-4s %-6s %-6s %-6s %-6s %-6s %-6s" % (
            "cond", "seed", "hit", "base", "gated", "gate", "cons",
        ))
        for seed in args.seeds:
            model = build_symbol_world(
                VOCAB, hidden_dim=128, batch_size=64, seed=seed,
                propagation="conditional",
            )
            for _ in range(4):
                model.fit_stream(
                    encode(model.encoder, train_stream(seed)), epochs=1,
                    stream_chunks=16, window_steps=64,
                )
            graph = build_memory(model, seed + 100, per_condition=args.memory)
            for name, condition in CONDITIONS.items():
                stats = run_space(
                    model, graph, condition, "canonical",
                    seed + 200, space, count=args.queries,
                )
                print("%-4s %-6d %-6.3f %-6.3f %-6.3f %-6.3f %-6.3f" % (
                    name, seed, stats["hit"], stats["baseline"],
                    stats["gated"], stats["gate"], stats["consensus"],
                ))


if __name__ == "__main__":
    main()
