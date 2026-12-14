"""Adaptive memory-readout strength on longer dialogue turns.

Fixed alpha=6 under-injects on seed 17 while alpha=12 works on both seeds.
This probe replaces the global alpha with a margin-matching bias: the memory
colour is lifted to at least ``model_top_logit + delta`` when the focus memory
is concentrated on one colour, scaled by the readout gate.

Methods compared:

* baseline;
* fixed alpha 6 / 12;
* adaptive delta 0.5 / 1.0 / 2.0.

Usage:
    python probes/dialogue_adaptive_readout.py
    python probes/dialogue_adaptive_readout.py --seeds 7 --queries 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dialogue_long_turns import (  # noqa: E402
    FEELINGS, NAMES, build_memory, mixed_dialogue, prompt, train_stream,
)
from memory_node_retrieval import (  # noqa: E402
    COLORS, VOCAB, bag_of_words, build_symbol_world, colour_bow, encode,
    focus_key, last_colour,
)
from memory_readout_dialogue import (  # noqa: E402
    colour_distribution, colour_logits,
)
from core.arch.memory_readout import MemoryReadout  # noqa: E402


CONDITIONS = {
    "short": dict(distractors=0, filler=0, profile=False),
    "facts2": dict(distractors=2, filler=0, profile=False),
    "turns4": dict(distractors=0, filler=4, profile=True),
    "turns8": dict(distractors=0, filler=8, profile=True),
    "turns16": dict(distractors=0, filler=16, profile=True),
    "facts2_turns8": dict(distractors=2, filler=8, profile=True),
    "facts4_turns8": dict(distractors=4, filler=8, profile=True),
    "facts8_turns16": dict(distractors=8, filler=16, profile=True),
}


def adaptive_bias(
    logits, dist, gate, delta, *, min_gate=0.0, min_consensus=0.0,
    consensus=1.0,
):
    if (
        not dist.any()
        or gate < float(min_gate)
        or consensus < float(min_consensus)
    ):
        return np.zeros_like(logits)
    memory_colour = int(np.argmax(dist))
    top = float(np.max(logits))
    need = max(
        0.0, top - float(logits[memory_colour]) + float(delta),
    )
    scale = need / max(float(gate) * float(dist[memory_colour]), 1e-6)
    return scale * float(gate) * dist


def run_condition(model, graph, condition, seed, space="focus", count=40):
    rng = np.random.default_rng(seed)
    readout = MemoryReadout(
        graph, space=space, k=5, temperature=0.1,
        support_prior=1.0, label_field="target",
    )
    methods = (
        "baseline", "fixed6", "fixed12", "adapt0.5", "adapt1",
        "adapt1_gated",
    )
    correct = {name: 0 for name in methods}
    hit = 0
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
            filler=condition.get("filler", 0),
            profile=condition.get("profile", False),
        )
        tokens = prompt(turns) + ["i", "like"]
        logits = colour_logits(model, tokens)
        if space == "focus":
            key = focus_key(last_colour(tokens))
        elif space == "content":
            key = bag_of_words(tokens)
        else:
            key = colour_bow(tokens)
        result = readout.read(key)
        dist = colour_distribution(graph, result)
        hit += int(
            bool(dist.any())
            and COLORS[int(np.argmax(dist))] == target
        )

        variants = {
            "baseline": logits,
            "fixed6": logits + 6.0 * result.gate * dist,
            "fixed12": logits + 12.0 * result.gate * dist,
            "adapt0.5": logits + adaptive_bias(
                logits, dist, result.gate, 0.5,
                consensus=result.consensus,
            ),
            "adapt1": logits + adaptive_bias(
                logits, dist, result.gate, 1.0,
                consensus=result.consensus,
            ),
            "adapt1_gated": logits + adaptive_bias(
                logits, dist, result.gate, 1.0,
                min_gate=0.05, min_consensus=0.8,
                consensus=result.consensus,
            ),
        }
        for method, modified in variants.items():
            correct[method] += int(
                COLORS[int(np.argmax(modified))] == target
            )
    return {
        "hit": hit / count,
        **{name: value / count for name, value in correct.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17])
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument(
        "--space", choices=("focus", "content", "entity"), default="focus",
    )
    args = parser.parse_args()

    methods = (
        "baseline", "fixed6", "fixed12", "adapt0.5", "adapt1",
        "adapt1_gated",
    )
    print("%-15s %-6s " % ("condition", "seed") + " ".join(
        "%-8s" % method for method in methods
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
                space=args.space, count=args.queries,
            )
            print("%-15s %-6d " % (name, seed) + " ".join(
                "%-8.3f" % stats[method] for method in methods
            ))


if __name__ == "__main__":
    main()
