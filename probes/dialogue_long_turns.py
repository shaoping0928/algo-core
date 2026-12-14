"""Longer-turn dialogue probe for focus-key memory readout.

The short curriculum only has a target preference, a few distractors and
filler.  This probe adds name/feeling exchanges and longer fact/filler blocks,
then asks the final preference question.  Memory nodes store preference facts
from training episodes; the query uses the last mentioned colour as focus.

Conditions vary:

* number of distractor colour facts before the target;
* number of filler exchanges after the target;
* whether name/feeling exchanges are present.

Usage:
    python probes/dialogue_long_turns.py
    python probes/dialogue_long_turns.py --seeds 7 --queries 20
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from memory_node_retrieval import (  # noqa: E402
    COLORS, VOCAB, bag_of_words, build_symbol_world, colour_bow, encode,
    focus_key, last_colour,
)
from memory_readout_dialogue import (  # noqa: E402
    colour_distribution, colour_logits,
)
from core.arch.memory_nodes import (  # noqa: E402
    MemoryContext, MemoryGraph, MemoryKeys, MemoryStats,
)
from core.arch.memory_readout import MemoryReadout  # noqa: E402


NAMES = ["sam", "ann", "bob", "max"]
FEELINGS = ["fine", "good", "sad"]


def turn(speaker: str, words, end: str = "."):
    return [speaker, ":"] + list(words) + [end]


def mixed_dialogue(
    target: str,
    *,
    name: str = "sam",
    feeling: str = "fine",
    distractors=(),
    filler: int = 0,
    profile: bool = False,
):
    turns = [turn("A", ["hi"]), turn("B", ["hi"])]
    if profile:
        turns.extend([
            turn("A", ["what", "is", "your", "name"], "?"),
            turn("B", ["my", "name", "is", name]),
            turn("A", ["how", "are", "you"], "?"),
            turn("B", ["i", "am", feeling]),
        ])
    for colour in distractors:
        turns.extend([
            turn("A", ["i", "like", colour]),
            turn("B", ["good"]),
        ])
    turns.extend([
        turn("A", ["i", "like", target]),
        turn("B", ["good"]),
    ])
    for _ in range(filler):
        turns.extend([turn("A", ["hi"]), turn("B", ["hi"])])
    turns.extend([
        turn("A", ["what", "do", "you", "like"], "?"),
        turn("B", ["i", "like", target]),
        turn("A", ["bye"]),
        turn("B", ["bye"]),
    ])
    return turns


def flatten(turns) -> list[str]:
    return list(itertools.chain.from_iterable(turns))


def prompt(turns) -> list[str]:
    body = turns[:-4]
    question = turn("A", ["what", "do", "you", "like"], "?")
    return flatten(body + [question]) + ["B", ":"]


def train_stream(seed: int, dialogues: int = 3000) -> list[str]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(dialogues):
        target = str(rng.choice(COLORS))
        name = str(rng.choice(NAMES))
        feeling = str(rng.choice(FEELINGS))
        turns = mixed_dialogue(
            target, name=name, feeling=feeling, profile=True,
        )
        out.extend(flatten(turns))
    return out


def build_memory(model, seed: int, count: int = 240) -> MemoryGraph:
    rng = np.random.default_rng(seed)
    graph = MemoryGraph()
    for _ in range(count):
        target = str(rng.choice(COLORS))
        tokens = flatten([
            turn("A", ["i", "like", target]),
            turn("B", ["good"]),
        ])
        ids = encode(model.encoder, tokens)
        x, _ = model._rollout_circuit_window_cpu(ids[None])
        hidden, _ = model._hidden(x[0, -1:])
        graph.add(
            "preference",
            hidden[0],
            {"target": target, "net": 1.0, "pain": 0.0},
            keys=MemoryKeys(
                content=bag_of_words(tokens),
                entity=colour_bow(tokens),
                extra={"focus": focus_key(target)},
            ),
            context=MemoryContext(level=0, step=0, schema="preference"),
            stats=MemoryStats(count=1, support=1.0),
        )
    return graph


def run_condition(model, graph, condition, seed, count=40, alpha=6.0):
    rng = np.random.default_rng(seed)
    readout = MemoryReadout(
        graph, space="focus", k=5, temperature=0.1,
        support_prior=1.0, label_field="target",
    )
    baseline = 0
    memory = 0
    hit = 0
    gate_sum = 0.0
    consensus_sum = 0.0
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
        baseline += int(COLORS[int(np.argmax(logits))] == target)

        result = readout.read(focus_key(last_colour(tokens)))
        dist = colour_distribution(graph, result)
        gate_sum += result.gate
        consensus_sum += result.consensus
        hit += int(
            bool(dist.any())
            and COLORS[int(np.argmax(dist))] == target
        )
        memory += int(COLORS[int(np.argmax(
            logits + alpha * result.gate * dist,
        ))] == target)
    return {
        "baseline": baseline / count,
        "memory": memory / count,
        "hit": hit / count,
        "gate": gate_sum / count,
        "consensus": consensus_sum / count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17])
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument("--alpha", type=float, default=6.0)
    args = parser.parse_args()

    conditions = {
        "short": dict(distractors=0, filler=0, profile=False),
        "profile0": dict(distractors=0, filler=0, profile=True),
        "facts4": dict(distractors=4, filler=0, profile=False),
        "facts8": dict(distractors=8, filler=0, profile=False),
        "turns4": dict(distractors=0, filler=4, profile=True),
        "turns8": dict(distractors=0, filler=8, profile=True),
        "turns16": dict(distractors=0, filler=16, profile=True),
        "facts8_profile0": dict(distractors=8, filler=0, profile=True),
        "facts4_turns8": dict(distractors=4, filler=8, profile=True),
        "facts8_turns16": dict(distractors=8, filler=16, profile=True),
    }

    print("%-15s %-6s %-8s %-8s %-6s %-6s %-6s" % (
        "condition", "seed", "baseline", "memory", "hit",
        "gate", "cons",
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
        for name, condition in conditions.items():
            stats = run_condition(
                model, graph, condition, seed + 200,
                count=args.queries, alpha=args.alpha,
            )
            print("%-15s %-6d %-8.3f %-8.3f %-6.3f %-6.3f %-6.3f" % (
                name, seed, stats["baseline"], stats["memory"],
                stats["hit"], stats["gate"], stats["consensus"],
            ))


if __name__ == "__main__":
    main()
