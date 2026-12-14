"""Memory-readout probe on the simple dialogue preference task.

Memories come from seen conditions only.  At question time three key spaces
are compared:

* focus   - binary symbol-pair signature;
* content - bag of words of the prompt;
* entity  - colour multi-hot.

For each space the probe reports retrieval hit rate, the support/uncertainty/
confidence/consensus gate, and answer accuracy before and after a gated colour
logit bias.  A fixed-gate variant shows what happens when retrieval confidence
and payload consensus are ignored.

Usage:
    python probes/memory_readout_dialogue.py
    python probes/memory_readout_dialogue.py --seeds 7 --queries 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from memory_node_retrieval import (  # noqa: E402
    COLORS, CONDITIONS, VOCAB, bag_of_words, build_memory,
    build_symbol_world, colour_bow, dialogue, encode, focus_key,
    prompt, train_stream,
)
from core.arch.memory_readout import MemoryReadout  # noqa: E402


def colour_logits(model, tokens):
    ids = encode(model.encoder, tokens)
    x, _ = model._rollout_circuit_window_cpu(ids[None])
    logits = model._batch_logits(x[0, -1:])[0]
    return np.asarray([
        float(logits[model.encoder.vocab[colour]]) for colour in COLORS
    ])


def query_keys(turns, question):
    tokens = prompt(turns, question)
    return {
        "focus": focus_key(tokens),
        "content": bag_of_words(tokens),
        "entity": colour_bow(tokens),
    }


def colour_distribution(graph, result):
    dist = np.zeros(len(COLORS), dtype=float)
    for node_id, weight in zip(result.nodes, result.weights):
        target = graph.get(int(node_id)).value.get("target")
        if target in COLORS:
            dist[COLORS.index(target)] += float(weight)
    total = float(dist.sum())
    return dist / total if total > 0.0 else dist


def run_space(
    model, graph, condition, question, seed, space,
    count=40, alpha=6.0, min_gate=0.0, min_consensus=0.0,
):
    rng = np.random.default_rng(seed)
    readout = MemoryReadout(
        graph, space=space, k=5, temperature=0.1,
        support_prior=1.0, score_floor=0.0,
        score_scale=1.0, margin_scale=2.0,
        min_gate=min_gate, min_consensus=min_consensus,
        label_field="target",
    )
    hits = baseline = gated = fixed = abstained = 0
    gate_sum = confidence_sum = consensus_sum = 0.0
    hit_gate, miss_gate = [], []
    for _ in range(count):
        target = str(rng.choice(COLORS))
        distractors = tuple(
            str(colour) for colour in rng.choice(
                COLORS, size=len(condition.get("distractors", ())),
                replace=False,
            )
        )
        turns = dialogue(
            target, filler=condition.get("filler", 0),
            distractors=distractors,
            target_slot=int(rng.integers(len(distractors) + 1)),
        )
        key = query_keys(turns, question)[space]
        result = readout.read(key)
        dist = colour_distribution(graph, result)
        predicted = COLORS[int(np.argmax(dist))] if dist.any() else None
        hit = int(predicted == target)
        hits += hit
        abstained += int(result.abstained)
        gate_sum += result.gate
        confidence_sum += result.confidence
        consensus_sum += result.consensus
        (hit_gate if hit else miss_gate).append(result.gate)

        logits = colour_logits(
            model, prompt(turns, question) + ["i", "like"],
        )
        baseline += int(COLORS[int(np.argmax(logits))] == target)
        gated += int(COLORS[int(np.argmax(
            logits + alpha * result.gate * dist,
        ))] == target)
        fixed += int(COLORS[int(np.argmax(
            logits + alpha * dist,
        ))] == target)
    return {
        "hit": hits / count,
        "baseline": baseline / count,
        "gated": gated / count,
        "fixed": fixed / count,
        "gate": gate_sum / count,
        "confidence": confidence_sum / count,
        "consensus": consensus_sum / count,
        "abstain": abstained / count,
        "hit_gate": float(np.mean(hit_gate)) if hit_gate else 0.0,
        "miss_gate": float(np.mean(miss_gate)) if miss_gate else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17])
    parser.add_argument("--memory", type=int, default=40)
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument("--alpha", type=float, default=6.0)
    parser.add_argument("--min-gate", type=float, default=0.0)
    parser.add_argument("--min-consensus", type=float, default=0.0)
    args = parser.parse_args()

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
        print("\nseed", seed, "memory nodes", len(graph))
        print(
            "%-8s %-4s %-6s %-6s %-6s %-6s %-6s %-6s %-6s %-6s %-6s" % (
                "space", "cond", "hit", "base", "gated", "fixed",
                "gate", "conf", "cons", "abst", "miss",
            )
        )
        for space in ("focus", "content", "entity"):
            for name, condition in CONDITIONS.items():
                stats = run_space(
                    model, graph, condition, "canonical",
                    seed + 200, space, count=args.queries,
                    alpha=args.alpha, min_gate=args.min_gate,
                    min_consensus=args.min_consensus,
                )
                print(
                    "%-8s %-4s %-6.3f %-6.3f %-6.3f %-6.3f "
                    "%-6.3f %-6.3f %-6.3f %-6.3f %-6.3f" % (
                        space, name, stats["hit"], stats["baseline"],
                        stats["gated"], stats["fixed"], stats["gate"],
                        stats["confidence"], stats["consensus"],
                        stats["abstain"], stats["miss_gate"],
                    )
                )


if __name__ == "__main__":
    main()
