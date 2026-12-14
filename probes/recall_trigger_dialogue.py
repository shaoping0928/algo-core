"""Recall-trigger probe on the simple dialogue task.

Mechanism 1 is the model's colour logits.  When their probability margin is
low, the controller triggers mechanism 2 (focus-key memory readout).  The probe
reports baseline accuracy, always-on memory accuracy, triggered accuracy, and
how often recall fired.

Usage:
    python probes/recall_trigger_dialogue.py
    python probes/recall_trigger_dialogue.py --seeds 7 --queries 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_node_retrieval import (  # noqa: E402
    COLORS, VOCAB, build_memory, build_symbol_world, dialogue, encode,
    prompt, train_stream,
)
from memory_readout_dialogue import (  # noqa: E402
    colour_distribution, colour_logits, query_keys,
)
from core.arch.memory_readout import MemoryReadout  # noqa: E402
from core.arch.recall import (  # noqa: E402
    RecallController, RecallSignal, RunningScale,
)


CONDITIONS = {
    "f0": dict(filler=0),
    "f4": dict(filler=4),
    "f16": dict(filler=16),
    "f64": dict(filler=64),
    "d2": dict(distractors=("red", "blue")),
}


def softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def prompt_nll(model, tokens, tail=8):
    ids = encode(model.encoder, tokens)
    x, _ = model._rollout_circuit_window_cpu(ids[None])
    probs = softmax(model._batch_logits(x[0, :-1]))
    y = ids[1:]
    index = np.arange(len(y))
    nll = -np.log(probs[index, y] + 1e-12)
    valid = y > 0
    if not valid.any():
        return 0.0
    return float(nll[valid][-tail:].mean())


def calibrate_nll(model, scale, count=40, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        target = str(rng.choice(COLORS))
        turns = dialogue(target, filler=0)
        tokens = prompt(turns, "canonical") + ["i", "like"]
        scale.update(prompt_nll(model, tokens))


def run_condition(
    model, graph, condition, seed, controller, count=40, alpha=6.0,
    window=64, nll_scale=None,
):
    rng = np.random.default_rng(seed)
    readout = MemoryReadout(
        graph, space="focus", k=5, temperature=0.1,
        support_prior=1.0, label_field="target",
    )
    baseline = always = triggered = 0
    trigger_count = nll_z_count = 0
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
        tokens = prompt(turns, "canonical") + ["i", "like"]
        logits = colour_logits(model, tokens)
        probs = softmax(logits)
        ordered = np.sort(probs)[::-1]
        nll = prompt_nll(model, tokens)
        signal = RecallSignal(
            uncertainty=float(1.0 - ordered[0]),
            margin=float(ordered[0] - ordered[1]),
            horizon=float(len(tokens)) / max(int(window), 1),
            prediction_nll=nll,
            prediction_nll_z=(
                0.0 if nll_scale is None else nll_scale.z(nll)
            ),
        )
        decision = controller.evaluate(signal)
        result = readout.read(
            query_keys(turns, "canonical")["focus"],
        )
        dist = colour_distribution(graph, result)
        memory_logits = logits + alpha * result.gate * dist

        baseline += int(COLORS[int(np.argmax(logits))] == target)
        always += int(COLORS[int(np.argmax(memory_logits))] == target)
        trigger_count += int(decision.triggered)
        nll_z_count += int("prediction_nll_z" in decision.reasons)
        chosen = memory_logits if decision.triggered else logits
        triggered += int(COLORS[int(np.argmax(chosen))] == target)
    return {
        "baseline": baseline / count,
        "always": always / count,
        "triggered": triggered / count,
        "trigger": trigger_count / count,
        "nll_z": nll_z_count / count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17])
    parser.add_argument("--memory", type=int, default=40)
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument("--alpha", type=float, default=6.0)
    parser.add_argument("--uncertainty", type=float, default=1.0)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--horizon", type=float, default=1.0)
    parser.add_argument("--nll", type=float, default=100.0)
    parser.add_argument("--nll-z", type=float, default=2.0)
    parser.add_argument("--window", type=int, default=64)
    args = parser.parse_args()

    controller = RecallController(
        uncertainty_threshold=args.uncertainty,
        margin_threshold=args.margin,
        horizon_threshold=args.horizon,
        prediction_nll_threshold=args.nll,
        prediction_nll_z_threshold=args.nll_z,
        mode="any",
    )
    print(
        "trigger: uncertainty>%.2f or margin<%.2f or horizon>%.2f "
        "or nll>%.2f or nll_z>%.2f" % (
            args.uncertainty, args.margin, args.horizon, args.nll,
            args.nll_z,
        )
    )
    print("%-4s %-6s %-7s %-7s %-8s %-7s %-7s" % (
        "cond", "seed", "base", "always", "trigger", "rate", "nll_z",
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
        scale = RunningScale(decay=0.95, min_count=8)
        calibrate_nll(model, scale, seed=seed + 50)
        for name, condition in CONDITIONS.items():
            stats = run_condition(
                model, graph, condition, seed + 200, controller,
                count=args.queries, alpha=args.alpha,
                window=args.window, nll_scale=scale,
            )
            print("%-4s %-6d %-7.3f %-7.3f %-8.3f %-7.3f %-7.3f" % (
                name, seed, stats["baseline"], stats["always"],
                stats["triggered"], stats["trigger"], stats["nll_z"],
            ))


if __name__ == "__main__":
    main()
