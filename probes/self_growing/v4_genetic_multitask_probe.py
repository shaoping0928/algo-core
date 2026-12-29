"""Multi-task real local-text validation of the V4 genetic population layer."""
from __future__ import annotations

import argparse
import json
import time
import unicodedata
from pathlib import Path

import numpy as np

from core.self_growing.v4 import (
    GeneticConfig,
    GeneticV4Population,
    UnifiedKernelConfig,
    UnifiedSelfGrowingAgent,
)
from core.self_growing.v4.genetic import clone_agent

CLASSES = ("boundary", "cjk", "ascii", "digit", "other")
LAGS = 4
FEATURES = tuple(
    f"lag{lag}_{cls}" for lag in range(1, LAGS + 1) for cls in CLASSES
) + ("line_pos", "since_boundary", "boundary_rate")

TRAIN_TASKS = (
    ("README.md", "ascii_alpha"),
    ("README.md", "boundary"),
    ("docs/cross-task-generalization.md", "ascii_alpha"),
    ("docs/cross-task-generalization.md", "boundary"),
)
HELD_OUT_TASK = ("docs/current-status-and-config.md", "ascii_alpha")


def _is_boundary(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("P", "Z")


def _cls(ch: str) -> str:
    if _is_boundary(ch):
        return "boundary"
    if "\u4e00" <= ch <= "\u9fff":
        return "cjk"
    if ch.isascii() and ch.isalnum():
        return "ascii"
    if ch.isdigit():
        return "digit"
    return "other"


def _features(text: str, t: int, ema: float) -> dict[str, float]:
    row: dict[str, float] = {}
    for lag in range(1, LAGS + 1):
        ch = text[t - lag] if t - lag >= 0 else "\n"
        c = _cls(ch)
        for name in CLASSES:
            row[f"lag{lag}_{name}"] = 1.0 if c == name else 0.0
    line_start = text.rfind("\n", 0, t) + 1
    row["line_pos"] = min(t - line_start, 80) / 80.0
    last = max((i for i in range(t - 1, -1, -1) if _is_boundary(text[i])), default=-1)
    row["since_boundary"] = min(t - last - 1 if last >= 0 else t, 20) / 20.0
    row["boundary_rate"] = float(ema)
    return row


def _target(ch: str, kind: str) -> float:
    if kind == "boundary":
        return 1.0 if _is_boundary(ch) else 0.0
    if kind == "ascii_alpha":
        return 1.0 if ch.isascii() and ch.isalpha() else 0.0
    raise ValueError(kind)


def _build_stream(corpus: str, kind: str, train_chars: int, test_chars: int):
    text = Path(corpus).read_text(encoding="utf-8")
    train_end = min(len(text) - LAGS, train_chars)
    test_end = min(len(text), train_end + test_chars)
    ema = 0.5
    train_obs, train_y = [], []
    for t in range(LAGS, train_end):
        train_obs.append(_features(text, t, ema))
        y = _target(text[t], kind)
        train_y.append(y)
        ema = 0.98 * ema + 0.02 * y
    test_obs, test_y = [], []
    for t in range(train_end, test_end):
        test_obs.append(_features(text, t, ema))
        y = _target(text[t], kind)
        test_y.append(y)
        ema = 0.98 * ema + 0.02 * y
    return train_obs, train_y, test_obs, test_y


def _evaluate(agent, obs, targets):
    preds, ys = [], []
    for o, y in zip(obs, targets):
        frame = agent.predict(o)
        preds.append(float(frame.formal_preds["y"]))
        agent.advance(frame, {"y": float(y)})
        ys.append(float(y))
    a = np.asarray(preds)
    b = np.asarray(ys)
    return {
        "n": len(ys),
        "accuracy": round(float(np.mean((a >= 0.5) == (b > 0.5))), 4),
        "brier": round(float(np.mean((a - b) ** 2)), 4),
        "positive_rate": round(float(b.mean()), 4),
        "pred_positive_rate": round(float((a >= 0.5).mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-chars", type=int, default=1200)
    ap.add_argument("--test-chars", type=int, default=500)
    ap.add_argument("--population", type=int, default=6)
    ap.add_argument("--eval-block", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--diversity-weight", type=float, default=0.2)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    all_specs = list(TRAIN_TASKS) + [HELD_OUT_TASK]
    data = {}
    for corpus, kind in all_specs:
        data[(corpus, kind)] = _build_stream(corpus, kind, args.train_chars, args.test_chars)

    n_blocks = min(
        len(data[spec][0]) // args.eval_block for spec in TRAIN_TASKS
    )
    eval_steps = args.eval_block * len(TRAIN_TASKS)
    stream_obs, stream_targets = [], []
    for g in range(n_blocks):
        for spec in TRAIN_TASKS:
            obs, y, _, _ = data[spec]
            start = g * args.eval_block
            stream_obs.extend(obs[start:start + args.eval_block])
            stream_targets.extend(y[start:start + args.eval_block])

    def factory():
        return UnifiedSelfGrowingAgent(
            list(FEATURES),
            ("y",),
            kernel_config=UnifiedKernelConfig(probability_ports=("y",)),
            min_history=20,
            max_history=128,
            memory_max_slots=32,
            seed=args.seed,
            stream="v4_genetic_multitask",
        )

    pop = GeneticV4Population(
        factory,
        GeneticConfig(
            population_size=args.population,
            elite_count=max(1, args.population // 2),
            eval_steps=eval_steps,
            mutation_rate=0.9,
            crossover_rate=0.5,
            max_generations=n_blocks,
            diversity_weight=args.diversity_weight,
            seed=args.seed,
        ),
    )
    t0 = time.perf_counter()
    report = pop.run_stream(stream_obs, stream_targets)
    train_s = time.perf_counter() - t0

    best_ind = min(
        pop.individuals,
        key=lambda ind: ind.fitness if ind.fitness is not None else float("inf"),
    )
    task_results = {}
    for corpus, kind in all_specs:
        _, _, test_obs, test_y = data[(corpus, kind)]
        agent = clone_agent(best_ind.agent)
        task_results[f"{corpus}:{kind}"] = _evaluate(agent, test_obs, test_y)

    result = {
        "seed": args.seed,
        "train_tasks": [f"{c}:{k}" for c, k in TRAIN_TASKS],
        "held_out_task": f"{HELD_OUT_TASK[0]}:{HELD_OUT_TASK[1]}",
        "train_positions_per_task": args.train_chars,
        "test_positions_per_task": args.test_chars,
        "n_blocks": n_blocks,
        "eval_steps": eval_steps,
        "population": args.population,
        "train_seconds": round(train_s, 2),
        "generations": report["generations"],
        "best_train_fitness": report["best_fitness"],
        "task_results": task_results,
        "history": [
            {
                "generation": h["generation"],
                "best_fitness": round(h["best_fitness"], 4),
                "mean_fitness": round(float(np.mean(h["fitness"])), 4),
                "diversity": round(h.get("diversity", 0.0), 3),
                "events": h.get("reproduction", {}).get("events", []),
            }
            for h in report["history"]
        ],
    }
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
