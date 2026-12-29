"""Genetic V4 population on a real local text stream (binary next-character class)."""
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

CLASSES = ("boundary", "cjk", "ascii", "digit", "other")
LAGS = 4
FEATURES = tuple(
    f"lag{lag}_{cls}" for lag in range(1, LAGS + 1) for cls in CLASSES
) + ("line_pos", "since_boundary", "boundary_rate")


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
    line_pos = t - line_start
    row["line_pos"] = min(line_pos, 80) / 80.0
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="README.md")
    ap.add_argument("--train-chars", type=int, default=1200)
    ap.add_argument("--test-chars", type=int, default=400)
    ap.add_argument("--population", type=int, default=4)
    ap.add_argument("--generations", type=int, default=6)
    ap.add_argument("--eval-steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", choices=("boundary", "ascii_alpha"), default="ascii_alpha")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    text = Path(args.corpus).read_text(encoding="utf-8")
    train_end = min(len(text) - LAGS, args.train_chars)
    test_end = min(len(text), train_end + args.test_chars)
    train_text = text[:train_end]
    test_text = text[:test_end]

    def build_obs(text_part: str, start: int, end: int, ema: list[float]):
        obs = []
        targets = []
        for t in range(start, end):
            obs.append(_features(text_part, t, ema[0]))
            y = _target(text_part[t], args.target)
            targets.append(y)
            ema[0] = 0.98 * ema[0] + 0.02 * y
        return obs, targets

    train_ema = [0.5]
    train_obs, train_targets = build_obs(train_text, LAGS, train_end, train_ema)
    test_ema = [train_ema[0]]
    test_obs, test_targets = build_obs(test_text, max(LAGS, train_end), test_end, test_ema)

    def factory():
        return UnifiedSelfGrowingAgent(
            list(FEATURES),
            ("y",),
            kernel_config=UnifiedKernelConfig(probability_ports=("y",)),
            min_history=20,
            max_history=128,
            memory_max_slots=32,
            seed=args.seed,
            stream="v4_genetic_text",
        )

    population = GeneticV4Population(
        factory,
        GeneticConfig(
            population_size=args.population,
            elite_count=max(1, args.population // 2),
            eval_steps=args.eval_steps,
            mutation_rate=0.9,
            crossover_rate=0.5,
            max_generations=args.generations,
            diversity_weight=0.2,
            seed=args.seed,
        ),
    )
    t0 = time.perf_counter()
    report = population.run_stream(train_obs, train_targets)
    train_s = time.perf_counter() - t0

    def eval_agent(agent):
        preds = []
        ys = []
        for obs, y in zip(test_obs, test_targets):
            frame = agent.predict(obs)
            pred = float(frame.formal_preds["y"])
            agent.advance(frame, {"y": y})
            preds.append(pred)
            ys.append(float(y))
        preds = np.asarray(preds)
        ys = np.asarray(ys)
        return {
            "n": len(ys),
            "accuracy": round(float(np.mean((preds >= 0.5) == (ys > 0.5))), 4),
            "brier": round(float(np.mean((preds - ys) ** 2)), 4),
            "positive_rate": round(float(ys.mean()), 4),
            "pred_positive_rate": round(float((preds >= 0.5).mean()), 4),
        }

    # Frozen test on the last evaluated population (best final fitness).
    best = min(population.individuals, key=lambda ind: ind.fitness if ind.fitness is not None else float("inf"))
    test_metrics = eval_agent(best.agent)
    majority = max(0.5, float(np.mean(train_targets))) if train_targets else 0.5
    result = {
        "corpus": args.corpus,
        "target": args.target,
        "train_positions": len(train_obs),
        "test_positions": len(test_obs),
        "population": args.population,
        "eval_steps": args.eval_steps,
        "generations": report["generations"],
        "train_seconds": round(train_s, 2),
        "train_majority": round(majority, 4),
        "history": [
            {
                "generation": row["generation"],
                "best_fitness": round(row["best_fitness"], 4),
                "mean_fitness": round(float(np.mean(row["fitness"])), 4),
                "active_nodes": row["active_nodes"],
                "diversity": round(row.get("diversity", 0.0), 3),
                "events": row.get("reproduction", {}).get("events", []),
            }
            for row in report["history"]
        ],
        "best_train_fitness": report["best_fitness"],
        "test": test_metrics,
    }
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
