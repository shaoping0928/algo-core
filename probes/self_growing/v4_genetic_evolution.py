"""Opt-in V4 genetic population evolution probe."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from core.self_growing.v4 import (
    GeneticConfig,
    GeneticV4Population,
    UnifiedKernelConfig,
    UnifiedSelfGrowingAgent,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--population", type=int, default=6)
    ap.add_argument("--generations", type=int, default=6)
    ap.add_argument("--eval-steps", type=int, default=30)
    args = ap.parse_args()

    def factory():
        return UnifiedSelfGrowingAgent(
            ["x0", "x1"],
            ("y",),
            kernel_config=UnifiedKernelConfig(
                min_shadow_trials=2,
                min_shadow_util_gain=0.001,
                min_shadow_rel_err_drop=0.01,
                min_shadow_win_rate=0.0,
            ),
            min_history=10,
            max_history=64,
            memory_max_slots=0,
            seed=args.seed,
        )

    rng = np.random.default_rng(args.seed)
    n = args.population * 0 + args.generations * args.eval_steps
    x = rng.uniform(-2.0, 2.0, (n, 2))
    y = x[:, 0] * x[:, 1]
    observations = [{"x0": float(a), "x1": float(b)} for a, b in x]
    targets = [float(v) for v in y]
    population = GeneticV4Population(
        factory,
        GeneticConfig(
            population_size=args.population,
            elite_count=max(1, args.population // 3),
            eval_steps=args.eval_steps,
            mutation_rate=1.0,
            crossover_rate=0.5,
            max_generations=args.generations,
            seed=args.seed,
        ),
    )
    t0 = time.perf_counter()
    report = population.run_stream(observations, targets)
    elapsed = time.perf_counter() - t0
    summary = {
        "seconds": round(elapsed, 3),
        "generations": report["generations"],
        "best_fitness": report["best_fitness"],
        "history": [
            {
                "generation": row["generation"],
                "best_fitness": round(row["best_fitness"], 4),
                "fitness": [round(v, 4) for v in row["fitness"]],
                "active_nodes": row["active_nodes"],
                "events": row.get("reproduction", {}).get("events", []),
            }
            for row in report["history"]
        ],
    }
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
