"""Validate the temporal memory at full budget across exploration rates."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402

from evaluator import run_seed  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="100,101,103")
    parser.add_argument("--coverages", default="0.02,0.1")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--eval-seeds", default="200-209")
    parser.add_argument("--env", default="cartpole_pomdp")
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=10)
    args = parser.parse_args()

    seeds = [int(v) for v in args.seeds.split(",") if v.strip()]
    coverages = [float(v) for v in args.coverages.split(",") if v.strip()]
    low, high = args.eval_seeds.split("-")
    eval_seeds = list(range(int(low), int(high) + 1))

    for coverage in coverages:
        means = []
        for seed in seeds:
            row = run_seed(dict(
                env=args.env, seed=seed, steps=args.steps, epochs=5,
                max_nodes=5000, coverage=coverage, cap=args.cap,
                lag=args.lag, horizon=args.horizon,
                temporal_memory=True, eval_seeds=eval_seeds,
                eval_episodes=1,
            ))
            frames = [float(item["frames"]) for item in row["evals"]]
            means.append(float(np.mean(frames)))
            print("cov=%.3f seed=%d frames=%.1f %s"
                  % (coverage, seed, means[-1],
                     [round(v, 1) for v in frames[:5]]), flush=True)
        print("SUMMARY cov=%.3f mean=%.2f per-seed=%s"
              % (coverage, float(np.mean(means)),
                 [round(v, 1) for v in means]), flush=True)


if __name__ == "__main__":
    main()
