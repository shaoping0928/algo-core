"""Delay sweep on the base CartPole tasks.

One configuration per process so several lags can run in parallel.  Reports the
per-seed mean survival frames on ten evaluation worlds; with cap 500 a score of
500 means the pole was still balanced at the horizon.
"""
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
    parser.add_argument("--env", default="cartpole")
    parser.add_argument("--lag", type=int, default=0)
    parser.add_argument("--seeds", default="100,101,103")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--eval-seeds", default="200-209")
    args = parser.parse_args()

    seeds = [int(v) for v in args.seeds.split(",") if v.strip()]
    low, high = args.eval_seeds.split("-")
    eval_seeds = list(range(int(low), int(high) + 1))

    means = []
    for seed in seeds:
        row = run_seed(dict(
            env=args.env, seed=seed, steps=args.steps, epochs=5,
            max_nodes=5000, coverage=0.1, cap=args.cap, lag=args.lag,
            horizon=10, eval_seeds=eval_seeds, eval_episodes=1,
        ))
        frames = [float(item["frames"]) for item in row["evals"]]
        means.append(float(np.mean(frames)))
        print("%s lag=%d seed=%d mean=%.1f %s"
              % (args.env, args.lag, seed, means[-1],
                 [round(v, 1) for v in frames[:5]]), flush=True)
    print("SUMMARY %s lag=%d mean=%.2f per-seed=%s"
          % (args.env, args.lag, float(np.mean(means)),
             [round(v, 1) for v in means]), flush=True)


if __name__ == "__main__":
    main()
