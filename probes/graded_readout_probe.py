"""Compare the cell readouts against the soft-neighbour valence readouts."""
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
    parser.add_argument("--seeds", default="100")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--eval-seeds", default="200-209")
    parser.add_argument("--value-readout", default="cells")
    parser.add_argument("--hazard-readout", default="calibrated")
    parser.add_argument("--precursor-labels", action="store_true")
    parser.add_argument("--pain-horizon", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--beam-width", type=int, default=0)
    parser.add_argument("--feature-value-weight", type=float, default=0.02)
    args = parser.parse_args()

    seeds = [int(v) for v in args.seeds.split(",") if v.strip()]
    low, high = args.eval_seeds.split("-")
    eval_seeds = list(range(int(low), int(high) + 1))
    means = []
    for seed in seeds:
        row = run_seed(dict(
            env=args.env, seed=seed, steps=args.steps, epochs=5,
            max_nodes=5000, coverage=0.1, cap=args.cap, lag=args.lag,
            horizon=args.horizon, eval_seeds=eval_seeds, eval_episodes=1,
            value_readout=args.value_readout,
            hazard_readout=args.hazard_readout,
            precursor_labels=args.precursor_labels,
            pain_horizon=args.pain_horizon,
            feature_value_weight=args.feature_value_weight,
            beam_width=args.beam_width,
        ))
        frames = [float(item["frames"]) for item in row["evals"]]
        means.append(float(np.mean(frames)))
        print("%s lag=%d value=%s hazard=%s seed=%d mean=%.1f %s"
              % (args.env, args.lag, args.value_readout,
                 args.hazard_readout, seed, means[-1],
                 [round(v, 1) for v in frames[:5]]), flush=True)
    print("SUMMARY %s lag=%d value=%s hazard=%s mean=%.2f per-seed=%s"
          % (args.env, args.lag, args.value_readout, args.hazard_readout,
             float(np.mean(means)), [round(v, 1) for v in means]),
          flush=True)


if __name__ == "__main__":
    main()
