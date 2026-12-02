"""Surface behaviour of the fully observed CartPole without action delay."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402

from cartpole_env import make_cartpole_factory  # noqa: E402
from evaluator import evaluate  # noqa: E402
from trainer import fit  # noqa: E402


def _runs(actions):
    lengths = []
    current = 0
    previous = None
    for action in actions:
        if action == previous:
            current += 1
        else:
            if previous is not None:
                lengths.append(current)
            current = 1
            previous = action
    if current:
        lengths.append(current)
    return lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="100,101")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lag", type=int, default=0)
    parser.add_argument("--eval-seeds", default="200-204")
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=10)
    args = parser.parse_args()

    low, high = args.eval_seeds.split("-")
    eval_seeds = list(range(int(low), int(high) + 1))
    base = make_cartpole_factory(lag=args.lag, cap=args.cap)
    threshold = float(base(0).theta_threshold)

    for seed in [int(v) for v in args.seeds.split(",") if v.strip()]:
        world, agent = fit(
            seed, steps=args.steps, coverage=0.1, max_nodes=5000, epochs=5,
            lag=args.lag, env_factory=base,
        )
        rows = []
        for eval_seed in eval_seeds:
            frames, actions, _ = evaluate(
                seed=0, world=world, agent=agent, cap=args.cap,
                horizon=args.horizon, lag=args.lag,
                env_seed=int(eval_seed) * 10000, decision="search",
                env_factory=base,
            )
            env = base(int(eval_seed) * 10000)
            states = []
            for action in actions:
                states.append(np.asarray(env.state, dtype=float).copy())
                env.step(int(action))
            final = np.asarray(env.state, dtype=float).copy()
            theta = np.asarray([s[2] for s in states])
            actions = np.asarray(actions)
            runs = _runs(actions.tolist())
            positive = theta > 0
            rows.append(dict(
                frames=len(actions),
                left=float(np.mean(actions == 0)),
                runs=float(np.mean(runs)) if runs else 0.0,
                follow=float(np.mean(actions[positive] == 1))
                if positive.any() else float("nan"),
                death_theta=bool(abs(final[2]) > threshold),
                death_x=bool(abs(final[0]) > 2.4),
                mean_abs_theta=float(np.mean(np.abs(theta))),
                mean_abs_x=float(np.mean(np.abs([s[0] for s in states]))),
            ))
        joined = {key: float(np.mean([row[key] for row in rows]))
                  for key in rows[0]}
        print("full lag=%d seed=%d frames=%6.1f left=%.2f runs=%.1f "
              "P(a=1|th>0)=%.2f death_th=%.2f death_x=%.2f "
              "mean|th|=%.3f mean|x|=%.2f"
              % (args.lag, seed, joined["frames"], joined["left"],
                 joined["runs"], joined["follow"], joined["death_theta"],
                 joined["death_x"], joined["mean_abs_theta"],
                 joined["mean_abs_x"]), flush=True)


if __name__ == "__main__":
    main()
