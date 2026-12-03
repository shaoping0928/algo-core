"""Run the architecture reference loop on the analytic LineWalk toy."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    LineWalk,
    SystemConfig,
    build_reference_system,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--epsilon", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = SystemConfig(
        rounds=args.rounds,
        steps_per_round=args.steps,
        max_episode_steps=20,
        horizon=args.horizon,
        epsilon=args.epsilon,
        epsilon_decay=0.4,
        seed=args.seed,
    )
    system = build_reference_system(
        lambda seed: LineWalk(length=args.length, seed=seed), config,
    )
    history = system.run()
    print("round  success  pain  timeout  mean_steps  transitions")
    for row in history:
        print("%5d  %7.2f  %4.2f  %7.2f  %10.2f  %11d"
              % (row["round"], row["success_rate"], row["pain_rate"],
                 row["timeout_rate"], row["mean_steps"],
                 row["transitions"]))

    analytic = LineWalk(length=args.length, seed=0).analytic_values(
        config.gamma
    )
    print("")
    print("pos  learned_value  analytic_value  pain")
    for pos in range(args.length):
        state = system.state(np.eye(args.length)[pos], np.zeros(0))
        pain, value = system.value.intensities(state)
        print("%3d  %13.3f  %14.3f  %5.2f"
              % (pos, value, analytic[pos], pain))


if __name__ == "__main__":
    main()
