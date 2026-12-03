"""Compare a null memory with a window memory on the hidden-cue task."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    CueWalk,
    NullMemory,
    SystemConfig,
    WindowMemory,
    build_reference_system,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--history", type=int, default=3)
    parser.add_argument("--epsilon", type=float, default=0.3)
    args = parser.parse_args()

    config = SystemConfig(
        rounds=args.rounds,
        steps_per_round=args.steps,
        max_episode_steps=3,
        horizon=2,
        epsilon=args.epsilon,
        epsilon_decay=0.5,
        seed=0,
    )
    for name, memory in (
        ("null", NullMemory()),
        ("window%d" % args.history, WindowMemory(4, args.history)),
    ):
        system = build_reference_system(
            lambda seed: CueWalk(seed=seed), config,
            memory=memory, quadratic=True,
        )
        history = system.run()
        print(name)
        for row in history:
            print("  round=%d success=%.2f pain=%.2f return=%.2f"
                  % (row["round"], row["success_rate"],
                     row["pain_rate"], row["mean_return"]))


if __name__ == "__main__":
    main()
