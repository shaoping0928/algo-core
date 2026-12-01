"""Diagnose MountainCar separately from the planner.

Two questions, answered without the decision stack:

1. Is the goal physically reachable under this force/gravity/cap?
2. Does the behaviour stream used for training ever visit the goal?

A positive answer to (1) and a zero in (2) means the failure is coverage /
exploration, not a broken frame adapter or utility.

The energy-pumping policy is a diagnostic tool only.  It is never installed in
the learner; it exists to prove reachability.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tests  # noqa: F401,E402  (sets the repository import paths)
from mountaincar_env import (  # noqa: E402
    DelayedMountainCar,
    make_mountaincar_factory,
)
from substrate_generic import collect  # noqa: E402


def pump_policy(env):
    """Push in the direction of travel; the standard energy-pumping heuristic."""
    if env.velocity > 0.0:
        return 2
    if env.velocity < 0.0:
        return 0
    return 0 if env.position < 0.0 else 2


def random_policy(env, rng):
    return int(rng.randint(len(env.action_space)))


def run_episode(policy, seed, lag, cap, rng=None):
    env = DelayedMountainCar(seed=seed, lag=lag, cap=cap)
    while not env.dead:
        action = policy(env) if rng is None else policy(env, rng)
        env.step(action)
    return env.t, int(env.passed)


def _summary(frames, goals):
    return dict(
        n=len(frames),
        goals=int(sum(goals)),
        mean_frames=float(np.mean(frames)) if frames else 0.0,
        min_frames=int(min(frames)) if frames else 0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=200)
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--cap", type=int, default=200)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--coverages", nargs="+", type=float,
                        default=[0.0, 0.1, 0.3])
    args = parser.parse_args()

    rng = np.random.RandomState(0)
    rows = [run_episode(random_policy, seed, args.lag, args.cap, rng)
            for seed in range(args.seeds)]
    print("random:", _summary([r[0] for r in rows], [r[1] for r in rows]))

    rows = [run_episode(pump_policy, seed, args.lag, args.cap)
            for seed in range(args.seeds)]
    print("pump:  ", _summary([r[0] for r in rows], [r[1] for r in rows]))

    for lag in sorted({0, 1, args.lag, 3, 5}):
        rows = [run_episode(pump_policy, seed, lag, args.cap)
                for seed in range(min(args.seeds, 100))]
        print("pump lag=%d:" % lag,
              _summary([r[0] for r in rows], [r[1] for r in rows]))

    for coverage in args.coverages:
        transitions, _counts = collect(
            100, steps=args.steps, coverage=coverage, lag=args.lag,
            env_factory=make_mountaincar_factory(lag=args.lag, cap=args.cap),
        )
        goals = sum(
            1 for row in transitions
            if float(row["signals"][0]) >= 10.0
        )
        print("collect coverage=%s: rows=%d goal_transitions=%d" % (
            coverage, len(transitions), goals))


if __name__ == "__main__":
    main()
