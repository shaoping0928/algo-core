"""Diagnose whether the learned MountainCar policy pumps energy left-right.

A solved MountainCar policy does not push straight at the goal.  It pushes
with the velocity, lets the car build amplitude, and only then climbs out.
This probe measures the learned behaviour, the scripted pump policy and a
random policy on the same world and reports:

    position range, peak speed, velocity sign changes, action reversals,
    fraction of steps whose action agrees with the velocity sign,
    goal reaches.

The scripted pump policy is a reference only, never part of the learner.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402
from evaluator import evaluate  # noqa: E402
from mountaincar_env import DelayedMountainCar, make_mountaincar_factory  # noqa: E402
from mountaincar_stage1 import build_demo  # noqa: E402
from substrate_nodes import decision_action  # noqa: E402
from trainer import fit  # noqa: E402


def _metrics(label, actions, positions, velocities, goals):
    actions = np.asarray(actions, dtype=int)
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    left = actions == 0
    right = actions == 2
    aligned = int(np.sum((right & (velocities > 0)) | (left & (velocities < 0))))
    opposed = int(np.sum((right & (velocities < 0)) | (left & (velocities > 0))))
    reversals = int(np.sum(np.abs(np.diff(actions[actions != 1])) == 2))
    sign_changes = int(np.sum(np.diff(np.sign(velocities)) != 0))
    print(
        "%-10s frames=%3d goals=%d pos=[%+.2f,%+.2f] range=%.2f "
        "peak|v|=%.3f signs=%2d rev=%2d aligned=%2d opposed=%2d "
        "actions(0/1/2)=%d/%d/%d"
        % (
            label,
            len(actions),
            int(goals),
            positions.min() if len(positions) else 0.0,
            positions.max() if len(positions) else 0.0,
            (positions.max() - positions.min()) if len(positions) else 0.0,
            float(np.max(np.abs(velocities))) if len(velocities) else 0.0,
            sign_changes,
            reversals,
            aligned,
            opposed,
            int(np.sum(actions == 0)),
            int(np.sum(actions == 1)),
            int(np.sum(actions == 2)),
        )
    )


def _pump(env):
    if env.velocity > 0.0:
        return 2
    if env.velocity < 0.0:
        return 0
    return 0 if env.position < 0.0 else 2


def _run_scripted(seed, cap, lag, policy):
    env = DelayedMountainCar(seed=seed, lag=lag, cap=cap)
    actions, positions, velocities = [], [], []
    while not env.dead:
        action = policy(env)
        actions.append(action)
        positions.append(env.position)
        velocities.append(env.velocity)
        env.step(action)
    return actions, positions, velocities, int(env.passed)


def _run_random(seed, cap, lag, rng):
    env = DelayedMountainCar(seed=seed, lag=lag, cap=cap)
    actions, positions, velocities = [], [], []
    while not env.dead:
        action = int(rng.randint(len(env.action_space)))
        actions.append(action)
        positions.append(env.position)
        velocities.append(env.velocity)
        env.step(action)
    return actions, positions, velocities, int(env.passed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=200)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--cap", type=int, default=200)
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--demo-steps", type=int, default=0)
    parser.add_argument("--demo-repeat", type=int, default=1)
    parser.add_argument("--progress-weight", type=float, default=0.0)
    parser.add_argument("--risk-weight", type=float, default=1.0)
    parser.add_argument("--value-readout", choices=("cells", "association"),
                        default="cells")
    parser.add_argument("--force-right", action="store_true",
                        help="prime the action queue with right pushes before "
                             "the planner takes over")
    parser.add_argument("--trace", type=int, default=20)
    args = parser.parse_args()

    factory = make_mountaincar_factory(
        lag=args.lag, cap=args.cap,
        progress_weight=args.progress_weight,
    )
    demo = None
    if args.demo_steps > 0:
        demo, goals = build_demo(
            args.seed, args.demo_steps, args.lag, args.cap,
            progress_weight=args.progress_weight,
        )
        if args.demo_repeat > 1:
            base = list(demo)
            demo = []
            for repeat in range(args.demo_repeat):
                for row in base:
                    copy = dict(row)
                    copy["episode"] = (
                        int(row["episode"]) + repeat * 1_000_000
                    )
                    demo.append(copy)
        print("demo rows=%d goals=%d repeat=%d" % (
            len(demo), goals * args.demo_repeat, args.demo_repeat,
        ))

    world, agent = fit(
        args.seed,
        steps=args.steps,
        coverage=0.1,
        max_nodes=5000,
        epochs=5,
        lag=args.lag,
        env_factory=factory,
        seed_transitions=demo,
        value_readout=args.value_readout,
    )
    if args.force_right:
        from collections import deque

        env = factory(args.eval_seed)
        env._q = deque(
            [2] * (args.lag + 1), maxlen=args.lag + 1,
        )
        prefix = np.asarray([2.0] * args.lag, dtype=float)
        actions, positions, velocities = [], [], []
        while not env.dead and env.t < args.cap:
            actions.append(int(list(env._q)[0]))
            positions.append(float(env.position))
            velocities.append(float(env.velocity))
            action = int(decision_action(
                env, world, agent, prefix, horizon=20, lag=args.lag,
                decision="chained", chain_chunk_size=2, chain_hops=5,
                chain_beam_width=6, chain_max_hops=5,
                chain_wide_beam_width=6, risk_weight=args.risk_weight,
            ))
            prefix = np.concatenate([[float(action)], prefix[:-1]])
            env.step(action)
        frames = len(actions)
        goals = int(env.passed)
    else:
        frames, actions, transitions = evaluate(
            args.seed, world, agent, cap=args.cap, horizon=20, lag=args.lag,
            decision="chained", chain_chunk_size=2, chain_hops=5,
            chain_beam_width=6, chain_max_hops=5, chain_wide_beam_width=6,
            risk_weight=args.risk_weight,
            env_factory=factory, env_seed=args.eval_seed, record=True,
        )
        positions = [float(row["obs"][0]) for row in transitions]
        velocities = [float(row["obs"][1]) for row in transitions]
        goals = sum(
            1 for row in transitions if float(row["signals"][0]) >= 10.0
        )
    _metrics("learned", actions, positions, velocities, goals)
    _metrics(
        "pump",
        *_run_scripted(args.eval_seed, args.cap, args.lag, _pump),
    )
    rng = np.random.RandomState(0)
    _metrics(
        "random",
        *_run_random(args.eval_seed, args.cap, args.lag, rng),
    )
    if args.trace:
        print("\nlearned trace (t, x, v, a):")
        step = max(1, len(actions) // max(1, args.trace))
        for index in range(0, len(actions), step):
            print("  %3d  %+0.3f  %+0.4f  %d" % (
                index, positions[index], velocities[index], actions[index],
            ))


if __name__ == "__main__":
    main()
