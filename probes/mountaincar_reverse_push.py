"""Does the world model predict the reverse/energy-pumping push, and why does
the planner still choose left?

Two checks, using a lag-0 MountainCar so the acting action is unambiguous:

1. Counterfactual one-step: at states with positive and negative velocity,
   compare the learned next state for action 0 (left) and action 2 (right)
   with the true environment step, plus the value/pain of the predicted next
   state.
2. Short world rollout: from the initial state, roll the learned model forward
   with the pump policy (push with velocity) and with all-left, and compare
   the predicted terminal position with the real environment.

The scripted pump is a reference only, never part of the learner.
"""
import argparse
from collections import deque
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402
from mountaincar_env import DelayedMountainCar, make_mountaincar_factory  # noqa: E402
from mountaincar_stage1 import build_demo  # noqa: E402
from trainer import fit  # noqa: E402


def _counterfactual(x, v, action, cap=200):
    env = DelayedMountainCar(seed=0, lag=0, cap=cap)
    env.position = float(x)
    env.velocity = float(v)
    env.t = 0
    env.dead = False
    env._goal_reached = False
    env._q = deque([int(action)], maxlen=1)
    next_obs, _dopamine, _dead = env.step(int(action))
    return np.asarray(next_obs, dtype=float)


def _value(agent, obs, pending=()):
    from substrate_nodes import association_value_batch

    encoded = np.concatenate([
        np.asarray(obs, dtype=float).reshape(-1),
        np.asarray(pending, dtype=float).reshape(-1),
    ]) / np.asarray(agent.scales, dtype=float)
    if getattr(agent, "value_readout", "cells") == "association":
        value, support = association_value_batch(agent, encoded[None])
    else:
        value, support = agent.feature_value_batch(
            encoded[None], return_support=True,
        )
    pain = float(np.asarray(agent.pain_signal_batch(encoded[None])).reshape(-1)[0])
    return float(np.asarray(value).reshape(-1)[0]), pain, float(
        np.asarray(support).reshape(-1)[0]
    )


def _pump_action(obs):
    position = float(obs[0])
    velocity = float(obs[1])
    if velocity > 0.0:
        return 2
    if velocity < 0.0:
        return 0
    return 0 if position < 0.0 else 2


def _rollout(world, obs, action_fn, steps):
    obs = np.asarray(obs, dtype=float).reshape(-1)
    positions = [float(obs[0])]
    velocities = [float(obs[1])]
    for _ in range(int(steps)):
        action = int(action_fn(obs))
        obs = np.asarray(
            world.predict(obs[None], np.asarray([[action]], dtype=float))[0],
            dtype=float,
        )
        positions.append(float(obs[0]))
        velocities.append(float(obs[1]))
    return positions, velocities


def _real_rollout(action_fn, steps, cap):
    env = DelayedMountainCar(seed=200, lag=0, cap=cap)
    positions = [env.position]
    velocities = [env.velocity]
    for _ in range(int(steps)):
        if env.dead:
            break
        env.step(int(action_fn(env.obs())))
        positions.append(env.position)
        velocities.append(env.velocity)
    return positions, velocities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--demo-steps", type=int, default=2000)
    parser.add_argument("--cap", type=int, default=200)
    parser.add_argument("--rollout", type=int, default=40)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--value-trust-samples", type=float, default=150.0)
    parser.add_argument("--feature-value-weight", type=float, default=0.02)
    parser.add_argument("--value-readout", choices=("cells", "association"),
                        default="cells")
    args = parser.parse_args()

    demo, goals = build_demo(args.seed, args.demo_steps, 0, args.cap)
    print("demo rows=%d goals=%d" % (len(demo), goals))
    world, agent = fit(
        args.seed, steps=args.steps, coverage=0.1, max_nodes=5000,
        epochs=5, lag=0, env_factory=make_mountaincar_factory(
            lag=0, cap=args.cap,
        ),
        seed_transitions=demo,
        value_trust_samples=args.value_trust_samples,
        feature_value_weight=args.feature_value_weight,
        value_readout=args.value_readout,
    )

    # States with positive and negative velocity, from the demo.
    positive = [row for row in demo if float(row["obs"][1]) > 0.005]
    negative = [row for row in demo if float(row["obs"][1]) < -0.005]
    print("one-step counterfactual:")
    print("  v-sign | action | pred dx/dv | true dx/dv | value | pain | support")
    for label, rows in (("v>0", positive), ("v<0", negative)):
        step = max(1, len(rows) // max(1, args.samples))
        picked = rows[::step][:args.samples]
        for row in picked:
            x = float(row["obs"][0])
            v = float(row["obs"][1])
            for action in (0, 2):
                pred = np.asarray(
                    world.predict(
                        np.asarray([row["obs"]], dtype=float),
                        np.asarray([[float(action)]], dtype=float),
                    )[0],
                    dtype=float,
                )
                true = _counterfactual(x, v, action, args.cap)
                value, pain, support = _value(agent, pred)
                print(
                    "  %s | %d | %+.3f/%+.3f | %+.3f/%+.3f | %+.3f | %.3f | %.1f"
                    % (
                        label, action,
                        pred[0] - x, pred[1] - v,
                        true[0] - x, true[1] - v,
                        value, pain, support,
                    )
                )

    print("\nworld rollout from the initial state:")
    for label, action_fn in (
        ("pump", _pump_action),
        ("left", lambda obs: 0),
    ):
        start = np.asarray([-0.5, 0.0, 0.0], dtype=float)
        positions, velocities = _rollout(
            world, start, action_fn, args.rollout,
        )
        real_positions, real_velocities = _real_rollout(
            action_fn, args.rollout, args.cap,
        )
        print(
            "  %-4s predicted x=[%+.2f,%+.2f] final v=%+.3f | "
            "real x=[%+.2f,%+.2f] final v=%+.3f"
            % (
                label,
                min(positions), max(positions), velocities[-1],
                min(real_positions), max(real_positions), real_velocities[-1],
            )
        )


if __name__ == "__main__":
    main()
