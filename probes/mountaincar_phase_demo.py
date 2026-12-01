"""Phase demo for MountainCar: away transition, return transition and the
potential the value should read.

The pump trajectory is split into:

    start -> left extreme      (away: reverse movement builds amplitude)
    left extreme -> goal       (return: the accumulated momentum carries right)

For each phase boundary the probe compares the learned one-step predictions of
action 0 and 2 with the true environment, reads the current value/support, and
computes the demo's discounted return-to-go.  The return-to-go is the potential
the value head would need: it should be higher once the car has moved away and
built reverse momentum, not lower.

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


def pump_action(obs):
    position = float(obs[0])
    velocity = float(obs[1])
    if velocity > 0.0:
        return 2
    if velocity < 0.0:
        return 0
    return 0 if position < 0.0 else 2


def run_pump(seed, cap):
    env = DelayedMountainCar(seed=seed, lag=0, cap=cap)
    positions, velocities, actions, rewards = [], [], [], []
    while not env.dead:
        positions.append(float(env.position))
        velocities.append(float(env.velocity))
        action = int(pump_action(env.obs()))
        actions.append(action)
        env.step(action)
        feedback = env.feedback()
        rewards.append(float(feedback["dopamine"]) - float(feedback["pain"]))
    return positions, velocities, actions, rewards, int(env.passed)


def counterfactual(x, v, action, cap):
    env = DelayedMountainCar(seed=0, lag=0, cap=cap)
    env.position = float(x)
    env.velocity = float(v)
    env.t = 0
    env.dead = False
    env._goal_reached = False
    env._q = deque([int(action)], maxlen=1)
    obs, _dopamine, _dead = env.step(int(action))
    return np.asarray(obs, dtype=float)


def read_value(agent, obs, association):
    from substrate_nodes import association_value_batch

    encoded = np.asarray(obs, dtype=float) / np.asarray(
        agent.scales, dtype=float,
    )
    if association:
        value, support = association_value_batch(agent, encoded[None])
    else:
        value, support = agent.feature_value_batch(
            encoded[None], return_support=True,
        )
    return float(np.asarray(value).reshape(-1)[0]), float(
        np.asarray(support).reshape(-1)[0]
    )


def return_to_go(rewards, index, gamma):
    total = 0.0
    discount = 1.0
    for reward in rewards[int(index):]:
        total += discount * float(reward)
        discount *= float(gamma)
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=200)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--demo-steps", type=int, default=2000)
    parser.add_argument("--cap", type=int, default=200)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--association", action="store_true")
    args = parser.parse_args()

    positions, velocities, actions, rewards, passed = run_pump(
        args.eval_seed, args.cap,
    )
    left = int(np.argmin(positions))
    first_right = next(
        (index for index in range(left, len(actions))
         if actions[index] == 2),
        None,
    )
    print("pump phases: frames=%d goal=%d left=%d x=%.3f "
          "first_right=%s" % (
              len(actions), passed, left, positions[left], first_right,
          ))
    for label, index in (
        ("start", 0),
        ("left", left),
        ("right", first_right),
        ("goal", len(actions) - 1),
    ):
        if index is None:
            continue
        print("  %-6s t=%3d x=%+.3f v=%+.4f a=%d" % (
            label, index, positions[index], velocities[index],
            actions[index],
        ))

    demo, goals = build_demo(args.seed, args.demo_steps, 0, args.cap)
    print("demo rows=%d goals=%d" % (len(demo), goals))
    world, agent = fit(
        args.seed, steps=args.steps, coverage=0.1, max_nodes=5000,
        epochs=5, lag=0,
        env_factory=make_mountaincar_factory(lag=0, cap=args.cap),
        seed_transitions=demo,
        value_readout="association" if args.association else "cells",
    )

    print("\nphase boundary counterfactual and potential:")
    print("  phase | action | pred dx/dv | true dx/dv | value | support | "
          "return-to-go")
    for label, index in (
        ("start", 0),
        ("left", left),
        ("right", first_right),
    ):
        if index is None:
            continue
        x = positions[index]
        v = velocities[index]
        rtg = return_to_go(rewards, index, args.gamma)
        for action in (0, 2):
            pred = np.asarray(
                world.predict(
                    np.asarray([[x, v, 0.0]], dtype=float),
                    np.asarray([[float(action)]], dtype=float),
                )[0],
                dtype=float,
            )
            true = counterfactual(x, v, action, args.cap)
            value, support = read_value(agent, pred, args.association)
            print(
                "  %-5s | %d | %+.3f/%+.3f | %+.3f/%+.3f | %+.3f | %5.0f | "
                "%+.3f"
                % (
                    label, action,
                    pred[0] - x, pred[1] - v,
                    true[0] - x, true[1] - v,
                    value, support, rtg,
                )
            )

    print("\nworld rollout from the start (pump vs left):")
    start = np.asarray([positions[0], velocities[0], 0.0], dtype=float)
    for label, action_fn in (
        ("pump", lambda obs: pump_action(obs)),
        ("left", lambda obs: 0),
    ):
        obs = start.copy()
        xs = [float(obs[0])]
        vs = [float(obs[1])]
        for _ in range(len(actions)):
            action = int(action_fn(obs))
            obs = np.asarray(
                world.predict(
                    obs[None], np.asarray([[float(action)]], dtype=float),
                )[0],
                dtype=float,
            )
            xs.append(float(obs[0]))
            vs.append(float(obs[1]))
        print("  %-4s predicted x=[%+.2f,%+.2f] final v=%+.4f" % (
            label, min(xs), max(xs), vs[-1],
        ))


if __name__ == "__main__":
    main()
