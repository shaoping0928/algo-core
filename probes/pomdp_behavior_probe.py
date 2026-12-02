"""Surface behaviour of the learned policies on partially observed CartPole.

Trains one model per configuration, replays the evaluation actions on the raw
adapter and reports what the policy actually does: action balance, run lengths,
whether the action follows the pole angle, and how the episode ends.  No metric
here enters the learner; the replay only records the executed actions.
"""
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
from live_memory_causal import (  # noqa: E402
    LaggedOracleConst,
    OracleConstAppend,
    _wrap,
    live_factory,
)
from temporal_memory import wrap_env_factory_with_temporal_memory  # noqa: E402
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


def _summary(actions, states, threshold, final=None):
    actions = np.asarray(actions)
    theta = np.asarray([state[2] for state in states])
    x = np.asarray([state[0] for state in states])
    runs = _runs(actions.tolist())
    positive = theta > 0
    negative = theta < 0
    follow = float(np.mean(actions[positive] == 1)) if positive.any() else float("nan")
    against = float(np.mean(actions[negative] == 1)) if negative.any() else float("nan")
    end = np.asarray(final if final is not None else states[-1], dtype=float)
    death_theta = bool(abs(end[2]) > threshold)
    return dict(
        frames=len(actions),
        left=float(np.mean(actions == 0)),
        runs=float(np.mean(runs)) if runs else 0.0,
        follow=follow,
        against=against,
        death_theta=death_theta,
        death_x=bool(abs(end[0]) > 2.4),
        mean_abs_theta=float(np.mean(np.abs(theta))),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--eval-seeds", default="200-204")
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--configs", default="")
    args = parser.parse_args()

    low, high = args.eval_seeds.split("-")
    eval_seeds = list(range(int(low), int(high) + 1))
    base = make_cartpole_factory(lag=args.lag, cap=args.cap, partial=True)
    threshold = float(base(args.seed).theta_threshold)

    oracle_train = _wrap(base, OracleConstAppend)
    configs = {
        "no memory": _wrap(base, lambda env: env),
        "stage memory": live_factory(base, 2, 2.0),
        "temporal": wrap_env_factory_with_temporal_memory(base),
        "teacher (current)": oracle_train,
        "teacher (lagged)": oracle_train,
    }
    train_factory = {
        "no memory": base,
        "stage memory": configs["stage memory"],
        "temporal": configs["temporal"],
        "teacher (current)": oracle_train,
        "teacher (lagged)": oracle_train,
    }
    eval_factory = {
        "no memory": base,
        "stage memory": configs["stage memory"],
        "temporal": configs["temporal"],
        "teacher (current)": oracle_train,
        "teacher (lagged)": _wrap(base, LaggedOracleConst),
    }
    if args.configs:
        wanted = [name.strip() for name in args.configs.split(",") if name.strip()]
        train_factory = {name: train_factory[name] for name in wanted}

    for name, factory in train_factory.items():
        world, agent = fit(
            args.seed, steps=args.steps, coverage=0.1, max_nodes=5000,
            epochs=5, lag=args.lag, env_factory=factory,
            world_drop_terminal=(name == "temporal"),
        )
        rows = []
        examples = []
        for eval_seed in eval_seeds:
            frames, actions, _transitions = evaluate(
                seed=0, world=world, agent=agent, cap=args.cap,
                horizon=args.horizon, lag=args.lag,
                env_seed=int(eval_seed) * 10000, decision="search",
                env_factory=eval_factory[name],
            )
            env = base(int(eval_seed) * 10000)
            states = []
            for action in actions:
                states.append(np.asarray(env.state, dtype=float).copy())
                env.step(int(action))
            final = np.asarray(env.state, dtype=float).copy()
            rows.append(_summary(actions, states, threshold, final))
            if len(examples) < 1:
                examples.append((actions, [s[2] for s in states]))
        joined = {key: float(np.mean([row[key] for row in rows]))
                  for key in rows[0]}
        print("%-17s frames=%6.1f left=%.2f runs=%.1f "
              "P(a=1|th>0)=%.2f P(a=1|th<0)=%.2f death_th=%.2f "
              "death_x=%.2f mean|th|=%.3f"
              % (name, joined["frames"], joined["left"], joined["runs"],
                 joined["follow"], joined["against"],
                 joined["death_theta"], joined["death_x"],
                 joined["mean_abs_theta"]),
              flush=True)
        actions, theta = examples[0]
        print("  example actions : %s" % "".join(str(a) for a in actions)[:60])
        print("  example sign(th): %s"
              % "".join("+" if t > 0 else "-" for t in theta)[:60], flush=True)


if __name__ == "__main__":
    main()
