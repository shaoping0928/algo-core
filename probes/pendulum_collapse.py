"""Why does the pendulum solve at 7000 steps and collapse at 8000?

Trains the same model at two budgets, replays one evaluation episode, and
compares the ingredients the planner uses:

  - policy action histogram (the collapse shows up as one dominant torque);
  - one-step world prediction error along the replayed states;
  - value, support and pain of the one-step predicted next state for each
    candidate action, i.e. the per-action spread the search can see;
  - whether the value argmax agrees with the action the planner actually took.

Diagnostic only: it reads the planner and never changes it.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402
from evaluator import evaluate  # noqa: E402
from pendulum_env import DelayedPendulum, make_pendulum_factory  # noqa: E402
from trainer import fit  # noqa: E402

ACTIONS = (0, 1, 2)


def _value(agent, obs, window):
    from substrate_nodes import association_value_batch

    encoded = np.concatenate([
        np.asarray(obs, dtype=float).reshape(-1),
        np.asarray(window, dtype=float).reshape(-1),
    ]) / np.asarray(agent.scales, dtype=float)
    if getattr(agent, "value_readout", "cells") == "association":
        value, support = association_value_batch(agent, encoded[None])
    else:
        value, support = agent.feature_value_batch(
            encoded[None], return_support=True,
        )
    pain = float(np.asarray(
        agent.pain_signal_batch(encoded[None])
    ).reshape(-1)[0])
    return (
        float(np.asarray(value).reshape(-1)[0]),
        float(np.asarray(support).reshape(-1)[0]),
        pain,
    )


def _true_step(seed, states, actions, lag):
    """Replay the real environment and return the true next observation."""
    env = DelayedPendulum(seed=seed, lag=lag, cap=400)
    # Bring the environment to the recorded state by replaying the episode.
    for action in actions:
        if env.dead:
            break
        env.step(int(action))
    if env.dead:
        return None
    return np.asarray(env.obs(), dtype=float)


def _rollout_errors(world, rows, actions, lag, horizon, samples=12):
    """Mean |predicted - true| for theta and theta_dot at each rollout depth."""
    totals = {}
    counts = {}
    usable = len(rows) - horizon - 1
    if usable <= 0:
        return {depth: (0.0, 0.0) for depth in (1, 4, 8)}
    picks = np.linspace(0, usable - 1, min(samples, usable)).astype(int)
    for index in picks:
        history = np.asarray(rows[index]["history"], dtype=float).reshape(-1)
        obs = np.asarray(rows[index]["obs"], dtype=float).reshape(-1)
        for depth in range(1, horizon + 1):
            action = float(actions[index + depth - 1]) if index + depth - 1 < len(actions) else 0.0
            if history.size:
                history = np.concatenate([[action], history[:-1]])
            obs = np.asarray(
                world.predict(obs[None], history[None])[0], dtype=float,
            )
            target = np.asarray(
                rows[index + depth]["obs"], dtype=float,
            ).reshape(-1)
            error = np.abs(obs[:2] - target[:2])
            key = depth if depth in (1, 4, 8) else None
            if key is not None:
                totals[key] = totals.get(key, np.zeros(2)) + error
                counts[key] = counts.get(key, 0) + 1
    return {
        depth: (
            float(totals[depth][0] / counts[depth]),
            float(totals[depth][1] / counts[depth]),
        )
        for depth in totals
    }


def _analyse(seed, steps, lag, horizon, cap, world_seed, sample_every):
    factory = make_pendulum_factory(lag=lag, cap=cap)
    world, agent = fit(
        seed, steps=steps, coverage=0.1, max_nodes=5000, epochs=5,
        lag=lag, env_factory=factory,
    )
    frames, actions, rows = evaluate(
        seed, world, agent, cap=cap, horizon=horizon, lag=lag,
        decision="search", env_seed=world_seed, record=True,
        env_factory=factory,
    )
    counts = np.bincount(np.asarray(actions, dtype=int), minlength=3)
    print("")
    print("steps=%d frames=%d actions=%s rate=%.2f"
          % (steps, frames, counts.tolist(), float(np.mean(actions)) if actions else 0.0))

    predictions = []
    spreads = []
    supports = []
    pains = []
    agree = 0
    compared = 0
    for index in range(0, len(rows), sample_every):
        obs = np.asarray(rows[index]["obs"], dtype=float).reshape(-1)
        history = np.asarray(
            rows[index].get("history", np.zeros(lag + 1)), dtype=float,
        ).reshape(-1)
        chosen = int(actions[index]) if index < len(actions) else -1
        values = []
        for action in ACTIONS:
            candidate_history = history.copy()
            if candidate_history.size:
                candidate_history[0] = float(action)
            nxt = np.asarray(
                world.predict(
                    obs[None], candidate_history[None],
                )[0],
                dtype=float,
            )
            predictions.append(nxt)
            value, support, pain = _value(agent, nxt, [float(action)])
            values.append(value)
            supports.append(support)
            pains.append(pain)
        values = np.asarray(values)
        spread = float(values.max() - values.min())
        spreads.append(spread)
        if chosen >= 0:
            compared += 1
            agree += int(int(np.argmax(values)) == chosen)

    predictions = np.asarray(predictions, dtype=float)
    print("  world next-obs mean per dim: %s"
          % np.round(predictions.mean(axis=0), 4).tolist())
    print("  world next-obs std per dim:  %s"
          % np.round(predictions.std(axis=0), 4).tolist())
    errors = _rollout_errors(world, rows, actions, lag, horizon)
    print("  multi-step world error (theta, theta_dot): "
          "h1=%.4f/%.4f h4=%.4f/%.4f h8=%.4f/%.4f"
          % (
              errors[1][0], errors[1][1],
              errors[4][0], errors[4][1],
              errors[8][0], errors[8][1],
          ))
    print("  value spread across actions: mean=%.4f median=%.4f max=%.4f"
          % (float(np.mean(spreads)), float(np.median(spreads)),
             float(np.max(spreads))))
    print("  support: mean=%.2f median=%.2f nonzero=%d/%d"
          % (float(np.mean(supports)), float(np.median(supports)),
             int(np.sum(np.asarray(supports) > 0)), len(supports)))
    print("  pain: mean=%.4f nonzero=%d/%d"
          % (float(np.mean(pains)), int(np.sum(np.asarray(pains) > 0)),
             len(pains)))
    print("  value argmax agrees with chosen action: %d/%d"
          % (agree, compared))
    return dict(steps=steps, frames=frames, counts=counts.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps-list", nargs="+", type=int,
                        default=[7000, 8000])
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--cap", type=int, default=400)
    parser.add_argument("--world-seed", type=int, default=200)
    parser.add_argument("--sample-every", type=int, default=5)
    args = parser.parse_args()

    for steps in args.steps_list:
        _analyse(
            args.seed, steps, args.lag, args.horizon, args.cap,
            args.world_seed, args.sample_every,
        )


if __name__ == "__main__":
    main()
