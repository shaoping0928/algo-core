"""Belief-filter smoke test: prediction error and hidden-velocity tracking."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    BeliefFilter,
    PointMass,
    SystemConfig,
    build_reference_q_system,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--gain", type=float, default=10.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()

    config = SystemConfig(
        rounds=args.rounds,
        steps_per_round=args.steps,
        max_episode_steps=30,
        horizon=3,
        epsilon=0.5,
        epsilon_decay=0.5,
        seed=0,
    )
    memory = BeliefFilter(1, 1, gain=args.gain, alpha=args.alpha)
    system = build_reference_q_system(
        lambda seed: PointMass(seed=seed), config,
        memory=memory, quadratic=True,
        ridge=1e-2, inner_iters=4, tau=0.3,
    )
    for round_index in range(args.rounds):
        system.fit(system.collect_round())
        metrics = system.evaluate(worlds=6)
        print("round=%d prediction_error=%.5f return=%.2f pain=%.2f"
              % (round_index, metrics["mean_prediction_error"],
                 metrics["mean_return"], metrics["pain_rate"]))

    env = PointMass(seed=0)
    obs = np.asarray(env.reset(), dtype=float)
    system.encoder.reset()
    memory.reset()
    memory.update(obs)
    history = np.zeros(0, dtype=float)
    print("step  true_v  belief_v  error")
    for step in range(12):
        state = system.state(obs, history)
        action = int(system.policy.act(state))
        predicted = system.world.predict(state, action, history)
        next_obs, signal, done = env.step(action)
        next_obs = np.asarray(next_obs, dtype=float)
        next_history = np.concatenate([[float(action)], history])[:4]
        observed = system._observed(next_obs, next_history)
        memory.correct(predicted, observed)
        belief = float(memory.vector()[0])
        print("%4d  %+.3f  %+.3f  %.3f"
              % (step, env.v, belief, abs(belief - env.v)))
        history = next_history
        obs = next_obs
        if done:
            break


if __name__ == "__main__":
    main()
