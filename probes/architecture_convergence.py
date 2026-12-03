"""Convergence of the fitted-Q loop on the analytic LineWalk.

Two rows are reported: the one-hot state (a table in disguise) and the scalar
state with quadratic features.  The scalar row is the one that needs the target
network and ridge stabilisation; without them the same loop diverges.
"""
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
    build_reference_q_system,
)


def _run(length, scalar, steps, rounds, epsilon, decay, ridge, inner, tau):
    config = SystemConfig(
        rounds=rounds,
        steps_per_round=steps,
        max_episode_steps=20,
        horizon=3,
        epsilon=epsilon,
        epsilon_decay=decay,
        seed=0,
    )
    system = build_reference_q_system(
        lambda seed: LineWalk(length, seed, scalar=scalar), config,
        quadratic=True, ridge=ridge, inner_iters=inner, tau=tau,
    )
    reference = LineWalk(length, 0, scalar=scalar)
    _q_star, v_star = reference.analytic_q(config.gamma)
    errors = []
    success = []
    for round_index in range(rounds):
        if round_index > 0:
            system.behavior.epsilon = max(
                0.05, epsilon * (decay ** round_index),
            )
        system.fit(system.collect_round())
        metrics = system.evaluate()
        values = []
        for pos in range(1, reference.goal):
            obs = (
                np.asarray([pos / float(length - 1)])
                if scalar else np.eye(length)[pos]
            )
            state = system.state(obs, np.zeros(0))
            values.append(float(np.max(system.value.q_values(state))))
        errors.append(float(np.sqrt(np.mean(
            (np.asarray(values) - v_star[1:reference.goal]) ** 2
        ))))
        success.append(round(metrics["success_rate"], 2))
    return errors, success


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()

    rows = (
        ("one-hot", 5, False, args.steps * 4, 1e-4, 8, 0.5),
        ("scalar+target", 7, True, args.steps, 1e-2, 4, 0.3),
        ("scalar no-target", 7, True, args.steps, 1e-4, 8, 1.0),
    )
    for name, length, scalar, steps, ridge, inner, tau in rows:
        errors, success = _run(
            length, scalar, steps, args.rounds,
            epsilon=0.5, decay=0.6,
            ridge=ridge, inner=inner, tau=tau,
        )
        print("%-17s rmse=%s" % (name, [round(e, 3) for e in errors]))
        print("%-17s succ=%s" % ("", success))


if __name__ == "__main__":
    main()
