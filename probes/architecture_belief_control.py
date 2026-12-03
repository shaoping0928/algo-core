"""Paired screen: belief-state Q control with a local feature basis.

The legacy reference stack uses a global quadratic basis over ``[position,
belief velocity]``.  On PointMass it fits the sweep through the origin but
extrapolates positively at high speed, so the greedy policy keeps accelerating
into the wall.  This probe compares the same budget with an RBF basis and with
a one-step world lookahead.

Usage:
    python probes/architecture_belief_control.py --seeds 3
    python probes/architecture_belief_control.py --seeds 6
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
    BeliefFilter,
    PointMass,
    SystemConfig,
    build_reference_q_system,
)


VARIANTS = {
    "quadratic": dict(),
    "rbf": dict(
        feature_map="rbf", normalize=True, risk_weight=1.0,
        replay_size=1500,
    ),
    "rbf+lookahead": dict(
        feature_map="rbf", normalize=True, risk_weight=1.0,
        replay_size=1500, lookahead=True,
        lookahead_blend=0.5, lookahead_risk=0.0,
        veto_threshold=0.5,
    ),
    "rbf+lookahead+feedback": dict(
        feature_map="rbf", normalize=True, risk_weight=1.0,
        replay_size=1500, error_weighting=True, lookahead=True,
        lookahead_blend=0.5, lookahead_risk=0.0,
        veto_threshold=0.5,
    ),
}


def run_variant(seed: int, kwargs: dict, rounds: int, steps: int,
                worlds: int):
    config = SystemConfig(
        rounds=rounds,
        steps_per_round=steps,
        max_episode_steps=30,
        horizon=3,
        epsilon=0.5,
        epsilon_decay=0.5,
        seed=seed,
    )
    memory = BeliefFilter(1, 1, gain=10.0, alpha=0.5)
    system = build_reference_q_system(
        lambda value: PointMass(seed=value), config, memory=memory,
        quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
        **kwargs,
    )
    history = system.run()
    metrics = system.evaluate(worlds=worlds)
    return history, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--variants", type=str, default="quadratic,rbf,rbf+lookahead")
    args = parser.parse_args()

    names = [name.strip() for name in args.variants.split(",") if name.strip()]
    results = {}
    for name in names:
        if name not in VARIANTS:
            raise SystemExit("unknown variant: %s" % name)
        results[name] = []
        print("\n== %s ==" % name)
        for seed in range(args.seeds):
            history, metrics = run_variant(
                seed, VARIANTS[name], args.rounds, args.steps, args.worlds,
            )
            results[name].append(metrics)
            print(
                "seed=%d return=%.2f pain=%.2f success=%.2f "
                "pred_err=%.5f rows=%d curve=%s"
                % (
                    seed,
                    metrics["mean_return"],
                    metrics["pain_rate"],
                    metrics["success_rate"],
                    metrics["mean_prediction_error"],
                    history[-1].get("training_rows", 0),
                    [round(row["mean_return"], 2) for row in history],
                )
            )

    print("\n== summary ==")
    for name in names:
        rows = results[name]
        print(
            "%-14s return=%.2f pain=%.2f success=%.2f"
            % (
                name,
                float(np.mean([row["mean_return"] for row in rows])),
                float(np.mean([row["pain_rate"] for row in rows])),
                float(np.mean([row["success_rate"] for row in rows])),
            )
        )

    if "quadratic" in results:
        base = results["quadratic"]
        for name in names:
            if name == "quadratic":
                continue
            wins = sum(
                candidate["mean_return"] > reference["mean_return"]
                for candidate, reference in zip(results[name], base)
            )
            print(
                "%s vs quadratic: return wins %d/%d"
                % (name, wins, len(base))
            )


if __name__ == "__main__":
    main()
