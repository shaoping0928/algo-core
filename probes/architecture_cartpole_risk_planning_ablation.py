"""Separate planner-time risk from training-time co-adaptation on CartPole.

Train one quadratic risk system per seed with risk_weight=10, then evaluate the
same trained system with the planner risk term set to 0, 5, 10 and 100.  If the
score collapses at evaluation risk_weight=0, the gain came from the planner
term.  If it stays high, the gain came from risk-guided data collection.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world
from core.legacy.env.cartpole_env import DelayedCartPole
from probes.architecture_cartpole_risk_calibration import _train

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def run_seed(seed):
    cap = 500
    frames = 2000
    rounds = 4

    def factory(env_seed):
        return connect_world(
            DelayedCartPole(seed=env_seed, lag=0, cap=cap),
            action_space=(0, 1), lag=0,
        )

    config = SystemConfig(
        rounds=rounds, steps_per_round=frames // rounds,
        max_episode_steps=cap, horizon=12, gamma=0.98,
        epsilon=0.25, epsilon_decay=0.65, min_epsilon=0.05,
        max_history=0, replay_size=frames, seed=seed,
    )
    system = build_search_system(
        factory, config,
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=0.01, risk_weight=10.0, sum_pain_weight=0.5,
        n_trees=24, max_depth=6, ensemble_rounds=3, max_pos_weight=150.0,
        risk_target="horizon", td_iters=0, td_damping=1.0,
        risk_model="quadratic", risk_ridge=1e-2,
    )
    _train(system, frames, rounds)
    original = float(system.policy.planner.risk_weight)
    rows = {}
    for weight in (0.0, 5.0, 10.0, 100.0):
        system.policy.planner.risk_weight = float(weight)
        metrics = system.evaluate(worlds=20, seed_base=10_000)
        rows["eval@%g" % weight] = {
            "mean_steps": float(metrics["mean_steps"]),
            "pain_rate": float(metrics["pain_rate"]),
            "timeout_rate": float(metrics["timeout_rate"]),
        }
    system.policy.planner.risk_weight = original
    return {"seed": int(seed), "rows": rows}


def main():
    with ProcessPoolExecutor(max_workers=10) as pool:
        reports = list(pool.map(run_seed, SEEDS))
    for report in reports:
        print(
            "seed=%d " % report["seed"]
            + " ".join(
                "%s=%.1f" % (key, value["mean_steps"])
                for key, value in report["rows"].items()
            ),
            flush=True,
        )
    summary = {}
    for key in reports[0]["rows"]:
        values = [report["rows"][key]["mean_steps"] for report in reports]
        summary[key] = {
            "mean_steps": float(np.mean(values)),
            "median_steps": float(np.median(values)),
            "min_steps": float(np.min(values)),
            "per_seed": values,
            "pain_rate": float(np.mean([
                report["rows"][key]["pain_rate"] for report in reports
            ])),
        }
    print(json.dumps(summary, indent=2))
    path = ROOT / "results" / "cartpole_risk_planning_ablation.json"
    path.write_text(
        json.dumps({"reports": reports, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print("report=%s" % path)


if __name__ == "__main__":
    main()
