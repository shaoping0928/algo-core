"""Convergence-aware training audit with per-round validation tracking.

Trains each task with its best-known recipe for up to ``--max-rounds`` while
recording per-round Bellman residual and a fixed-validation-set evaluation.
Stopping requires BOTH a small residual and a flat validation band for
``--patience`` rounds; a large validation swing is recorded as oscillation.
Damping: epsilon decays to zero after the warm-up and the replay window keeps
several rounds of data so refits see a stabler distribution.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world, make_flappy_env
from core.legacy.env.cartpole_env import DelayedCartPole
from core.legacy.env.pendulum_env import DelayedPendulum

ROOT = Path(__file__).resolve().parents[1]


RECIPES = {
    "cartpole": {
        "cap": 500, "value_target": "td", "value_aggregation": "terminal",
        "decision_noise": 0.3, "curiosity_weight": 0.0,
    },
    "flappy": {
        "cap": 2000, "value_target": "td", "value_aggregation": "terminal",
        "decision_noise": 0.0, "curiosity_weight": 0.0,
    },
    "pendulum": {
        "cap": 400, "value_target": "td", "value_aggregation": "blend",
        "decision_noise": 0.0, "curiosity_weight": 0.0,
    },
    "cartpole_lag2": {
        "cap": 500, "value_target": "mc", "value_aggregation": "blend",
        "decision_noise": 0.0, "curiosity_weight": 0.5,
    },
}


def _make_env(task, seed):
    recipe = RECIPES[task]
    if task == "flappy":
        return make_flappy_env(max_t=recipe["cap"], lag=3)(int(seed))
    if task == "cartpole":
        return connect_world(
            DelayedCartPole(seed=int(seed), lag=0, cap=recipe["cap"]),
            action_space=(0, 1), lag=0,
        )
    if task == "cartpole_lag2":
        return connect_world(
            DelayedCartPole(seed=int(seed), lag=2, cap=recipe["cap"]),
            action_space=(0, 1), lag=0,
        )
    return connect_world(
        DelayedPendulum(seed=int(seed), lag=0, cap=recipe["cap"]),
        action_space=(0, 1, 2), lag=0,
    )


def run_one(job):
    task, seed, max_rounds, min_rounds, patience, overrides = job
    recipe = dict(RECIPES[task])
    recipe.update(overrides or {})
    cap = int(recipe["cap"])
    config = SystemConfig(
        rounds=int(max_rounds), steps_per_round=500,
        max_episode_steps=cap, horizon=12, gamma=0.98,
        epsilon=0.25, epsilon_decay=0.65, min_epsilon=0.0,
        max_history=4, replay_size=4000, seed=int(seed),
        curiosity_weight=float(recipe["curiosity_weight"]),
        decision_noise=float(recipe["decision_noise"]),
    )
    system = build_search_system(
        lambda s: _make_env(task, s), config,
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=0.01, risk_weight=100.0, sum_pain_weight=0.5,
        n_trees=24, max_depth=6, ensemble_rounds=3, max_pos_weight=150.0,
        risk_target="horizon", td_iters=0, td_damping=1.0,
        risk_model="forest", risk_combine="gated",
        risk_forest_threshold=0.8,
        value_target=recipe["value_target"],
        value_td_truncated="bootstrap",
        value_aggregation=recipe["value_aggregation"],
        value_blend=0.25,
    )
    rows = []
    series = []
    converged = False
    band = 0.05 * cap
    last_round = 0
    for round_index in range(int(max_rounds)):
        if round_index > 0:
            system.behavior.epsilon = max(
                config.min_epsilon,
                config.epsilon * (config.epsilon_decay ** round_index),
            )
        rows.extend(system.collect_round(500))
        rows = rows[-config.replay_size:]
        system.fit(rows)
        last_round = round_index + 1
        if last_round < max(int(min_rounds), 1):
            continue
        residual = float(system._value_residual(rows))
        validation = system.evaluate(
            worlds=2, seed_base=4_000_000 + int(seed) * 10,
        )
        entry = {
            "round": last_round,
            "residual": residual,
            "val_mean": float(validation["mean_steps"]),
            "val_pain": float(validation["pain_rate"]),
        }
        series.append(entry)
        window = series[-int(patience):]
        if (
            len(window) >= int(patience)
            and residual < 0.02
            and (max(e["val_mean"] for e in window)
                 - min(e["val_mean"] for e in window)) <= band
        ):
            converged = True
            break
    final = system.evaluate(worlds=5, seed_base=2_000_000 + int(seed) * 1000)
    oscillation = 0.0
    if len(series) >= 3:
        values = np.asarray([e["val_mean"] for e in series], dtype=float)
        diffs = np.diff(values)
        oscillation = float(np.std(diffs) / max(cap, 1))
    return {
        "task": task,
        "seed": int(seed),
        "rounds": int(last_round),
        "converged": bool(converged),
        "oscillation": oscillation,
        "series": series,
        "final_mean_steps": float(final["mean_steps"]),
        "final_pain_rate": float(final["pain_rate"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="cartpole,flappy,pendulum,cartpole_lag2")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--max-rounds", type=int, default=30)
    parser.add_argument("--min-rounds", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--value-target", default="")
    parser.add_argument("--value-aggregation", default="")
    parser.add_argument("--curiosity-weight", type=float, default=-1.0)
    parser.add_argument("--decision-noise", type=float, default=-1.0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    names = [item.strip() for item in args.tasks.split(",") if item.strip()]
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    overrides = {}
    if args.value_target:
        overrides["value_target"] = args.value_target
    if args.value_aggregation:
        overrides["value_aggregation"] = args.value_aggregation
    if args.curiosity_weight >= 0.0:
        overrides["curiosity_weight"] = args.curiosity_weight
    if args.decision_noise >= 0.0:
        overrides["decision_noise"] = args.decision_noise
    jobs = [
        (task, seed, args.max_rounds, args.min_rounds, args.patience, overrides)
        for task in names for seed in seeds
    ]
    reports = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as pool:
        for report in pool.map(run_one, jobs):
            reports.append(report)
            last = report["series"][-1] if report["series"] else {}
            print(
                "%-14s seed=%d conv=%s rounds=%2d residual=%.4f "
                "val=%6.1f final=%6.1f osc=%.3f" % (
                    report["task"], report["seed"], report["converged"],
                    report["rounds"], last.get("residual", 0.0),
                    last.get("val_mean", 0.0), report["final_mean_steps"],
                    report["oscillation"],
                ),
                flush=True,
            )
    path = Path(args.out) if args.out else (
        ROOT / "results" / "convergence_audit.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reports), encoding="utf-8")
    print("report=%s" % path)


if __name__ == "__main__":
    main()
