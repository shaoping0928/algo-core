"""Cross-task regression check for the default search stack.

Runs the current default configuration (including terminal value aggregation)
on Flappy, Pendulum, and DelayedCartPole.  This is a smoke/regression probe,
not a benchmark: the goal is to catch a task that collapses after a core change.

Reference points from earlier runs:
* Flappy lag=3, cap=2000: search stack reached the 2000-frame cap (24 passes).
* Pendulum lag=0, cap=400: reached the 400-step cap.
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
CAPS = {"flappy": 2000, "pendulum": 400, "cartpole_lag2": 500}


def _factory(task, cap):
    if task == "flappy":
        return make_flappy_env(max_t=cap, lag=3)
    if task == "pendulum":
        return lambda seed: connect_world(
            DelayedPendulum(seed=int(seed), lag=0, cap=cap),
            action_space=(0, 1, 2), lag=0,
        )
    if task == "cartpole_lag2":
        return lambda seed: connect_world(
            DelayedCartPole(seed=int(seed), lag=2, cap=cap),
            action_space=(0, 1), lag=0,
        )
    raise ValueError("unknown task %r" % (task,))


def run_one(job):
    task, seed, worlds = job
    cap = CAPS[task]
    config = SystemConfig(
        rounds=4,
        steps_per_round=500,
        max_episode_steps=cap,
        horizon=12,
        gamma=0.98,
        epsilon=0.25,
        epsilon_decay=0.65,
        min_epsilon=0.05,
        max_history=4,
        replay_size=2000,
        seed=int(seed),
    )
    system = build_search_system(
        _factory(task, cap), config,
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=0.01, risk_weight=100.0, sum_pain_weight=0.5,
        n_trees=24, max_depth=6, ensemble_rounds=3, max_pos_weight=150.0,
        risk_target="horizon", td_iters=0, td_damping=1.0,
        risk_model="forest",
    )
    rows = []
    for round_index in range(config.rounds):
        if round_index > 0:
            system.behavior.epsilon = max(
                config.min_epsilon,
                config.epsilon * (config.epsilon_decay ** round_index),
            )
        rows.extend(system.collect_round(config.steps_per_round))
        rows = rows[-config.replay_size:]
        system.fit(rows)
    metrics = system.evaluate(worlds=worlds, seed_base=2_000_000 + seed * 1000)
    return {
        "task": task,
        "seed": int(seed),
        "mean_steps": float(metrics["mean_steps"]),
        "pain_rate": float(metrics["pain_rate"]),
        "timeout_rate": float(metrics["timeout_rate"]),
        "success_rate": float(metrics["success_rate"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="flappy,pendulum,cartpole_lag2")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    jobs = [(task, seed, args.worlds) for task in tasks for seed in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        for row in pool.map(run_one, jobs):
            rows.append(row)
            print(
                "%-14s seed=%d mean=%7.1f cap=%.3f pain=%.2f timeout=%.2f"
                % (
                    row["task"], row["seed"], row["mean_steps"],
                    row["mean_steps"] / CAPS[row["task"]],
                    row["pain_rate"], row["timeout_rate"],
                ),
                flush=True,
            )
    summary = {}
    for task in tasks:
        selected = [item for item in rows if item["task"] == task]
        summary[task] = {
            "seeds": len(selected),
            "mean_steps": float(np.mean([item["mean_steps"] for item in selected])),
            "median_steps": float(np.median([item["mean_steps"] for item in selected])),
            "min_steps": float(np.min([item["mean_steps"] for item in selected])),
            "pain_rate": float(np.mean([item["pain_rate"] for item in selected])),
            "timeout_rate": float(np.mean([item["timeout_rate"] for item in selected])),
            "per_seed": [item["mean_steps"] for item in selected],
        }
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))
    path = Path(args.out) if args.out else (
        ROOT / "results" / "cross_task_regression.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"rows": rows, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print("report=%s" % path)


if __name__ == "__main__":
    main()
