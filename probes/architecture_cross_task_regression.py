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
    (
        task, seed, worlds, value_target, value_td_truncated,
        value_aggregation, value_blend, adaptive_rounds,
        min_rounds, max_rounds, value_residual_threshold,
        value_residual_patience, curiosity_weight, decision_noise,
    ) = job
    cap = CAPS[task]
    config = SystemConfig(
        rounds=max(int(max_rounds), 1) if adaptive_rounds else 4,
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
        adaptive_rounds=adaptive_rounds,
        min_rounds=min_rounds,
        max_rounds=max_rounds,
        value_residual_threshold=value_residual_threshold,
        value_residual_patience=value_residual_patience,
        curiosity_weight=curiosity_weight,
        decision_noise=decision_noise,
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
        value_target=value_target, value_td_truncated=value_td_truncated,
        value_aggregation=value_aggregation, value_blend=value_blend,
    )
    rows = []
    adaptive = bool(config.adaptive_rounds)
    min_r = max(int(config.min_rounds), 1)
    total_r = max(int(config.max_rounds), min_r)
    patience = max(int(config.value_residual_patience), 0)
    round_index = 0
    previous_residual = None
    stalled = 0
    stop = False
    while round_index < total_r:
        if round_index > 0:
            system.behavior.epsilon = max(
                config.min_epsilon,
                config.epsilon * (config.epsilon_decay ** round_index),
            )
        rows.extend(system.collect_round(config.steps_per_round))
        rows = rows[-config.replay_size:]
        system.fit(rows)
        round_index += 1
        if adaptive and round_index >= min_r:
            residual = system._value_residual(rows)
            if residual < config.value_residual_threshold:
                stop = True
            else:
                if previous_residual is not None and residual >= previous_residual:
                    stalled += 1
                else:
                    stalled = 0
                previous_residual = residual
                if stalled >= patience:
                    stop = True
    metrics = system.evaluate(worlds=worlds, seed_base=2_000_000 + seed * 1000)
    return {
        "task": task,
        "seed": int(seed),
        "rounds": int(round_index),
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
    parser.add_argument("--value-target", default="mc")
    parser.add_argument("--value-td-truncated", default="bootstrap")
    parser.add_argument("--value-aggregation", default="blend")
    parser.add_argument("--value-blend", type=float, default=0.25)
    parser.add_argument("--adaptive-rounds", action="store_true")
    parser.add_argument("--curiosity-weight", type=float, default=0.0)
    parser.add_argument("--decision-noise", type=float, default=0.0)
    parser.add_argument("--min-rounds", type=int, default=4)
    parser.add_argument("--max-rounds", type=int, default=12)
    parser.add_argument("--value-residual-threshold", type=float, default=0.02)
    parser.add_argument("--value-residual-patience", type=int, default=2)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    jobs = [
        (
            task, seed, args.worlds, args.value_target,
            args.value_td_truncated, args.value_aggregation,
            args.value_blend, args.adaptive_rounds, args.min_rounds,
            args.max_rounds, args.value_residual_threshold,
            args.value_residual_patience, args.curiosity_weight,
            args.decision_noise,
        )
        for task in tasks for seed in seeds
    ]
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
