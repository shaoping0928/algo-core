"""Compare risk-head choices in closed-loop CartPole.

The default ``risk_model="forest"`` combines a forest with boundary rules and
``pain_horizon=1``.  The ``linear`` and ``quadratic`` options fit a smooth
ridge model directly on discounted future terminal pain.  This probe trains
each option on the same seeds and evaluates the resulting search system on
the same fresh worlds.

No task-specific risk labels are used by the learner; the only supervision is
terminal pain.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world
from core.legacy.env.cartpole_env import DelayedCartPole
from probes.architecture_cartpole_risk_calibration import _train

ROOT = Path(__file__).resolve().parents[1]


def run_one(job):
    (
        label, model, seed, frames, rounds, worlds, cap, horizon, ridge,
        risk_weight, risk_target, risk_stat, value_aggregation, value_blend,
        value_gamma, risk_combine, risk_forest_threshold,
        cold_start_mode, cold_start_low, cold_start_high,
        value_target, value_td_iters, value_td_damping, value_td_truncated,
        adaptive_rounds, min_rounds, max_rounds,
        value_residual_threshold, value_residual_patience,
        curiosity_weight, decision_noise,
    ) = job
    build_model = "forest" if model == "none" else model
    build_risk_weight = 0.0 if model == "none" else risk_weight

    def factory(env_seed):
        return connect_world(
            DelayedCartPole(seed=env_seed, lag=0, cap=cap),
            action_space=(0, 1), lag=0,
        )

    config = SystemConfig(
        rounds=rounds,
        steps_per_round=max(1, frames // max(rounds, 1)),
        max_episode_steps=cap,
        horizon=horizon,
        gamma=0.98,
        epsilon=0.25,
        epsilon_decay=0.65,
        min_epsilon=0.05,
        max_history=0,
        replay_size=frames,
        seed=seed,
        adaptive_rounds=adaptive_rounds,
        min_rounds=min_rounds,
        max_rounds=max_rounds,
        value_residual_threshold=value_residual_threshold,
        value_residual_patience=value_residual_patience,
        curiosity_weight=curiosity_weight,
        decision_noise=decision_noise,
    )
    system = build_search_system(
        factory, config,
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=0.01, risk_weight=build_risk_weight, sum_pain_weight=0.5,
        n_trees=24, max_depth=6, ensemble_rounds=3, max_pos_weight=150.0,
        risk_target=risk_target, td_iters=0, td_damping=1.0,
        risk_model=build_model, risk_ridge=ridge,
        risk_stat=risk_stat, value_aggregation=value_aggregation,
        value_blend=value_blend,
        value_gamma=value_gamma,
        risk_combine=risk_combine,
        risk_forest_threshold=risk_forest_threshold,
        cold_start_mode=cold_start_mode,
        cold_start_low=cold_start_low,
        cold_start_high=cold_start_high,
        value_target=value_target,
        value_td_iters=value_td_iters,
        value_td_damping=value_td_damping,
        value_td_truncated=value_td_truncated,
    )
    _train(system, frames, rounds)
    metrics = system.evaluate(worlds=worlds, seed_base=10_000)
    return {
        "label": label,
        "model": model,
        "risk_weight": float(build_risk_weight),
        "risk_stat": risk_stat,
        "value_aggregation": value_aggregation,
        "value_blend": float(value_blend),
        "value_gamma": value_gamma,
        "effective_risk_target": getattr(
            system.value, "effective_risk_target", "horizon",
        ),
        "seed": int(seed),
        "mean_steps": float(metrics["mean_steps"]),
        "pain_rate": float(metrics["pain_rate"]),
        "timeout_rate": float(metrics["timeout_rate"]),
        "success_rate": float(metrics["success_rate"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument(
        "--models", default="forest,linear,quadratic,none",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--frames", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--risk-ridge", type=float, default=1e-2)
    parser.add_argument("--risk-weight", type=float, default=100.0)
    parser.add_argument("--risk-target", default="horizon")
    parser.add_argument("--risk-stat", default="max_plus_sum")
    parser.add_argument("--value-aggregation", default="blend")
    parser.add_argument("--value-blend", type=float, default=0.25)
    parser.add_argument("--value-target", default="mc")
    parser.add_argument("--value-td-iters", type=int, default=4)
    parser.add_argument("--value-td-damping", type=float, default=0.5)
    parser.add_argument("--value-td-truncated", default="bootstrap")
    parser.add_argument("--adaptive-rounds", action="store_true")
    parser.add_argument("--curiosity-weight", type=float, default=0.0)
    parser.add_argument("--decision-noise", type=float, default=0.0)
    parser.add_argument("--min-rounds", type=int, default=4)
    parser.add_argument("--max-rounds", type=int, default=12)
    parser.add_argument("--value-residual-threshold", type=float, default=0.02)
    parser.add_argument("--value-residual-patience", type=int, default=2)
    parser.add_argument("--risk-combine", default="gated")
    parser.add_argument("--risk-forest-threshold", type=float, default=0.8)
    parser.add_argument("--cold-start-mode", default="alternate")
    parser.add_argument("--cold-start-low", type=float, default=0.02)
    parser.add_argument("--cold-start-high", type=float, default=0.35)
    parser.add_argument("--value-gamma", type=float, default=None)
    parser.add_argument("--config-label", default="")
    parser.add_argument(
        "--risk-weights", default="",
        help="Comma-separated sweep; overrides --risk-weight when set.",
    )
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    weights = (
        [float(item) for item in args.risk_weights.split(",") if item.strip()]
        if args.risk_weights else [float(args.risk_weight)]
    )
    configs = []
    suffix = ("|" + args.config_label) if args.config_label else ""
    for model in models:
        if model == "none":
            configs.append(("none" + suffix, model, 0.0))
            continue
        for weight in weights:
            label = (
                model if len(weights) == 1
                else "%s@%g" % (model, weight)
            )
            configs.append((label + suffix, model, weight))
    jobs = [
        (
            label, model, seed, args.frames, args.rounds, args.worlds,
            args.cap, args.horizon, args.risk_ridge, weight,
            args.risk_target, args.risk_stat, args.value_aggregation,
            args.value_blend, args.value_gamma,
            args.risk_combine, args.risk_forest_threshold,
            args.cold_start_mode, args.cold_start_low,
            args.cold_start_high,
            args.value_target, args.value_td_iters,
            args.value_td_damping, args.value_td_truncated,
            args.adaptive_rounds, args.min_rounds, args.max_rounds,
            args.value_residual_threshold, args.value_residual_patience,
            args.curiosity_weight, args.decision_noise,
        )
        for seed in seeds for label, model, weight in configs
    ]
    labels = [label for label, _model, _weight in configs]
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as pool:
        for row in pool.map(run_one, jobs):
            rows.append(row)
            print(
                "%-12s seed=%d mean=%6.1f pain=%.2f timeout=%.2f success=%.2f"
                % (
                    row["label"], row["seed"], row["mean_steps"],
                    row["pain_rate"], row["timeout_rate"], row["success_rate"],
                ),
                flush=True,
            )
    summary = {}
    for label in labels:
        selected = [row for row in rows if row["label"] == label]
        if not selected:
            continue
        lengths = np.asarray([row["mean_steps"] for row in selected], dtype=float)
        summary[label] = {
            "seeds": len(selected),
            "mean_steps": float(lengths.mean()),
            "median_steps": float(np.median(lengths)),
            "min_steps": float(lengths.min()),
            "max_steps": float(lengths.max()),
            "per_seed": lengths.tolist(),
            "pain_rate": float(np.mean([row["pain_rate"] for row in selected])),
            "timeout_rate": float(np.mean([row["timeout_rate"] for row in selected])),
            "success_rate": float(np.mean([row["success_rate"] for row in selected])),
        }
        print(label, json.dumps(summary[label]), flush=True)
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))
    path = Path(args.out) if args.out else (
        ROOT / "results" / "cartpole_risk_head_compare.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"rows": rows, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print("report=%s" % path)


if __name__ == "__main__":
    main()
