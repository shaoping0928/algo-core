"""Compare value heads on an identical fixed replay.

The collector policy produces one replay per training seed.  Both value-head
configurations are then fitted on exactly the same transitions, so offline
value errors are not confounded by different online data collection.  Closed
loop evaluation is still policy-dependent and is reported separately.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world
from core.legacy.env.cartpole_env import DelayedCartPole

ROOT = Path(__file__).resolve().parents[1]
CAP = 500
FRAMES = 2000
ROUNDS = 4
EVAL_WORLDS = 20
VALUE_CONFIGS = {
    "value24": (24, 6, False),
    "value48": (48, 7, False),
    "value24_quad": (24, 6, True),
}


def _factory(env_seed):
    return connect_world(
        DelayedCartPole(seed=int(env_seed), lag=0, cap=CAP),
        action_space=(0, 1), lag=0,
    )


def _build(seed, value_trees=24, value_depth=6, augment_quadratic=False,
           risk_weight=100.0, value_gamma=None):
    config = SystemConfig(
        rounds=ROUNDS,
        steps_per_round=FRAMES // ROUNDS,
        max_episode_steps=CAP,
        horizon=12,
        gamma=0.98,
        epsilon=0.25,
        epsilon_decay=0.65,
        min_epsilon=0.05,
        max_history=0,
        replay_size=FRAMES,
        seed=int(seed),
    )
    return build_search_system(
        _factory, config,
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=0.01, risk_weight=float(risk_weight),
        sum_pain_weight=0.5,
        n_trees=24, max_depth=6, min_leaf=2,
        ensemble_rounds=3, max_pos_weight=150.0,
        value_trees=int(value_trees), value_depth=int(value_depth),
        value_gamma=value_gamma,
        augment_quadratic=bool(augment_quadratic),
        risk_target="horizon", td_iters=0, td_damping=1.0,
        risk_action=False, risk_action_weight=0.0,
    )


def _train(system, replay):
    for round_index in range(ROUNDS):
        if round_index > 0:
            system.behavior.epsilon = max(
                system.config.min_epsilon,
                system.config.epsilon * (system.config.epsilon_decay ** round_index),
            )
        rows = system.collect_round(FRAMES // ROUNDS)
        replay.extend(rows)
        if len(replay) > FRAMES:
            replay = replay[-FRAMES:]
        system.fit(replay)
    return replay


def _value_metrics(system, holdout):
    encoded = system.encode_transitions(holdout)
    # LocalForestValue is fitted on the successor state with the return of the
    # transition that entered it; score the same state to avoid a one-step bias.
    states = np.asarray([row.next_state.as_array() for row in encoded], dtype=float)
    _pain, values = system.value.predict_batch(states)
    by_episode = {}
    for row in holdout:
        by_episode.setdefault(int(row.episode), []).append(row)
    returns = {}
    value_gamma = float(getattr(
        system.value, "value_gamma", system.config.gamma,
    ))
    for episode, rows in by_episode.items():
        rows = sorted(rows, key=lambda row: int(row.step))
        running = 0.0
        for row in reversed(rows):
            running = float(row.signal.dopamine) + value_gamma * running
            returns[(episode, int(row.step))] = running
    targets = np.asarray(
        [returns[(int(row.episode), int(row.step))] for row in encoded],
        dtype=float,
    )
    error = values - targets
    corr = 0.0
    if float(np.std(values)) > 1e-12 and float(np.std(targets)) > 1e-12:
        corr = float(np.corrcoef(values, targets)[0, 1])
    return {
        "rows": len(encoded),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "correlation": corr,
        "mean_prediction": float(values.mean()),
        "mean_return": float(targets.mean()),
        "prediction_range": [float(values.min()), float(values.max())],
        "return_range": [float(targets.min()), float(targets.max())],
    }


def run_seed(seed, risk_weight=100.0, value_gamma=None):
    collector = _build(seed, 24, 6, False, risk_weight, value_gamma)
    replay = _train(collector, [])
    episodes = sorted({int(row.episode) for row in replay})
    holdout_count = max(1, len(episodes) // 5)
    holdout_eps = set(episodes[-holdout_count:])
    train_rows = [row for row in replay if int(row.episode) not in holdout_eps]
    holdout_rows = [row for row in replay if int(row.episode) in holdout_eps]
    report = {
        "seed": int(seed),
        "risk_weight": float(risk_weight),
        "value_gamma": value_gamma,
        "train_rows": len(train_rows),
        "holdout_rows": len(holdout_rows),
    }
    for name, (trees, depth, quadratic) in VALUE_CONFIGS.items():
        system = _build(seed, trees, depth, quadratic, risk_weight, value_gamma)
        system.fit(train_rows)
        metrics = system.evaluate(worlds=EVAL_WORLDS, seed_base=10_000)
        report[name] = {
            "value": _value_metrics(system, holdout_rows),
            "closed_loop": {
                "mean_steps": float(metrics["mean_steps"]),
                "pain_rate": float(metrics["pain_rate"]),
                "timeout_rate": float(metrics["timeout_rate"]),
            },
        }
    return report


def _run_job(payload):
    seed, risk_weight, value_gamma = payload
    return run_seed(seed, risk_weight, value_gamma)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--risk-weight", type=float, default=100.0)
    parser.add_argument("--value-gamma", type=float, default=None)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    reports = []
    payloads = [
        (seed, args.risk_weight, args.value_gamma) for seed in seeds
    ]
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(seeds))) as pool:
        for report in pool.map(_run_job, payloads):
            reports.append(report)
            print(json.dumps(report, sort_keys=True), flush=True)
    summary = {}
    for name in VALUE_CONFIGS:
        rows = [report[name] for report in reports]
        summary[name] = {
            "seeds": len(rows),
            "mae": float(np.mean([row["value"]["mae"] for row in rows])),
            "rmse": float(np.mean([row["value"]["rmse"] for row in rows])),
            "corr": float(np.mean([row["value"]["correlation"] for row in rows])),
            "mean_prediction": float(np.mean([row["value"]["mean_prediction"] for row in rows])),
            "mean_return": float(np.mean([row["value"]["mean_return"] for row in rows])),
            "mean_steps": float(np.mean([row["closed_loop"]["mean_steps"] for row in rows])),
            "pain": float(np.mean([row["closed_loop"]["pain_rate"] for row in rows])),
            "per_seed": [
                {
                    "seed": report["seed"],
                    "mae": report[name]["value"]["mae"],
                    "corr": report[name]["value"]["correlation"],
                    "mean_steps": report[name]["closed_loop"]["mean_steps"],
                }
                for report in reports
            ],
        }
    print("SUMMARY")
    print(json.dumps(summary, indent=2))
    path = Path(args.out) if args.out else ROOT / "results" / "value_head_fixed_replay.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"reports": reports, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print("report=%s" % path)


if __name__ == "__main__":
    main()
