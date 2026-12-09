"""Diagnose the Pendulum regression under td + bootstrap + adaptive.

Trains four value configurations on the same seeds, records per-round Bellman
residual and value-field statistics, then evaluates with per-world death
 forensics (steps, theta, theta_dot at death, action histogram).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world
from core.legacy.env.pendulum_env import DelayedPendulum

ROOT = Path(__file__).resolve().parents[1]
CAP = 400

CONFIGS = {
    "mc_blend": {
        "value_target": "mc", "value_td_truncated": "bootstrap",
        "value_aggregation": "blend", "value_blend": 0.25,
    },
    "td_boot_term": {
        "value_target": "td", "value_td_truncated": "bootstrap",
        "value_aggregation": "terminal",
    },
    "td_boot_blend": {
        "value_target": "td", "value_td_truncated": "bootstrap",
        "value_aggregation": "blend", "value_blend": 0.25,
    },
    "td_mc_term": {
        "value_target": "td", "value_td_truncated": "mc",
        "value_aggregation": "terminal",
    },
}


def _factory(seed):
    return connect_world(
        DelayedPendulum(seed=int(seed), lag=0, cap=CAP),
        action_space=(0, 1, 2), lag=0,
    )


def _value_stats(system, replay):
    encoded = system.encode_transitions(
        replay, observe_regions=False, observe_edges=False,
        track_candidates=False,
    )
    states = np.asarray(
        [row.next_state.as_array() for row in encoded], dtype=float,
    )
    if len(states) == 0:
        return {}
    _, values = system.value.predict_batch(states)
    values = np.asarray(values, dtype=float)
    gamma = float(getattr(system.value, "value_gamma", None) or 0.98)
    returns = {}
    by_episode = {}
    for row in encoded:
        by_episode.setdefault(int(row.episode), []).append(row)
    targets = []
    for rows in by_episode.values():
        rows = sorted(rows, key=lambda r: int(r.step))
        running = 0.0
        per_row = {}
        for row in reversed(rows):
            running = float(row.signal.dopamine) + gamma * running
            per_row[int(row.step)] = running
        for row in rows:
            targets.append(per_row[int(row.step)])
            returns[(int(row.episode), int(row.step))] = running
    targets = np.asarray(targets, dtype=float)
    corr = 0.0
    if np.std(values) > 1e-12 and np.std(targets) > 1e-12:
        corr = float(np.corrcoef(values, targets)[0, 1])
    return {
        "v_mean": float(values.mean()),
        "v_std": float(values.std()),
        "v_min": float(values.min()),
        "v_max": float(values.max()),
        "return_mean": float(targets.mean()),
        "value_return_corr": corr,
    }


def _death_forensics(system, worlds):
    output = []
    for world in range(int(worlds)):
        env = _factory(2_000_000 + world)
        obs = np.asarray(env.reset(), dtype=float)
        system.encoder.reset()
        system.memory.reset()
        system.memory.update(obs)
        system._begin_stage_demand()
        history = np.zeros(0, dtype=float)
        actions = []
        death = None
        for step in range(CAP):
            state = system.state(obs, history)
            action = int(system.policy.act(state, history=history))
            actions.append(action)
            next_obs, signal, done = env.step(action)
            obs = np.asarray(next_obs, dtype=float)
            system.memory.update(obs)
            system._advance_stage_demand(obs)
            history = np.asarray([], dtype=float)
            if done or float(signal.pain) > 0.5:
                death = {
                    "step": step + 1,
                    "theta": float(obs[0]),
                    "theta_dot": float(obs[1]),
                }
                break
        histogram = {
            str(action): actions.count(action) for action in (0, 1, 2)
        }
        output.append({
            "world": world,
            "steps": len(actions),
            "death": death,
            "action_histogram": histogram,
        })
    return output


def run_one(job):
    name, seed, worlds = job
    options = CONFIGS[name]
    config = SystemConfig(
        rounds=12, steps_per_round=500,
        max_episode_steps=CAP, horizon=12, gamma=0.98,
        epsilon=0.25, epsilon_decay=0.65, min_epsilon=0.05,
        max_history=4, replay_size=2000, seed=int(seed),
        adaptive_rounds=True, min_rounds=4, max_rounds=12,
        value_residual_threshold=0.02, value_residual_patience=2,
    )
    system = build_search_system(
        _factory, config,
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=0.01, risk_weight=100.0, sum_pain_weight=0.5,
        n_trees=24, max_depth=6, ensemble_rounds=3, max_pos_weight=150.0,
        risk_target="horizon", td_iters=0, td_damping=1.0,
        risk_model="forest", risk_combine="gated",
        risk_forest_threshold=0.8,
        value_target=options["value_target"],
        value_td_truncated=options["value_td_truncated"],
        value_aggregation=options["value_aggregation"],
        value_blend=options.get("value_blend", 0.25),
        cold_start_mode="alternate",
    )
    replay = []
    adaptive = bool(config.adaptive_rounds)
    min_r = max(int(config.min_rounds), 1)
    total_r = max(int(config.max_rounds), min_r)
    round_index = 0
    previous_residual = None
    stalled = 0
    rounds_series = []
    stop = False
    while round_index < total_r:
        if round_index > 0:
            system.behavior.epsilon = max(
                config.min_epsilon,
                config.epsilon * (config.epsilon_decay ** round_index),
            )
        replay.extend(system.collect_round(500))
        replay = replay[-config.replay_size:]
        system.fit(replay)
        round_index += 1
        if adaptive and round_index >= min_r:
            residual = system._value_residual(replay)
            stats = _value_stats(system, replay)
            rounds_series.append({"round": round_index, "residual": residual, **stats})
            if residual < config.value_residual_threshold:
                stop = True
            else:
                if previous_residual is not None and residual >= previous_residual:
                    stalled += 1
                else:
                    stalled = 0
                previous_residual = residual
                if stalled >= config.value_residual_patience:
                    stop = True
    metrics = system.evaluate(worlds=worlds, seed_base=2_000_000)
    return {
        "config": name,
        "seed": int(seed),
        "rounds": int(round_index),
        "mean_steps": float(metrics["mean_steps"]),
        "pain_rate": float(metrics["pain_rate"]),
        "rounds_series": rounds_series,
        "forensics": _death_forensics(system, worlds),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--worlds", type=int, default=5)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    names = [item.strip() for item in args.configs.split(",") if item.strip()]
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    jobs = [(name, seed, args.worlds) for name in names for seed in seeds]
    reports = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as pool:
        for report in pool.map(run_one, jobs):
            reports.append(report)
            forensics = report["forensics"]
            deaths = [item["death"] for item in forensics if item["death"]]
            print(
                "%-14s seed=%d rounds=%2d mean=%6.1f deaths=%d/%d "
                "death_steps=%s"
                % (
                    report["config"], report["seed"], report["rounds"],
                    report["mean_steps"], len(deaths), len(forensics),
                    [item["step"] for item in deaths][:5],
                ),
                flush=True,
            )
    path = Path(args.out) if args.out else (
        ROOT / "results" / "pendulum_td_diagnosis.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print("report=%s" % path)


if __name__ == "__main__":
    main()
