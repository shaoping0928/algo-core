"""Offline audit of beam-level value/risk signal structure per task.

Trains one system per task/seed with the standard recipe, then evaluates
under each value aggregation (blend / terminal / sum) with the planner's
opt-in audit sink enabled, recording per-frame beam statistics: value and
risk spreads, terminal-vs-mean rank correlation, and the top-1 first action
each aggregation would pick on the same beam.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world, make_flappy_env
from core.arch.loop import _with_terminal_signal
from core.arch.types import advance_action_history
from core.legacy.env.cartpole_env import DelayedCartPole
from core.legacy.env.pendulum_env import DelayedPendulum

ROOT = Path(__file__).resolve().parents[1]
MAX_HISTORY = 4

TASKS = {
    "flappy": {"cap": 2000, "lag": 3, "actions": (0, 1)},
    # DelayedCartPole carries the delay internally (env lag=2); the adapter
    # must not add another lag layer and the force action space is binary.
    "cartpole_lag2": {"cap": 500, "lag": 0, "actions": (0, 1)},
    "pendulum": {"cap": 400, "lag": 0, "actions": (0, 1, 2)},
}


def _make_env(task, seed):
    spec = TASKS[task]
    if task == "flappy":
        return make_flappy_env(max_t=spec["cap"], lag=spec["lag"])(int(seed))
    if task == "cartpole_lag2":
        return connect_world(
            DelayedCartPole(seed=int(seed), lag=2, cap=spec["cap"]),
            action_space=spec["actions"], lag=spec["lag"],
        )
    return connect_world(
        DelayedPendulum(seed=int(seed), lag=spec["lag"], cap=spec["cap"]),
        action_space=spec["actions"], lag=spec["lag"],
    )


def _audit_pass(system, task, seed, worlds, frames_cap):
    spec = TASKS[task]
    records = []
    outcomes = []
    planner = system.policy.planner
    planner.audit_sink = records
    try:
        for world in range(int(worlds)):
            env = _make_env(task, 2_000_000 + 31 * world + seed)
            obs = np.asarray(env.reset(), dtype=float)
            system.encoder.reset()
            system.memory.reset()
            system.memory.update(obs)
            system._begin_stage_demand()
            history = np.zeros(0, dtype=float)
            steps = 0
            for step in range(min(frames_cap, spec["cap"])):
                state = system.state(obs, history)
                action = int(system.policy.act(state, history=history))
                next_obs, signal, done = env.step(action)
                signal, done = _with_terminal_signal(signal, done)
                next_obs = np.asarray(next_obs, dtype=float)
                next_history = advance_action_history(
                    history, action, MAX_HISTORY,
                )
                system.memory.update(next_obs, signal)
                system._advance_stage_demand(next_obs)
                obs = next_obs
                history = next_history
                steps = step + 1
                if done or float(signal.pain) > 0.5:
                    break
            outcomes.append(steps)
    finally:
        planner.audit_sink = None
    return records, outcomes


def run_one(job):
    task, seed, rounds, adaptive_rounds, frames_cap, record_stride, worlds = job
    config = SystemConfig(
        rounds=max(int(rounds), 1), steps_per_round=500,
        max_episode_steps=TASKS[task]["cap"], horizon=12, gamma=0.98,
        epsilon=0.25, epsilon_decay=0.65, min_epsilon=0.05,
        max_history=4, replay_size=2000, seed=int(seed),
        adaptive_rounds=bool(adaptive_rounds),
        min_rounds=4, max_rounds=int(rounds),
        value_residual_threshold=0.02, value_residual_patience=2,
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
        value_target="td", value_td_truncated="bootstrap",
        value_aggregation="blend", value_blend=0.25,
        cold_start_mode="alternate",
    )
    rows = []
    adaptive = bool(adaptive_rounds)
    min_r = 4
    patience = 2
    round_index = 0
    previous_residual = None
    stalled = 0
    stop = False
    while round_index < int(rounds):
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
    passes = {}
    outcomes = {}
    for aggregation in ("blend", "terminal", "sum"):
        system.policy.planner.value_aggregation = aggregation
        records, pass_outcomes = _audit_pass(
            system, task, int(seed), worlds=worlds, frames_cap=frames_cap,
        )
        passes[aggregation] = records[::max(int(record_stride), 1)]
        outcomes[aggregation] = pass_outcomes
    return {
        "task": task, "seed": int(seed), "rounds": int(round_index),
        "passes": passes, "outcomes": outcomes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="flappy,cartpole_lag2,pendulum")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--fixed-rounds", action="store_true")
    parser.add_argument("--frames-cap", type=int, default=0)
    parser.add_argument("--record-stride", type=int, default=4)
    parser.add_argument("--worlds", type=int, default=2)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    names = [item.strip() for item in args.tasks.split(",") if item.strip()]
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    jobs = [
        (
            task, seed, args.rounds, not args.fixed_rounds,
            args.frames_cap if args.frames_cap > 0 else TASKS[task]["cap"],
            args.record_stride, args.worlds,
        )
        for task in names for seed in seeds
    ]
    reports = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as pool:
        for report in pool.map(run_one, jobs):
            reports.append(report)
            counts = {
                agg: len(records)
                for agg, records in report["passes"].items()
            }
            print(
                "%-14s seed=%d rounds=%2d frames=%s outcomes=%s" % (
                    report["task"], report["seed"], report["rounds"],
                    counts, report["outcomes"],
                ),
                flush=True,
            )
    path = Path(args.out) if args.out else (
        ROOT / "results" / "aggregation_signal_audit.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reports), encoding="utf-8")
    print("report=%s" % path)


if __name__ == "__main__":
    main()
