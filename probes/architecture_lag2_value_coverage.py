"""Value-coverage audit for DelayedCartPole lag2.

Tests whether the learned value field is trustworthy where the planner needs
it: replay coverage across |theta|, predicted-vs-realized value accuracy per
region, presence of successful valley-crossing trajectories, and the trained
policy's actual swing amplitude during evaluation.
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
THRESH = 12.0 * np.pi / 180.0
GAMMA = 0.98
VALLEY = 0.15  # rad; "deep" region between comfort zone and death


def _factory(seed):
    return connect_world(
        DelayedCartPole(seed=int(seed), lag=2, cap=CAP),
        action_space=(0, 1, 2), lag=2,
    )


def _value_stats(system, replay):
    encoded = system.encode_transitions(
        replay, observe_regions=False, observe_edges=False,
        track_candidates=False,
    )
    states = np.asarray(
        [row.next_state.as_array() for row in encoded], dtype=float,
    )
    thetas = states[:, 2]
    by_episode = {}
    for pos, row in enumerate(encoded):
        by_episode.setdefault(int(row.episode), []).append((row, pos))
    realized = np.zeros(len(encoded), dtype=float)
    for rows in by_episode.values():
        rows = sorted(rows, key=lambda item: int(item[0].step))
        running = 0.0
        per_row = {}
        for row, _pos in reversed(rows):
            running = float(row.signal.dopamine) + GAMMA * running
            per_row[int(row.step)] = running
        for row, pos in rows:
            realized[pos] = per_row[int(row.step)]
    _, values = system.value.predict_batch(states)
    values = np.asarray(values, dtype=float)
    edges = np.array([0.0, 0.05, 0.10, VALLEY, THRESH + 0.01])
    buckets = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (np.abs(thetas) >= lo) & (np.abs(thetas) < hi)
        n = int(mask.sum())
        entry = {"lo": float(lo), "hi": float(hi), "n": n}
        if n >= 10:
            pred = values[mask]
            real = realized[mask]
            entry["v_pred_mean"] = float(pred.mean())
            entry["return_mean"] = float(real.mean())
            entry["abs_err_mean"] = float(np.abs(pred - real).mean())
            if np.std(pred) > 1e-9 and np.std(real) > 1e-9:
                entry["corr"] = float(np.corrcoef(pred, real)[0, 1])
        buckets.append(entry)
    # valley-crossing survivors
    survivors = 0
    crossers = 0
    post_steps = []
    for rows in by_episode.values():
        rows = sorted(rows, key=lambda item: int(item[0].step))
        crossed = False
        count = 0
        for row, _pos in rows:
            theta = abs(float(row.next_state.as_array()[2]))
            if theta > VALLEY:
                if not crossed:
                    crossed = True
                    crossers += 1
                    count = 0
                count += 1
        if crossed:
            post_steps.append(count)
            if count >= 10:
                survivors += 1
    deaths = [
        abs(float(row.next_state.as_array()[2]))
        for rows in by_episode.values() for row, _pos in rows
        if float(row.signal.pain) > 0.5
    ]
    grid = np.histogram2d(
        thetas, states[:, 3], bins=[6, 6],
        range=[[-THRESH - 0.05, THRESH + 0.05], [-4.0, 4.0]],
    )[0].tolist()
    return {
        "buckets": buckets,
        "episodes": len(by_episode),
        "crossers": crossers,
        "cross_survivors_ge10": survivors,
        "cross_post_steps_median": (
            float(np.median(post_steps)) if post_steps else None
        ),
        "death_theta_median": (
            float(np.median(deaths)) if deaths else None
        ),
        "death_theta_max": (
            float(np.max(deaths)) if deaths else None
        ),
        "coverage_grid_theta_thetadot": grid,
        "v_mean": float(values.mean()),
        "v_std": float(values.std()),
    }


def _synthetic_field(system):
    query = []
    for theta in np.linspace(-THRESH - 0.02, THRESH + 0.02, 21):
        for theta_dot in (-2.0, -1.0, 0.0, 1.0, 2.0):
            query.append([0.0, 0.0, float(theta), float(theta_dot), 50.0])
    _, values = system.value.predict_batch(np.asarray(query, dtype=float))
    grid = np.asarray(values, dtype=float).reshape(21, 5)
    return {
        "theta_axis": np.linspace(
            -THRESH - 0.02, THRESH + 0.02, 21,
        ).tolist(),
        "theta_dot_axis": [-2.0, -1.0, 0.0, 1.0, 2.0],
        "values": grid.tolist(),
        "center_v": float(grid[10, 2]),
        "edge_v_mean": float(
            np.mean(np.concatenate([grid[0, :], grid[-1, :]])),
        ),
    }


def _behavior_trace(system, seed, worlds=2, frames=250):
    amplitudes = []
    actions_used = []
    for world in range(int(worlds)):
        env = _factory(2_000_000 + 31 * world + int(seed))
        obs = np.asarray(env.reset(), dtype=float)
        system.encoder.reset()
        system.memory.reset()
        system.memory.update(obs)
        system._begin_stage_demand()
        history = np.zeros(0, dtype=float)
        for _ in range(int(frames)):
            state = system.state(obs, history)
            action = int(system.policy.act(state, history=history))
            actions_used.append(action)
            next_obs, signal, done = env.step(action)
            obs = np.asarray(next_obs, dtype=float)
            amplitudes.append(abs(float(obs[2])))
            system.memory.update(obs)
            system._advance_stage_demand(obs)
            history = np.asarray([], dtype=float)
            if done or float(signal.pain) > 0.5:
                break
    amplitudes = np.asarray(amplitudes, dtype=float)
    return {
        "frames": int(len(amplitudes)),
        "frac_gt_0p10": float(np.mean(amplitudes > 0.10)),
        "frac_gt_valley": float(np.mean(amplitudes > VALLEY)),
        "p95_amplitude": float(np.percentile(amplitudes, 95)) if len(amplitudes) else None,
        "action_histogram": {
            str(a): actions_used.count(a) for a in sorted(set(actions_used))
        },
    }


def run_one(seed):
    config = SystemConfig(
        rounds=6, steps_per_round=500,
        max_episode_steps=CAP, horizon=12, gamma=GAMMA,
        epsilon=0.25, epsilon_decay=0.65, min_epsilon=0.05,
        max_history=4, replay_size=2000, seed=int(seed),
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
        value_target="td", value_td_truncated="bootstrap",
        value_aggregation="blend", value_blend=0.25,
        cold_start_mode="alternate",
    )
    replay = []
    for round_index in range(int(config.rounds)):
        if round_index > 0:
            system.behavior.epsilon = max(
                config.min_epsilon,
                config.epsilon * (config.epsilon_decay ** round_index),
            )
        replay.extend(system.collect_round(500))
        replay = replay[-config.replay_size:]
        system.fit(replay)
    return {
        "seed": int(seed),
        "value_stats": _value_stats(system, replay),
        "synthetic_field": _synthetic_field(system),
        "behavior": _behavior_trace(system, int(seed)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    reports = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(seeds)))) as pool:
        for report in pool.map(run_one, seeds):
            reports.append(report)
            vs = report["value_stats"]
            print(
                "seed=%d episodes=%d crossers=%d survivors=%d "
                "behavior_frac_valley=%.3f"
                % (
                    report["seed"], vs["episodes"], vs["crossers"],
                    vs["cross_survivors_ge10"],
                    report["behavior"]["frac_gt_valley"],
                ),
                flush=True,
            )
    path = Path(args.out) if args.out else (
        ROOT / "results" / "lag2_value_coverage_audit.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print("report=%s" % path)


if __name__ == "__main__":
    main()
