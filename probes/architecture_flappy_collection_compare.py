"""Compare trained artifacts across value aggregations on Flappy.

Trains the end-to-end protocol (12 adaptive rounds) once per aggregation and
dumps the trained system's value-field quality and replay composition, to test
whether blend-guided collection produces systematically worse training data
than terminal/sum-guided collection (the training-time pathology hypothesis).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system, make_flappy_env

ROOT = Path(__file__).resolve().parents[1]
CAP = 2000
GAMMA = 0.98
AGGREGATIONS = ("blend", "terminal", "sum")


def _factory(seed):
    return make_flappy_env(max_t=CAP, lag=3)(int(seed))


def _value_quality(system, rows):
    encoded = system.encode_transitions(
        rows, observe_regions=False, observe_edges=False,
        track_candidates=False,
    )
    states = np.asarray(
        [row.next_state.as_array() for row in encoded], dtype=float,
    )
    offsets = np.abs(states[:, 3])  # |gap_center - y| corridor offset
    by_episode = {}
    for pos, row in enumerate(encoded):
        by_episode.setdefault(int(row.episode), []).append((row, pos))
    realized = np.zeros(len(encoded), dtype=float)
    for items in by_episode.values():
        items = sorted(items, key=lambda item: int(item[0].step))
        running = 0.0
        per_row = {}
        for row, _pos in reversed(items):
            running = float(row.signal.dopamine) + GAMMA * running
            per_row[int(row.step)] = running
        for row, pos in items:
            realized[pos] = per_row[int(row.step)]
    _, values = system.value.predict_batch(states)
    values = np.asarray(values, dtype=float)
    edges = np.array([0.0, 0.05, 0.10, 0.20, 0.40, 10.0])
    buckets = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (offsets >= lo) & (offsets < hi)
        n = int(mask.sum())
        entry = {"lo": float(lo), "hi": float(hi), "n": n}
        if n >= 20:
            pred = values[mask]
            real = realized[mask]
            entry["v_pred_mean"] = float(pred.mean())
            entry["return_mean"] = float(real.mean())
            entry["abs_err_mean"] = float(np.abs(pred - real).mean())
            if np.std(pred) > 1e-9 and np.std(real) > 1e-9:
                entry["corr"] = float(np.corrcoef(pred, real)[0, 1])
        buckets.append(entry)
    lengths = np.asarray(
        [
            max(int(r.step) for r, _ in items) - min(int(r.step) for r, _ in items) + 1
            for items in by_episode.values()
        ],
        dtype=float,
    )
    return {
        "rows": int(len(encoded)),
        "episodes": int(len(by_episode)),
        "episode_len_mean": float(lengths.mean()),
        "episode_len_p90": float(np.percentile(lengths, 90)),
        "v_mean": float(values.mean()),
        "v_std": float(values.std()),
        "buckets": buckets,
    }


def run_one(job):
    aggregation, seed = job
    config = SystemConfig(
        rounds=12, steps_per_round=500,
        max_episode_steps=CAP, horizon=12, gamma=GAMMA,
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
        value_target="td", value_td_truncated="bootstrap",
        value_aggregation=aggregation, value_blend=0.25,
    )
    rows = []
    min_r = 4
    patience = 2
    round_index = 0
    previous_residual = None
    stalled = 0
    stop = False
    while round_index < int(config.max_rounds):
        if round_index > 0:
            system.behavior.epsilon = max(
                config.min_epsilon,
                config.epsilon * (config.epsilon_decay ** round_index),
            )
        rows.extend(system.collect_round(config.steps_per_round))
        rows = rows[-config.replay_size:]
        system.fit(rows)
        round_index += 1
        if round_index >= min_r:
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
    metrics = system.evaluate(worlds=2, seed_base=2_000_000 + int(seed) * 1000)
    return {
        "aggregation": aggregation,
        "seed": int(seed),
        "rounds": int(round_index),
        "eval_mean_steps": float(metrics["mean_steps"]),
        "value_quality": _value_quality(system, rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    jobs = [(agg, seed) for agg in AGGREGATIONS for seed in seeds]
    reports = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as pool:
        for report in pool.map(run_one, jobs):
            reports.append(report)
            q = report["value_quality"]
            print(
                "%-8s seed=%d rounds=%2d eval=%7.1f episodes=%d len_mean=%.0f "
                "v_mean=%.1f v_std=%.1f" % (
                    report["aggregation"], report["seed"], report["rounds"],
                    report["eval_mean_steps"], q["episodes"],
                    q["episode_len_mean"], q["v_mean"], q["v_std"],
                ),
                flush=True,
            )
    path = Path(args.out) if args.out else (
        ROOT / "results" / "flappy_collection_compare.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reports), encoding="utf-8")
    print("report=%s" % path)


if __name__ == "__main__":
    main()
