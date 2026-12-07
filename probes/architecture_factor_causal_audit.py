"""Audit what the StageBridge factor learner actually selects.

The stage bonus is disabled by weight 0, so this probe only observes the
learner.  It prints one line per fit, then ranks base observation channels by
survival lift and by action-conditioned effect, and repeats the action-effect
measurement after shuffling action labels within episodes.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch import SystemConfig, build_search_system
from probes.architecture_flappy_compare import play, train_factory

CAP = 2000
FRAMES = 2000
ROUNDS = 4
SEEDS = (200, 201, 202, 203, 204)
MAX_LAG = 6


def _extend(bridge, values):
    values = np.asarray(values, dtype=float)
    if bridge is None or bridge._obs_dim <= 0:
        return values
    return bridge._extend_obs(values)


def _factor_series(bridge, rows, col):
    vectors = _extend(
        bridge, np.vstack([np.asarray(row.obs, dtype=float) for row in rows]),
    )
    if col >= vectors.shape[1]:
        return None
    return vectors[:, col]


def _action_gap(bridge, rows, col, seed=None):
    """Max mean future-factor difference between actions, over lags 1..6."""
    grouped = {}
    for row in rows:
        grouped.setdefault(int(row.episode), []).append(row)
    rng = np.random.RandomState(seed) if seed is not None else None
    values_by_lag = {lag: {0: [], 1: []} for lag in range(1, MAX_LAG + 1)}
    for items in grouped.values():
        items = sorted(items, key=lambda row: int(row.step))
        series = _factor_series(bridge, items, col)
        if series is None:
            continue
        actions = np.asarray([int(row.action) for row in items], dtype=int)
        if rng is not None:
            actions = actions[rng.permutation(len(actions))]
        for pos in range(len(items) - 1):
            for lag in range(1, MAX_LAG + 1):
                future = pos + lag
                if future >= len(items):
                    break
                values_by_lag[lag][int(actions[pos])].append(float(series[future]))
    best = 0.0
    best_lag = 0
    for lag, by_action in values_by_lag.items():
        values = [np.asarray(v) for v in by_action.values() if v]
        if len(values) < 2:
            continue
        means = [float(np.mean(v)) for v in values]
        pooled = float(np.std(np.concatenate(values))) + 1e-6
        gap = (max(means) - min(means)) / pooled
        if gap > best:
            best = gap
            best_lag = lag
    return best, best_lag


def _survival_lift(bridge, rows, col):
    """Difference in survival rate when the channel is above its median."""
    grouped = {}
    for row in rows:
        grouped.setdefault(int(row.episode), []).append(row)
    per_episode = []
    all_values = []
    for items in grouped.values():
        items = sorted(items, key=lambda row: int(row.step))
        series = _factor_series(bridge, items, col)
        if series is None or not len(series):
            continue
        per_episode.append((float(np.median(series)), bool(items[-1].signal.pain <= 0.5)))
        all_values.extend(float(value) for value in series)
    if not per_episode:
        return 0.0, 0.0, 0
    threshold = float(np.median(all_values))
    present = [hit for value, hit in per_episode if value >= threshold]
    absent = [hit for value, hit in per_episode if value < threshold]
    if not present or not absent:
        return 0.0, threshold, len(per_episode)
    rate_present = float(np.mean(present))
    rate_absent = float(np.mean(absent))
    return rate_present - rate_absent, threshold, len(per_episode)


def _selected_factor(bridge):
    if bridge is None or bridge.demand is None:
        return None
    return int(bridge.demand.factor_id)


def _rank_joint(bridge, rows, limit=5):
    items = []
    for col in range(int(bridge._obs_dim)):
        lift, _threshold, _episodes = _survival_lift(bridge, rows, col)
        gap, lag = _action_gap(bridge, rows, col)
        score = max(0.0, float(lift)) * max(0.0, float(gap))
        items.append({
            "factor_id": int(col),
            "survival_lift": float(lift),
            "action_gap": float(gap),
            "action_lag": int(lag),
            "joint_score": float(score),
        })
    items.sort(key=lambda item: item["joint_score"], reverse=True)
    return items[:limit]


def _print_fit(round_index, rows, bridge):
    report = bridge.diagnostics()
    demand = report.get("demand")
    factors = report.get("belief_factors", [])
    selected = _selected_factor(bridge)
    gap = None
    if selected is not None:
        gap = _action_gap(bridge, rows, selected)
    print(
        "fit=%d rows=%d admitted=%s edges=%d demand=%s factors=%s "
        "validated=%d settlements=%d hits=%d misses=%d missing=%d "
        "unwired=%d selected_gap=%s"
        % (
            round_index, len(rows), ",".join(report["admitted"]),
            report["n_stage_edges"],
            None if demand is None else (
                "%s/%s/conf=%.2f" % (
                    demand["stage_signal"], demand["factor_id"],
                    demand["confidence"],
                )
            ),
            [
                "%d:s%d/c%.2f" % (
                    item["factor_id"], item["support"], item["credit"],
                )
                for item in factors
            ],
            report["n_validated_factors"], report["settlements"],
            report["goal_hits"], report["goal_misses"],
            report["factor_missing"], report["goal_unwired"],
            None if gap is None else "%.3f@lag%d" % gap,
        ),
        flush=True,
    )
    print(
        "  joint_top=" + json.dumps(_rank_joint(bridge, rows), sort_keys=True),
        flush=True,
    )


def main():
    per_round = max(1, FRAMES // ROUNDS)
    system = build_search_system(
        train_factory,
        SystemConfig(
            rounds=ROUNDS,
            steps_per_round=per_round,
            max_episode_steps=CAP,
            horizon=8,
            gamma=0.98,
            epsilon=0.25,
            epsilon_decay=0.65,
            min_epsilon=0.05,
            seed=0,
            replay_size=FRAMES,
        ),
        beam_width=64,
        stage_search=True,
        stage_bonus_weight=0.0,
    )
    bridge = system.stage_bridge
    bridge.use_regime = False
    bridge.persist_validated_demand = False
    replay = []
    for round_index in range(ROUNDS):
        if round_index > 0:
            system.behavior.epsilon = max(
                system.config.min_epsilon,
                system.config.epsilon * (system.config.epsilon_decay ** round_index),
            )
        rows = system.collect_round(per_round)
        replay.extend(rows)
        if len(replay) > FRAMES:
            replay = replay[-FRAMES:]
        system.fit(replay)
        _print_fit(round_index, replay, bridge)

    evals = [play(system, seed * 10000) for seed in SEEDS]
    frames = [row["frames"] for row in evals]
    selected = _selected_factor(bridge)
    width = int(bridge._obs_dim)
    candidates = []
    for col in range(width):
        lift, threshold, n_eps = _survival_lift(bridge, replay, col)
        gap, lag = _action_gap(bridge, replay, col)
        shuffled, shuffled_lag = _action_gap(bridge, replay, col, seed=12345)
        candidates.append({
            "factor_id": col,
            "survival_lift": float(lift),
            "threshold": float(threshold),
            "episodes": int(n_eps),
            "action_gap": float(gap),
            "action_lag": int(lag),
            "shuffled_gap": float(shuffled),
            "shuffled_lag": int(shuffled_lag),
            "selected": bool(col == selected),
        })
    candidates_by_lift = sorted(
        candidates, key=lambda item: item["survival_lift"], reverse=True,
    )
    print("top_by_survival_lift:", flush=True)
    for item in candidates_by_lift[:10]:
        print("  " + json.dumps(item, sort_keys=True), flush=True)
    candidates_by_gap = sorted(
        candidates, key=lambda item: item["action_gap"], reverse=True,
    )
    print("top_by_action_gap:", flush=True)
    for item in candidates_by_gap[:10]:
        print("  " + json.dumps(item, sort_keys=True), flush=True)
    lift_values = [item["survival_lift"] for item in candidates]
    gap_values = [item["action_gap"] for item in candidates]
    lift_gap_corr = None
    if len(lift_values) >= 2 and np.std(lift_values) > 0 and np.std(gap_values) > 0:
        lift_gap_corr = float(np.corrcoef(lift_values, gap_values)[0, 1])
    selected_stats = None
    if selected is not None:
        lift, threshold, n_eps = _survival_lift(bridge, replay, selected)
        gap, lag = _action_gap(bridge, replay, selected)
        shuffled, shuffled_lag = _action_gap(bridge, replay, selected, seed=12345)
        selected_stats = {
            "factor_id": int(selected),
            "survival_lift": float(lift),
            "threshold": float(threshold),
            "episodes": int(n_eps),
            "action_gap": float(gap),
            "action_lag": int(lag),
            "shuffled_gap": float(shuffled),
            "shuffled_lag": int(shuffled_lag),
        }
        print("selected_stats=" + json.dumps(selected_stats, sort_keys=True), flush=True)
    print("lift_action_gap_corr=%s" % lift_gap_corr, flush=True)
    print(
        "eval mean_frames=%.1f capped=%d selected=%s"
        % (float(np.mean(frames)), int(sum(row["alive"] for row in evals)), selected),
        flush=True,
    )
    report = {
        "train_frames": len(replay),
        "eval_mean_frames": float(np.mean(frames)),
        "eval_frames": frames,
        "selected_factor": selected,
        "bridge": bridge.diagnostics(),
        "planner": system.planner.diagnostics(),
        "candidates_by_survival_lift": candidates_by_lift,
        "candidates_by_action_gap": candidates_by_gap,
        "selected_stats": selected_stats,
        "lift_action_gap_corr": lift_gap_corr,
    }
    out = ROOT / "results" / "factor_causal_audit.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
