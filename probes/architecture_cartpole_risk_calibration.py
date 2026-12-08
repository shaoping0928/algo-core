"""Measure whether learned state risk predicts future terminal pain.

This probe trains a normal search system, then follows its policy in fresh
evaluation worlds while recording the learned risk at each state.  For each
step it computes whether terminal pain occurs within h future transitions and
reports ranking/calibration metrics.  No task-specific risk labels are added to
the learner; the labels here are only for offline diagnosis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world
from core.arch.types import advance_action_history
from core.legacy.env.cartpole_env import DelayedCartPole

ROOT = Path(__file__).resolve().parents[1]


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    positive = int(labels.sum())
    negative = int((~labels).sum())
    if positive == 0 or negative == 0:
        return 0.0
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    # Average ranks for ties.
    sorted_scores = scores[order]
    start = 0
    for index in range(1, len(sorted_scores) + 1):
        if index == len(sorted_scores) or sorted_scores[index] != sorted_scores[start]:
            if index - start > 1:
                ranks[order[start:index]] = np.mean(
                    np.arange(start + 1, index + 1, dtype=float)
                )
            start = index
    rank_sum = float(ranks[labels].sum())
    return (rank_sum - positive * (positive + 1) / 2.0) / (positive * negative)


def _train(system, frames: int, rounds: int) -> None:
    per_round = max(1, int(frames) // max(int(rounds), 1))
    replay = []
    for round_index in range(int(rounds)):
        if round_index > 0:
            system.behavior.epsilon = max(
                system.config.min_epsilon,
                system.config.epsilon
                * (system.config.epsilon_decay ** round_index),
            )
        rows = system.collect_round(per_round)
        replay.extend(rows)
        if len(replay) > int(frames):
            replay = replay[-int(frames):]
        system.fit(replay)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--risk-target", default="td")
    parser.add_argument("--td-iters", type=int, default=8)
    parser.add_argument("--td-damping", type=float, default=1.0)
    parser.add_argument("--value-weight", type=float, default=0.01)
    parser.add_argument("--trees", type=int, default=24)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--value-trees", type=int, default=0)
    parser.add_argument("--value-depth", type=int, default=0)
    parser.add_argument("--eval-seed-base", type=int, default=10_000)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    def factory(env_seed):
        return connect_world(
            DelayedCartPole(seed=env_seed, lag=0, cap=args.cap),
            action_space=(0, 1), lag=0,
        )

    config = SystemConfig(
        rounds=args.rounds,
        steps_per_round=max(1, args.frames // max(args.rounds, 1)),
        max_episode_steps=args.cap,
        horizon=args.horizon,
        gamma=0.98,
        epsilon=0.25,
        epsilon_decay=0.65,
        min_epsilon=0.05,
        max_history=0,
        replay_size=args.frames,
        seed=args.seed,
    )
    system = build_search_system(
        factory, config,
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=args.value_weight, risk_weight=100.0,
        sum_pain_weight=0.5, n_trees=args.trees, max_depth=args.depth,
        ensemble_rounds=args.ensemble, max_pos_weight=150.0,
        value_trees=args.value_trees, value_depth=args.value_depth,
        risk_target=args.risk_target, td_iters=args.td_iters,
        td_damping=args.td_damping,
    )
    _train(system, args.frames, args.rounds)

    risks = []
    values = []
    returns = []
    future_pain = {h: [] for h in (1, 5, 10, 20)}
    step_index = []
    positions = []
    velocity = []
    lengths = []
    for world in range(int(args.worlds)):
        env = factory(args.eval_seed_base + world)
        obs = env.reset()
        system.encoder.reset()
        system.memory.reset()
        system.memory.update(obs)
        history = np.zeros(0, dtype=float)
        episode_risks = []
        episode_values = []
        episode_pain = []
        episode_dopamine = []
        episode_x = []
        episode_xdot = []
        steps = 0
        done = False
        while steps < args.cap and not done:
            state = system.state(obs, history)
            risk, value = system.value.intensities(state)
            action = int(system.policy.act(state, history=history))
            episode_risks.append(float(risk))
            episode_values.append(float(value))
            episode_x.append(float(obs[0]))
            episode_xdot.append(float(obs[1]))
            next_obs, signal, done = env.step(action)
            episode_pain.append(float(signal.pain))
            episode_dopamine.append(float(signal.dopamine))
            obs = np.asarray(next_obs, dtype=float)
            system.memory.update(obs)
            history = advance_action_history(
                history, action, system.config.max_history,
            )
            steps += 1
        n = len(episode_risks)
        lengths.append(n)
        episode_returns = np.zeros(n, dtype=float)
        running_return = 0.0
        for t in range(n - 1, -1, -1):
            running_return = (
                float(episode_dopamine[t]) + config.gamma * running_return
            )
            episode_returns[t] = running_return
        for t in range(n):
            risks.append(episode_risks[t])
            values.append(episode_values[t])
            returns.append(float(episode_returns[t]))
            positions.append(episode_x[t])
            velocity.append(episode_xdot[t])
            step_index.append(t)
            for h in future_pain:
                end = min(n, t + 1 + h)
                future_pain[h].append(
                    bool(np.any(np.asarray(episode_pain[t + 1:end]) > 0.5))
                )

    risks = np.asarray(risks, dtype=float)
    values = np.asarray(values, dtype=float)
    returns = np.asarray(returns, dtype=float)
    positions = np.asarray(positions, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    value_error = values - returns
    value_corr = 0.0
    if float(np.std(values)) > 1e-12 and float(np.std(returns)) > 1e-12:
        value_corr = float(np.corrcoef(values, returns)[0, 1])
    report = {
        "seed": args.seed,
        "risk_target": args.risk_target,
        "td_iters": args.td_iters,
        "td_damping": args.td_damping,
        "value_head": {
            "risk_trees": int(args.trees),
            "risk_depth": int(args.depth),
            "value_trees": int(args.value_trees) or int(args.trees),
            "value_depth": int(args.value_depth) or int(args.depth),
            "ensemble": int(args.ensemble),
        },
        "worlds": int(args.worlds),
        "steps": int(len(risks)),
        "mean_episode_length": float(np.mean(lengths)),
        "mean_risk": float(risks.mean()),
        "risk_range": [float(risks.min()), float(risks.max())],
        "value": {
            "mean_prediction": float(values.mean()),
            "mean_return": float(returns.mean()),
            "mae": float(np.mean(np.abs(value_error))),
            "rmse": float(np.sqrt(np.mean(value_error ** 2))),
            "correlation": value_corr,
            "prediction_range": [float(values.min()), float(values.max())],
            "return_range": [float(returns.min()), float(returns.max())],
        },
        "horizon": {},
        "by_position": {},
    }
    for h, labels in future_pain.items():
        labels_arr = np.asarray(labels, dtype=bool)
        report["horizon"][str(h)] = {
            "positive_rate": float(labels_arr.mean()),
            "auc": float(_auc(risks, labels_arr)),
            "mean_risk_positive": float(risks[labels_arr].mean()) if labels_arr.any() else 0.0,
            "mean_risk_negative": float(risks[~labels_arr].mean()) if (~labels_arr).any() else 0.0,
        }
    for low, high in ((-2.4, -1.2), (-1.2, 0.0), (0.0, 1.2), (1.2, 2.4)):
        mask = (positions >= low) & (positions < high)
        if mask.any():
            report["by_position"]["[%.1f,%.1f)" % (low, high)] = {
                "steps": int(mask.sum()),
                "mean_risk": float(risks[mask].mean()),
                "mean_velocity": float(velocity[mask].mean()),
                "mean_value": float(values[mask].mean()),
                "mean_return": float(returns[mask].mean()),
            }
    print(json.dumps(report, indent=2))
    path = Path(args.out) if args.out else (
        ROOT / "results" / (
            "cartpole_risk_calibration_seed%d.json" % args.seed
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % path)


if __name__ == "__main__":
    main()
