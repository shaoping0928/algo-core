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
import pickle
from concurrent.futures import ProcessPoolExecutor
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
        return float("nan")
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
    adaptive = bool(getattr(system.config, "adaptive_rounds", False))
    if adaptive:
        min_rounds = max(
            int(getattr(system.config, "min_rounds", rounds)), 1,
        )
        total_rounds = max(
            int(getattr(system.config, "max_rounds", rounds)), min_rounds,
        )
        threshold = float(
            getattr(system.config, "value_residual_threshold", 0.02)
        )
        patience = max(
            int(getattr(system.config, "value_residual_patience", 2)), 0,
        )
    else:
        min_rounds = total_rounds = max(int(rounds), 1)
        threshold = 0.0
        patience = 0
    replay: list = []
    round_index = 0
    previous_residual: float | None = None
    stalled = 0
    while round_index < total_rounds:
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
        round_index += 1
        if adaptive and round_index >= min_rounds:
            residual = system._value_residual(replay)
            if residual < threshold:
                break
            if previous_residual is not None and residual >= previous_residual:
                stalled += 1
            else:
                stalled = 0
            previous_residual = residual
            if stalled >= patience:
                break


def _cartpole_factory(seed: int, cap: int):
    return connect_world(
        DelayedCartPole(seed=int(seed), lag=0, cap=int(cap)),
        action_space=(0, 1), lag=0,
    )


def _play_world(payload):
    """Evaluate one world from a pickled system copy."""
    system_bytes, world_seed, cap, gamma = payload
    system = pickle.loads(system_bytes)
    system.env_factory = lambda seed: _cartpole_factory(seed, cap)
    env = system.env_factory(int(world_seed))
    obs = env.reset()
    system.encoder.reset()
    system.memory.reset()
    system.memory.update(obs)
    system._begin_stage_demand()
    history = np.zeros(0, dtype=float)
    risks = []
    values = []
    positions = []
    velocity = []
    pain = []
    dopamine = []
    steps = 0
    done = False
    while steps < int(cap) and not done:
        state = system.state(obs, history)
        action = int(system.policy.act(state, history=history))
        next_obs, signal, done = env.step(action)
        next_obs = np.asarray(next_obs, dtype=float)
        next_history = advance_action_history(
            history, action, system.config.max_history,
        )
        system.memory.update(next_obs)
        system._advance_stage_demand(next_obs)
        # LocalForestValue is trained on the successor state with the pain
        # received by the transition that entered it.  Score that same state
        # so the diagnostic labels and values are aligned with training.
        next_state = system.state(next_obs, next_history)
        risk, value = system.value.intensities(next_state)
        risks.append(float(risk))
        values.append(float(value))
        positions.append(float(next_obs[0]))
        velocity.append(float(next_obs[1]))
        pain.append(float(signal.pain))
        dopamine.append(float(signal.dopamine))
        obs = next_obs
        history = next_history
        steps += 1
    returns = np.zeros(len(dopamine), dtype=float)
    running = 0.0
    for index in range(len(dopamine) - 1, -1, -1):
        running = float(dopamine[index]) + float(gamma) * running
        returns[index] = running
    return {
        "risks": risks,
        "values": values,
        "returns": returns.tolist(),
        "positions": positions,
        "velocity": velocity,
        "pain": pain,
        "steps": steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--eval-workers", type=int, default=1)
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
    parser.add_argument(
        "--risk-model", default="forest",
        choices=("forest", "linear", "quadratic"),
    )
    parser.add_argument("--risk-ridge", type=float, default=1e-2)
    parser.add_argument("--eval-seed-base", type=int, default=10_000)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    def factory(env_seed):
        return connect_world(
            DelayedCartPole(seed=env_seed, lag=0, cap=args.cap),
            action_space=(0, 1), lag=0,
        )

    requested_target = args.risk_target
    risk_target = requested_target
    td_iters = args.td_iters
    if args.risk_model != "forest":
        risk_target = "discounted_pain"
        td_iters = 0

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
        risk_target=risk_target, td_iters=td_iters,
        td_damping=args.td_damping,
        risk_model=args.risk_model, risk_ridge=args.risk_ridge,
    )
    _train(system, args.frames, args.rounds)
    effective_target = getattr(
        system.value, "effective_risk_target", risk_target,
    )

    risks = []
    values = []
    returns = []
    future_pain = {h: [] for h in (1, 5, 10, 20, 50)}
    step_index = []
    positions = []
    velocity = []
    lengths = []
    system.env_factory = None
    system_bytes = pickle.dumps(system)
    payloads = [
        (
            system_bytes,
            args.eval_seed_base + world,
            int(args.cap),
            float(config.gamma),
        )
        for world in range(int(args.worlds))
    ]
    workers = max(1, min(int(args.eval_workers), len(payloads)))
    if workers == 1:
        world_results = [_play_world(payload) for payload in payloads]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            world_results = list(pool.map(_play_world, payloads))
    for result in world_results:
        episode_risks = result["risks"]
        episode_values = result["values"]
        episode_returns = result["returns"]
        episode_pain = result["pain"]
        episode_x = result["positions"]
        episode_xdot = result["velocity"]
        n = int(result["steps"])
        lengths.append(n)
        for t in range(n):
            risks.append(episode_risks[t])
            values.append(episode_values[t])
            returns.append(float(episode_returns[t]))
            positions.append(episode_x[t])
            velocity.append(episode_xdot[t])
            step_index.append(t)
            for h in future_pain:
                end = min(n, t + h)
                future_pain[h].append(
                    bool(np.any(np.asarray(episode_pain[t:end]) > 0.5))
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
        "risk_target": effective_target,
        "configured_risk_target": requested_target,
        "risk_model": args.risk_model,
        "risk_ridge": float(args.risk_ridge),
        "td_iters": td_iters,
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
            "cartpole_risk_calibration_%s_seed%d.json"
            % (args.risk_model, args.seed)
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % path)


if __name__ == "__main__":
    main()
