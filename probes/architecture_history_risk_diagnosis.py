"""Diagnose whether raw history improves risk prediction over the state-only head.

The learner is unchanged.  We collect trajectories from the current search
stack, build raw history features with the generic ``HistoryContext`` adapter,
and compare held-out future-pain AUC for:

* the current learned risk field on the current state;
* a temporary state-only ridge probe;
* a temporary history-conditioned ridge probe using raw lagged states/actions.

No hand-designed stage features are fed to the learner.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.arch import (
    HistoryContext,
    HistoryContextConfig,
    SystemConfig,
    build_search_system,
    connect_world,
)
from core.arch.types import advance_action_history
from core.legacy.env.cartpole_env import DelayedCartPole

ROOT = Path(__file__).resolve().parents[1]
CAP = 500


def _auc(scores, labels):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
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
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _ridge_fit(X, y, ridge=1e-2):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    gram = X.T @ X + ridge * np.eye(X.shape[1])
    return np.linalg.solve(gram, X.T @ y)


def _standardize(train, test):
    mean = train.mean(axis=0)
    std = train.std(axis=0) + 1e-8
    return (train - mean) / std, (test - mean) / std


def _build(seed):
    config = SystemConfig(
        rounds=4, steps_per_round=500, max_episode_steps=CAP,
        horizon=12, gamma=0.98, epsilon=0.25, epsilon_decay=0.65,
        min_epsilon=0.05, max_history=0, replay_size=2000, seed=int(seed),
    )
    return build_search_system(
        lambda s: connect_world(
            DelayedCartPole(seed=int(s), lag=0, cap=CAP),
            action_space=(0, 1), lag=0,
        ),
        config,
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=0.01, risk_weight=100.0, sum_pain_weight=0.5,
        n_trees=24, max_depth=6, ensemble_rounds=3, max_pos_weight=150.0,
        risk_target="horizon", td_iters=0, td_damping=1.0,
    )


def _train(system, frames, rounds):
    replay = []
    for round_index in range(int(rounds)):
        if round_index > 0:
            system.behavior.epsilon = max(
                system.config.min_epsilon,
                system.config.epsilon * (system.config.epsilon_decay ** round_index),
            )
        rows = system.collect_round(max(1, int(frames) // max(int(rounds), 1)))
        replay.extend(rows)
        replay = replay[-int(frames):]
        system.fit(replay)


def _collect(system, worlds):
    states = []
    actions = []
    episodes = []
    risks = []
    values = []
    pains = []
    for world in range(int(worlds)):
        env = system.env_factory(10_000 + world)
        obs = env.reset()
        system.encoder.reset()
        system.memory.reset()
        system.memory.update(obs)
        history = np.zeros(0, dtype=float)
        steps = 0
        done = False
        while steps < CAP and not done:
            state = system.state(obs, history)
            risk, value = system.value.intensities(state)
            action = int(system.policy.act(state, history=history))
            states.append(state.as_array())
            actions.append(action)
            episodes.append(world)
            risks.append(float(risk))
            values.append(float(value))
            next_obs, signal, done = env.step(action)
            pains.append(float(signal.pain))
            obs = np.asarray(next_obs, dtype=float)
            system.memory.update(obs)
            history = advance_action_history(
                history, action, system.config.max_history,
            )
            steps += 1
    return (
        np.asarray(states, dtype=float),
        np.asarray(actions, dtype=int),
        np.asarray(episodes, dtype=int),
        np.asarray(risks, dtype=float),
        np.asarray(values, dtype=float),
        np.asarray(pains, dtype=float),
    )


def _future_pain(pain, episodes, horizon):
    labels = np.zeros(len(pain), dtype=bool)
    for episode in np.unique(episodes):
        indices = np.flatnonzero(episodes == episode)
        values = pain[indices]
        for position in range(len(indices)):
            end = min(len(indices), position + 1 + int(horizon))
            labels[indices[position]] = bool(np.any(values[position + 1:end] > 0.5))
    return labels


def run_seed(seed, frames=2000, rounds=4, worlds=20, strides=(1, 2, 4, 8)):
    system = _build(seed)
    _train(system, frames, rounds)
    states, actions, episodes, risks, values, pains = _collect(system, worlds)
    context = HistoryContext(
        HistoryContextConfig(strides=tuple(int(s) for s in strides)),
    )
    context.fit(states, actions, episodes)
    history_features = context.transform(states, actions, episodes)

    unique_episodes = sorted(set(int(ep) for ep in episodes))
    train_count = max(1, int(round(len(unique_episodes) * 0.7)))
    train_episodes = set(unique_episodes[:train_count])
    train_mask = np.asarray([int(ep) in train_episodes for ep in episodes])
    test_mask = ~train_mask
    report = {
        "seed": int(seed),
        "steps": int(len(states)),
        "train_steps": int(train_mask.sum()),
        "test_steps": int(test_mask.sum()),
        "positives": {},
        "auc": {"current_risk": {}, "state_probe": {}, "history_probe": {}},
    }
    for horizon in (10, 20, 50):
        labels = _future_pain(pains, episodes, horizon)
        y_train = labels[train_mask].astype(float)
        y_test = labels[test_mask].astype(bool)
        report["positives"][str(horizon)] = int(y_test.sum())
        report["auc"]["current_risk"][str(horizon)] = float(
            _auc(risks[test_mask], y_test)
        )
        state_train = states[train_mask]
        state_test = states[test_mask]
        state_train, state_test = _standardize(state_train, state_test)
        w_state = _ridge_fit(state_train, y_train)
        report["auc"]["state_probe"][str(horizon)] = float(
            _auc(state_test @ w_state, y_test)
        )
        hist_train = history_features[train_mask]
        hist_test = history_features[test_mask]
        hist_train, hist_test = _standardize(hist_train, hist_test)
        w_hist = _ridge_fit(hist_train, y_train)
        report["auc"]["history_probe"][str(horizon)] = float(
            _auc(hist_test @ w_hist, y_test)
        )
    report["strides"] = list(strides)
    return report


def _run_job(payload):
    seed, frames, rounds, worlds, strides = payload
    return run_seed(seed, frames, rounds, worlds, strides)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--frames", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--strides", default="1,2,4,8")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    strides = tuple(int(value) for value in args.strides.split(",") if value.strip())
    payloads = [
        (seed, args.frames, args.rounds, args.worlds, strides)
        for seed in seeds
    ]
    reports = []
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(seeds))) as pool:
        for report in pool.map(_run_job, payloads):
            reports.append(report)
            print(
                "seed=%d steps=%d test=%d" % (
                    report["seed"], report["steps"], report["test_steps"],
                ),
                flush=True,
            )
            for kind in ("current_risk", "state_probe", "history_probe"):
                print(
                    "  %s AUC h10/20/50 = %.3f / %.3f / %.3f"
                    % (
                        kind,
                        report["auc"][kind]["10"],
                        report["auc"][kind]["20"],
                        report["auc"][kind]["50"],
                    ),
                    flush=True,
                )
    summary = {}
    for kind in ("current_risk", "state_probe", "history_probe"):
        summary[kind] = {
            str(horizon): float(np.mean([
                report["auc"][kind][str(horizon)] for report in reports
            ]))
            for horizon in (10, 20, 50)
        }
    print("SUMMARY")
    print(json.dumps(summary, indent=2))
    path = Path(args.out) if args.out else ROOT / "results" / "history_risk_diagnosis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"reports": reports, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print("report=%s" % path)


if __name__ == "__main__":
    main()
