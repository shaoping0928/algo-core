"""Counterfactual decision diagnosis for the existing search stack.

At sampled states we compare the planner's action with the true best action
under a fixed diagnostic continuation controller, and we measure one-step world
model error on the same actions.  This separates prediction error from decision
error without changing the learner or the default planner.
"""
from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world
from core.arch.types import advance_action_history
from core.legacy.env.cartpole_env import DelayedCartPole

ROOT = Path(__file__).resolve().parents[1]
CAP = 500
PD_GAINS = (1.0, 0.2, 2.0, 0.2)


def _factory(seed):
    return connect_world(
        DelayedCartPole(seed=int(seed), lag=0, cap=CAP),
        action_space=(0, 1), lag=0,
    )


def _pd_action(obs):
    x, x_dot, theta, theta_dot = np.asarray(obs[:4], dtype=float)
    score = (
        PD_GAINS[0] * x + PD_GAINS[1] * x_dot
        + PD_GAINS[2] * theta + PD_GAINS[3] * theta_dot
    )
    return 1 if score > 0 else 0


def _train(system, frames, rounds):
    per_round = max(1, int(frames) // max(int(rounds), 1))
    replay = []
    for round_index in range(int(rounds)):
        if round_index > 0:
            system.behavior.epsilon = max(
                system.config.min_epsilon,
                system.config.epsilon * (system.config.epsilon_decay ** round_index),
            )
        rows = system.collect_round(per_round)
        replay.extend(rows)
        if len(replay) > int(frames):
            replay = replay[-int(frames):]
        system.fit(replay)


def _true_rollout(env, action, horizon):
    clone = copy.deepcopy(env)
    obs, signal, done = clone.step(int(action))
    survival = 0 if done else 1
    total_return = float(signal.dopamine)
    pain = float(signal.pain)
    steps = 1
    final_obs = np.asarray(obs, dtype=float)
    while not done and steps < int(horizon):
        action = _pd_action(obs)
        obs, signal, done = clone.step(action)
        final_obs = np.asarray(obs, dtype=float)
        survival += 1
        total_return += float(signal.dopamine)
        pain = max(pain, float(signal.pain))
        steps += 1
    return survival, total_return, pain, final_obs


def _build(seed, value_trees=24, value_depth=6):
    config = SystemConfig(
        rounds=4, steps_per_round=500, max_episode_steps=CAP,
        horizon=12, gamma=0.98, epsilon=0.25, epsilon_decay=0.65,
        min_epsilon=0.05, max_history=0, replay_size=2000, seed=int(seed),
    )
    return build_search_system(
        _factory, config,
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=0.01, risk_weight=100.0, sum_pain_weight=0.5,
        n_trees=24, max_depth=6, min_leaf=2,
        ensemble_rounds=3, max_pos_weight=150.0,
        value_trees=int(value_trees), value_depth=int(value_depth),
        risk_target="horizon", td_iters=0, td_damping=1.0,
        risk_action=False, risk_action_weight=0.0,
    )


def run_seed(seed, frames=2000, rounds=4, worlds=20, sample_every=20, rollout=50):
    system = _build(seed)
    _train(system, frames, rounds)
    records = []
    for world in range(int(worlds)):
        env = _factory(10_000 + world)
        obs = env.reset()
        system.encoder.reset()
        system.memory.reset()
        system.memory.update(obs)
        history = np.zeros(0, dtype=float)
        steps = 0
        done = False
        while steps < CAP and not done:
            state = system.state(obs, history)
            action = int(system.policy.act(state, history=history))
            if steps % int(sample_every) == 0:
                outcomes = {}
                one_step_errors = []
                for candidate in (0, 1):
                    survival, ret, pain, final_obs = _true_rollout(
                        env, candidate, rollout,
                    )
                    outcomes[candidate] = (survival, ret, pain)
                    predicted = system.world.predict(
                        state, candidate, history,
                    ).as_array()
                    true_next = _true_rollout(env, candidate, 1)[3]
                    width = min(len(predicted), len(true_next))
                    one_step_errors.append(
                        float(np.mean((predicted[:width] - true_next[:width]) ** 2))
                    )
                best_action = max(
                    (0, 1),
                    key=lambda a: (outcomes[a][0], outcomes[a][1]),
                )
                planner_survival = outcomes[action][0]
                best_survival = outcomes[best_action][0]
                records.append({
                    "step": steps,
                    "world": world,
                    "action": action,
                    "best_action": best_action,
                    "agreement": float(action == best_action),
                    "regret_survival": float(best_survival - planner_survival),
                    "planner_survival": float(planner_survival),
                    "best_survival": float(best_survival),
                    "one_step_mse": float(np.mean(one_step_errors)),
                    "true_actions": outcomes,
                })
            next_obs, signal, done = env.step(action)
            obs = np.asarray(next_obs, dtype=float)
            system.memory.update(obs)
            history = advance_action_history(
                history, action, system.config.max_history,
            )
            steps += 1
    agreements = [row["agreement"] for row in records]
    regrets = [row["regret_survival"] for row in records]
    mses = [row["one_step_mse"] for row in records]
    return {
        "seed": int(seed),
        "samples": len(records),
        "accuracy": float(np.mean(agreements)) if agreements else 0.0,
        "mean_regret": float(np.mean(regrets)) if regrets else 0.0,
        "median_regret": float(np.median(regrets)) if regrets else 0.0,
        "mean_one_step_mse": float(np.mean(mses)) if mses else 0.0,
        "records": records,
    }


def _run_job(payload):
    seed, frames, rounds, worlds, sample_every, rollout = payload
    return run_seed(seed, frames, rounds, worlds, sample_every, rollout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--frames", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--sample-every", type=int, default=20)
    parser.add_argument("--rollout", type=int, default=50)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]

    payloads = [
        (
            seed, args.frames, args.rounds, args.worlds,
            args.sample_every, args.rollout,
        )
        for seed in seeds
    ]
    reports = []
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(seeds))) as pool:
        for report in pool.map(_run_job, payloads):
            reports.append(report)
            print(
                "seed=%d samples=%d accuracy=%.3f mean_regret=%.2f one_step_mse=%.5f"
                % (
                    report["seed"], report["samples"], report["accuracy"],
                    report["mean_regret"], report["mean_one_step_mse"],
                ),
                flush=True,
            )
    summary = {
        "seeds": len(reports),
        "samples": int(sum(report["samples"] for report in reports)),
        "accuracy": float(np.mean([report["accuracy"] for report in reports])),
        "mean_regret": float(np.mean([report["mean_regret"] for report in reports])),
        "median_regret": float(np.mean([report["median_regret"] for report in reports])),
        "mean_one_step_mse": float(np.mean([report["mean_one_step_mse"] for report in reports])),
        "per_seed": [
            {
                "seed": report["seed"],
                "samples": report["samples"],
                "accuracy": report["accuracy"],
                "mean_regret": report["mean_regret"],
                "one_step_mse": report["mean_one_step_mse"],
            }
            for report in reports
        ],
    }
    print("SUMMARY")
    print(json.dumps(summary, indent=2))
    path = Path(args.out) if args.out else ROOT / "results" / "cartpole_decision_diagnosis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"reports": reports, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print("report=%s" % path)


if __name__ == "__main__":
    main()
