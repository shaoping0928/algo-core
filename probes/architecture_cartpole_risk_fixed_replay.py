"""Compare trained risk heads on one shared replay of CartPole states.

Closed-loop calibration is confounded by the policy: a better policy produces
far fewer positive future-pain labels, so AUC becomes noisy.  This probe fixes
the *evaluation state distribution* instead (the training replays are still
independent, because the planner/risk head changes behavior after the first
fit):

* train ``forest``, ``linear`` and ``quadratic`` risk heads independently;
* follow the forest system's planner to collect one shared evaluation replay;
* score every trained risk head on exactly those states.

It also fits a diagnostic ridge probe on the shared replay (episode split) to
provide an upper bound for the same state features.  The learner still only
uses terminal pain; labels here are diagnostic only.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world
from core.arch.types import advance_action_history
from core.legacy.env.cartpole_env import DelayedCartPole
from probes.architecture_cartpole_risk_calibration import _auc, _train
from probes.architecture_history_risk_diagnosis import (
    _ridge_fit,
    _standardize,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("forest", "linear", "quadratic")


def _build(seed, model, frames, rounds, cap, horizon, ridge):
    def factory(env_seed):
        return connect_world(
            DelayedCartPole(seed=env_seed, lag=0, cap=cap),
            action_space=(0, 1), lag=0,
        )

    config = SystemConfig(
        rounds=rounds,
        steps_per_round=max(1, frames // max(rounds, 1)),
        max_episode_steps=cap,
        horizon=horizon,
        gamma=0.98,
        epsilon=0.25,
        epsilon_decay=0.65,
        min_epsilon=0.05,
        max_history=0,
        replay_size=frames,
        seed=int(seed),
    )
    return build_search_system(
        factory, config,
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=0.01, risk_weight=100.0, sum_pain_weight=0.5,
        n_trees=24, max_depth=6, ensemble_rounds=3, max_pos_weight=150.0,
        risk_target="horizon", td_iters=0, td_damping=1.0,
        risk_model=model, risk_ridge=ridge,
    )


def _collect(system, worlds, cap):
    states = []
    pains = []
    episodes = []
    for world in range(int(worlds)):
        env = system.env_factory(10_000 + world)
        obs = np.asarray(env.reset(), dtype=float)
        system.encoder.reset()
        system.memory.reset()
        system.memory.update(obs)
        system._begin_stage_demand()
        history = np.zeros(0, dtype=float)
        for _ in range(int(cap)):
            state = system.state(obs, history)
            action = int(system.policy.act(state, history=history))
            next_obs, signal, done = env.step(action)
            next_obs = np.asarray(next_obs, dtype=float)
            next_history = advance_action_history(
                history, action, system.config.max_history,
            )
            system.memory.update(next_obs)
            system._advance_stage_demand(next_obs)
            # Score the successor state: LocalForestValue is trained on
            # next_state with the pain of the transition that entered it.
            next_state = system.state(next_obs, next_history)
            states.append(next_state.as_array())
            pains.append(float(signal.pain))
            episodes.append(world)
            obs = next_obs
            history = next_history
            if done or float(signal.pain) > 0.5:
                break
    return (
        np.asarray(states, dtype=float),
        np.asarray(pains, dtype=float),
        np.asarray(episodes, dtype=int),
    )


def _future_pain_inclusive(pain, episodes, horizon):
    labels = np.zeros(len(pain), dtype=bool)
    for episode in np.unique(episodes):
        indices = np.flatnonzero(episodes == episode)
        values = pain[indices]
        for position in range(len(indices)):
            end = min(len(indices), position + int(horizon))
            labels[indices[position]] = bool(
                np.any(values[position:end] > 0.5)
            )
    return labels


def _quantile_calibration(scores, labels, bins=5):
    order = np.argsort(scores, kind="mergesort")
    output = []
    for indices in np.array_split(order, int(bins)):
        if len(indices) == 0:
            continue
        output.append({
            "mean_score": float(scores[indices].mean()),
            "positive_rate": float(labels[indices].mean()),
            "count": int(len(indices)),
        })
    return output


def run_seed(job):
    seed, frames, rounds, worlds, cap, horizon, ridge = job
    systems = {}
    for model in MODELS:
        system = _build(seed, model, frames, rounds, cap, horizon, ridge)
        _train(system, frames, rounds)
        systems[model] = system

    states, pains, episodes = _collect(systems["forest"], worlds, cap)
    labels = {
        horizon: _future_pain_inclusive(pains, episodes, horizon)
        for horizon in (10, 20, 50)
    }
    report = {
        "seed": int(seed),
        "steps": int(len(states)),
        "episodes": int(len(np.unique(episodes))),
        "heads": {},
    }
    for model in MODELS:
        risks, _values = systems[model].value.predict_batch(states)
        risks = np.asarray(risks, dtype=float)
        report["heads"][model] = {
            "mean_risk": float(risks.mean()),
            "risk_quantiles": [
                float(items) for items in np.quantile(
                    risks, [0.0, 0.25, 0.5, 0.75, 1.0],
                )
            ],
            "auc": {
                str(horizon): float(_auc(risks, label))
                for horizon, label in labels.items()
            },
            "calibration50": _quantile_calibration(risks, labels[50]),
        }

    unique_episodes = sorted(int(ep) for ep in np.unique(episodes))
    train_count = max(1, int(round(len(unique_episodes) * 0.7)))
    train_episodes = set(unique_episodes[:train_count])
    train_mask = np.asarray([int(ep) in train_episodes for ep in episodes])
    test_mask = ~train_mask
    train_states, test_states = _standardize(
        states[train_mask], states[test_mask],
    )
    report["ridge_probe"] = {}
    for steps, label in labels.items():
        weights = _ridge_fit(train_states, label[train_mask].astype(float))
        report["ridge_probe"][str(steps)] = float(
            _auc(test_states @ weights, label[test_mask])
        )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--frames", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--risk-ridge", type=float, default=1e-2)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    jobs = [
        (
            seed, args.frames, args.rounds, args.worlds, args.cap,
            args.horizon, args.risk_ridge,
        )
        for seed in seeds
    ]
    reports = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as pool:
        for report in pool.map(run_seed, jobs):
            reports.append(report)
            print(
                "seed=%d steps=%d" % (report["seed"], report["steps"]),
                flush=True,
            )
            for model in MODELS:
                head = report["heads"][model]
                print(
                    "  %-9s mean=%.3f q50=%.3f auc10=%.3f auc20=%.3f auc50=%.3f"
                    % (
                        model, head["mean_risk"], head["risk_quantiles"][2],
                        head["auc"]["10"], head["auc"]["20"], head["auc"]["50"],
                    ),
                    flush=True,
                )
            print(
                "  ridge     auc10=%.3f auc20=%.3f auc50=%.3f"
                % (
                    report["ridge_probe"]["10"],
                    report["ridge_probe"]["20"],
                    report["ridge_probe"]["50"],
                ),
                flush=True,
            )
    summary = {}
    for model in MODELS:
        summary[model] = {
            "mean_risk": float(np.mean([
                report["heads"][model]["mean_risk"] for report in reports
            ])),
            "auc": {
                str(horizon): float(np.nanmean([
                    report["heads"][model]["auc"][str(horizon)]
                    for report in reports
                ]))
                for horizon in (10, 20, 50)
            },
            "per_seed_auc50": [
                report["heads"][model]["auc"]["50"] for report in reports
            ],
        }
    summary["ridge_probe"] = {
        str(horizon): float(np.nanmean([
            report["ridge_probe"][str(horizon)] for report in reports
        ]))
        for horizon in (10, 20, 50)
    }
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))
    path = Path(args.out) if args.out else (
        ROOT / "results" / "cartpole_risk_fixed_replay.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"reports": reports, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print("report=%s" % path)


if __name__ == "__main__":
    main()
