"""Diagnose whether flat StateTaxonomy and RidgeWorldModel differ on shared data.

The closed-loop A/B probe lets each arm collect its own online data.  This
probe removes that confound: it collects one replay with the baseline policy,
fits both world models on exactly the same transitions, compares held-out
predictions and fitted weights, then evaluates both worlds on the same
evaluation worlds.

Usage::

    python -m probes.architecture_taxonomy_model_diff --task cartpole --seed 0
    python -m probes.architecture_taxonomy_model_diff --task cartpole --seed 9
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from core.arch import (
    RidgeWorldModel,
    SystemConfig,
    TaxonomyWorldModel,
    build_search_system,
    connect_world,
)
from core.legacy.env.cartpole_env import DelayedCartPole


ROOT = Path(__file__).resolve().parents[1]


def _task_config(task: str, cap: int, lag: int):
    if task == "cartpole":
        def factory(seed: int):
            return connect_world(
                DelayedCartPole(seed=seed, lag=lag, cap=cap),
                action_space=(0, 1),
                lag=0,
            )
        return factory, (0, 1)
    if task == "pendulum":
        from core.legacy.env.pendulum_env import DelayedPendulum

        def factory(seed: int):
            return connect_world(
                DelayedPendulum(seed=seed, lag=lag, cap=cap),
                action_space=(0, 1, 2),
                lag=0,
            )
        return factory, (0, 1, 2)
    raise ValueError("model_diff currently supports cartpole/pendulum")


def _collect(system, frames: int, rounds: int) -> list:
    per_round = max(1, int(frames) // max(int(rounds), 1))
    replay = []
    encoded = []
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
        encoded = system.fit(replay)
    return encoded


def _evaluate_world(system, world, worlds: int, seed_base: int) -> dict:
    trial = copy.deepcopy(system)
    trial.world = world
    trial.policy.world = world
    metrics = trial.evaluate(worlds=int(worlds), seed_base=int(seed_base))
    return {key: float(value) for key, value in metrics.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("cartpole", "pendulum"), default="cartpole")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--lag", type=int, default=0)
    parser.add_argument("--eval-worlds", type=int, default=20)
    parser.add_argument("--eval-seed-base", type=int, default=10_000)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    env_factory, action_space = _task_config(args.task, args.cap, args.lag)
    config = SystemConfig(
        rounds=int(args.rounds),
        steps_per_round=max(1, int(args.frames) // max(int(args.rounds), 1)),
        max_episode_steps=int(args.cap),
        horizon=8,
        gamma=0.98,
        epsilon=0.25,
        epsilon_decay=0.65,
        min_epsilon=0.05,
        max_history=0,
        replay_size=int(args.frames),
        seed=int(args.seed),
    )
    system = build_search_system(
        env_factory,
        config,
        beam_width=64,
        ridge=1e-6,
        drop_terminal=True,
        robust_mad=8.0,
    )
    replay = _collect(system, args.frames, args.rounds)
    if not replay:
        raise RuntimeError("no replay rows collected")

    state_dim = system.encoder.dim + system.memory.dim
    ridge_world = RidgeWorldModel(
        state_dim, action_space, ridge=1e-6, history_dim=0,
        drop_terminal=True, robust_mad=8.0,
    )
    ridge_world.fit(replay)
    tax_world = TaxonomyWorldModel(
        state_dim, action_space, drop_terminal=True, robust_mad=8.0,
        precision_target=0.9, min_support=20, max_features=6,
        ridge=1e-6, auto_split=True, abstract_parents=True, refit_full=True,
    )
    tax_world.fit(replay)

    states = np.asarray([row.state.as_array() for row in replay], dtype=float)
    actions = np.asarray([row.action for row in replay], dtype=int)
    next_states = np.asarray(
        [row.next_state.as_array() for row in replay], dtype=float,
    )
    episodes = sorted({int(row.episode) for row in replay})
    holdout_eps = set(episodes[-max(1, len(episodes) // 5):])
    holdout = np.asarray(
        [int(row.episode) in holdout_eps for row in replay], dtype=bool,
    )
    ridge_pred = ridge_world.predict_batch(states, actions)
    tax_pred = tax_world.predict_batch(states, actions)
    pred_diff = np.abs(ridge_pred - tax_pred)
    holdout_rmse = {
        "ridge": float(np.sqrt(np.mean((ridge_pred[holdout] - next_states[holdout]) ** 2))),
        "taxonomy": float(np.sqrt(np.mean((tax_pred[holdout] - next_states[holdout]) ** 2))),
        "ridge_vs_taxonomy": float(np.sqrt(np.mean(pred_diff[holdout] ** 2))),
        "max_abs_prediction_diff": float(np.max(pred_diff)),
    }
    weights = {
        "ridge_shape": list(np.asarray(ridge_world.weights).shape),
        "taxonomy_shape": list(
            np.asarray(tax_world.taxonomy.nodes[0].source_model.weights).shape,
        ),
    }
    if np.asarray(ridge_world.weights).shape == np.asarray(
        tax_world.taxonomy.nodes[0].source_model.weights
    ).shape:
        weights["max_abs_weight_diff"] = float(np.max(np.abs(
            np.asarray(ridge_world.weights)
            - np.asarray(tax_world.taxonomy.nodes[0].source_model.weights)
        )))

    report = {
        "task": args.task,
        "seed": int(args.seed),
        "frames": int(args.frames),
        "rounds": int(args.rounds),
        "replay_rows": len(replay),
        "episodes": len(episodes),
        "holdout_rows": int(holdout.sum()),
        "prediction": holdout_rmse,
        "weights": weights,
        "taxonomy_diagnostics": tax_world.taxonomy.diagnostics(),
        "ridge_eval": _evaluate_world(
            system, ridge_world, args.eval_worlds, args.eval_seed_base,
        ),
        "taxonomy_eval": _evaluate_world(
            system, tax_world, args.eval_worlds, args.eval_seed_base,
        ),
    }
    print(json.dumps({
        "seed": report["seed"],
        "replay_rows": report["replay_rows"],
        "prediction": report["prediction"],
        "weights": report["weights"],
        "taxonomy": {
            "nodes": report["taxonomy_diagnostics"]["nodes"],
            "weighted_precision": report["taxonomy_diagnostics"]["weighted_precision"],
        },
        "ridge_eval": report["ridge_eval"],
        "taxonomy_eval": report["taxonomy_eval"],
    }, indent=2))
    path = Path(args.out) if args.out else (
        ROOT / "results" / (
            "state_taxonomy_model_diff_%s_seed%d.json" % (args.task, args.seed)
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % path)


if __name__ == "__main__":
    main()
