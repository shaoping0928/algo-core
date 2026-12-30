"""Multi-task real-environment test of the standalone self_interface runtime.

Runs the new `core/self_interface/standalone.py` implementation without
`core.arch.System` / `System.fit` / `collect_round` on:
  - DelayedCartPole (obs 5, actions 2, cap 500)
  - DelayedPendulum (obs 3, actions 3, cap 400)
  - Flappy (obs 6, actions 2, cap 500)
  - DelayedMountainCar (obs 3, actions 3, cap 200)

Each task gets 5000 real environment steps of self-controlled feedback,
online model updates, and held-out evaluation (8 worlds).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from core.legacy.env.cartpole_env import DelayedCartPole
from core.legacy.env.flappy import Flappy
from core.legacy.env.mountaincar_env import DelayedMountainCar
from core.legacy.env.pendulum_env import DelayedPendulum
from core.self_interface.standalone import (
    OnlineSelfController,
    SelfInterfaceRuntime,
    _reset_env,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_FRAMES = 5000
FIT_EVERY = 500
EVAL_SEEDS = tuple(range(9100, 9108))

TASKS = {
    "cartpole": {
        "obs_dim": 5, "actions": (0, 1), "cap": 500,
        "factory": lambda seed: DelayedCartPole(seed=int(seed), lag=0, cap=500),
    },
    "pendulum": {
        "obs_dim": 3, "actions": (0, 1, 2), "cap": 400,
        "factory": lambda seed: DelayedPendulum(seed=int(seed), lag=0, cap=400),
    },
    "flappy": {
        "obs_dim": 6, "actions": (0, 1), "cap": 500,
        "factory": lambda seed: Flappy(seed=int(seed), max_t=500),
    },
    "mountaincar": {
        "obs_dim": 3, "actions": (0, 1, 2), "cap": 200,
        "factory": lambda seed: DelayedMountainCar(seed=int(seed), lag=0, cap=200),
    },
}


def _random_baseline(task: str, seeds=EVAL_SEEDS) -> dict:
    spec = TASKS[task]
    rows = []
    for env_seed in seeds:
        env = spec["factory"](env_seed)
        _reset_env(env)
        rng = np.random.RandomState(12345 + int(env_seed))
        steps = 0
        while steps < int(spec["cap"]):
            action = int(spec["actions"][rng.randint(len(spec["actions"]))])
            _, _, done = env.step(action)
            steps += 1
            if done:
                break
        rows.append({"seed": int(env_seed), "steps": int(steps),
                     "passed": int(getattr(env, "passed", 0))})
    steps = [row["steps"] for row in rows]
    return {
        "mean_steps": float(np.mean(steps)) if steps else 0.0,
        "median_steps": float(np.median(steps)) if steps else 0.0,
        "mean_passed": float(np.mean([row["passed"] for row in rows])) if rows else 0.0,
        "rows": rows,
    }


def _run_task(task: str, seed: int, *, eval_worlds: int = 8,
              update_mode: str = "batch",
              online_learning_rate: float = 0.004,
              online_batch_size: int = 64,
              online_steps_per_frame: int = 2,
              online_min_updates: int = 512,
              online_forgetting: float = 0.999,
              online_weight_decay: float = 1e-3,
              hidden_dims: tuple[int, ...] = (32, 16)) -> dict:
    spec = TASKS[task]
    started = time.perf_counter()
    runtime = SelfInterfaceRuntime()
    controller = OnlineSelfController(
        obs_dim=int(spec["obs_dim"]),
        action_space=spec["actions"],
        epochs=16,
        seed=int(seed),
        hidden_dims=hidden_dims,
        update_mode=update_mode,
        forgetting=online_forgetting,
        online_weight_decay=online_weight_decay,
        online_learning_rate=online_learning_rate,
        online_batch_size=online_batch_size,
        online_steps_per_frame=online_steps_per_frame,
        online_min_updates=online_min_updates,
    )
    env = spec["factory"](seed)
    training = controller.train(
        env,
        total_frames=TRAIN_FRAMES,
        runtime=runtime,
        fit_every=FIT_EVERY,
        max_episode_steps=int(spec["cap"]),
        seed=int(seed),
    )
    rows = training.pop("episode_rows")
    action_means = {
        "pain_frames": int(sum(1 for row in rows if row["pain"] > 0.5)),
        "dopamine_sum": float(sum(row["dopamine"] for row in rows)),
        "reward_sum": float(sum(row["reward"] for row in rows)),
    }
    eval_seeds = EVAL_SEEDS[:int(eval_worlds)]
    evaluation = controller.evaluate(
        spec["factory"], seeds=eval_seeds, max_steps=int(spec["cap"]),
    )
    baseline = _random_baseline(task, eval_seeds)
    replay_result = None
    if len(runtime.interface.replay):
        shadow = runtime.interface.evaluation_shadow()
        replay = runtime.interface.replay.replay(shadow)
        replay_result = {
            "steps": int(replay.steps),
            "shadow_clock": int(shadow.clock),
        }
    result = {
        "task": task,
        "seed": int(seed),
        "obs_dim": int(spec["obs_dim"]),
        "actions": list(spec["actions"]),
        "cap": int(spec["cap"]),
        "training": {
            "frames": int(training["frames"]),
            "episodes": int(training["episodes"]),
            **action_means,
        },
        "model_updates": int(controller.learn_updates),
        "online_updates": int(controller.online_updates),
        "online_gradient_steps": int(training.get("online_gradient_steps", 0)),
        "update_mode": update_mode,
        "runtime": runtime.summary(),
        "evaluation": evaluation,
        "random_baseline": baseline,
        "replay": replay_result,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    update_count = (
        int(training.get("online_gradient_steps", 0))
        if update_mode == "online" else int(controller.learn_updates)
    )
    print(
        "%-12s seed=%d train=%d eval_steps=%.1f (random=%.1f) "
        "passed=%.2f updates=%d elapsed=%.1fs"
        % (
            task, seed, result["training"]["frames"],
            evaluation["mean_steps"], baseline["mean_steps"],
            evaluation["mean_passed"], update_count,
            result["elapsed_seconds"],
        ),
        flush=True,
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="cartpole,pendulum,flappy,mountaincar")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--eval-worlds", type=int, default=8)
    parser.add_argument("--update-mode", choices=("batch", "online"), default="batch")
    parser.add_argument("--online-learning-rate", type=float, default=0.004)
    parser.add_argument("--online-batch-size", type=int, default=64)
    parser.add_argument("--online-steps-per-frame", type=int, default=2)
    parser.add_argument("--online-min-updates", type=int, default=512)
    parser.add_argument("--online-forgetting", type=float, default=0.999)
    parser.add_argument("--online-weight-decay", type=float, default=1e-3)
    parser.add_argument("--hidden-dims", default="32,16")
    parser.add_argument(
        "--out", default="results/self_interface/multitask_standalone.json",
    )
    args = parser.parse_args(argv)
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    results = [
        _run_task(
            task, seed, eval_worlds=args.eval_worlds,
            update_mode=args.update_mode,
            online_learning_rate=args.online_learning_rate,
            online_batch_size=args.online_batch_size,
            online_steps_per_frame=args.online_steps_per_frame,
            online_min_updates=args.online_min_updates,
            online_forgetting=args.online_forgetting,
            online_weight_decay=args.online_weight_decay,
            hidden_dims=tuple(int(x) for x in args.hidden_dims.split(",") if x),
        )
        for task in tasks for seed in seeds
    ]
    output = {
        "source": "core.self_interface.standalone",
        "protocol": {
            "train_frames": TRAIN_FRAMES,
            "fit_every": FIT_EVERY,
            "update_mode": args.update_mode,
            "online_learning_rate": args.online_learning_rate,
            "online_batch_size": args.online_batch_size,
            "online_steps_per_frame": args.online_steps_per_frame,
            "online_min_updates": args.online_min_updates,
            "online_forgetting": args.online_forgetting,
            "seeds": seeds,
            "eval_seeds": list(EVAL_SEEDS[:int(args.eval_worlds)]),
            "legacy_host": False,
            "v2_system_fit": False,
        },
        "results": results,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({
        "summary": [
            {
                "task": row["task"],
                "seed": row["seed"],
                "eval_mean_steps": row["evaluation"]["mean_steps"],
                "eval_median_steps": row["evaluation"]["median_steps"],
                "eval_mean_passed": row["evaluation"]["mean_passed"],
                "random_mean_steps": row["random_baseline"]["mean_steps"],
                "online_updates": row["online_updates"],
                "online_gradient_steps": row["online_gradient_steps"],
                "runtime_failures": row["runtime"]["failures"],
                "control_receipts": row["runtime"]["control_receipts"],
                "graph_receipts": row["runtime"]["graph_receipts"],
                "residual_reports": row["runtime"]["residual_reports"],
                "elapsed_seconds": row["elapsed_seconds"],
            }
            for row in results
        ],
        "report": str(path),
    }, indent=2))
    return output


if __name__ == "__main__":
    main()
