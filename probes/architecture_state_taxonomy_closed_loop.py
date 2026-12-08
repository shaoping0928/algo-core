"""Closed-loop A/B probe: StateTaxonomy world model vs RidgeWorldModel.

The probe uses the public search stack, replaces only its world model with a
``TaxonomyWorldModel``, and keeps the planner/value/config identical.  It is
read-only with respect to the default stack: nothing here is imported by the
runtime unless a caller explicitly builds a taxonomy world.

Examples::

    python -m probes.architecture_state_taxonomy_closed_loop --task flappy --smoke
    python -m probes.architecture_state_taxonomy_closed_loop --task cartpole --frames 2000
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from core.arch import (
    SystemConfig,
    TaxonomyWorldModel,
    build_search_system,
    connect_world,
    make_flappy_env,
)
from core.legacy.env.cartpole_env import DelayedCartPole
from core.legacy.env.pendulum_env import DelayedPendulum

ROOT = Path(__file__).resolve().parents[1]


def _task_config(task: str, cap: int, lag: int):
    if task == "flappy":
        return make_flappy_env(max_t=cap, lag=lag), (0, 1)
    if task == "cartpole":
        def factory(seed: int):
            return connect_world(
                DelayedCartPole(seed=seed, lag=lag, cap=cap),
                action_space=(0, 1),
                lag=0,
            )
        return factory, (0, 1)
    if task == "pendulum":
        def factory(seed: int):
            return connect_world(
                DelayedPendulum(seed=seed, lag=lag, cap=cap),
                action_space=(0, 1, 2),
                lag=0,
            )
        return factory, (0, 1, 2)
    raise ValueError("unknown task: %r" % (task,))


def _train(system, frames: int, rounds: int) -> int:
    per_round = max(1, int(frames) // max(int(rounds), 1))
    replay = []
    trained = 0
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
        trained = len(replay)
    return trained


def _run_arm(
    task: str,
    arm: str,
    *,
    frames: int,
    rounds: int,
    cap: int,
    lag: int,
    horizon: int,
    beam_width: int,
    eval_worlds: int,
    eval_seed_base: int,
    seed: int,
    tax_kwargs: dict,
) -> dict:
    env_factory, action_space = _task_config(task, cap, lag)
    config = SystemConfig(
        rounds=int(rounds),
        steps_per_round=max(1, int(frames) // max(int(rounds), 1)),
        max_episode_steps=int(cap),
        horizon=int(horizon),
        gamma=0.98,
        epsilon=0.25,
        epsilon_decay=0.65,
        min_epsilon=0.05,
        max_history=0,
        replay_size=int(frames),
        seed=int(seed),
    )
    system = build_search_system(
        env_factory,
        config,
        beam_width=int(beam_width),
        ridge=1e-6,
        drop_terminal=True,
        robust_mad=8.0,
    )
    if arm == "taxonomy":
        world = TaxonomyWorldModel(
            system.encoder.dim + system.memory.dim,
            action_space,
            drop_terminal=True,
            robust_mad=8.0,
            **tax_kwargs,
        )
        system.world = world
        system.policy.world = world
    trained = _train(system, frames, rounds)
    metrics = system.evaluate(
        worlds=int(eval_worlds), seed_base=int(eval_seed_base), details=True,
    )
    metrics["arm"] = arm
    metrics["task"] = task
    metrics["trained_rows"] = int(trained)
    if arm == "taxonomy":
        metrics["taxonomy"] = system.world.taxonomy.diagnostics()
    return metrics


def _run_job(job: dict) -> dict:
    """Run one (train_seed, arm) job; kept top-level for process pools."""
    metrics = _run_arm(
        job["task"],
        job["arm"],
        frames=job["frames"],
        rounds=job["rounds"],
        cap=job["cap"],
        lag=job["lag"],
        horizon=job["horizon"],
        beam_width=job["beam_width"],
        eval_worlds=job["eval_worlds"],
        eval_seed_base=job["eval_seed_base"],
        seed=job["train_seed"],
        tax_kwargs=job["tax_kwargs"],
    )
    metrics["train_seed"] = int(job["train_seed"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("flappy", "cartpole", "pendulum"), default="flappy")
    parser.add_argument("--frames", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--lag", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--beam-width", type=int, default=64)
    parser.add_argument("--eval-worlds", type=int, default=5)
    parser.add_argument("--eval-seed-base", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-seeds", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if args.smoke:
        args.frames = min(args.frames, 300)
        args.rounds = min(args.rounds, 2)
        args.eval_worlds = min(args.eval_worlds, 2)
        args.horizon = min(args.horizon, 4)
        args.beam_width = min(args.beam_width, 16)
    tax_kwargs = dict(
        precision_target=0.9,
        min_support=20,
        max_features=6,
        ridge=1e-6,
        auto_split=True,
        abstract_parents=True,
        refit_full=True,
    )
    report = {
        "task": args.task,
        "frames": int(args.frames),
        "rounds": int(args.rounds),
        "cap": int(args.cap),
        "lag": int(args.lag),
        "horizon": int(args.horizon),
        "beam_width": int(args.beam_width),
        "eval_worlds": int(args.eval_worlds),
        "train_seeds": int(args.train_seeds),
        "runs": [],
        "summary": {},
    }
    train_seeds = [
        int(args.seed) + offset for offset in range(max(int(args.train_seeds), 1))
    ]
    jobs = [
        dict(
            task=args.task,
            arm=arm,
            train_seed=train_seed,
            frames=args.frames,
            rounds=args.rounds,
            cap=args.cap,
            lag=args.lag,
            horizon=args.horizon,
            beam_width=args.beam_width,
            eval_worlds=args.eval_worlds,
            eval_seed_base=args.eval_seed_base,
            tax_kwargs=tax_kwargs,
        )
        for train_seed in train_seeds
        for arm in ("baseline", "taxonomy")
    ]
    workers = max(1, min(int(args.workers), len(jobs)))
    report["workers"] = workers

    def _record(metrics: dict) -> None:
        report["runs"].append(metrics)
        print(
            "seed=%d %s: mean_steps=%.1f success=%.3f pain=%.3f timeout=%.3f"
            % (
                metrics["train_seed"],
                metrics["arm"],
                metrics["mean_steps"],
                metrics["success_rate"],
                metrics["pain_rate"],
                metrics["timeout_rate"],
            )
        )
        if metrics["arm"] == "taxonomy":
            diag = metrics["taxonomy"]
            print(
                "  taxonomy: nodes=%d total_edges=%d retained=%d weighted=%.4f"
                % (
                    diag["nodes"],
                    diag["total_edges"],
                    diag["retained_edges"],
                    diag["weighted_precision"],
                )
            )

    if workers == 1:
        for job in jobs:
            _record(_run_job(job))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_job, job) for job in jobs]
            for future in as_completed(futures):
                _record(future.result())
    report["runs"].sort(
        key=lambda row: (int(row["train_seed"]), row["arm"] != "baseline")
    )
    for arm in ("baseline", "taxonomy"):
        rows = [row for row in report["runs"] if row["arm"] == arm]
        if not rows:
            continue
        report["summary"][arm] = {
            "runs": len(rows),
            "mean_steps": float(np.mean([row["mean_steps"] for row in rows])),
            "success_rate": float(np.mean([row["success_rate"] for row in rows])),
            "pain_rate": float(np.mean([row["pain_rate"] for row in rows])),
            "timeout_rate": float(np.mean([row["timeout_rate"] for row in rows])),
        }
        summary = report["summary"][arm]
        print(
            "summary %s: runs=%d mean_steps=%.1f success=%.3f pain=%.3f timeout=%.3f"
            % (
                arm,
                summary["runs"],
                summary["mean_steps"],
                summary["success_rate"],
                summary["pain_rate"],
                summary["timeout_rate"],
            )
        )

    baseline = {
        int(row["train_seed"]): row
        for row in report["runs"] if row["arm"] == "baseline"
    }
    taxonomy = {
        int(row["train_seed"]): row
        for row in report["runs"] if row["arm"] == "taxonomy"
    }
    paired = sorted(set(baseline) & set(taxonomy))
    if paired:
        step_deltas = [
            float(taxonomy[seed]["mean_steps"] - baseline[seed]["mean_steps"])
            for seed in paired
        ]
        pain_deltas = [
            float(taxonomy[seed]["pain_rate"] - baseline[seed]["pain_rate"])
            for seed in paired
        ]
        report["comparison"] = {
            "paired_seeds": len(paired),
            "mean_steps_delta": float(np.mean(step_deltas)),
            "taxonomy_step_wins": sum(delta > 0.0 for delta in step_deltas),
            "taxonomy_step_losses": sum(delta < 0.0 for delta in step_deltas),
            "taxonomy_step_ties": sum(delta == 0.0 for delta in step_deltas),
            "mean_pain_delta": float(np.mean(pain_deltas)),
            "taxonomy_lower_pain": sum(delta < 0.0 for delta in pain_deltas),
            "taxonomy_higher_pain": sum(delta > 0.0 for delta in pain_deltas),
        }
        comparison = report["comparison"]
        print(
            "comparison: seeds=%d step_delta=%+.1f wins/losses/ties=%d/%d/%d "
            "pain_delta=%+.3f lower/higher=%d/%d"
            % (
                comparison["paired_seeds"],
                comparison["mean_steps_delta"],
                comparison["taxonomy_step_wins"],
                comparison["taxonomy_step_losses"],
                comparison["taxonomy_step_ties"],
                comparison["mean_pain_delta"],
                comparison["taxonomy_lower_pain"],
                comparison["taxonomy_higher_pain"],
            )
        )
    path = Path(args.out) if args.out else (
        ROOT / "results" / ("state_taxonomy_closed_loop_%s.json" % args.task)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % path)


if __name__ == "__main__":
    main()
