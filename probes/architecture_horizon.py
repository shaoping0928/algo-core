"""Compare the opt-in multi-step Q planner at horizons 1/3/6.

It trains one system per task and seed with one-step lookahead. Evaluation
uses fixed models and the same held-out worlds for every horizon. The world
model supplies dopamine and the termination model supplies one-step outcomes.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    CueDelayWalk,
    LineWalk,
    PointMassGoal,
    SystemConfig,
    WindowMemory,
    build_reference_q_system,
)


def _build(task: str, horizon: int, seed: int):
    if task == "linewalk":
        config = SystemConfig(
            rounds=3, steps_per_round=300, max_episode_steps=10,
            horizon=horizon, epsilon=0.3, epsilon_decay=0.5, seed=seed,
            multi_step_planner=True,
        )
        return build_reference_q_system(
            lambda value: LineWalk(length=5, seed=value), config,
            quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
            feature_map="quadratic", replay_size=1000, lookahead=True,
            outcomes=True, termination=True,
        ), 60_000

    if task == "cuedelay":
        config = SystemConfig(
            rounds=4, steps_per_round=400, max_episode_steps=8,
            horizon=horizon, epsilon=0.3, epsilon_decay=0.5, seed=seed,
            multi_step_planner=True,
        )
        return build_reference_q_system(
            lambda value: CueDelayWalk(seed=value, delay=5), config,
            memory=WindowMemory(4, history=7), quadratic=True,
            ridge=1e-2, inner_iters=4, tau=0.3,
            feature_map="quadratic", replay_size=1500, lookahead=True,
            outcomes=True, termination=True,
        ), 65_000

    if task == "pointmass_goal":
        config = SystemConfig(
            rounds=4, steps_per_round=1200, max_episode_steps=40,
            horizon=horizon, epsilon=0.4, epsilon_decay=0.6, seed=seed,
            multi_step_planner=True,
        )
        return build_reference_q_system(
            lambda value: PointMassGoal(seed=value, cap=40), config,
            memory=WindowMemory(1, history=3), quadratic=True,
            ridge=1e-2, inner_iters=4, tau=0.3,
            feature_map="quadratic", replay_size=2400, lookahead=True,
            outcomes=True, termination=True,
        ), 70_000

    raise ValueError("unknown task: %s" % task)


def screen(
    tasks, horizons, seeds: int, worlds: int,
) -> dict:
    report = {
        "seeds": int(seeds),
        "worlds": int(worlds),
        "horizons": [int(item) for item in horizons],
        "training_horizon": 1,
        "outcomes": True,
        "termination": True,
        "tasks": {},
    }
    for task in tasks:
        task_rows = {str(horizon): {"rows": []} for horizon in horizons}
        for seed in range(int(seeds)):
            system, seed_base = _build(task, 1, seed)
            with contextlib.redirect_stdout(io.StringIO()):
                system.run()
            for horizon in horizons:
                system.planner.horizon = int(horizon)
                metrics = system.evaluate(
                    worlds=int(worlds),
                    seed_base=seed_base + seed * int(worlds),
                )
                task_rows[str(horizon)]["rows"].append({
                    "training_seed": seed,
                    "success_rate": float(metrics["success_rate"]),
                    "pain_rate": float(metrics["pain_rate"]),
                    "mean_return": float(metrics["mean_return"]),
                })
                print(
                    "task=%s horizon=%d seed=%d success=%.3f"
                    % (task, horizon, seed, metrics["success_rate"]),
                    flush=True,
                )
        for values in task_rows.values():
            rows = values["rows"]
            values.update({
                "mean_success_rate": float(np.mean([
                    row["success_rate"] for row in rows
                ])),
                "mean_pain_rate": float(np.mean([
                    row["pain_rate"] for row in rows
                ])),
                "mean_return": float(np.mean([
                    row["mean_return"] for row in rows
                ])),
            })
        report["tasks"][task] = task_rows
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks", default="linewalk,cuedelay,pointmass_goal",
    )
    parser.add_argument("--horizons", default="1,3,6")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument(
        "--output", type=Path,
        default=_ROOT / "results" / "architecture_horizon_screen.json",
    )
    args = parser.parse_args()
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    horizons = [
        int(item) for item in args.horizons.split(",") if item.strip()
    ]
    if not horizons or min(horizons) < 1:
        parser.error("--horizons must contain positive integers")
    report = screen(tasks, horizons, args.seeds, args.worlds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for task, values in report["tasks"].items():
        summary = " ".join(
            "h%s=%.3f" % (
                horizon, values[horizon]["mean_success_rate"],
            )
            for horizon in map(str, horizons)
        )
        print("%s %s" % (task, summary))
    print("report=%s" % args.output)


if __name__ == "__main__":
    main()
