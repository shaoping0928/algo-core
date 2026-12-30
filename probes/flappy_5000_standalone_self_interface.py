"""Flappy 5000-frame test through the new self_interface standalone runtime.

No V2 ``core.arch.System``, no ``System.fit``, no ``collect_round`` and no
``evaluate`` host loop are used.  The environment is only the real legacy
Flappy world; learning uses ``core.self_interface.standalone``.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from core.legacy.env.flappy import Flappy
from core.self_interface.standalone import (
    OnlineFlappyController,
    SelfInterfaceRuntime,
)

ROOT = Path(__file__).resolve().parents[1]
CAP = 500
TRAIN_FRAMES = 5000
EVAL_SEEDS = tuple(range(9100, 9108))


def main():
    started = time.perf_counter()
    runtime = SelfInterfaceRuntime()
    controller = OnlineFlappyController(
        obs_dim=6, action_space=(0, 1), epochs=16, seed=0,
    )
    train_env = Flappy(seed=0, max_t=CAP)
    training = controller.train(
        train_env,
        total_frames=TRAIN_FRAMES,
        runtime=runtime,
        fit_every=500,
        max_episode_steps=CAP,
        seed=0,
    )
    rows = training.pop("episode_rows")
    actions = Counter()
    # Reconstruct action counts from the actual training episodes via replay
    # records is not needed; report feedback sums from the collected rows.
    training["pain_frames"] = int(sum(1 for row in rows if row["pain"] > 0.5))
    training["dopamine_sum"] = float(sum(row["dopamine"] for row in rows))
    training["reward_sum"] = float(sum(row["reward"] for row in rows))
    training.pop("episode_rows", None)
    evaluation = controller.evaluate(
        lambda seed: Flappy(seed=seed, max_t=CAP),
        seeds=EVAL_SEEDS,
        max_steps=CAP,
    )
    replay_result = None
    if len(runtime.interface.replay):
        shadow = runtime.interface.evaluation_shadow()
        replay = runtime.interface.replay.replay(shadow)
        replay_result = {
            "steps": int(replay.steps),
            "begin_reports": len(replay.begin_reports),
            "settle_reports": len(replay.settle_reports),
            "end_reports": len(replay.end_reports),
            "shadow_clock": int(shadow.clock),
        }
    report = {
        "source": "core.self_interface.standalone",
        "protocol": {
            "task": "Flappy",
            "cap": CAP,
            "train_frames": TRAIN_FRAMES,
            "seed": 0,
            "eval_seeds": list(EVAL_SEEDS),
            "fit_every": 500,
            "legacy_host": False,
            "v2_system_fit": False,
        },
        "training": training,
        "runtime": runtime.summary(),
        "model_updates": controller.learn_updates,
        "evaluation": evaluation,
        "replay": replay_result,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    path = Path("results/self_interface/flappy_5000_standalone.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "training": {
            key: training[key]
            for key in ("frames", "episodes", "pain_frames", "dopamine_sum")
        },
        "runtime": runtime.summary(),
        "model_updates": controller.learn_updates,
        "evaluation": {
            key: evaluation[key]
            for key in (
                "worlds", "mean_steps", "median_steps", "max_steps",
                "mean_passed", "max_passed",
            )
        },
        "evaluation_rows": evaluation["rows"],
        "replay": replay_result,
        "elapsed_seconds": report["elapsed_seconds"],
        "report": str(path),
    }, indent=2))
    return report


if __name__ == "__main__":
    main()
