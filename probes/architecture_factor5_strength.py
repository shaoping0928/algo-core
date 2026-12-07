"""Sweep the influence strength of the joint-selected factor 5."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_factor_choice_experiment import (
    SEEDS,
    _candidate_stats,
    _clear,
    _install,
    _train_learner,
)
from probes.architecture_flappy_compare import play

STRENGTHS = (2.0, 1.0, 0.5, 0.25)


def _evaluate(system, bridge, stats, stage_value):
    _clear(bridge)
    _install(bridge, stats, stage_value=stage_value)
    bridge.observe_step = lambda *args, **kwargs: None
    system.planner.stage_bonus_weight = 0.05
    calls = [0, 0, 0.0]
    original = bridge.stage_bonus

    def counted(states):
        out = original(states)
        calls[0] += 1
        calls[1] += int(np.any(out > 0.0))
        calls[2] += float(np.sum(out))
        return out

    bridge.stage_bonus = counted
    decisions0 = system.planner.stage_decisions
    changes0 = system.planner.stage_changes
    evals = [play(system, seed * 10000) for seed in SEEDS]
    decisions = system.planner.stage_decisions - decisions0
    changes = system.planner.stage_changes - changes0
    bridge.stage_bonus = original
    frames = [int(row["frames"]) for row in evals]
    return {
        "stage_value": float(stage_value),
        "mean_frames": float(np.mean(frames)),
        "median_frames": float(np.median(frames)),
        "capped": int(sum(row["alive"] for row in evals)),
        "frames": frames,
        "bonus_nonzero_rate": (
            float(calls[1]) / float(calls[0]) if calls[0] else 0.0
        ),
        "bonus_sum": float(calls[2]),
        "stage_decisions": int(decisions),
        "stage_changes": int(changes),
        "stage_change_rate": (
            float(changes) / float(decisions) if decisions else 0.0
        ),
    }


def main():
    system, bridge, replay = _train_learner()
    candidates = [
        _candidate_stats(bridge, replay, col)
        for col in range(int(bridge._obs_dim))
    ]
    positive = [item for item in candidates if item["survival_lift"] > 0.0]
    joint = max(positive, key=lambda item: item["joint_score"])
    print("joint_factor=%s" % joint["factor_id"], flush=True)
    results = []
    for stage_value in STRENGTHS:
        result = _evaluate(system, bridge, joint, stage_value)
        results.append(result)
        print(
            "stage_value=%.2f mean=%.1f capped=%d frames=%s "
            "bonus_rate=%.3f changes=%.3f"
            % (
                stage_value, result["mean_frames"], result["capped"],
                result["frames"], result["bonus_nonzero_rate"],
                result["stage_change_rate"],
            ),
            flush=True,
        )
    out = ROOT / "results" / "factor5_strength.json"
    out.write_text(json.dumps({
        "joint_factor": joint,
        "results": results,
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
