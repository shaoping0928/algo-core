"""Held-out stage cuts, summary transition scores, and demand expansion.

A signal is kept only when the state changes at its edge on both splits.
The next stage is predicted from the summary, from the stage name, and from
summaries whose next-stage labels have been rotated. Child instants are read
only for a named demand.
"""

import json
from pathlib import Path

from core.arch.stage_memory import (
    StageStep,
    Trajectory,
    build_memory,
    predict_transitions,
)


HEIGHT, ALIGN, HAZARD = 0, 1, 2
INSTANTS = (HEIGHT, ALIGN, HAZARD)


def step(height, align, hazard, signals):
    return StageStep(
        ((HEIGHT, height), (ALIGN, align), (HAZARD, hazard)),
        tuple(signals),
    )


def episode(kind):
    if kind == "fail":
        drift = (0.2, 0.0, 0.0)
        later = (0.2, 0.0, 1.0)
    else:
        drift = (0.8, 1.0, 0.0)
        later = (0.8, 1.0, 1.0)
    steps = [step(0.5, 0.5, 0.5, ())]
    steps.extend(step(*drift, ("drift",)) for _ in range(4))
    steps[2] = step(*drift, ("drift", "tag"))
    steps.extend(step(*later, (kind,)) for _ in range(2))
    return Trajectory(tuple(steps))


def main():
    kinds = tuple(kind for kind in ("fail", "cross") for _ in range(8))
    train = tuple(episode(kind) for kind in kinds)
    holdout = tuple(episode(kind) for kind in kinds)
    report = predict_transitions(train, holdout, INSTANTS)
    admitted = {
        cut.key_signal: cut.holdout_separation
        for cut in report.cuts
        if cut.admitted
    }
    memory = build_memory((episode("cross"),), admitted, INSTANTS)
    report_body = {
        "cuts": [
            {
                "signal": cut.key_signal,
                "train_separation": cut.train_separation,
                "holdout_separation": cut.holdout_separation,
                "admitted": cut.admitted,
            }
            for cut in report.cuts
        ],
        "summary_accuracy": report.summary_accuracy,
        "name_accuracy": report.name_accuracy,
        "shuffled_accuracy": report.shuffled_accuracy,
        "train_count": report.train_count,
        "holdout_count": report.holdout_count,
        "closed": {
            "stage": memory.read(0).key_signal,
            "summary": memory.read(0).summary,
            "expanded": memory.read(0).expanded,
        },
        "align_demand": {
            "expanded": memory.read(0, (ALIGN,)).expanded,
        },
    }
    path = Path("results") / "architecture_stage_memory.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report_body, indent=2), encoding="utf-8")
    print(json.dumps(report_body, indent=2))


if __name__ == "__main__":
    main()
