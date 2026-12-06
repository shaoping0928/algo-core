"""Coarse-window forecast against one-step value, on held-out episodes.

The demand is opened from training windows only. Holdout episodes are scored
with the same candidates and the same budget for local value, one-step
lookahead, and the carried demand.
"""

import json
from pathlib import Path

from core.arch.stage_feedback import WiringBelief
from core.arch.stage_horizon import (
    Choice,
    LayerSpec,
    compare_policies,
    demand_from_windows,
    forecast_accuracy,
    roll,
    separating_instant,
)


ALIGN, NOISE = 1, 2
INSTANTS = (ALIGN, NOISE)
CROSSING = 5


def window(kind):
    aligns = (1.0, 1.0, 1.0, 0.0) if kind == "cross" else (0.0, 0.0, 0.0, 0.0)
    return tuple(zip(aligns, (0.0, 1.0, 0.0, 1.0)))


def choices(include_factor):
    return (
        Choice(0, 1.0, 0.8, (NOISE,), 0.0),
        Choice(1, 0.2, 0.3, (ALIGN,) if include_factor else (NOISE,), 1.0 if include_factor else 0.0),
    )


def episode():
    return tuple(choices(index == 2) for index in range(4))


def main():
    kinds = tuple(kind for kind in ("cross", "fail") for _ in range(8))
    train = tuple(window(kind) for kind in kinds)
    holdout_windows = tuple(window(kind) for kind in kinds)
    spec = LayerSpec(1, 4, 4)
    demand = demand_from_windows(train, kinds, INSTANTS, spec, CROSSING, 1.0)
    report = compare_policies(tuple(episode() for _ in range(8)), demand)
    one = roll(episode(), demand, WiringBelief(), "demand")
    body = {
        "short_accuracy": forecast_accuracy(train, kinds, holdout_windows, kinds, 1),
        "coarse_accuracy": forecast_accuracy(train, kinds, holdout_windows, kinds, 4),
        "separating_instant": separating_instant(train, kinds, INSTANTS, 4),
        "short_instant": separating_instant(train, kinds, INSTANTS, 1),
        "actions": list(one.actions),
        "reranked": list(one.reranked),
        "local_return": report.local_return,
        "lookahead_return": report.lookahead_return,
        "demand_return": report.demand_return,
        "demand_reached": report.demand_reached,
    }
    path = Path("results") / "architecture_stage_horizon.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    print(json.dumps(body, indent=2))


if __name__ == "__main__":
    main()
