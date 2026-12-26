"""Matched stationary and A -> B -> A tests without task labels or switch cues."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing.v4 import ActivityConfig, UnifiedSelfGrowingAgent  # noqa: E402
from core.self_growing.v4.fit_history import select_fit_history  # noqa: E402
from probes.self_growing.v4_capability_return import _data, _phase  # noqa: E402

ARMS = {
    "full_history": {},
    "adaptive": {"adaptive_history": True},
    "growth": {"independent_growth": True},
    "growth_adaptive": {"independent_growth": True, "adaptive_history": True},
}


def _observe(agent, train, test, prior=()):
    # Read-only diagnostic every step, including steps on which no edit runs.
    # Counts include hypothetical cuts in the two arms with the selector off.
    # Never pass time, these cuts or the task identity to the agent.
    cuts = {}

    def stream():
        for t, sample in enumerate(train, 1):
            yield sample
            history = agent.graph.history
            chosen = select_fit_history(history, "y")
            if len(chosen) < len(history):
                cuts.setdefault(str(t + 1 - len(chosen)), t)

    result = _phase(agent, stream(), test, prior)
    result["inferred_start_to_first_detection"] = cuts
    return result


def run(spec):
    seed, arm = spec
    cols = np.random.default_rng(seed + 11_000).permutation(6).tolist()
    data = {name: (_data(seed + k * 1000, cols, 170, task),
                   _data(seed + (k + 10) * 1000, cols, 128, task))
            for name, task, k in (("initial", "A", 21), ("switch", "B", 22), ("return", "A", 23))}
    rng = np.random.default_rng(seed + 77_000)
    noise = list(zip(rng.uniform(-1.5, 1.5, (298, 6)), rng.standard_normal(298).tolist()))

    def new():
        return UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), seed=seed,
                                       activity_config=ActivityConfig(**ARMS[arm]))

    agent = new()
    first = _observe(agent, *data["initial"])
    prior = {k.split("+")[0] for k in first["held"]["sources"]} & set(first["active"])
    return {
        "initial": first,
        "switch": _observe(agent, *data["switch"], prior),
        "return": _observe(agent, *data["return"], prior),
        "noise": _observe(new(), noise[:170], noise[170:]),
    }


def summarize(rows):
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for phase in ("initial", "switch", "return", "noise"):
            group = [r[arm][phase] for r in rows]
            starts = [r["first10_start"] for r in group if r["first10_start"] is not None]
            detections = [r["inferred_start_to_first_detection"] for r in group]
            result[arm][phase] = {
                "reached": len(starts), "first10_start": mean(starts) if starts else None,
                "held_solved": sum(r["held"]["mae"] < .05 for r in group),
                "held_mae": mean(r["held"]["mae"] for r in group),
                "cost": mean(r["total_cost"] for r in group),
                "old_hits": sum(r["prior_final_hits"] for r in group),
                "detected": sum(map(bool, detections)),
                "located_exactly": sum("1" in x for x in detections),
                "promotions": sum(e["action"] == "promoted" for r in group for e in r["events"]),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(211, 219)))
    parser.add_argument("--output", type=Path, default=ROOT / "results/self_growing/capability/fit_history.json")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        reports = pool.map(run, ((s, arm) for s in args.seeds for arm in ARMS))
        rows = [dict(seed=s, **{arm: next(reports) for arm in ARMS}) for s in args.seeds]
    summary = summarize(rows)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2, allow_nan=False),
                           encoding="utf-8")
    print(json.dumps(summary, indent=2))
