"""Frozen search cost of filling exact cutoff ties versus a wider fixed beam."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from probes.operation_monitor_probe import paired
from probes.path_value_probe import evaluate
from probes.world_rule_probe import TASKS, train


def run(job):
    task, seed, worlds, trees = job
    system = train(task, seed, True, value_trees=trees)[0]
    planner, world = system.planner, system.world
    predict = world.predict_batch
    start = 1_000_000 + seed * 10_000
    extra = len(system.policy.action_space)
    width = planner.beam_width
    arms = {}

    def measured(states, *args, **kwargs):
        nonlocal expanded
        expanded += len(states)
        return predict(states, *args, **kwargs)

    for arm, fixed, reserve in (("base", width, 0), ("ties", width, extra),
                                ("wide", width + extra, 0)):
        expanded = 0
        with patch.object(planner, "beam_width", fixed), patch.object(world, "predict_batch", measured):
            result = evaluate(system, worlds, start, reserve=reserve)
        if not expanded:
            raise RuntimeError("expected batched predictions")
        arms[arm] = dict(expanded=expanded, **result)
    return dict(task=task.__name__, seed=seed, trees=trees, arms=arms)


def summarize(rows):
    result = {}
    for arm in ("base", "ties", "wide"):
        group = [r["arms"][arm] for r in rows]
        result[arm] = dict(net=float(np.mean([g["net"] for g in group])),
                           per_decision=sum(g["expanded"] for g in group) / sum(g["decisions"] for g in group))
    for ref in ("base", "wide"):
        result["ties_vs_" + ref] = paired([r["arms"]["ties"]["net"] - r["arms"][ref]["net"] for r in rows])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1401, 1601, 10)))
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--out", type=Path, default=Path("results/feedback_integrity/reserve_budget.json"))
    args = parser.parse_args()
    if min(args.jobs, args.worlds) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("positive job and world counts and unique seeds required")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, product(TASKS, args.seeds, [args.worlds], [4, 32])))
    summary = {f"{t.__name__}_{n}": summarize([r for r in rows if r["task"] == t.__name__ and r["trees"] == n])
               for t in TASKS for n in (4, 32)}
    print(json.dumps(summary, indent=2, allow_nan=False))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(dict(worlds=args.worlds, summary=summary, rows=rows),
                                   indent=2, allow_nan=False), encoding="utf8")
