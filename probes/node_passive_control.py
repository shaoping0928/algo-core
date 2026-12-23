"""Paired 2x2 control experiment for passive inputs and association spread.

Run python -B -m probes.node_passive_control with single-threaded BLAS.
Each process trains all four arms from scratch for its task/seed. Operations
and links are frozen counters, while timings include both training and eval.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from math import fsum
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

from core.arch import NodeReasoning, NodeReasoningConfig
from core.arch.passive_inputs import select_entry_cue
from probes import node_reasoning_control as control
from probes.node_sensing_control import GROUPS


ARMS = {"counts": (False, False), "inputs": (True, False),
        "spread": (False, True), "both": (True, True)}
COUNTERS = ("changed", "operations", "reads", "first_reads", "empty_reads",
            "passive_frames", "passive_links", "passive_excitations", "passive_inhibitions")


def config(arm):
    passive, spread = ARMS[arm]
    return NodeReasoningConfig(internal_sensing="adaptive", sequence_exploration=True,
                               passive_inputs=passive, association_spread=spread)


def train(task, seed, arm):
    # Observe the deployed vector before any internal operations. Comparing
    # its aggregate MSE alone would miss swapped or cancelling differences.
    forecasts = []
    screens = []
    issue = NodeReasoning.issue

    def record(self, tree, episode, current, action, baseline, **kwargs):
        if not kwargs.get("learn", False):
            forecasts.append((episode, action, tuple(baseline)))
        return issue(self, tree, episode, current, action, baseline, **kwargs)

    def screen(rows, split):
        cue = select_entry_cue(rows, split)
        windows = []
        for window in (rows[:split], rows[split:]):
            eligible = [y for x, y in window if x.get("entry.history", 1.)]
            windows.append(dict(available=len(eligible), helpful=sum(eligible)))
        screens.append(dict(windows=windows, cue=asdict(cue) if cue else None))
        return cue

    with patch.object(NodeReasoning, "issue", record), patch(
            "core.arch.node_reasoning.select_entry_cue", screen):
        cpu, wall = process_time(), perf_counter()
        system, rounds, steps, metrics = control.train(task, seed, config(arm))
        elapsed = dict(cpu_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall)
    scores = metrics.pop("node_reasoning")
    n = sum(metrics["world_steps"])
    if not n or scores["predictions"] != n or len(forecasts) < n:
        raise AssertionError((task, seed, arm, "incomplete evaluation coverage"))
    # The final evaluation follows any checks made inside system.run().
    facts = dict(training_frames=tuple(system.experience_tree.frames),
                 training_metrics=rounds, issued=system.node_reasoning.clock,
                 evaluation_trace=steps, evaluation_metrics=metrics,
                 deployed_forecasts=forecasts[-n:], world_mse=scores["baseline_mse"])
    active = {i: dict(expression=str(s.proposal.expression), cue=asdict(s.cue) if s.cue else None)
              for i, s in system.node_reasoning.studies.items() if s.policy is not None}
    return facts, dict(**scores, **elapsed, active=active, screens=screens)


def paired(job):
    task, seed, start = job
    # Rotate the first arm so that startup costs do not always affect counts.
    names = list(ARMS)
    scores = {}
    reference = None
    for name in names[start:] + names[:start]:
        facts, scores[name] = train(task, seed, name)
        if reference is None:
            reference = facts
        else:
            for key in reference:
                if reference[key] != facts[key]:
                    raise AssertionError((task, seed, names[start], name, key))
    return dict(task=task, seed=seed, arms=scores, checks=dict.fromkeys(reference, True),
                training_frames=len(reference["training_frames"]), issued=reference["issued"])


def summary(runs):
    rows = [r["arms"] for r in runs]
    n = sum(row["counts"]["predictions"] for row in rows)
    report = {}
    for arm in ARMS:
        totals = {k: sum(row[arm][k] for row in rows) for k in COUNTERS}
        for k in ("cpu_seconds", "wall_seconds"):
            totals[k] = fsum(row[arm][k] for row in rows)
        for k in ("mse", "baseline_mse"):
            totals[k] = fsum(row[arm]["predictions"] * row[arm][k] for row in rows) / n
        gains = [row["counts"]["mse"] - row[arm]["mse"] for row in rows]
        rules = [s for row in rows for s in row[arm]["active"].values()]
        screens = [s for row in rows for s in row[arm].get("screens", ())]
        flat = sum(any(w["helpful"] in (0, w["available"]) for w in s["windows"])
                   for s in screens)
        totals.update(predictions=n, operations_per_frame=totals["operations"]/n,
                      active_rules=len(rules), with_cue=sum(s["cue"] is not None for s in rules),
                      screens=len(screens), constant_window=flat,
                      passed=sum(s["cue"] is not None for s in screens),
                      improved_seeds=sum(g > 0 for g in gains),
                      worsened_seeds=sum(g < 0 for g in gains))
        report[arm] = totals
        totals["mse_gain"] = report["counts"]["mse"] - totals["mse"]
        totals["operations_saved"] = report["counts"]["operations"] - totals["operations"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    seeds = [s for group in GROUPS.values() for s in group]
    jobs = [(t, s, i % len(ARMS)) for t in control.TASKS for i, s in enumerate(seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pairs = list(pool.map(paired, jobs))
    report = dict(training=control.TRAIN, search=control.SEARCH,
                  configs={a: asdict(config(a)) for a in ARMS},
                  eval_seed_offset=control.OFFSET, eval_worlds=control.WORLDS,
                  workers=args.workers, groups={}, overall={})
    for task in control.TASKS:
        runs = [r for r in pairs if r["task"] == task]
        report["overall"][task] = summary(runs)
        for label, ids in GROUPS.items():
            group = [r for r in runs if r["seed"] in ids]
            report["groups"].setdefault(label, {})[task] = dict(runs=group, summary=summary(group))
        for name, scores in report["overall"][task].items():
            print(task, name, scores, flush=True)
    path = Path("results/learning_trace/node_passive_control.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
