"""Compare frozen count-only and content-aware node policies on paired worlds.

Run python -B -m probes.node_sensing_control with single-threaded BLAS.
Each changed count refers to the same deployed world prediction. Positive
gain is lower MSE with internal sensing. Both policies stay in shadow.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from math import fsum
from pathlib import Path

from core.arch import NodeReasoningConfig
from probes import node_reasoning_control as control


GROUPS = {**control.GROUPS, "held": (40101, 40201, 40301, 40401)}


def pair(job):
    task, seed, config = job
    base, rounds, steps, metrics = control.train(task, seed, NodeReasoningConfig())
    sensed, other_rounds, other_steps, result = control.train(task, seed, config)
    counts, content = metrics.pop("node_reasoning"), result.pop("node_reasoning")
    checks = dict(training_frames=base.experience_tree.frames == sensed.experience_tree.frames,
                  training_metrics=rounds == other_rounds, evaluation_trace=steps == other_steps,
                  evaluation_metrics=metrics == result, issued=base.node_reasoning.clock == sensed.node_reasoning.clock,
                  full_coverage=counts["predictions"] == content["predictions"] == sum(result["world_steps"]),
                  world_mse=counts["baseline_mse"] == content["baseline_mse"])
    if not all(checks.values()):
        raise AssertionError((task, seed, checks))

    def active(system):
        return {i: str(s.proposal.expression) for i, s in system.node_reasoning.studies.items()
                if s.policy is not None}

    return dict(task=task, seed=seed, checks=checks, issued=base.node_reasoning.clock,
                selected={i: s.selected for i, s in sensed.node_reasoning.studies.items()
                          if s.policy is not None},
                counts=counts, content=content, gain=counts["mse"] - content["mse"],
                active_counts=active(base), active_content=active(sensed))


def summary(runs):
    n = sum(r["counts"]["predictions"] for r in runs)
    counts, content = (fsum(r[k]["predictions"] * r[k]["mse"] for r in runs) / n
                       for k in ("counts", "content"))
    return dict(predictions=n, counts_mse=counts, content_mse=content, gain=counts-content,
                relative_gain=(counts-content)/counts if counts else None,
                counts_changed=sum(r["counts"]["changed"] for r in runs),
                content_changed=sum(r["content"]["changed"] for r in runs),
                improved_seeds=sum(r["gain"] > 0 for r in runs),
                worsened_seeds=sum(r["gain"] < 0 for r in runs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("off", "full", "adaptive"), default="adaptive")
    parser.add_argument("--sequence", action="store_true", help="use path exploration in the trial arm")
    args = parser.parse_args()
    config = NodeReasoningConfig(internal_sensing=args.mode, sequence_exploration=args.sequence)
    jobs = [(t, s, config) for seeds in GROUPS.values() for t in control.TASKS for s in seeds]
    with ProcessPoolExecutor(max_workers=6) as pool:
        pairs = list(pool.map(pair, jobs))
    report = dict(training=control.TRAIN, search=control.SEARCH,
                  counts=asdict(NodeReasoningConfig()), content=asdict(config),
                  eval_seed_offset=control.OFFSET, eval_worlds=control.WORLDS, groups={})
    for label, seeds in GROUPS.items():
        group = report["groups"][label] = {}
        for task in control.TASKS:
            runs = [r for r in pairs if r["task"] == task and r["seed"] in seeds]
            group[task] = dict(runs=runs, summary=summary(runs))
            print(label, task, group[task]["summary"])
    suffix = args.mode + ("_sequence" if args.sequence else "")
    output = Path(f"results/learning_trace/node_sensing_control_{suffix}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
