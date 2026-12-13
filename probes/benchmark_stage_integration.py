"""Paired stage benchmarks. Use the same jobs and evaluator for both revisions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from pathlib import Path
import argparse
import json

from probes.architecture_learning_trace import run


def benchmark(job):
    directory, task, seed, hold_last_stage, rule_memory, partition_memory, joint = job
    out = directory / str(seed)
    run((task, seed, 0), worlds=5, directory=out, hold_last_stage=hold_last_stage,
        rule_memory=rule_memory, partition_memory=partition_memory, joint=joint)
    trace = json.loads((out / task / "trace.json").read_text(encoding="utf8"))
    metrics = trace["evaluation"]["metrics"]
    return dict(task=task, seed=seed, steps=metrics["mean_steps"],
                error=metrics["mean_prediction_error"], returns=metrics["world_returns"],
                train_changes=sum(not r["evaluation"] for r in trace["changes"]),
                eval_changes=sum(r["evaluation"] for r in trace["changes"]),
                failures=sum(r["failures"] for r in trace["rounds"]))


def summarize(root):
    rows = json.loads((root / "summary.json").read_text(encoding="utf8"))
    groups = {}
    for task in sorted({r["task"] for r in rows}):
        items = [r for r in rows if r["task"] == task]
        gates = Counter()
        worlds = {}
        executed = pairs = reached = 0
        for r in items:
            directory = root / str(r["seed"]) / task
            trace = json.loads((directory / "trace.json").read_text(encoding="utf8"))
            memory = json.loads((directory / "memory.json").read_text(encoding="utf8"))
            ev = trace["evaluation"]
            gates.update(ev["gates"])
            for i, ret in enumerate(r["returns"]):
                key = (r["seed"], ev["world"] + i)
                assert key not in worlds
                worlds[key] = ret
            for change in trace["changes"]:
                if not change["evaluation"]:
                    executed += int(memory["frames"][change["index"]]["action"] == change["choice"])
            for epoch in trace["rounds"]:
                pairs += sum(bool(rule.get("extra")) for rule in epoch["exit_conditions"])
            for passage in memory["passages"]:
                record = passage.get("settlement")
                if record and record.get("pre_exit") and record["reason"] == "commit":
                    reached += int(record["target"] == passage["target"])
        groups[task] = dict(steps=mean(r["steps"] for r in items),
                            mean_seed_prediction_error=mean(r["error"] for r in items),
                            train_changes=sum(r["train_changes"] for r in items),
                            train_executed_changes=executed,
                            eval_changes=sum(r["eval_changes"] for r in items),
                            eval_gates=dict(gates), conditional_reached=reached,
                            conjunctions_across_fits=pairs, worlds=worlds)
    return groups


def compare(base, updated):
    left, right = summarize(base), summarize(updated)
    assert left.keys() == right.keys()
    report = {}
    for task in left:
        prior, current = left[task].pop("worlds"), right[task].pop("worlds")
        assert prior.keys() == current.keys()
        delta = [current[w] - prior[w] for w in prior]
        report[task] = dict(base=left[task], updated=right[task], mean_return_delta=mean(delta),
                            wins=sum(x > 0 for x in delta), ties=delta.count(0),
                            losses=sum(x < 0 for x in delta))
    (updated / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--compare-only", type=Path, metavar="BASE")
    parser.add_argument("--hold-last-stage", action="store_true",
                        help="Skip only the final stage refit, preserving its last collected credit.")
    parser.add_argument("--rule-memory", action="store_true",
                        help="Compare frozen stage rules on the following collection.")
    parser.add_argument("--partition-memory", action="store_true",
                        help="Compare stage partitions on new real episodes before switching.")
    parser.add_argument("--joint", action="store_true",
                        help="Enable compatible learning mechanisms and audit their use.")
    args = parser.parse_args()
    if args.joint and args.hold_last_stage:
        parser.error("--joint requires every stage refit")
    if args.compare_only:
        print(json.dumps(compare(args.compare_only, args.out), indent=2))
        raise SystemExit
    jobs = [(args.out, task, seed, args.hold_last_stage, args.rule_memory, args.partition_memory, args.joint) for task, seeds in (
        ("flappy", (1507, 71, 2701)), ("cartpole_lag2", (301, 11, 2001)),
        ("pendulum", (903, 41, 2401))) for seed in seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(benchmark, jobs))
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    for row in rows:
        print(row, flush=True)
