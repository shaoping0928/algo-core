"""Matched-budget exploration and training-only ablations on real rollouts."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from probes.benchmark_stage_entry import JOBS, REPLICATION
from probes.report_stage_entry import load, first_fork


def executed(run):
    costs = []
    counts = []
    start = 0
    for block in run["rounds"]:
        actions = block["actions"]
        steps = [c["index"] for c in block.get("changes", [])]
        assert steps == sorted(set(steps))
        assert all(start <= i < start+len(actions) for i in steps)
        changes = [c for c in block.get("changes", []) if actions[c["index"]-start] == c["after"]]
        counts.append(len(changes))
        costs.extend(c["cost_gap"] for c in changes)
        start += len(actions)
    assert start == 6000 and len(counts) == 12
    return counts, costs


def read_seed(root, task, seed, modes):
    runs = {m: load(root, m, task, seed) for m in modes}
    assert len({r["world"] for r in runs.values()}) == 1
    reference, _ = executed(runs["all"])
    if "train_only" in runs:
        assert [b["actions"] for b in runs["all"]["rounds"]] == [
            b["actions"] for b in runs["train_only"]["rounds"]]
        assert not runs["train_only"]["evaluation"]["changes"]
    result = dict(seed=seed, world=runs["base"]["world"], modes={})
    for m, r in runs.items():
        counts, costs = executed(r)
        evaluation = r["evaluation"]
        assert len(evaluation["world_returns"]) == 5
        if m in ("random", "random2"):
            assert counts == reference and not evaluation["changes"]
        train = sum((Counter(b.get("stats", {})) for b in r["rounds"]), Counter())
        if m == "explore":
            assert not evaluation["updates"]
            assert not evaluation["stats"].get("exploration_distinct")
            updates = [u["index"] for b in r["rounds"] for u in b["updates"]]
            assert updates == sorted(set(updates))
            assert all(sum(c["visits"]) == c["count"] for b in r["rounds"]
                       for c in b["credit"].values())
            result["first_difference_vs_adaptive"] = first_fork(runs["adaptive"], r)
        result["modes"][m] = dict(steps=evaluation["mean_steps"], returns=evaluation["world_returns"],
                                  failures=sum(b["failures"] for b in r["rounds"]),
                                  per_round=counts, costs=costs, usage=train,
                                  eval_changes=len(evaluation.get("changes", [])))
    return result


def summarize(rows, mode):
    data = [r["modes"][mode] for r in rows]
    costs = [x for d in data for x in d["costs"]]
    return dict(steps=mean(d["steps"] for d in data),
                mean_return=mean(y for d in data for y in d["returns"]),
                failures=sum(d["failures"] for d in data),
                train_changes=len(costs), median_gap=median(costs) if costs else None,
                eval_changes=sum(d["eval_changes"] for d in data),
                explore_changes=sum(d["usage"].get("exploration_changes", 0) for d in data))


def paired(rows, left, right):
    delta = [[a-b for a, b in zip(r["modes"][left]["returns"], r["modes"][right]["returns"])]
             for r in rows]
    def wtl(values):
        return [sum(x > 0 for x in values), values.count(0), sum(x < 0 for x in values)]
    return dict(gain=mean(map(mean, delta)), seed_wtl=wtl(list(map(mean, delta))),
                world_wtl=wtl([v for group in delta for v in group]))


def report(live, repeat):
    results = {}
    for task in sorted({t for t, _ in JOBS}):
        modes = ["base", "all", "adaptive", "explore"]
        pairs = [("explore", m) for m in modes[:-1]]
        if task == "cartpole_lag2":
            modes += ["train_only", "random", "random2"]
            pairs += [("train_only", m) for m in ("base", "random", "random2")]
            pairs.append(("all", "train_only"))
        rows = [read_seed(root, t, seed, modes) for root, jobs in ((live, JOBS), (repeat, REPLICATION))
                for t, seed in jobs if t == task]
        summary = {m: summarize(rows, m) for m in modes}
        comparisons = {a+"-"+b: paired(rows, a, b) for a, b in pairs}
        results[task] = dict(summary=summary, comparisons=comparisons, seeds=rows)
        print(task, {k: round(v["steps"], 2) for k, v in summary.items()})
        print(comparisons)
    (live / "exploration_summary.json").write_text(json.dumps(results, allow_nan=False, indent=2),
                                                   encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("live", type=Path)
    parser.add_argument("repeat", type=Path)
    args = parser.parse_args()
    report(args.live, args.repeat)
