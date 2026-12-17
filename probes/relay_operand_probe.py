"""Replay the far arm and audit the discarded operands after settlement.

python -m probes.relay_operand_probe
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from statistics import mean, median
from time import perf_counter

import numpy as np

from core.arch import FeaturePoint
from probes.relay_goal_probe import controller, describe, example, mount
from probes.feature_relay_probe import Case, evaluate


def cases(seed, scenario="far"):
    rng = Random(seed)
    perm = rng.sample(range(6), 6)
    for name in ("near", "far", "trap"):
        training = [example(rng, perm, 2, name, False) for _ in range(6)]
        tests = [example(rng, perm, rng.randrange(3), name, True) for _ in range(32)]
        if name == scenario:
            return training, [Case(q, y, rows, tuple(range(len(rows)))) for q, y, rows in tests]
    raise ValueError(scenario)


def possible_pairs(columns, keys, source, destination):
    """Exhaustive offline check. No simulator or learner is called here."""
    values = np.stack([columns[k] for k in keys])
    left, right = np.triu_indices(len(keys), 1)
    for name, op in (("add", np.add), ("sub", np.subtract), ("mul", np.multiply)):
        result = op(values[left], values[right])
        equal = result == result[:, source:source+1]
        for idx in np.flatnonzero(equal[:, destination] & (equal.sum(axis=1) == 2)):
            yield name, keys[left[idx]], keys[right[idx]]


def audit(model, index, rows):
    # In the generator only, the last of the three destinations is planted.
    # The learner has already settled and cannot access this information.
    i, j = index.rows[rows[0][1]], index.rows[rows[3][0]]
    policy = model.rules.relay_policy
    first = [key for s in policy.control.trace if s.get("action", (None,))[0] == 0
             for key in s["roots"]]
    if not first:
        return dict(stage="not_searched")
    graph = index.graph
    seeds = set(index.columns) - {key for s in policy.control.trace for key in s.get("roots", ())}
    fronts = [seeds | {s["root"] for s in step["chosen"]} for step in policy.trace]
    pairs = list(possible_pairs(index.columns, first + sorted(seeds), i, j))
    eligible = [(op, a, b) for op, a, b in pairs if any(a in f and b in f for f in fronts)]
    executed = [key for key, column in index.columns.items()
                if column[i] == column[j] and np.count_nonzero(column == column[i]) == 2]
    union = set().union(*fronts)
    if executed:
        stage = "computed"
    elif eligible:
        stage = "not_scheduled"
    elif any(a in union and b in union for _, a, b in pairs):
        stage = "separate_fronts"
    elif pairs:
        stage = "pruned"
    else:
        stage = "no_pair"
    return dict(stage=stage, first=len(first), viable=len(pairs), eligible=len(eligible),
                hints=[(hint[0], describe(graph, hint[1]), describe(graph, hint[2]))
                       for s in policy.trace if (hint := s.get("complement"))],
                computed=[describe(graph, key) for key in executed],
                kept=[[describe(graph, k) for k in sorted(f - seeds)] for f in fronts],
                possibilities=[[op, describe(graph, a), describe(graph, b)] for op, a, b in pairs])


def replay(seed, pairing="off", budget=128):
    training, tests = cases(seed)
    model = controller("progress", budget)
    control = model.rules.relay_policy.control
    control.config = replace(control.config, pairing=pairing)
    steps = []
    for q, y, rows in training:
        mount(model, rows)
        result = model.forecast([q], learn=True)
        snapshot, _, _, trials = model.rules.pending
        observation = model.observe_result([q], y)
        report = audit(model, snapshot.relays, rows)
        report.update(terms=model.rules.relay_policy.evaluations, proposed=len(observation.proposed),
                      trials=len(trials), hits=sum(v == y for v in trials.values()),
                      verified=len(model.rules.concepts.roots), correct=result.value == y)
        steps.append(report)
    first = next((i for i, s in enumerate(steps, 1) if s["proposed"]), None)
    return dict(seed=seed, first=first, steps=steps, scores=evaluate(model, tests)["scores"])


def extra_cases(seed, scenario):
    rng = Random(seed)
    permutation = rng.sample(range(6), 6)

    def point(dx=None, dy=None):
        if scenario != "product":
            bound = {"dense": 12, "dense_unique": 12, "collision": 1000}.get(scenario, 1_000_000)
            return FeaturePoint(tuple(rng.randrange(bound) for _ in permutation))
        if dx is None:
            dx, dy = rng.sample(range(2500, 250000), 2)
        x, y, z = rng.sample(range(1_000_000), 3)
        values = (x + dx, x, y + dy, y, z, z + rng.randrange(1, 50000))
        return FeaturePoint(tuple(values[i] for i in permutation))

    def make(frozen):
        q, answer, u, v, w, z = rng.sample(range(1 << 50), 6)
        a, b, c, d = rng.sample(range(50, 500), 4)
        distinct = frozen or scenario == "dense_unique"
        choices = [(point(), u if distinct else answer), (point(), v if distinct else answer)]
        choices.insert(rng.randrange(3) if frozen else 2, (point(a*c, b*d), answer))
        rows = [(q, point(a*b, c*d)), *choices, (point(), w), (point(), z)]
        return q, answer, rows

    training = [make(False) for _ in range(6)]
    tests = [Case(q, y, rows, tuple(range(len(rows)))) for q, y, rows in
             (make(True) for _ in range(32))]
    return training, tests


MODES = ("off", "retain", "schedule")


def validate(seed):
    result = {}
    for scenario in ("far", "near", "trap", "product", "noise", "collision", "dense", "dense_unique"):
        training, tests = (cases(seed, scenario) if scenario in ("far", "near", "trap")
                           else extra_cases(seed, scenario))
        result[scenario] = {}
        for mode in Random(seed).sample(MODES, len(MODES)):
            model = controller("progress", 128)
            policy = model.rules.relay_policy
            policy.control.config = replace(policy.control.config, pairing=mode)
            totals = Counter()
            evidence = []
            for step, (q, answer, rows) in enumerate(training, 1):
                mount(model, rows)
                start = perf_counter()
                pred = model.forecast([q], learn=True)
                snapshot, _, _, trials = model.rules.pending
                graph = model.rules.concepts
                added = model.observe_result([q], answer)
                totals["ms"] += 1000 * (perf_counter() - start)
                if scenario.startswith("dense"):
                    for path, value in trials.items():
                        record = snapshot.resolve(path).trace[-1].record
                        evidence.append(dict(step=step, expression=describe(graph, path.link.root),
                                             row=rows.index(snapshot.records[record]), hit=value == answer))
                totals["terms"] += policy.evaluations
                totals["indexed"] += sum(s["considered"] for s in policy.trace) if mode != "off" else 0
                totals["proposed"] += len(added.proposed)
                totals["online"] += int(pred.value == answer)
            totals["verified"] = int(bool(model.rules.concepts.roots))
            rules = [dict(expression=describe(model.rules.concepts, path.link.root),
                          hits=stat.hits, misses=stat.misses)
                     for path, stat in model.rules.evidence.items() if model.rules.verified(path)]
            result[scenario][mode] = dict(totals=totals, scores=evaluate(model, tests)["scores"],
                                          rules=rules, evidence=evidence)
    return dict(seed=seed, result=result)


def report_validation(rows):
    for scenario in rows[0]["result"]:
        for mode in MODES:
            group = [row["result"][scenario][mode] for row in rows]
            scores = sum((Counter(r["scores"]) for r in group), Counter())
            totals = [r["totals"] for r in group]
            print(scenario, mode, scores["correct"], scores["wrong"],
                  *(sum(t[k] for t in totals) for k in ("proposed", "verified", "online")),
                  round(mean(t["terms"] for t in totals), 1), round(mean(t["indexed"] for t in totals), 1),
                  round(median(t["ms"] for t in totals), 2))


def summarize(rows):
    for r in rows:
        if not r["scores"]["correct"]:
            print(r["seed"], r["first"], Counter(s["stage"] for s in r["steps"]),
                  [(s["hits"], s["trials"]) for s in r["steps"] if s["trials"]])
    for name, group in (("all", rows), ("never", [r for r in rows if not r["first"]]),
                        ("late", [r for r in rows if r["first"] and not r["scores"]["correct"]])):
        print(name, len(group), Counter(s["stage"] for r in group for s in r["steps"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/relay_operands.json"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--start", type=int, default=701)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        audit_rows = {}
        for mode in MODES:
            audit_rows[mode] = list(pool.map(replay, range(601, 621), [mode]*20))
            summarize(audit_rows[mode])
        validation = list(pool.map(validate, range(args.start, args.start + args.seeds)))
    report_validation(validation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(audit=audit_rows, validation=validation),
                                   indent=2), encoding="utf-8")
