"""Frozen audit of extrapolation beyond the two windows that promoted a rule."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from statistics import mean

from core.arch import SearchMonitorConfig
from core.arch.search_monitor import ACTION, HEADS
from core.arch.search_reflection import _FIELDS
from probes.reflection_increment_probe import frozen_test
from probes.world_rule_probe import TASKS, train


def operands(expr):
    if isinstance(expr, tuple):
        for child in expr[1:]:
            yield from operands(child)
    elif isinstance(expr, str) and expr.startswith("x") and expr[1:].isdigit():
        yield int(expr[1:])


def validation_boxes(learner, history, name):
    boxes = {}
    for rule in learner.library.macro_rules():
        if rule.status != "active":
            continue
        start = rule.metadata["born"]
        stop = start + 2 * learner.window
        if stop > len(history):
            raise AssertionError("incomplete promotion history")
        inputs = [tuple(row[name][k] for k in _FIELDS) + tuple(row["reflection"]["context"])
                  for row in history[start:stop]]
        columns = sorted(set(operands(learner.expressions[rule.rule_id])))
        boxes[rule.rule_id] = {j: (min(x[j] for x in inputs), max(x[j] for x in inputs))
                               for j in columns}
    return boxes


def run(job):
    task, seed = job
    system, _, _ = train(task, seed, True, search_monitor=SearchMonitorConfig(
        reflection=True, reflection_incremental=True))
    history = [f.search_feedback for f in system.experience_tree.frames if f.search_feedback]
    router = system.planner.search_monitor.reflection
    boxes = {name: validation_boxes(router.learners[name, ACTION], history, name) for name in HEADS}
    counts, worst = defaultdict(Counter), {}
    errors = {name: defaultdict(list) for name in HEADS}

    def observe(world, heads, proposal, fact):
        for i, name in enumerate(HEADS):
            actual = fact[name]["action_improvement"]
            base = proposal.baselines[i][1]
            prediction = proposal.estimates[i][1]
            x = heads[i] + proposal.context
            outside = {}
            if prediction != base:
                trace = {}
                value = router.learners[name, ACTION].predict(x, base, trace=trace)
                if prediction != value:
                    raise AssertionError("forecast changed during audit")
                counts[name]["changed"] += 1
                outside = {f"x{j}": [lo, x[j], hi] for j, (lo, hi) in boxes[name][trace["winner"]].items()
                           if not lo <= x[j] <= hi}
                if outside:
                    counts[name]["outside"] += 1
                    loss = (actual - prediction)**2
                    if name not in worst or loss > worst[name]["loss"]:
                        worst[name] = dict(world=world, expression=trace["expression"], outside=outside,
                                           prediction=prediction, actual=actual, loss=loss)
            errors[name][world].append(((base - actual)**2, (prediction - actual)**2,
                                        ((base if outside else prediction) - actual)**2))

    # Only the diagnostic compares a fallback. It cannot change actions or learning.
    frozen_test(system, {}, 60_000_000 + 10000 * seed, 16, audit=observe)
    result = {}
    for name, episodes in errors.items():
        mse = [mean(mean(x[j] for x in rows) for rows in episodes.values()) for j in range(3)]
        result[name] = dict(changed=counts[name]["changed"], outside=counts[name]["outside"],
                            prior=mse[0], raw=mse[1], fallback=mse[2], worst=worst.get(name))
    return dict(task=task.__name__, seed=seed, targets=result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1801, 2201, 10)))
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, product(TASKS, args.seeds)))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
