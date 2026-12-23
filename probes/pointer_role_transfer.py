"""Measure query-layout transfer after training exclusively on clean queries.

Run with python -m probes.pointer_role_transfer. Each layout uses the same
unseen keys and original target. Moving query roles deliberately changes
the order of the evidence, without changing the scorer's intended roles.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import pickle
from random import Random

from core.arch import DiscoveryConfig, InternalControlConfig, PointerSearchConfig, ReferenceRuleController
from probes.pointer_branch_growth import SEEDS, _issue, _samples


TASKS = ("product", "chain")
BINDINGS = ("offset", "record_order")
OUTCOMES = ("correct", "wrong", "abstain")


def _layouts(records, query, extra_key, extra_value):
    middle = query[:2] + (extra_key,) + query[2:]
    yield "normal", records, query
    yield "extra_first", records, (extra_key,) + query
    yield "extra_middle", records, middle
    yield "extra_last", records, query + (extra_key,)
    yield "reverse_records", records[::-1], query
    yield "missing_record", records[:1] + records[2:], query
    # This query is identical to extra_middle. The extra key now resolves.
    yield "matched_extra", records + ((extra_key, extra_value),), middle
    # Move the first key across the product's two pairs and the chain's
    # multiplication boundary. Swapping within a sum would be uninformative.
    yield "permuted_roles", records, (query[2], query[1], query[0], query[3])


def run(seed, task, binding, *, train=64, held=128):
    if task not in TASKS or binding not in BINDINGS or train < 1 or held < 1:
        raise ValueError("expected a supported task and binding with nonempty train and holdout")
    discovery = DiscoveryConfig(operators=("add", "mul"), depth=3, combinations=2048,
                                recursive_subgoals=True, branch_composition=True,
                                control=InternalControlConfig())
    model = ReferenceRuleController(path_search=PointerSearchConfig(
        max_hops=1, evaluation="incremental", discovery=discovery, query_binding=binding))
    samples = _samples(seed, task, train + held)
    for _ in range(train):
        records, query, target = next(samples)
        result = _issue(model, records, query, learn=True)
        model.observe_result(query, target, prediction=result.value, rule=result.path)

    frozen = pickle.dumps(model.rules)
    scores, example = {}, {}
    rng = Random(-1000 - seed)
    for step, (records, query, target) in enumerate(samples, train + 1):
        # The injected key has the same shape as the original keys.
        extra_key = (seed, step, len(query))
        extra_value = rng.randint(101, 1000)
        for name, rows, ctx in _layouts(records, query, extra_key, extra_value):
            trace = {} if step == train + 1 else None
            result = _issue(model, rows, ctx, learn=False, trace=trace)
            outcome = ("abstain" if result.path is None else
                       "correct" if result.value == target else "wrong")
            scores.setdefault(name, Counter(correct=0, wrong=0, abstain=0))[outcome] += 1
            if step == train + 1:
                if name == "normal":
                    example = dict(target=target, records=records, extra_record=(extra_key, extra_value),
                                   path=asdict(result.path) if result.path else None, layouts={})
                example["layouts"][name] = dict(query=ctx, prediction=result.value,
                                                bindings=trace.get("query_bindings", {}),
                                                reason=result.reason, outcome=outcome)
    if frozen != pickle.dumps(model.rules):
        raise AssertionError("query-layout evaluation changed frozen knowledge")
    return dict(seed=seed, task=task, binding=binding, train=train, held=held,
                frozen={key: dict(counts) for key, counts in scores.items()}, example=example)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/recursive_subgoals/role_transfer.json"))
    args = parser.parse_args()
    report = {}
    for task in TASKS:
        report[task] = {}
        for binding in BINDINGS:
            runs = [run(seed, task, binding) for seed in SEEDS]
            summary = {layout: {k: sum(row["frozen"][layout][k] for row in runs) for k in OUTCOMES}
                       for layout in runs[0]["frozen"]}
            report[task][binding] = dict(summary=summary, runs=runs)
            print(task, binding, summary, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
