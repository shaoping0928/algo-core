"""Paired online predictions with and without a learned operator on fresh inputs.

Run with python -m probes.self_growing.transfer_quality. Search counts refer to
the target runtime only. Each offer is scored before learning its true value.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from statistics import mean

import numpy as np

from core.self_growing import SelfGrowingControlAgent


def _score(agent, inputs, targets):
    runtime = agent.risk_engine
    errors = []
    for x, target in zip(inputs, targets, strict=True):
        receipt = runtime.predict(x)
        errors.append(abs(receipt.formal_pred - float(target)))
        runtime.settle(receipt, float(target))
    if not np.all(np.isfinite(errors)):
        raise ValueError("nonfinite online prediction error")
    return dict(mae=mean(errors), last_half_mae=mean(errors[len(errors) // 2:]),
                trials=runtime.total_search_trials)


def paired_run(seed):
    source, target, noise = np.random.SeedSequence(seed).spawn(3)
    donor = SelfGrowingControlAgent(2, (0, 1), stream="source")
    train = np.random.default_rng(source).normal(size=(60, 2))
    _score(donor, train, train[:, 0] ** 2 + train[:, 1])
    operators = donor.export_lifted_operators()

    x = np.random.default_rng(target).uniform(-2., 2., size=(96, 4))
    matched = x[:, 2] ** 2 + x[:, 3]
    unrelated = x[:, 0] * x[:, 1]
    cases = dict(matched=matched, composed=matched * x[:, 1], unrelated=unrelated,
                 switch=np.where(np.arange(len(x)) < len(x) // 2, matched, unrelated),
                 noise=np.random.default_rng(noise).normal(size=len(x)))
    for task, answers in cases.items():
        cold = SelfGrowingControlAgent(4, (0, 1), stream="cold")
        warm = SelfGrowingControlAgent(4, (0, 1), stream="warm")
        imported = warm.import_lifted_operators(operators)
        yield dict(seed=seed, task=task, imported=imported,
                   cold=_score(cold, x, answers), warm=_score(warm, x, answers))


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task"]].append(row)
    result = {}
    for task, pairs in grouped.items():
        metrics = {}
        for key in ("mae", "last_half_mae", "trials"):
            delta = [r["warm"][key] - r["cold"][key] for r in pairs]
            metrics[key] = dict(cold=mean(r["cold"][key] for r in pairs),
                                warm=mean(r["warm"][key] for r in pairs),
                                lower=sum(d < -1e-8 for d in delta),
                                higher=sum(d > 1e-8 for d in delta))
        result[task] = dict(seeds=len(pairs), with_import=sum(r["imported"] > 0 for r in pairs),
                            **metrics)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=8101)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--raw", action="store_true", help="Show individual pairs")
    args = parser.parse_args()
    if args.start < 0 or args.count < 1:
        parser.error("expected nonnegative start and positive count")
    rows = [row for i in range(args.start, args.start + args.count) for row in paired_run(i)]
    print(json.dumps(rows if args.raw else summarize(rows), indent=2, allow_nan=False))
