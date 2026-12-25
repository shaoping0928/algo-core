"""Paired live streams and same-prefix checks for a self-applicable policy."""
from __future__ import annotations

import argparse
import json
from statistics import mean

import numpy as np

from core.self_growing import RecursiveRuntime, SelfGrowingRuntime
from core.self_growing.rule_choice import choose


def streams(seed, length):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(-1., 1., (length, 2))
    x, y = xs.T
    p = x * y
    targets = dict(product=p, lag=np.r_[0., x[:-1]],
                   noise=rng.uniform(-1., 1., xs.shape).prod(axis=1),
                   switch=np.choose(np.arange(length) * 4 // length, (p, x**2, x + y, p)))
    return xs, targets


def _paths(rt, events):
    """Replay only the policy nominations under the removed seed on identical offers."""
    records = list(rt.kernel.ledger.records.values())
    changed = reviews = strict = 0
    for i, r in enumerate(records):
        if r.kind != "frontier" or r.target != "policy" or r.version == rt.seed.body.format():
            continue
        reviews += 1
        steps = choose(rt.seed, r.details["offers"], error=r.details["error"], reviewing=True,
                       budget=rt.config.challengers)
        seed = [s.offer.body.format() for s in steps if s.offer]
        actual = []
        ties = []
        for entry in records[i+1:i+1+rt.config.challengers]:
            if entry.kind not in ("propose", "stop") or entry.target != "policy":
                break
            ties.append(entry.details["ties"])
            if entry.kind == "stop":
                break
            actual.append(entry.details["body"])
        changed += seed != actual
        # Only the first differing step still has a common history.
        first = next((j for j, (a, b) in enumerate(zip(actual, seed)) if a != b),
                     min(len(seed), len(actual)))
        unique = seed != actual and first < len(ties) and ties[first] == 1
        strict += unique
        if events is not None:
            events.append(dict(index=r.ref.fact.index, policy=r.version, self_offers=actual,
                               seed_offers=seed, ties=ties, unique_change=unique))
    return reviews, changed, strict


def run_one(xs, ys, mode, *, trace=False):
    names = ("x", "y")
    rt = (SelfGrowingRuntime(names) if mode == "legacy"
          else RecursiveRuntime(names, adapt=mode == "recursive"))
    errors, changes = [], 0
    events = [] if trace else None
    answers = 0
    body = None
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        receipt = rt.predict(x)
        report = rt.settle(receipt, y)
        errors.append(report["formal_err"])
        if mode == "legacy":
            continue
        if body != report["answer"]:
            if body is not None:
                answers += 1
            body = report["answer"]
            if trace:
                events.append(dict(index=i, answer=body))
        if "review" in report:
            review = report["review"]
            if review["winner"]:
                changes += 1
            if trace:
                events.append(dict(index=i, policy=report["policy"], review=review))
    stats = dict(mae=mean(errors), last=mean(errors[-len(xs)//4:]),
                 total=rt.kernel.total_cost_spent)
    if mode != "legacy":
        reviews, changed, strict = _paths(rt, events)
        stats.update(live=rt.live_cost, review=rt.review_cost, replacements=changes,
                     answers=answers, self_decisions=reviews, self_changed=changed,
                     self_unique=strict)
    if trace:
        stats["events"] = sorted(events, key=lambda r: r["index"])
    return stats


def run(start=13, count=8, length=384, raw=False):
    if start < 0 or count < 1 or length < 32 or length % 4:
        raise ValueError("expected a seed range and at least 32 facts in four equal segments")
    cases = {}
    for seed in range(start, start + count):
        x, targets = streams(seed, length)
        for task, y in targets.items():
            case = cases.setdefault(task, {})
            for mode in ("legacy", "fixed", "recursive"):
                row = run_one(x, y, mode, trace=raw and mode == "recursive")
                case.setdefault(mode, []).append(row)
    summary = {}
    for task, modes in cases.items():
        summary[task] = {mode: {key: mean(r[key] for r in rows) for key in rows[0] if key != "events"}
                         for mode, rows in modes.items()}
    return dict(start=start, count=count, length=length, summary=summary,
                **(dict(rows=cases) if raw else {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=13)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--length", type=int, default=384)
    parser.add_argument("--raw", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
