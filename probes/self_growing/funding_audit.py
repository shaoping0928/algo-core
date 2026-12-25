"""Paired online cost and quality audit of the recursive runtime's funding rules.

Each summary entry is a mean per stream, including each bin in the requested
slot histograms. A start requires at least one actual trial or private learner.
A grant can therefore cost work without starting a trial. The last allocation
of a stream can still be pending. Never impute a payoff for it. A seed win
can restore both the selection and budget formulas in a single review.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import fsum, isclose
from statistics import mean

from core.self_growing import ExprNode, FundingConfig, RecursiveRuntime
from .recursive_growth import streams


def _modes():
    return dict(always=None, fixed=FundingConfig(learn=False),
                no_reserve=FundingConfig(reserve=ExprNode("var", "value"), evolve=False),
                budget_seed=FundingConfig(evolve=False), learned=FundingConfig())


def run_one(xs, ys, funding, *, raw=False):
    rt = RecursiveRuntime(("x", "y"), funding=funding)
    ledger = rt.kernel.ledger
    errors = []
    events = []
    counts = Counter(answer_changes=0, policy_changes=0, budget_changes=0,
                     policy_wins=0, budget_wins=0, seed_wins=0,
                     changed_slots=0, skipped_by_edit=0, opened_by_edit=0,
                     policy_branches=0, budget_branches=0, seed_branches=0)
    slots = dict(answer=Counter(), policy=Counter())
    for target in slots:
        for field in ("opportunities", "funded", "starts", "used", "payoffs", "observed",
                      "risk_changes", "value_changes"):
            counts[f"{target}_{field}"] = 0

    for index, (x, y) in enumerate(zip(xs, ys, strict=True)):
        begin = len(ledger.ordered_refs)
        report = rt.settle(rt.predict(x), y)
        errors.append(report["formal_err"])
        for ref in ledger.ordered_refs[begin:]:
            op = ledger.records[ref]
            if op.status != "executed":
                continue
            target, d = op.target, op.details
            if op.kind == "payoff":
                counts[f"{target}_payoffs"] += 1
                counts[f"{target}_observed"] += d["recovered"] is not None
                counts[f"{target}_risk_changes"] += d["changed"][0]
                counts[f"{target}_value_changes"] += d["changed"][1]
                if raw:
                    events.append(dict(index=index, kind=op.kind, target=target, **d))
            elif op.kind == "allocate" or (funding is None and op.kind == "frontier" and d["live"]):
                reviewing = target == "policy"
                used = len(rt.shadows) if reviewing else len(report["trials"])
                if reviewing:
                    for lane in rt.shadows:
                        counts[lane.role + "_branches"] += 1
                if funding is None:
                    # Always offers the full nominal capacity, including a
                    # separate seed comparison when the policy has changed.
                    capacity = (rt.config.challengers + int(rt.policy.body != rt.seed.body)
                                if reviewing else rt.config.proposals)
                    d = dict(slots=capacity, limit=capacity)
                requested = d["slots"]
                if not 0 <= used <= requested <= d["limit"]:
                    raise RuntimeError("inconsistent allocation receipt")
                if funding is not None and not reviewing:
                    # Offline comparison on exactly the same information. It
                    # changes no choices and cannot estimate an untried outcome.
                    seed = funding.reserve.eval_dict({**d["nodes"], "value": d["value"]})
                    if seed is None:
                        seed = d["value"]
                    original = sum(seed > d["price"] * d["nodes"]["cost"] * i
                                   for i in range(1, d["limit"] + 1))
                    counts["changed_slots"] += original != requested
                    counts["skipped_by_edit"] += requested == 0 < original
                    counts["opened_by_edit"] += original == 0 < requested
                    if raw:
                        d = dict(d, seed_slots=original)
                slots[target][str(requested)] += 1
                counts[f"{target}_opportunities"] += 1
                counts[f"{target}_funded"] += requested > 0
                counts[f"{target}_starts"] += used > 0
                counts[f"{target}_used"] += used
                if raw:
                    trials = ([(lane.role, lane.contender.body.format()) for lane in rt.shadows]
                              if reviewing else report["trials"])
                    events.append(dict(index=index, kind="allocate" if funding else "capacity",
                                       target=target, used=used, trials=trials, **d))
            elif op.kind == "policy_trial" and d["winner"]:
                winner = d["winner"]
                role = d["roles"][winner]
                counts[role + "_wins"] += 1
                for field, versions in (("policy", d["policies"]), ("budget", d["reserves"])):
                    if versions[0] == versions[winner]:
                        continue
                    counts[field + "_changes"] += 1
                    if raw:
                        events.append(dict(index=index, kind="replace", target=field, role=role,
                                           previous=versions[0], current=versions[winner],
                                           start=d["start"], support=d["support"],
                                           scores=[d["scores"][j] for j in (0, winner)]))
            elif op.kind == "withdraw" or (op.kind == "answer_trial" and d["changed"]):
                counts["answer_changes"] += 1
                if raw:
                    if op.kind == "withdraw":
                        d = dict(previous=target, **d)
                        target = "memory.baseline"
                    events.append(dict(index=index, kind=op.kind, target="answer", current=target, **d))

    total = rt.kernel.total_cost_spent
    if not isclose(total, rt.live_cost + rt.review_cost) or not isclose(
            total, fsum(op.cost for op in ledger.records.values())):
        raise RuntimeError("ledger and runtime costs disagree")
    return dict(mae=mean(errors), last=mean(errors[-(len(errors) // 4):]),
                live=rt.live_cost, review=rt.review_cost, total=total,
                loss=fsum(errors) + rt.config.price * total, **counts,
                slots=slots, **(dict(events=events) if raw else {}))


def _summary(rows):
    result = {k: mean(row[k] for row in rows) for k in rows[0] if k not in ("seed", "events", "slots")}
    result["slots"] = {}
    for target in ("answer", "policy"):
        hist = Counter()
        for row in rows:
            hist.update(row["slots"][target])
        result["slots"][target] = {k: hist[k] / len(rows) for k in sorted(hist)}
    return result


def run(start=13, count=8, length=384, raw=False):
    if start < 0 or count < 1 or length < 32 or length % 4:
        raise ValueError("expected a seed range and at least 32 facts in four equal segments")
    modes = _modes()
    rows = {}
    for seed in range(start, start + count):
        x, targets = streams(seed, length)
        for task, y in targets.items():
            case = rows.setdefault(task, {})
            for name, funding in modes.items():
                row = run_one(x, y, funding, raw=raw)
                if raw:
                    row["seed"] = seed
                case.setdefault(name, []).append(row)
    summary = {task: {name: _summary(samples) for name, samples in case.items()}
               for task, case in rows.items()}
    return dict(start=start, count=count, length=length, summary=summary,
                **(dict(rows=rows) if raw else {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=13)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--length", type=int, default=384)
    parser.add_argument("--raw", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False))
