"""Test a second use of the same intermediate pointer on fresh entities.

Run from the repository root with python -m probes.pointer_operand_reuse.
The learner receives records, queries and one factual outcome per training
step. The expressions below are only used to generate and score examples.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import pickle
from random import Random

from core.arch import (
    DiscoveryConfig, InternalControlConfig, PointerFormula, PointerPath,
    PointerSearchConfig, ReferenceRuleController,
)


SEEDS = (7, 17, 27)
CHILD = PointerPath(-2, (1,), formula=PointerFormula("add", -1))
FIRST = PointerPath(-3, (1,), formula=PointerFormula("mul", CHILD))
SECOND = PointerPath(-4, (1,), formula=PointerFormula("sub", CHILD))
OUTPUT = Path("results/learning_trace/repaired/pointer_operand_reuse.json")


def _samples(seed, held):
    rng = Random(seed)

    def example(i, stage):
        x, y, q = rng.randrange(200, 500), rng.randrange(5000, 10000), rng.randrange(5, 98)
        a, b = (seed, i, 0), (seed, i, 1)
        records = ((a, x), (b, y))
        if stage == "child":
            return records[1:], (b, q), y + q
        if stage == "first":
            return records, (a, b, q), x * (y + q)
        # Different query lengths distinguish the two tasks. A fresh filler
        # has no matching record. Both tasks use the last two positions.
        return records, (a, ("auxiliary", i), b, q), x - (y + q)

    return ([example(i, "child") for i in range(3)],
            [example(i, "first") for i in range(3, 15)],
            [example(i, "second") for i in range(15, 27)],
            [example(i, "first") for i in range(100, 100 + held)],
            [example(i, "second") for i in range(200 + held, 200 + 2 * held)])


def _forecast(model, records, ctx, learn):
    model.begin_episode()
    model.focus(model.group([model.remember_leaf(row) for row in records]))
    return model.forecast(ctx, baseline=-1, learn=learn)


def _evaluate(model, samples):
    before = pickle.dumps(model.rules)
    scores = Counter(correct=0, wrong=0, abstain=0)
    for records, ctx, target in samples:
        answer = _forecast(model, records, ctx, False)
        scores["abstain" if answer.path is None else
               "correct" if answer.value == target else "wrong"] += 1
    if before != pickle.dumps(model.rules):
        raise RuntimeError("Frozen evaluation changed learner state")
    return scores


def run(seed, *, control, scenario, held=128):
    child, first, second, held_first, held_second = _samples(seed, held)
    warmup = {"direct": child, "reuse": child + first, "unverified": child[:2]}[scenario]
    model = ReferenceRuleController(path_search=PointerSearchConfig(
        max_hops=1, evaluation="incremental", discovery=DiscoveryConfig(
            operators=("add", "sub", "mul", "div"), depth=2,
            control=InternalControlConfig() if control else None)))
    rules = model.rules

    for records, ctx, target in warmup:
        answer = _forecast(model, records, ctx, True)
        model.observe_result(ctx, target, prediction=answer.value, rule=answer.path)

    trial = dict(seed=seed, warmup=len(warmup),
                 child_verified=CHILD in rules.evidence and rules.verified(CHILD),
                 first_verified=FIRST in rules.evidence and rules.verified(FIRST))
    trace = []
    for n, (records, ctx, target) in enumerate(second, 1):
        answer = _forecast(model, records, ctx, True)
        outcome = model.observe_result(ctx, target, prediction=answer.value, rule=answer.path)
        permitted = {p for (p, _), v in rules.usage_review().items() if v.admitted}
        policy = rules.internal_control
        trace.append(dict(
            n=n, step=n + len(warmup), predicted=answer.value, target=target,
            child_verified=CHILD in rules.evidence and rules.verified(CHILD),
            child_used=answer.path == CHILD, child_admitted=CHILD in permitted,
            proposed=SECOND in outcome.proposed, authorized=SECOND in permitted,
            correct=answer.path == SECOND and answer.value == target,
            hits=rules.evidence[SECOND].hits if SECOND in rules.evidence else None,
            immediate=sum(e.gain for e in policy.last) if policy else None,
            credits=[asdict(c) for c in policy.credits] if policy else []))
        if n == 3:
            trial["after_three"] = _evaluate(model, held_second)

    for key in ("proposed", "authorized", "correct"):
        trial[key] = next((r["n"] for r in trace if r[key]), None)
    trial["final"] = _evaluate(model, held_second)
    if scenario == "reuse":
        trial["retention"] = _evaluate(model, held_first)
    return dict(trial, trace=trace)


def structural_reuse(seed, *, block):
    """Can an uninformative first task earn credit only when its work pays off?"""
    from probes.feature_relay_probe import evaluate
    from probes.structural_memory_probe import controller, episodes, observe

    cfg = replace(controller(True).rules.config, reuse_window=16, evaluation="incremental",
                  discovery=DiscoveryConfig(control=InternalControlConfig()))
    model = ReferenceRuleController(max_rules=32, path_search=cfg)
    rules = model.rules
    _, shared, later, _, held = episodes(seed)
    for case in shared:
        observe(model, case)
    prior = set(rules.structure.roots) - set(rules.concepts.roots)
    stats = dict(initial_operator_gain=sum(pair[0] for pair in rules.relay_policy.credit.values()),
                 credited_predictions=0, earlier_searches=0)
    trace = []
    for case in later:
        outcome = observe(model, case, block=block)
        policy = rules.internal_control
        earlier = [c for c in policy.credits if c.step <= len(shared) and c.action == "search"]
        stats["credited_predictions"] += bool(earlier)
        stats["earlier_searches"] += len(earlier)
        trace.append(dict(step=policy.clock, correct=outcome["correct"],
                          credits=[asdict(c) for c in policy.credits]))
    before = pickle.dumps(rules)
    result = evaluate(model, held, prior)
    if before != pickle.dumps(rules):
        raise RuntimeError("Frozen evaluation changed learner state")
    return dict(seed=seed, stats={**stats, **result["scores"]}, trace=trace,
                expression=(result["trace"] or {}).get("expression"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--structure", action="store_true",
                        help="Also compare open and blocked structural reuse over 20 seeds")
    args = parser.parse_args()
    report = {}
    for label, control in (("discovery", False), ("control", True)):
        for scenario in ("direct", "reuse", "unverified"):
            rows = [run(seed, control=control, scenario=scenario) for seed in SEEDS]
            name = f"{label}_{scenario}"
            totals = {key: {s: sum(r[key][s] for r in rows) for s in rows[0][key]}
                      for key in ("after_three", "final", "retention") if key in rows[0]}
            report[name] = dict(totals=totals, runs=rows)
            print(name, totals)
    if args.structure:
        for name, block in (("structure_open", False), ("structure_blocked", True)):
            rows = [structural_reuse(seed, block=block) for seed in range(301, 321)]
            totals = {k: sum(row["stats"][k] for row in rows) for k in rows[0]["stats"]}
            report[name] = dict(totals=totals, runs=rows)
            print(name, totals)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
