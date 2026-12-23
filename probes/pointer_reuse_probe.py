"""Paired transfer study for non-voting operands. No task IDs enter the model.

python -m probes.pointer_reuse_probe
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import pickle
from random import Random
from time import perf_counter

from core.arch import (DiscoveryConfig, PointerFormula, PointerPath,
                       PointerSearchConfig, ReferenceRuleController)
from probes.pointer_lifecycle import PointerLifecycle, PointerVoteAudit


OPS = ("add", "sub", "mul", "div")
OUTPUT = Path("results/rule_lifecycle/pointer_reuse.json")


def stream(seed, gap, held, demo):
    rng = Random(seed)
    rows = [(rng.randrange(200, 500), rng.randrange(5000, 10000), rng.randrange(5, 98))
            for _ in range(6 + held + gap)]
    # Keep inputs, baselines and held-out keys paired, even across gap lengths.
    order = [*range(3), *range(6 + held, len(rows)), *range(3, 6 + held)]
    for i in order:
        x, y, q = rows[i]
        a, b = (seed, i, 0), (seed, i, 1)
        target = y + q if demo and i < 3 else x * (y + q)
        if i >= 6 + held:
            target = y - q
        yield ((a, x), (b, y)), (a, b, q), -1 if i == 0 else y + q, target


def run(seed, gap, horizon, *, capacity=1, policy="inactive", held=24, demo=True,
        random_control=False, audit=True):
    if gap < 0 or held < 1:
        raise ValueError("expected a nonnegative gap and positive test size")
    cfg = PointerSearchConfig(max_hops=1, evaluation="incremental", discovery=DiscoveryConfig(
        operators=OPS, operand_horizon=horizon, operand_capacity=capacity, operand_policy=policy))
    ctrl = ReferenceRuleController(path_search=cfg)
    rules = ctrl.rules
    tracker = PointerLifecycle() if audit else None
    votes = PointerVoteAudit()
    counts = Counter(correct=0, fallback=0, wrong_vote=0)
    steps = []
    for i, (records, ctx, baseline, target) in enumerate(stream(seed, gap, held, demo)):
        ctrl.begin_episode()
        ctrl.focus(ctrl.group([ctrl.remember_leaf(row) for row in records]))
        if i < gap + 6:
            if tracker:
                result, view, _ = tracker.learn(ctrl, ctx, baseline, target)
            else:
                result = ctrl.forecast(ctx, baseline=baseline, learn=True)
                ctrl.observe_result(ctx, target, prediction=result.value, rule=result.path)
            if random_control and i == 3:
                # One-gap placebo only. Draw a read and operator independently of
                # the next outcome. Replace only the search slot (no vote or trial).
                if (gap, horizon, demo) != (1, 1, True):
                    raise ValueError("random control requires a single gap and one-step memory")
                (_, remaining), = rules.discovery_state.operands
                rng = Random(seed + 100_000)
                random_path = PointerPath(rng.choice((-3, -2)), (1,),
                                          formula=PointerFormula(rng.choice(OPS), -1))
                rules.discovery_state.operands = ((random_path, remaining),)
            if tracker:
                steps.append(dict(step=i+1, prediction=result.value, baseline=baseline, actual=target,
                                  known=len(view.known), proposed=[asdict(p) for p in view.proposals],
                                  retained_after=[dict(path=asdict(p), remaining=n)
                                                  for p, n in rules.discovery_state.operands],
                                  verified=sum(rules.verified(p) for p in rules.evidence)))
            continue

        if i == gap + 6:
            frozen = pickle.dumps(rules)
        trace = {} if audit else None
        result = ctrl.forecast(ctx, baseline=baseline, trace=trace)
        if audit:
            votes.observe(rules, trace["votes"], baseline, result.value, target,
                          operand_sources=tracker.operand_sources)
        counts["correct" if result.value == target else
               "fallback" if result.path is None else "wrong_vote"] += 1
    if pickle.dumps(rules) != frozen:
        raise AssertionError("test feedback changed the learner")
    counts.update({k: rules.discovery_stats.get(k, 0) for k in (
        "operand_checks", "operand_resolved", "operand_expired", "operand_over_capacity")})
    return counts, frozen, dict(train=tracker.report() if tracker else None, steps=steps,
                                held_out=votes.report())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", type=int, default=16)
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("expected positive seed count")
    arms = {f"gap{g}_h{h}": dict(gap=g, horizon=h) for g in (0, 1, 2, 4, 5) for h in (0, 1, 4)}
    for gap in (4, 5):
        for capacity in (1, 2):
            arms[f"gap{gap}_h4_recent_cap{capacity}"] = dict(
                gap=gap, horizon=4, capacity=capacity, policy="recent")
    arms["gap1_h1_random"] = dict(gap=1, horizon=1, random_control=True)
    for horizon in (0, 4):
        arms[f"no_demo_h{horizon}"] = dict(gap=0, horizon=horizon, demo=False)
    report = {}
    for label, options in arms.items():
        by_seed, totals = {}, Counter()
        start = perf_counter()
        for seed in range(2201, 2201 + args.seeds):
            scores, _, detail = run(seed, **options)
            if seed == 2201:
                example = detail
            by_seed[seed] = dict(scores)
            totals.update(scores)
        report[label] = dict(options=options, scores=dict(totals), by_seed=by_seed, first_seed=example,
                             elapsed_seconds=round(perf_counter() - start, 4))
        print(label, dict(totals), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
