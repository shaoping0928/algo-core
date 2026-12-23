"""Compare chain and two-branch growth on the same streams of anonymous keys.

Run with python -m probes.pointer_branch_growth. The learner receives one
factual outcome per step. Only the probe knows the generating expression.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from random import Random

from core.arch import DiscoveryConfig, InternalControlConfig, PointerSearchConfig, ReferenceRuleController
from probes.pointer_intermediate_trace import OPS, _frozen, _issue


SEEDS = (7, 17, 27)
TASKS = ("chain", "product", "two_demo")


def _samples(seed, task, count):
    rng = Random(seed)
    for i in range(1, count + 1):
        keys = tuple((seed, i, j) for j in range(4))
        x, y, z, w = values = tuple(rng.randint(101, 1000) for _ in keys)
        rows = tuple(zip(keys, values))
        target = x * (y + (z + w)) if task == "chain" else (x + y) * (z + w)
        # Preserve query positions across both demonstrations and transfer.
        if task == "two_demo" and i <= 6:
            rows, target = (rows[:2], x + y) if i <= 3 else (rows[2:], z + w)
        yield rows, keys, target


def run(seed, task, enabled, *, depth=3, budget=2048, train=64, held=128, operators=("add", "mul")):
    if task not in TASKS or train < 7 or held < 1:
        raise ValueError("expected a branch task, at least seven training facts and a holdout")
    discovery = DiscoveryConfig(operators=operators, depth=depth, combinations=budget,
                                recursive_subgoals=True, branch_composition=enabled,
                                control=InternalControlConfig())
    model = ReferenceRuleController(path_search=PointerSearchConfig(
        max_hops=1, evaluation="incremental", discovery=discovery))
    rules = model.rules
    rows = list(_samples(seed, task, train + held))
    first = dict(proposed=None, verified=None, admitted=None, correct_use=None)
    parents = set()
    totals = Counter(work=0, peak_work=0, proposals=0, admitted_to_pool=0, compound_steps=0)
    first_use = None
    for step, (records, ctx, actual) in enumerate(rows[:train], 1):
        result = _issue(model, records, ctx, learn=True, trace={})
        view = rules.pending[0]
        known = [v.value for v in view.known]
        obs = model.observe_result(ctx, actual, prediction=result.value, rule=result.path)
        events = rules.internal_control.last
        work = sum(op.work for op in events if op.action == "derive")
        if work > budget:
            raise AssertionError("shared per-fact work budget exceeded")
        totals["work"] += work
        totals["peak_work"] = max(totals["peak_work"], work)
        if step == 7:
            step7 = dict(values=[v for _, v in records], target=actual,
                         pre_feedback_verified=known, work=work,
                         proposals=[asdict(p) for p in view.proposals])
        if task == "two_demo" and step <= 6:
            continue
        # Exclude earlier demonstration votes from every composite milestone.
        totals.update(compound_steps=1, proposals=len(view.proposals), admitted_to_pool=len(obs.proposed))
        parents.update(view.proposals)
        authorized = {p for (p, _), u in rules.usage_review().items() if u.admitted}
        milestones = dict(proposed=bool(view.proposals),
                          verified=any(rules.verified(p) for p in parents & rules.evidence.keys()),
                          admitted=bool(parents & authorized),
                          correct_use=result.path in parents and result.value == actual)
        for key, hit in milestones.items():
            if hit and first[key] is None:
                first[key] = step
        if first["correct_use"] == step:
            first_use = dict(path=asdict(result.path),
                             credits=[asdict(c) for c in rules.internal_control.credits])
    if totals["work"] != rules.discovery_stats.get("derive_work", 0):
        raise AssertionError("discovery and internal operation work disagree")
    # The shared evaluator also checks the frozen rule state byte-for-byte.
    frozen = _frozen(model, rows[train:])
    return dict(seed=seed, task=task, enabled=enabled, depth=depth, budget=budget, operators=operators,
                first=first, first_use=first_use, totals=dict(totals), step7=step7,
                discovery=rules.discovery_stats, frozen=frozen)


def reuse_after_parent_loss(seed, horizon):
    """Remove one record. Distinguish reuse from rediscovery on the next fact."""
    discovery = DiscoveryConfig(operators=("add", "mul"), combinations=64, depth=2,
                                recursive_subgoals=True, branch_composition=True,
                                operand_horizon=horizon, control=InternalControlConfig())
    model = ReferenceRuleController(path_search=PointerSearchConfig(
        max_hops=1, evaluation="incremental", discovery=discovery))
    rules = model.rules
    trace = []
    for step, (rows, ctx, target) in enumerate(_samples(seed, "product", 9), 1):
        if step > 5:
            rows = rows[:2] + rows[3:]
            target = (rows[0][1] + rows[1][1]) * rows[2][1]
        result = _issue(model, rows, ctx, learn=True, trace={})
        view = rules.pending[0]
        model.observe_result(ctx, target, prediction=result.value, rule=result.path)
        trace.append(dict(step=step, correct=result.path is not None and result.value == target,
                          verified_reads=len(view.known), stored=len(rules.discovery_state.operands),
                          proposed=[asdict(p) for p in view.proposals], fresh=len(view.fresh_operands),
                          work=sum(op.work for op in rules.internal_control.last if op.action == "derive"),
                          origins=[c.step for c in rules.internal_control.credits if c.action == "derive"]))
    return dict(seed=seed, horizon=horizon, trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/recursive_subgoals/branch_growth.json"))
    args = parser.parse_args()
    report = {}
    configs = [(task + "_" + label, task, enabled, {}) for task in TASKS
               for label, enabled in (("off", False), ("on", True))]
    configs.extend([("shallow", "product", True, dict(depth=1)),
                    ("tight", "product", True, dict(budget=1)),
                    ("four_ops_small", "product", True, dict(depth=2, budget=64, operators=OPS))])
    for name, task, enabled, opts in configs:
        runs = [run(seed, task, enabled, **opts) for seed in SEEDS]
        summary = {k: sum(r["frozen"]["normal"][k] for r in runs) for k in ("correct", "wrong", "abstain")}
        summary.update({k: sum(r["totals"][k] for r in runs) for k in ("proposals", "work")})
        report[name] = dict(summary=summary, runs=runs)
        print(name, summary, flush=True)
    report["parent_loss"] = [reuse_after_parent_loss(seed, horizon)
                             for seed in SEEDS for horizon in (0, 8)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
