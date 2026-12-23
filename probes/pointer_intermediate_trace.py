"""Trace failed joins in pointer discovery. Run as a standalone, single-threaded probe.

python -m probes.pointer_intermediate_trace

Only shadow arms inject extra operands. Recursive arms exercise the learner's
own search and are compared step by step against an uninstrumented copy.
"""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from itertools import chain, islice
import json
from pathlib import Path
import pickle
from random import Random
from unittest.mock import patch

from core.arch import (DiscoveryConfig, InternalControlConfig, PointerFormula, PointerPath,
                       PointerSearchConfig, ReferenceRuleController)
from core.arch import derived_pointer as dp, pointer_search as ps


RECURSIVE = ("recursive", "recursive_demo", "recursive_wrong_demo", "recursive_swap",
             "recursive_depth1", "recursive_tight")
ARMS = ("none", "demo", "wrong_demo", "budget_x4", "raw", "one_layer_depth1", "one_layer", *RECURSIVE)
SHADOW = ("raw", "one_layer_depth1", "one_layer")
OPS = ("add", "sub", "mul", "div")
OUTPUT = Path("results/rule_lifecycle/pointer_intermediate_trace.json")


def _samples(seed, sign, arm, train, held):
    rng = Random(seed)
    for i in range(train + held):
        x, y, q = rng.randrange(200, 500), rng.randrange(5000, 10000), rng.randrange(5, 98)
        a, b = (seed, i, 0), (seed, i, 1)
        actual = x * (y + sign * q)
        demo = arm.removeprefix("recursive_")
        if i < 3 and demo in ("demo", "wrong_demo"):
            actual = y + (sign if demo == "demo" else -sign) * q
        ctx = (b, a, q) if arm == "recursive_swap" else (a, b, q)
        yield ((a, x), (b, y)), ctx, actual


def _issue(model, records, ctx, *, learn, trace=None):
    model.begin_episode()
    model.focus(model.group([model.remember_leaf(r) for r in records]))
    return model.forecast(ctx, baseline=-1, learn=learn, trace=trace)


def _extra(view, cfg, arm):
    """Use only the frozen reads and numeric query positions. No outcome input."""
    reads = ps._operands(view, cfg)
    if arm == "raw":
        yield from reads
        return
    opt = cfg.discovery
    positions = [p for p, _ in dp._operands(view, (), False, opt.depth, opt.combinations)]
    for read in reads:
        for pos in positions:
            for op in opt.operators:
                for reverse in ((False, True) if op in ("sub", "div") else (False,)):
                    child = replace(read.path, formula=PointerFormula(op, pos, reverse))
                    yield view.resolve(child)


def _measure(cfg, arm, log):
    """Wrap the real lazy derive iterator, including its approximate bucket checks."""
    operands, needs, compute = dp._operands, dp._needs, dp._compute

    def choices(*args):
        for key, value in operands(*args):
            log["choices"].append(dict(key=key if isinstance(key, int) else asdict(key), value=value))
            yield key, value

    def lookup(op, target, primary, reverse):
        required = needs(op, target, primary, reverse)
        log["lookups"].append(dict(target=target, primary=primary, op=op, reverse=reverse,
                                   need=None if required is None else sorted(required), checks=[]))
        return required

    def measured(view, demand, paths, verified, operators, budget, depth, **kwargs):
        stats = kwargs.get("stats", {})
        prior_joins = stats.get("subgoal_joins", 0)

        def check(op, left, right):
            value = compute(op, left, right)
            if stats.get("subgoal_joins", 0) > prior_joins + len(log["joins"]):
                log["joins"].append(dict(op=op, left=left, right=right, value=value))
            else:
                log["lookups"][-1]["checks"].append([left, right, value])
            return value

        def reads():
            for t in paths:
                path = asdict(t.path)
                log["reads"].append(dict(path=path, value=t.value))
                if arm in RECURSIVE and not any(c["key"] == path for c in log["choices"]):
                    log["choices"].append(dict(key=path, value=t.value))
                yield t

        # The controller must first schedule derive. Charge every attempted
        # extra operand, including unresolved ones, against the same cap.
        if arm in SHADOW:
            extra = list(islice(_extra(view, cfg, arm), budget // 2))
            log["extra_attempts"] = len(extra)
            log["extra_unresolved"] = sum(t is None for t in extra)
            log["extra_too_deep"] = sum(t is not None and dp.formula_depth(t.path.formula) >= depth
                                        for t in extra)
            budget -= len(extra)
            verified = chain(verified, (t for t in extra if t is not None))
        it = dp.derive(view, demand, reads(), verified, operators, budget, depth, **kwargs)
        while True:
            # Restore before yielding so replay/validation is never counted
            # as an inverse lookup or as an extra arithmetic check.
            with (patch.object(dp, "_operands", choices), patch.object(dp, "_needs", lookup),
                  patch.object(dp, "_compute", check)):
                path = next(it, None)
            if path is None:
                break
            log["generated"].append(asdict(path))
            yield path

    return measured


def _frozen(model, rows):
    before = pickle.dumps(model.rules)
    scores = {}
    for layout in ("normal", "reverse_records", "extra_query"):
        counts = Counter(correct=0, wrong=0, abstain=0)
        for records, ctx, actual in rows:
            if layout == "reverse_records":
                records = records[::-1]
            if layout == "extra_query":
                ctx = (*ctx, ("irrelevant",))
            result = _issue(model, records, ctx, learn=False)
            counts["abstain" if result.path is None else
                   "correct" if result.value == actual else "wrong"] += 1
        scores[layout] = dict(counts)
    if pickle.dumps(model.rules) != before:
        raise AssertionError("frozen evaluation changed the rules")
    return scores


def run(seed, sign, arm, *, train=64, held=128):
    if sign not in (1, -1) or arm not in ARMS or train < 4 or held < 1:
        raise ValueError("invalid trace protocol")
    rows = list(_samples(seed, sign, arm, train, held))
    cfg = PointerSearchConfig(max_hops=1, evaluation="incremental", discovery=DiscoveryConfig(
        operators=OPS, depth=1 if arm.endswith("_depth1") else 2,
        combinations={"budget_x4": 256, "recursive_tight": 12}.get(arm, 64),
        recursive_subgoals=arm in RECURSIVE, control=InternalControlConfig()))
    model = ReferenceRuleController(path_search=cfg)
    rules = model.rules
    reference = ReferenceRuleController(path_search=cfg) if arm not in SHADOW else None
    # These labels are used for scoring only, never for choosing operands.
    x_pos, y_pos = (-2, -3) if arm == "recursive_swap" else (-3, -2)
    child = PointerPath(y_pos, (1,), formula=PointerFormula("add" if sign == 1 else "sub", -1))
    parent = PointerPath(x_pos, (1,), formula=PointerFormula("mul", child))
    first = dict(proposed=None, first_hit=None, verified=None, admitted=None, correct_use=None)
    steps, totals = [], Counter()
    for step, (records, ctx, actual) in enumerate(rows[:train], 1):
        trace = {}
        result = _issue(model, records, ctx, learn=True, trace=trace)
        view, _, _, trials = rules.pending
        log = dict(step=step, prediction=result.value, actual=actual, votes=len(trace["votes"]),
                   trials=len(trials), known=len(view.known), reads=[], choices=[], lookups=[], joins=[],
                   extra_attempts=0, extra_unresolved=0, extra_too_deep=0, generated=[])
        with patch.object(ps, "derive", _measure(cfg, arm, log)):
            model.observe_result(ctx, actual, prediction=result.value, rule=result.path)
        if reference is not None:
            plain = _issue(reference, records, ctx, learn=True)
            reference.observe_result(ctx, actual, prediction=plain.value, rule=plain.path)
            if result != plain or pickle.dumps(rules) != pickle.dumps(reference.rules):
                raise AssertionError(f"instrumentation changed learning at {arm}/{seed}/{step}")

        x, y, q = records[0][1], records[1][1], ctx[-1]
        hidden = y + sign * q
        requested = any(r["target"] == actual and r["op"] == "mul" and r["primary"] == x and r["need"] == [hidden]
                        for r in log["lookups"])
        available = any(c["value"] == hidden for c in log["choices"])
        stat = rules.evidence.get(parent)
        review = rules.usage_review().get((parent, None))
        status = dict(proposed=parent in view.proposals, first_hit=bool(stat and stat.hits),
                      verified=bool(stat and rules.verified(parent)),
                      admitted=bool(review and review.admitted),
                      correct_use=result.path == parent and result.value == actual)
        for key, reached in status.items():
            if reached and first[key] is None:
                first[key] = step
        events = rules.internal_control.last
        actions = [op.action for op in events]
        work = sum(op.work for op in events if op.action == "derive") if arm in RECURSIVE else None
        for lookup in log["lookups"]:
            checks = lookup["checks"]
            lookup["outcome"] = ("no_check" if not checks else
                                 "match" if any(v == lookup["target"] for _, _, v in checks) else "mismatch")
        log.update(x=x, y=y, q=q, hidden=hidden, requested=requested, available=available,
                   recursive_work=work, fresh_operands=view.fresh_operands.get(parent, 0),
                   actions=actions, proposals=[asdict(p) for p in view.proposals],
                   parent_status=status, parent_hits=stat.hits if stat else None,
                   child_proposed=child in view.proposals,
                   child_verified=child in rules.evidence and rules.verified(child))
        outcomes = Counter(r["outcome"] for r in log["lookups"])
        totals.update(steps=1, errors=int(result.value != actual), derive_steps=int("derive" in actions),
                      reads=len(log["reads"]), lookups=len(log["lookups"]), joins=len(log["joins"]),
                      no_check=outcomes["no_check"], mismatch=outcomes["mismatch"], match=outcomes["match"],
                      checks=sum(len(r["checks"]) for r in log["lookups"]),
                      requested=int(requested), requested_but_missing=int(requested and not available),
                      extra_unresolved=log["extra_unresolved"], extra_too_deep=log["extra_too_deep"],
                      extra_attempts=log["extra_attempts"], generated=len(log["generated"]),
                      proposed=len(view.proposals), pruned=sum(p not in rules.evidence for p in view.proposals),
                      trials=len(trials), votes=len(trace["votes"]))
        steps.append(log)
    if arm in RECURSIVE:
        assert totals["joins"] == rules.discovery_stats.get("subgoal_joins", 0)
        assert sum(r["recursive_work"] for r in steps) == rules.discovery_stats.get("derive_work", 0)
    return dict(seed=seed, sign=sign, arm=arm, config=asdict(cfg), first=first, totals=dict(totals),
                reference_checked=reference is not None, discovery=rules.discovery_stats,
                frozen=_frozen(model, rows[train:]), steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    report = {}
    for arm in args.arms:
        runs = [run(seed, sign, arm) for seed in (7, 17, 27) for sign in (1, -1)]
        totals = {k: sum(r["totals"][k] for r in runs) for k in runs[0]["totals"]}
        frozen = {k: {s: sum(r["frozen"][k][s] for r in runs) for s in scores}
                  for k, scores in runs[0]["frozen"].items()}
        first = {key: [r["first"][key] for r in runs] for key in runs[0]["first"]}
        report[arm] = dict(totals=totals, frozen=frozen, first=first, runs=runs)
        print(arm, report[arm]["totals"], frozen["normal"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
