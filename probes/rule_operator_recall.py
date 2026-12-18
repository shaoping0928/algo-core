"""Diagnose expression coverage, version reuse, and historical rule matching.

The exhaustive comparison archive is local to this probe. It contains
only syntax from predictions actually selected in the past. The native
learner maintains its own archive of validated expressions independently.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import combinations, permutations, product
import json
from math import fsum
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from core.arch.residual_search import ResidualRuleSearch, _show
from core.arch.world_rules import WorldRuleBank


def fresh():
    return WorldRuleBank(1).learners[0]


def feed(model, x, y, baseline=0.):
    trace = {}
    value = model.predict(x, baseline, learn=True, trace=trace)
    model.settle(y)
    return value, trace


def cover(xs, ys, baseline, supplied=None):
    """Balanced, finite-domain representability check, not a holdout."""
    model = ResidualRuleSearch(window=32, interval=32, width=6, trials=4, capacity=12,
                               context_selection=True, fit_baseline=True, specialize=True)
    if supplied is None:
        for i in range(256):
            j = i % len(xs)
            feed(model, xs[j], ys[j], baseline)
    else:
        rule = model._compile(supplied)
        model.expressions[rule.rule_id] = supplied
        with patch.object(model, "_discover"):
            for i in range(2*model.window):
                j = i % len(xs)
                feed(model, xs[j], ys[j], baseline)
    outputs = [model.predict(x, baseline) for x in xs]
    return dict(correct=sum(model.loss(y, v) < 1e-18 for y, v in zip(ys, outputs)),
                total=len(xs), proposals=model.serial, active=model.active(), outputs=outputs)


def operators():
    bits = list(product((False, True), repeat=2))
    truth = {}
    for name, constant in (("raw", ()), ("with_true", (True,))):
        truth[name] = {}
        for values in product((False, True), repeat=4):
            key = "".join(str(int(v)) for v in values)
            truth[name][key] = cover([x + constant for x in bits], values, False)
    pairs = list(product((-2., -1., 1., 2.), repeat=2))
    cases, supplied = {}, {}
    expressions = {
        "y_minus_square": ("sub", "x1", ("mul", "x0", "x0")),
        "le": ("le", "x0", "x1"), "eq": ("eq", "x0", "x1"),
        "abs_difference": ("select", ("le", "x0", "x1"),
                           ("sub", "x1", "x0"), ("sub", "x0", "x1")),
        "max": ("select", ("le", "x0", "x1"), "x1", "x0")}
    for name, fn in (
        ("square_minus_y", lambda x, y: x*x-y), ("y_minus_square", lambda x, y: y-x*x),
        ("negate", lambda x, y: -x), ("abs", lambda x, y: abs(x)),
        ("ratio", lambda x, y: x/y), ("max", max), ("abs_difference", lambda x, y: abs(x-y)),
        ("le", lambda x, y: x <= y), ("eq", lambda x, y: x == y),
    ):
        values = [fn(*x) for x in pairs]
        baseline = False if type(values[0]) is bool else 0.
        cases[name] = cover(pairs, values, baseline)
        if name in expressions:
            supplied[name] = cover(pairs, values, baseline, expressions[name])
    cube = list(product((-1., 1.), repeat=4))
    for n in (3, 4):
        cases[f"product_{n}"] = cover(cube, [float(np.prod(x[:n])) for x in cube], 0.)
    supplied["product_4"] = cover(cube, [float(np.prod(x)) for x in cube], 0.,
                                  ("mul", ("mul", "x0", "x1"), ("mul", "x2", "x3")))
    return dict(boolean=truth, numeric=cases, supplied=supplied)


def inputs(seed, size):
    rng = Random(seed)
    return [tuple(rng.uniform(.5, 1.5) for _ in range(4)) for _ in range(size)]


def samples(seed, kind):
    order = list(range(4))
    Random(seed).shuffle(order)
    noise = Random(seed+200000)
    for x in inputs(seed+100000, 192+128):
        a, b, c, d = (x[i] for i in order)
        y = dict(returning=a+b, composite=c+d-(a+b), rescale=.35+1.4*(a+b),
                 nested=d-(a+b)*c, rebound=c-(a+b)*d,
                 noise=noise.uniform(-1., 1.))[kind]
        yield x, y


def evaluate(model, rows):
    clock = model.clock
    errors = [model.predict(x, 0.)-y for x, y in rows]
    assert model.clock == clock
    return dict(exact=sum(abs(e) < 1e-9 for e in errors),
                mse=fsum(e*e for e in errors)/len(errors), active=model.active())


def native(model, rows, source=None):
    start, first_call, calls, direct = model.clock, None, 0, 0
    report = dict(recall_steps=0, first_recall=None)
    for step, (x, y) in enumerate(rows[:192], 1):
        trace = {}
        prediction = model.predict(x, 0., learn=True, trace=trace)
        winner = trace["winner"]
        if winner is not None:
            origin = model.library.get_rule(winner).metadata.get("recall")
            if origin:
                report["recall_steps"] += 1
                if report["first_recall"] is None:
                    report["first_recall"] = dict(step=step, origin=origin, **trace,
                                                  x=x, issued=prediction, actual=y)
        if winner is not None and source:
            event = next(e for e in reversed(model.session.kernel.episodes)
                         if e.metadata["step"] == model.clock and e.result.metadata["rule_id"] == winner)
            direct += int((winner, event.result.metadata["rule_version"]) == source)
            if any(call.success and (call.transition_id, call.version) == source
                   for call in event.result.trace):
                calls += 1
                if first_call is None:
                    first_call = dict(step=step, winner=winner, expression=trace["expression"],
                                      x=x, issued=prediction, actual=y)
        model.settle(y)
        if step == 32:
            report["proposed"] = [e["expression"] for e in model.events
                                  if e["action"] == "propose" and e["step"] == start+step]
        if step in (96, 192):
            report[str(step)] = evaluate(model, rows[192:])
    return dict(**report, calls=calls, direct=direct, first_call=first_call)


def gaps(seed):
    """Keep the incoming task and fact clock alignment fixed for each delay."""
    results = {}
    rows = list(samples(seed, "composite"))
    # The old and new functions use the same columns, on disjoint inputs.
    order = list(range(4))
    Random(seed).shuffle(order)
    warm = inputs(seed, 192)
    for delay in (0, 32, 64, 96, 256):
        model = fresh()
        for x in warm:
            _, trace = feed(model, x, x[order[0]]+x[order[1]])
        rule = model.library.get_rule(trace["winner"])
        original = (rule.rule_id, rule.version)
        for x in inputs(seed+10000, delay):
            feed(model, x, 0.)
        state = ("active" if rule.status == "active" else
                 "dormant" if original in model._dormant else "unavailable")
        results[str(delay)] = dict(state=state, source=original, profile=len(rule.profile.contexts),
                                   **native(model, rows, original))
    return results


def cooldown(seed):
    """Remove just the known former winner from cooling in a diagnostic copy."""
    rng = Random(seed)
    stream = [(rng.uniform(.5, 1.5), rng.uniform(.5, 1.5)) for _ in range(512)]
    model = fresh()
    for x in stream[:192]:
        _, trace = feed(model, x, x[0]-x[1])
    expr = model.expressions[trace["winner"]]
    for x in stream[192:288]:
        feed(model, x, 0.)
    copy = deepcopy(model)
    result = dict(remaining=[t-model.clock for t, e in model.seen if e == expr])
    for item in list(copy.seen):
        if item[1] == expr:
            copy.seen.remove(item)
    for name, learner in (("native", model), ("released", copy), ("cold", fresh())):
        last_error = 0
        for step, x in enumerate(stream[288:], 1):
            guess, _ = feed(learner, x, x[0]-x[1])
            if abs(guess-(x[0]-x[1])) >= 1e-9:
                last_error = step
        result[name] = last_error+1 if last_error < 224 else None
    return result


def learn_archive(seed):
    """Log winners on one chronological stream, including unrelated formulas."""
    model = fresh()
    order = list(range(4))
    Random(seed).shuffle(order)
    # Rotate the four column roles and include simple and nested distractors.
    phases = [(op, (order[i:]+order[:i])[:3])
              for op, i in product(("add", "mul", "nested"), range(4))]
    Random(seed).shuffle(phases)
    archive = {}
    for index, (op, (i, j, k)) in enumerate(phases):
        stream = inputs(seed+300000+index*1000, 160+256)
        for x in stream[:160]:
            y = {"add": x[i]+x[j], "mul": x[i]*x[j], "nested": (x[i]+x[j])*x[k]}[op]
            trace = {}
            model.predict(x, 0., learn=True, trace=trace)
            if trace["winner"]:
                rule = model.library.get_rule(trace["winner"])
                assert rule.status == "active"
                archive[model.expressions[rule.rule_id]] = (rule.rule_id, rule.version, model.clock)
            model.settle(y)
        for x in stream[160:]:
            feed(model, x, 0.)
    assert not model._operands() and not model.expressions
    return model, archive


def rebind(term, names):
    if isinstance(term, tuple):
        return (term[0], *(rebind(arg, names) for arg in term[1:]))
    return names.get(term, term)


def rank_archive(model, archive, rows, mode, permutation):
    """Rank raw forecasts vs best attainable fit with one local modification."""
    t0 = perf_counter_ns()
    facts = list(model.history)
    assert len(facts) == model.window and all(
        tuple(f.inputs.values()) == x and f.actual == y for f, (x, y) in zip(facts, rows, strict=True))
    visible = list(facts[0].inputs)
    origins = {term: term for term in archive}
    if mode == "raw":
        # Same number of untrained syntax seeds, no historical selection.
        origins = {(op, a, b): None for op in ("add", "mul")
                   for a, b in combinations(visible, 2)}
    if mode.startswith("shuffled"):
        origins = {rebind(term, permutation): term for term in archive}
    if mode.endswith("rebind"):
        for term, source in tuple(origins.items()):
            for old, new in product(visible, repeat=2):
                origins.setdefault(rebind(term, {old: new}), source)
    terms = list(origins)
    z = np.array([[model._evaluate(expr, f) for f in facts] for expr in terms])
    y = np.asarray([f.actual for f in facts])
    local = dict(zip(visible, np.asarray([tuple(f.inputs.values()) for f in facts]).T))
    for i, a in enumerate(visible):
        for j, b in enumerate(visible):
            if j >= i:
                local["add", a, b] = local[a]+local[b]
                local["mul", a, b] = local[a]*local[b]
            if i != j:
                local["sub", a, b] = local[a]-local[b]
    raw = np.mean((y-z)**2, axis=1)
    # For each archived output, compare both sides of subtraction. No new
    # primitive is needed to change the role of a previously useful term.
    w = np.stack(list(local.values()))
    u, v = z[:, None, :], w[None, :, :]
    losses = np.stack([np.mean((y-a)**2, axis=2)
                       for a in (u+v, u-v, v-u, u*v)], axis=1)
    centered = z-z.mean(axis=1, keepdims=True)
    denom = np.sum(centered**2, axis=1)
    slope = np.divide(centered @ (y-y.mean()), denom, out=np.zeros(len(z)), where=denom > 1e-15)
    offset = y.mean()-slope*z.mean(axis=1)
    affine = np.mean((y-offset[:, None]-slope[:, None]*z)**2, axis=1)
    scores = np.column_stack((raw, affine, losses.reshape(len(z), -1)))
    result = {}
    choices = {mode: scores.min(axis=1).argmin()}
    if mode == "adapted":
        choices["direct"] = raw.argmin()
    for strategy, idx in choices.items():
        expr = terms[idx]
        choice = scores[idx].argmin()
        candidate = expr
        if choice == 1:
            candidate = ("add", float(offset[idx]), ("mul", float(slope[idx]), expr))
        elif choice > 1:
            op, col = divmod(choice-2, len(w))
            other = list(local)[col]
            candidate = (("add", expr, other), ("sub", expr, other),
                         ("sub", other, expr), ("mul", expr, other))[op]
        source = origins[expr]
        result[strategy] = dict(term=candidate, expression=_show(candidate), base_term=_show(expr),
                                source=_show(source) if source else None, origin=archive.get(source),
                                searched=len(terms), scores=scores.size,
                                fit_mse=float(scores[idx, choice]))
    return result, (perf_counter_ns()-t0)/1e6


def confirm(candidate, rows):
    """A single diagnostic candidate gets the standard two fresh windows."""
    trial = fresh()
    with patch.object(trial, "_discover"):
        for x, y in rows[:32]:
            feed(trial, x, y)
        rule = trial._compile(candidate)
        trial.expressions[rule.rule_id] = candidate
        assert trial.library.evidence_for(rule.rule_id).tries == 0
        for x, y in rows[32:96]:
            _, trace = feed(trial, x, y)
            assert trace["winner"] is None
    return dict(promoted=rule.status == "active", **evaluate(trial, rows[192:]))


def run(seed):
    output = dict(seed=seed, gaps=gaps(seed), cooldown=cooldown(seed), tasks={})
    model, archive = learn_archive(seed)
    output["archive"] = [_show(expr) for expr in archive]
    keys = tuple(f"x{i}" for i in range(4))
    derangements = [p for p in permutations(keys) if all(a != b for a, b in zip(keys, p))]
    # A bijection preserves the shape and size of the search. Only the
    # historical bindings change, independently of the incoming targets.
    permutation = dict(zip(keys, Random(seed+500000).choice(derangements)))
    output["permutation"] = permutation
    for kind in ("returning", "composite", "rescale", "nested", "rebound", "noise"):
        rows = list(samples(seed, kind))
        task = dict(size=len(archive), cold=native(fresh(), rows))
        # Preserve the native path. Inspect the first window on a copy only.
        inspection = deepcopy(model)
        for x, y in rows[:32]:
            feed(inspection, x, y)
        for mode in ("raw", "adapted", "rebind", "shuffled", "shuffled_rebind"):
            choices, task[mode+"_ms"] = rank_archive(inspection, archive, rows[:32], mode, permutation)
            for name, choice in choices.items():
                candidate = choice.pop("term")
                task[name] = dict(**confirm(candidate, rows), **choice)
        for name, control in (("adapted", "shuffled"), ("rebind", "shuffled_rebind")):
            assert task[name]["scores"] == task[control]["scores"]
        task["native"] = native(deepcopy(model), rows)
        empty = deepcopy(model)
        empty.archive.entries.clear()
        task["without_prior"] = native(empty, rows)
        output["tasks"][kind] = task
    return output


def summary(runs):
    report = {"gaps": {}, "tasks": {}}
    for delay in runs[0]["gaps"]:
        rows = [r["gaps"][delay] for r in runs]
        report["gaps"][delay] = dict(available=sum(r["state"] != "unavailable" for r in rows),
                                      reused=sum(r["calls"] > 0 for r in rows),
                                      exact=sum(r["192"]["exact"] for r in rows))
    for kind in runs[0]["tasks"]:
        rows = [r["tasks"][kind] for r in runs]
        stats = {f"{k}_{s}": sum(r[k][s]["exact"] for r in rows)
                 for k in ("cold", "native", "without_prior") for s in ("96", "192")}
        stats["used_archive"] = sum(r["native"]["recall_steps"] > 0 for r in rows)
        for k in ("raw", "direct", "adapted", "rebind", "shuffled", "shuffled_rebind"):
            stats[k] = dict(promoted=sum(r[k]["promoted"] for r in rows),
                            exact=sum(r[k]["exact"] for r in rows),
                            mse=fsum(r[k]["mse"] for r in rows)/len(rows))
        report["tasks"][kind] = stats
    report["median_rank_ms"] = {k: median(t[k+"_ms"] for r in runs for t in r["tasks"].values())
                                for k in ("raw", "adapted", "rebind")}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(201, 209)))
    parser.add_argument("--out", type=Path, default=Path(
        "results/feedback_integrity/rule_context/operator_recall.json"))
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(run, args.seeds))
    result = dict(summary=summary(runs), operators=operators(), runs=runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(result["summary"], indent=2))
