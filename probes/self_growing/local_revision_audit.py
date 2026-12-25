"""Can one edit repair a learned expression without rebuilding the rest?

Compare the frozen source, the selected edit used everywhere, and the same
edit behind its learned activation condition. All see identical new inputs.
"""
import argparse
from collections import Counter, defaultdict
import json
from statistics import mean

import numpy as np

from core.self_growing import SelfGrowingRuntime
from core.self_growing.local_revision import LocalRevision


NAMES = tuple(f"x{i}" for i in range(5))


def learn_source():
    runtime = SelfGrowingRuntime(NAMES)
    for row in np.random.default_rng(3).uniform(-2., 2., (64, len(NAMES))):
        forecast = runtime.predict(row)
        runtime.settle(forecast, float(row[0] * row[1] + row[2]))
    bound, = runtime.store.active_exprs().values()
    return runtime, bound


def cases(seed, n):
    rng = np.random.default_rng(seed)
    inputs = rng.uniform(-2., 2., (n, len(NAMES)))
    inputs[:, 4] = rng.choice((-1., 1.), n)
    a, b, c, d, flag = inputs.T
    shared = a * b
    old = shared + c
    targets = dict(unchanged=old, rebind=shared + d, operator=shared - c,
                   extend=old + d, conditional=shared + np.where(flag < 0, c, -c),
                   two_changes=shared - d,
                   noisy_old=old + rng.normal(0., .3, n))
    return [dict(zip(NAMES, map(float, row))) for row in inputs], targets


def _comparison(item):
    return dict(path=item.edit.path, before=item.edit.before.format(), after=item.edit.after.format(),
                paired=item.paired, changed=item.changed, wins=item.wins, losses=item.losses,
                paired_mean_gain=item.paired_mean_gain, recent_blocks=item.recent_blocks,
                selection_score=item.selection_score)


def _test(study, nodes, targets):
    edit = study.selected.edit if study.selected else None
    errors = defaultdict(list)
    uses = 0
    example = None
    for values, actual in zip(nodes, targets, strict=True):
        base = study.baseline(values)
        alternative = study.evaluate(edit.expression, values) if edit else None
        routed, used = study.predict(values)
        uses += int(used)
        # Missing operands or a singular division fall back to the old rule.
        fixed = alternative if alternative is not None else base
        for name, prediction in (("old", base), ("fixed", fixed), ("routed", routed)):
            errors[name].append(abs(prediction - float(actual)))
        if used and example is None:
            example = dict(nodes=values, old=base, revised=routed, actual=float(actual))
    return dict(anchor=study.anchor.format(), edit=edit.kind if edit else None, path=edit.path if edit else None,
                expression=edit.expression.format() if edit else None, condition=study.condition,
                attempted=len(study.edits), truncated=study.truncated,
                selected=_comparison(study.selected) if edit else None, events=study.events,
                bypasses=[_comparison(c) for c in study.comparisons if c.edit.kind == "bypass"],
                uses=uses, example=example, **{key: mean(values) for key, values in errors.items()})


def run(seed=1001, count=1, *, raw=False, follow_up=False, match_count=False):
    if match_count and not follow_up:
        raise ValueError("--match-count requires --follow-up")
    runtime, bound = learn_source()
    results = defaultdict(list)
    for trial in range(seed, seed + count):
        learning, testing, later = np.random.SeedSequence(trial).spawn(3)
        inputs, tasks = cases(learning, 80)
        held_out, answers = cases(testing, 96)
        if follow_up:
            new_inputs, new_tasks = cases(later, 80)
        for name, y in tasks.items():
            study = LocalRevision(bound, NAMES, atomics=runtime.atomics,
                                  lifted_ops=runtime.store.op_pool.operators)
            study.fit(zip(inputs, y, strict=True))
            branches = {}
            if follow_up:
                # Match the shorter list using only the structure, before seeing
                # any of the second round's outcomes.
                branches["from_edit"] = study.follow_up(limit=len(study.edits) if match_count else None)
                branches["from_source"] = study.follow_up(
                    reuse_edit=False, limit=len(branches["from_edit"].edits) if match_count else None)
                for branch in branches.values():
                    branch.fit(zip(new_inputs, new_tasks[name], strict=True))
            record = _test(study, held_out, answers[name])
            for key, branch in branches.items():
                record[key] = _test(branch, held_out, answers[name])
            results[name].append(dict(seed=trial, **record))
    if raw:
        return dict(source=bound.format_calibrated(), cases=results)
    summary = {}
    for name, rows in results.items():
        summary[name] = dict(
            edits=dict(Counter(row["edit"] or "keep" for row in rows)),
            better=sum(row["routed"] < row["old"] - 1e-9 for row in rows),
            worse=sum(row["routed"] > row["old"] + 1e-9 for row in rows),
            **{key: mean(row[key] for row in rows) for key in ("old", "fixed", "routed", "uses")},
        )
        if follow_up:
            for key in ("from_source", "from_edit"):
                arm = [row[key] for row in rows]
                summary[name][key] = dict(
                    mae=mean(r["routed"] for r in arm),
                    exact=sum(r["routed"] < 1e-9 for r in arm),
                    worse=sum(r["routed"] > r["old"] + 1e-9 for r in arm),
                    attempts=mean(r["attempted"] for r in arm),
                )
    return dict(source=bound.format_calibrated(), start=seed, count=count, cases=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--follow-up", action="store_true",
                        help="compare two edit starting points after 80 additional observations")
    parser.add_argument("--match-count", action="store_true",
                        help="cap both follow-up lists to the shorter candidate count")
    args = parser.parse_args()
    if args.match_count and not args.follow_up:
        parser.error("--match-count requires --follow-up")
    if args.seed < 0 or args.count < 1:
        parser.error("expected a nonnegative seed and a positive count")
    print(json.dumps(run(**vars(args)), indent=2, allow_nan=False))
