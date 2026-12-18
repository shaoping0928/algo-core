"""Compare isolated and shared coordinates on identical future observations.

All arms use the same new inputs, actions, labels and background forecasts.
The warm arms differ in the source labels or permission to share. The
wrong source is a structural distractor on the same input columns, not
independent noise. The probe never inserts rules, triggers discovery or
authorizes planning.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from math import fsum
from pathlib import Path
import pickle
from random import Random

import numpy as np

from core.arch.world_rules import WorldRuleBank


ARMS = ("cold", "private", "wrong", "shared", "mixed")
TASKS = ("unchanged", "compose", "rebind", "affine", "noise")
WARM, GAP, TRAIN, HOLD = 160, 128, 192, 128
SEEDS = (*range(201, 209), *range(301, 309))


def stream(seed, size):
    rng = Random(seed)
    return [(tuple(rng.uniform(.5, 1.5) for _ in range(4)), rng.randrange(2))
            for _ in range(size)]


def issue(bank, x, action):
    # Each issue precedes even the computation of this step's targets.
    prediction = np.zeros((1, len(bank.learners)))
    bank.apply(np.asarray([x]), [action], prediction, learn=True)
    assert not prediction.any() and not bank.control.allowed()


def prepare(arm, warm, columns, roles):
    target, source, decoy = roles
    bank = WorldRuleBank(len(roles), review=True, share=arm != "private")
    if arm != "cold":
        for i, (x, action) in enumerate(warm):
            issue(bank, x, action)
            y = np.zeros(len(roles))
            if i < WARM:
                a, b, c, _ = (x[k] for k in columns)
                y[source] = a*b+c if arm == "wrong" else (a+b)*c
                if arm == "mixed":
                    y[decoy] = a*b+c
            bank.settle(y)
    # No active or dormant operand can stand in for historical transfer.
    assert all(not m._operands() and not m.expressions for m in bank.learners)
    assert not bank.learners[target].archive.entries
    origins = {}
    for coord, learner in enumerate(bank.learners):
        for item in learner.archive.entries.values():
            origins[coord, *item.source] = item
    return bank, origins


def future(kind, x, columns, noise):
    a, b, c, d = (x[k] for k in columns)
    parent = (a+b)*c
    return dict(unchanged=parent, compose=d-parent, rebind=c-(a+b)*d,
                affine=.35+1.4*parent, noise=noise)[kind]


def frozen(bank, target, held, columns, kind):
    # Read the coordinate's shadow forecast, independently of permission
    # to put it into a beam. Evaluation must leave the bank unchanged.
    snapshot = pickle.dumps(bank)
    learner = bank.learners[target]
    errors = [learner.predict((*x, float(action)), 0.) - future(kind, x, columns, noise)
              for (x, action), noise in held]
    result = np.zeros((len(held), len(bank.learners)))
    bank.apply(np.asarray([x for (x, _), _ in held]),
               [action for (_, action), _ in held], result)
    assert not result.any() and pickle.dumps(bank) == snapshot
    return dict(exact=sum(abs(e) < 1e-9 for e in errors),
                mse=fsum(e*e for e in errors)/len(errors), active=learner.active())


def trace_origin(recall, origins):
    key = (recall["source_target"], *recall["source"])
    item = origins[key]
    assert item.stored_step == recall["stored_step"]
    return item


def branch(initial, origins, rows, columns, roles, kind):
    bank = deepcopy(initial)
    target, source, decoy = roles
    learner = bank.learners[target]
    start = learner.clock
    counts = Counter()
    report = {}
    errors = []
    borrowed = {}
    for step, ((x, action), noise) in enumerate(rows[:TRAIN], 1):
        issue(bank, x, action)
        actual = np.zeros(len(roles))
        actual[target] = future(kind, x, columns, noise)
        feedback = bank.settle(actual)
        assert all(m.clock == start+step for m in bank.learners)
        record = feedback["selected"].get(target)
        errors.append((float(actual[target]) - (record["prediction"] if record else 0.))**2)
        if record:
            assert not record["applied"]
            report.setdefault("first_selection", step)
            recall = record.get("recall", {})
            if "source_target" in recall:
                prior = trace_origin(recall, origins)
                assert recall["source_target"] in (source, decoy)
                born = borrowed[record["rule_id"], record["version"]]
                assert step > born + 2*learner.window
                counts["cross_selected"] += 1
                counts["decoy_selected"] += recall["source_target"] == decoy
                counts["cross_errors"] += errors[-1] >= 1e-18
                if "first_cross" not in report:
                    report["first_cross"] = dict(step=step, x=x, action=action,
                                                  source_term=prior.term,
                                                  actual=float(actual[target]), **record)
        if learner.clock % learner.interval == 0:
            fresh = [r for r in learner.library.macro_rules() if r.metadata["born"] == learner.clock]
            assert len(fresh) <= learner.trials
            counts["proposed"] += len(fresh)
            prior_count = len(borrowed)
            for rule in fresh:
                recall = rule.metadata.get("recall", {})
                if "source_target" not in recall:
                    continue
                trace_origin(recall, origins)
                assert learner.library.evidence_for(rule.rule_id).tries == 0
                assert rule.status == "candidate" and recall["stored_step"] <= start
                borrowed[rule.rule_id, rule.version] = step
                counts["cross_proposed"] += 1
                report.setdefault("first_proposal", step)
            assert len(borrowed) - prior_count <= 1
            for rule in learner.library.macro_rules():
                key = (rule.rule_id, rule.version)
                if key in borrowed and borrowed[key]+2*learner.window == step:
                    counts["cross_promoted"] += rule.status == "active"
        if step in (96, TRAIN):
            report[str(step)] = frozen(bank, target, rows[TRAIN:], columns, kind)
    return dict(**report, counts=counts, online_mse=fsum(errors)/TRAIN)


def run(seed):
    columns = Random(seed).sample(range(4), 4)
    roles = Random(seed+10000).sample(range(3), 3)
    warm = stream(seed+20000, WARM+GAP)
    noise = Random(seed+30000)
    rows = [(row, noise.uniform(-1., 1.)) for row in stream(seed+40000, TRAIN+HOLD)]
    tasks, history = {}, {}
    for arm in ARMS:
        initial, origins = prepare(arm, warm, columns, roles)
        history[arm] = [dict(coordinate=k[0], version=k[1:], term=v.term,
                             step=v.stored_step) for k, v in origins.items()]
        tasks[arm] = {kind: branch(initial, origins, rows, columns, roles, kind) for kind in TASKS}
    return dict(seed=seed, columns=columns, roles=roles, history=history, tasks=tasks)


def summarize(runs):
    summary = {}
    for kind in TASKS:
        arms = summary[kind] = {}
        for arm in ARMS:
            group = [r["tasks"][arm][kind] for r in runs]
            counts = Counter(proposed=0, cross_proposed=0, cross_promoted=0,
                             cross_selected=0, decoy_selected=0, cross_errors=0)
            for result in group:
                counts.update(result["counts"])
            first = Counter(r["first_cross"]["step"] for r in group if "first_cross" in r)
            arms[arm] = dict(counts=counts, first_cross_steps=first,
                             online_mse=fsum(r["online_mse"] for r in group)/len(group))
            for step in ("96", str(TRAIN)):
                delta = [r["tasks"]["private"][kind][step]["mse"] - choice[step]["mse"]
                         for r, choice in zip(runs, group, strict=True)]
                arms[arm][step] = dict(exact=sum(r[step]["exact"] for r in group),
                                       active=sum(bool(r[step]["active"]) for r in group),
                                       mse=fsum(r[step]["mse"] for r in group)/len(group),
                                       gain_vs_private=fsum(delta)/len(delta),
                                       improved=sum(d > 1e-12 for d in delta),
                                       worsened=sum(d < -1e-12 for d in delta))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(
        "results/feedback_integrity/rule_context/coordinate_transfer.json"))
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(run, args.seeds))
    summary = summarize(runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(warm=WARM, gap=GAP, train=TRAIN, hold=HOLD,
                                        summary=summary, runs=runs), indent=2, allow_nan=False),
                        encoding="utf8")
    for kind, arms in summary.items():
        print(kind, {k: (v["96"]["exact"], v["192"]["exact"], v["counts"]["cross_selected"])
                     for k, v in arms.items()})
