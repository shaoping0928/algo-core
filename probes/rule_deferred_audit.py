"""Score deferred loans against the actual local cohort, without issuing credit.

The search chooses an expression before any of its evaluation rows arrive.
Only the probe retains the facts. Nothing is fitted on the two validation
windows or on the subsequent observation window.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import product
import json
from math import fsum
from pathlib import Path
from types import SimpleNamespace

from core.arch.world_rules import WorldRuleBank
from probes.rule_retention_audit import FACTORIES, validation
from probes.rule_upgrade_audit import ROOT, SEEDS, issue


def score(learner, expr, facts):
    errors, margins = [], []
    for fact in facts:
        pred = learner._evaluate(expr, fact)
        loss = learner.loss(fact.baseline if pred is None else pred, fact.actual)
        errors.append(loss)
        if expr[0] == "select":
            arms = [learner._evaluate(t, fact) for t in expr[2:]]
            margins.append(tuple(learner.loss(a, fact.actual) - loss
                                 if pred is not None and a is not None else 0. for a in arms))
    return errors, list(zip(*margins))


def diagnose(learner, event, local, history, revisions):
    t, n = event["step"], learner.window
    result = dict(**event, local=[r.metadata["expression"] for r, _ in local])
    future = history[t:t+2*n]
    if len(future) < 2*n:
        return dict(result, failed=["unfinished"])
    trial = SimpleNamespace(rule_id="deferred", version=0, status="offline",
                            metadata=dict(expression=event["expression"], born=t))
    errors, margins = score(learner, event["term"], future)
    pairs = [(f.error - e, learner.loss(f.baseline, f.actual) - e)
             for f, e in zip(future, errors, strict=True)]
    checks = validation(learner, trial, pairs, margins)
    if revisions[t+2*n-1] != event["recall"]["revision"]:
        checks["failed"].append("refit")
    result.update(checks)
    result["local_promoted"] = [r.metadata["expression"] for r, _ in local
                                if r.metadata.get("verified_step") == t+2*n]
    result["last_promoted"] = local[-1][0].metadata.get("verified_step") == t+2*n
    result["vs_local"] = []
    for _, term in local:
        other, _ = score(learner, term, future)
        result["vs_local"].append([fsum(a-b for a, b in zip(other[j:j+n], errors[j:j+n]))/n
                                   for j in (0, n)])
    held = history[t+2*n:t+3*n]
    if len(held) == n and revisions[t+3*n-1] == event["recall"]["revision"]:
        losses, _ = score(learner, event["term"], held)
        result["held_gain"] = fsum(f.error-e for f, e in zip(held, losses))/n
    return result


def replay(job):
    task, seed, directory = job
    with gzip.open(directory / f"{task}_{seed}.json.gz", "rt", encoding="utf8") as f:
        info = json.load(f)
    bank = WorldRuleBank(info["dim"], share=True, fit_baseline=True)
    history = [[] for _ in bank.learners]
    revisions, pending = [], []
    for t, fact in enumerate(info["facts"], 1):
        issue(bank, fact)
        bank.settle(fact["y"])
        revisions.append(bank.learners[0].archive.revision)
        for learner, traces in zip(bank.learners, history):
            traces.append(learner.history[-1])
            if t % learner.interval:
                continue
            for event in reversed(learner.events):
                if event["step"] < t:
                    break
                if event["action"] != "defer":
                    continue
                local = [(r, learner.expressions[r.rule_id])
                         for r in learner.library.macro_rules() if r.metadata["born"] == t]
                assert len(local) == learner.trials
                pending.append((learner, event, local, traces))
    rows = [diagnose(*args, revisions) for args in pending]
    # One source can be adapted repeatedly. Keep the observations, but
    # flag overlapping windows rather than counting them as independent.
    seen = {}
    for r in rows:
        origin = r["recall"]
        key = (r["target"], origin.get("source_target"), origin["source"], origin["binding"])
        r["first_binding"] = key not in seen
        r["overlap"] = key in seen and r["step"] < seen[key]
        seen[key] = r["step"] + 2*bank.learners[r["target"]].window
    return dict(seed=seed, task=task, deferred=rows)


def summarize(rows):
    passed = [r for r in rows if not r["failed"]]
    later = [r["held_gain"] for r in passed if "held_gain" in r]
    return dict(deferred=len(rows), completed=sum("vs_local" in r for r in rows),
                distinct_bindings=sum(r["first_binding"] for r in rows),
                overlap=sum(r["overlap"] for r in rows),
                failed=Counter(reason for row in rows for reason in row["failed"]),
                local_last_promoted=sum(r.get("last_promoted", False) for r in rows),
                passed=len(passed), beat_every_local_mean=sum(
                    all(fsum(steps) > 0 for steps in r["vs_local"]) for r in passed),
                held_count=len(later), held_positive=sum(d > 0 for d in later),
                held_mean_gain=fsum(later)/len(later) if later else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--tasks", nargs="+", choices=FACTORIES, default=list(FACTORIES))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--directory", type=Path, default=ROOT/"upgrade_base")
    parser.add_argument("--out", type=Path, default=ROOT/"deferred.json")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(replay, product(args.tasks, args.seeds, [args.directory])))
    summary = {task: summarize([r for run in runs if run["task"] == task for r in run["deferred"]])
               for task in args.tasks}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, runs=runs), indent=2, allow_nan=False),
                        encoding="utf8")
    print(json.dumps(summary))
