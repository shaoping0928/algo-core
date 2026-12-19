"""Replay one frozen property library against a cold local learner.

Both banks continue normal discovery on the same recorded actions. They
issue their forecasts before either sees the next observation. The primary
denominator includes every target, including those never offered a transfer.

For a fresh checkout run python -m probes.property_transfer_audit --record-missing
to record missing factual traces and run the comparison. Existing traces are
reused. --check-local additionally needs the older property_ties reports.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
import json
from math import fsum, isclose
from pathlib import Path

from core.arch.world_rules import WorldRuleBank
from probes.rule_property_memory import read
from probes.rule_upgrade_audit import FACTORIES, ROOT, capture, issue


START, STOP = 97, 256
TOL = 1e-9


def source_library(directory, task, seed):
    dim, facts = read(directory, task, seed)
    bank = WorldRuleBank(dim, review=True, fit_baseline=True, properties=True)
    for f in facts:
        issue(bank, f)
        bank.settle(f["y"])
    assert all(m.clock == len(facts) for m in bank.learners)
    return bank.properties.library, len(facts)


def measure(rows):
    scores = Counter(positions=len(rows))
    for row in rows:
        a, b = (abs(row[k] - row["actual"]) < TOL for k in ("local", "transfer"))
        scores.update(local_exact=a, transfer_exact=b, gained=b and not a, lost=a and not b,
                      property_uses=row["property"] is not None, local_trials=row["local_trials"],
                      imported_uses=bool(row["property"] and row["property"]["imported"]),
                      transfer_trials=row["transfer_trials"], property_trials=len(row["candidates"]),
                      child_checks=len(row["children"]))
    for key in ("local", "transfer"):
        scores[key+"_mse"] = fsum((r[key] - r["actual"])**2 for r in rows)/len(rows)
    return scores


def aggregate(parts):
    result = Counter()
    for item in parts:
        result.update(item)
    count = result["positions"]
    for key in ("local", "transfer"):
        result[key+"_mse"] = fsum(p[key+"_mse"] * p["positions"] for p in parts)/count
        result[key+"_rate"] = result[key+"_exact"]/count
    result["mse_gain"] = result["local_mse"] - result["transfer_mse"]
    return result


def describe(target, rows, events):
    """Trace the first changed output and decisions around ambiguous forecasts."""
    first = next((r["step"] for r in rows if abs(r["local"] - r["transfer"]) >= TOL), None)
    uses = [r for r in rows if r["property"] is not None]
    initial = uses[0]["step"] if uses else None
    errors = [r["step"] for r in uses if abs(r["transfer"] - r["actual"]) >= TOL]
    points = {first, initial, *errors[:1], *errors[-1:]} - {None}
    actions = Counter(e["action"] for e in events)
    for event in events:
        if event["action"] != "promote":
            continue
        # Independently recompute the marginal gain over the transferred
        # subexpression, using only values captured before each settlement.
        rid = event["rule_id"]
        validation = rows[event["property"]["born"]:event["step"]]
        margins = []
        for r in validation:
            child, pred, y = r["children"][rid], r["candidates"][rid], r["actual"]
            margins.append((child-y)**2 - (pred-y)**2 if None not in (child, pred) else 0.)
        n = len(margins)//2
        halves = [fsum(margins[:n]), fsum(margins[n:])]
        assert min(halves) >= 0 and max(halves) > 0
        event["mean_gain_vs_child"] = [g/n for g in halves]
    record = dict(target=target, online=measure(rows), late=measure(rows[START-1:]),
                  actions=actions, events=events, first_use=initial,
                  first_change=first, property_errors=len(errors))
    disagreements = [e["step"] for e in events if e["action"] == "diverge"]
    changes = [b["step"] for a, b in zip(rows, rows[1:])
               if a["property"] and b["winner"] != a["winner"]]
    record["switches"] = changes
    points.update(changes)
    if disagreements:
        tick = disagreements[0]
        record["first_divergence"] = tick
        points.add(tick)
        # Include recurrence after a gap even if the winner did not change.
        points.update(t for last, t in zip(disagreements, disagreements[1:]) if t > last+1)
        if tick < STOP:
            # Do not credit the system for a repair on the very observation
            # that disambiguated two previously indistinguishable expressions.
            record["after_divergence"] = measure(rows[tick:])
    focus = {t + offset for t in points for offset in (-1, 0, 1, 2)}
    record["trace"] = [r for r in rows if r["step"] in focus]
    return record


def run(job):
    library, cohort, directory, task, seed = job
    dim, facts = read(directory, task, seed)
    facts = facts[:STOP]
    if len(facts) != STOP or len({f["version"] for f in facts}) != 1:
        raise ValueError("expected eight complete windows before refit")
    local = WorldRuleBank(dim, review=True, fit_baseline=True)
    transfer = WorldRuleBank(dim, review=True, fit_baseline=True, properties=True)
    frozen = library.snapshot()
    transfer.import_properties(library)
    imported = transfer.properties.library.summary()["imported"]
    banks = local, transfer
    assert all(a.capacity == b.capacity - b.property_slots
               for a, b in zip(local.learners, transfer.learners, strict=True))
    for bank in banks:
        assert all(m.clock == 0 and m.interval == m.window == 32 and m.trials == 3
                   for m in bank.learners)
    streams = [[] for _ in range(dim)]
    events = [[] for _ in range(dim)]
    for step, fact in enumerate(facts, 1):
        for bank in banks:
            issue(bank, fact)
        # Snapshot the numeric predictions before settlement, including fallback.
        issued = [tuple(float(item[0]) for item in bank._issued) for bank in banks]
        trials = [[len(m.pending[-1]) for m in bank.learners] for bank in banks]
        candidates = [{rule.rule_id: value for rule, _, value, _ in m.pending[-1]
                       if "property" in rule.metadata} for m in transfer.learners]
        children = [{rule.rule_id: branches[-1] for rule, _, _, branches in m.pending[-1]
                     if rule.status == "candidate" and "property" in rule.metadata}
                    for m in transfer.learners]
        scores = [{rule.rule_id: m._rank(rule) for rule, _, _, _ in m.pending[-1]
                   if rule.status == "active" and "property" in rule.metadata} for m in transfer.learners]
        winners = [winner for _, _, winner in transfer._issued]
        origins = [deepcopy(m.library.get_rule(rid).metadata.get("property")) if rid else None
                   for rid, m in zip(winners, transfer.learners)]
        actual = fact["y"]
        old, new = (b.settle(actual) for b in banks)
        assert old["baseline_mse"] == new["baseline_mse"]
        for feedback, values in zip((old, new), issued):
            for i, y in enumerate(values):
                pick = feedback["selected"].get(i, {})
                assert not pick.get("applied")
                assert y == pick.get("prediction", fact["b"][i])
            assert isclose(feedback["mse"], fsum((v-y)**2 for v, y in zip(values, actual))/dim,
                           rel_tol=1e-12, abs_tol=1e-25)
        for event in transfer.properties.events:
            if event["step"] == step:
                i = event["target"]
                if event["action"] == "diverge":
                    assert event["actual"] == actual[i] and event["winner"] == winners[i]
                    assert all(candidates[i][k] == v for k, v in event["predictions"].items())
                elif event["action"] == "propose":
                    assert event["rule_id"] not in candidates[i]
                elif event["action"] == "promote":
                    assert step == event["property"]["born"] + 2*transfer.learners[i].window
                events[event["target"]].append(deepcopy(event))
        for i, y in enumerate(actual):
            a = old["selected"].get(i, {})
            b = new["selected"].get(i, {})
            assert b.get("rule_id") == winners[i]
            if origins[i]:
                origins[i]["source"] = list(origins[i]["source"])
                assert origins[i]["born"] < b["verified_step"] < step
            assert origins[i] == b.get("property")
            streams[i].append(dict(step=step, episode=fact["episode"], episode_step=fact["step"],
                                   inputs=fact["x"], background=fact["b"][i], actual=y,
                                   local=issued[0][i], transfer=issued[1][i],
                                   local_expr=a.get("expression"), transfer_expr=b.get("expression"),
                                   local_trials=trials[0][i], transfer_trials=trials[1][i],
                                   candidates=candidates[i], children=children[i], active_ranks=scores[i],
                                   winner=winners[i], property=origins[i]))
    assert all(m.clock == STOP for b in banks for m in b.learners)
    assert library.snapshot() == frozen
    records = [describe(i, stream, events[i]) for i, stream in enumerate(streams)]
    return dict(cohort=cohort, task=task, seed=seed, records=records, imported_links=imported,
                local_slots=local.learners[0].capacity, property_slots=transfer.learners[0].property_slots)


def summarize(runs):
    records = [record for r in runs for record in r["records"]]
    def pooled(items):
        return {k: aggregate([r[k] for r in items]) for k in ("online", "late")}
    counts = Counter()
    for r in records:
        counts.update(r["actions"])
    by_target = {target: pooled([r for r in records if r["target"] == target])
                 for target in sorted({r["target"] for r in records})}
    return dict(seeds=len(runs), actions=counts, by_target=by_target, **pooled(records))


def check_local(rows, previous):
    """Earlier offline probe reported local errors only on proposed targets."""
    old = {(r["task"], r["seed"], q["target"]): q for r in previous["rows"]
           for q in r["records"]}
    for run in rows:
        for record in run["records"]:
            before = old[run["task"], run["seed"], record["target"]]
            if before["trial"]:
                now = record["late"]
                assert now["local_exact"] == before.get("local_exact", 0)
                assert isclose(now["local_mse"], before["local"], rel_tol=1e-12, abs_tol=1e-25)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=FACTORIES, default="PointMassGoal")
    parser.add_argument("--source-seed", type=int, default=7301)
    parser.add_argument("--source-dir", type=Path, default=ROOT/"upgrade_base")
    parser.add_argument("--directory", type=Path, default=ROOT/"new_transfer_facts")
    parser.add_argument("--fresh-dir", type=Path, default=ROOT/"property_fresh")
    parser.add_argument("--tasks", nargs="+", choices=FACTORIES, default=list(FACTORIES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(12101, 13001, 200)))
    parser.add_argument("--fresh-seeds", nargs="*", type=int, default=list(range(13101, 15001, 200)))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--record-missing", action="store_true",
                        help="Record missing input trajectories via rule_upgrade_audit.capture")
    parser.add_argument("--check-local", action="store_true",
                        help="Reproduce the local arm of property_ties*.json on prior targets")
    parser.add_argument("--out", type=Path, default=ROOT/"property_transfer.json")
    args = parser.parse_args()
    if args.source_seed in args.seeds + args.fresh_seeds or set(args.seeds) & set(args.fresh_seeds):
        parser.error("keep the source and the two recipient batches disjoint")
    jobs = list(product(["initial"], [args.directory], args.tasks, args.seeds))
    if "RegimePointMass" in args.tasks:
        jobs.extend(product(["additional"], [args.fresh_dir], ["RegimePointMass"], args.fresh_seeds))
    reports = {"initial": "property_ties.json", "additional": "property_ties_fresh.json"}
    if args.check_local:
        for cohort in sorted({job[0] for job in jobs}):
            path = ROOT/reports[cohort]
            if not path.is_file():
                parser.error(f"--check-local needs {path} from probes.rule_property_memory. "
                             "Omit --check-local to run independently.")
    required = [(args.source, args.source_seed, args.source_dir)]
    required.extend((task, seed, directory) for _, directory, task, seed in jobs)
    missing = [(task, seed, directory) for task, seed, directory in dict.fromkeys(required)
               if not (directory/f"{task}_{seed}.json.gz").is_file()]
    if missing and not args.record_missing:
        parser.error(f"{len(missing)} missing traces, rerun with --record-missing")
    if missing:
        for _, _, directory in missing:
            directory.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for recorded in pool.map(capture, missing):
                print("recorded", recorded["task"], recorded["seed"], recorded["settled"], flush=True)
    library, observed = source_library(args.source_dir, args.source, args.source_seed)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, ((library, *job) for job in jobs)))
    summary = {}
    for cohort, name in reports.items():
        group = [r for r in rows if r["cohort"] == cohort]
        if not group:
            continue
        if args.check_local:
            check_local(group, json.loads((ROOT/name).read_text(encoding="utf8")))
        summary[cohort] = {}
        for task in sorted({r["task"] for r in group}):
            data = summarize([r for r in group if r["task"] == task])
            summary[cohort][task] = data
            print(cohort, task, json.dumps(data["late"]))
    report = dict(source=dict(task=args.source, seed=args.source_seed, steps=observed,
                              library=library.summary(), snapshot=library.snapshot()),
                  online=[1, STOP], late=[START, STOP], tolerance=TOL,
                  checked_local=args.check_local, summary=summary, rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")
