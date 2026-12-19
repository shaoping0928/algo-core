"""Can a learner recover its own verified extension after a long interruption?

Warm up and return on disjoint versions of the same single-coordinate replay.
In between, use an unrelated synthetic stream to evict both expressions.
Only the ordinary rule bank issues predictions, generates trials and settles
them. No donor graph, tree lookup or formula installation is involved.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from math import fsum
from pathlib import Path
import pickle
from random import Random
from time import perf_counter

from core.arch.world_rules import WorldRuleBank
from probes.rule_property_memory import read
from probes.rule_upgrade_audit import ROOT, SEEDS, issue


WARM, BLOCK, TRAIN, HOLD = 256, 128, 192, 128


def interference(seed, version):
    """Stop old trials, learn a competing prediction, then let it expire."""
    rng = Random(seed+50100)
    for tick in range(3*BLOCK):
        x = [rng.uniform(-1, 1), rng.uniform(-1, 1), float(rng.randrange(3))]
        yield dict(x=x, b=[0.], y=[x[1] if BLOCK <= tick < 2*BLOCK else 0.], version=version)


def advance(banks, fact, meters=None):
    elapsed = [issue(bank, fact) for bank in banks]
    issued = [bank._issued[0][0] for bank in banks]
    selected = []
    for i, bank in enumerate(banks):
        if meters is not None:
            trials = bank.learners[0].pending[-1]
            property_count = sum("property" in rule.metadata for rule, *_ in trials)
            assert property_count <= bank.learners[0].property_slots
            meters[i].update(evaluations=len(trials), property_evaluations=property_count)
        before = perf_counter()
        selected.append(bank.settle(fact["y"])["selected"].get(0))
        if meters is not None:
            meters[i].update(seconds=elapsed[i]+(perf_counter()-before))
    for prediction, choice in zip(issued, selected, strict=True):
        assert prediction == (choice["prediction"] if choice else fact["b"][0])
    return selected


def lineage(bank):
    learner, = bank.learners
    verified = []
    for term, rule in learner._operands().items():
        if rule.status == "active":
            verified.append(dict(term=term, source=[rule.rule_id, rule.version],
                                 step=rule.metadata["verified_step"]))
    links = [(a, b) for a in verified for b in verified
             if a["step"] < b["step"] and a["term"] in b["term"][1:]]
    if not links:
        raise ValueError("no verified child and extension before interference")
    return links[-1]


def cleared(bank):
    learner, = bank.learners
    assert not learner.expressions and not learner._operands() and not learner._dormant
    assert not any(f.actual for f in learner.history)
    assert list(learner.archive.entries) == [("copy", "x1")]
    return dict(clock=learner.clock, archive=list(learner.archive.entries),
                properties=bank.properties.library.summary() if bank.properties else None)


def frozen(bank, held):
    snapshot = pickle.dumps(bank)
    learner, = bank.learners
    errors = [learner.predict(row["x"], row["b"][0]) - row["y"][0] for row in held]
    assert snapshot == pickle.dumps(bank)
    return dict(mse=fsum(e*e for e in errors)/len(held),
                exact=sum(abs(e) < 1e-9 for e in errors),
                active=[term for term, rule in learner._operands().items() if rule.status == "active"])


def compare(seed, facts):
    if any(len(f["x"]) != 3 or len(f["y"]) != 1 for f in facts):
        raise ValueError("expected a single coordinate, two observations and one action")
    warm = [f for f in facts if f["version"] == 1][:WARM]
    later = [f for f in facts if f["version"] == 2][:TRAIN+HOLD]
    if len(warm) != WARM or len(later) != TRAIN+HOLD:
        raise ValueError("incomplete warm-up or return stream")
    banks = [WorldRuleBank(1, review=True, fit_baseline=True, properties=enabled)
             for enabled in (False, True)]
    for bank in banks:
        bank.learners[0].archive.capacity = 1
    for row in warm:
        advance(banks, row)
    child, parent = lineage(banks[0])
    assert lineage(banks[1]) == (child, parent)
    for row in interference(seed, warm[-1]["version"]):
        advance(banks, row)
    arms = [dict(after_interference=cleared(bank), uses=0, property_uses=0, cost=Counter())
            for bank in banks]
    properties = banks[1].properties
    assert not properties.library.summary()["imported"]
    extension, = [e for e in properties.library.extensions(1, 3, 0)
                  if e.term == parent["term"] and e.child == child["term"]]
    assert not extension.imported and list(extension.source) == parent["source"]
    start = banks[0].learners[0].clock
    held = later[TRAIN:]
    retained = banks[1].learners[0]
    checks = []
    for tick, row in enumerate(later[:TRAIN], 1):
        # Retired trials can be collected during settlement. Keep a read-only
        # reference just until this tick closes their two validation windows.
        finishing = [r for r in retained.library.macro_rules()
                     if r.metadata.get("property", {}).get("born") == start+tick-2*retained.window]
        forecasts = advance(banks, row, [arm["cost"] for arm in arms])
        for rule in finishing:
            checks.append(dict(tick=tick, rule=rule.rule_id, status=rule.status,
                               child_gains=rule.metadata["child_gains"]))
        for bank, arm, selected in zip(banks, arms, forecasts, strict=True):
            learner = bank.learners[0]
            assert learner.clock == start+tick
            if selected:
                assert not selected["applied"] and tick > 3*learner.window
                arm.setdefault("first_selection", tick)
                arm["uses"] += 1
                if selected.get("property") is not None:
                    assert bank.properties is not None
                    origin = selected["property"]
                    assert not origin["imported"]
                    assert selected["verified_step"] == origin["born"] + 2*learner.window
                    assert start < selected["verified_step"] < selected["issued_step"] == start+tick
                    arm.setdefault("first_property", dict(tick=tick, x=row["x"],
                                                          actual=row["y"][0], **selected))
                    arm["property_uses"] += 1
            if tick % learner.interval == 0:
                for rule in learner.library.macro_rules():
                    if rule.metadata["born"] == learner.clock:
                        assert rule.status == "candidate"
                        assert not learner.library.evidence_for(rule.rule_id).tries
                        if learner.expressions[rule.rule_id] == parent["term"]:
                            arm.setdefault("first_original_proposal", tick)
            if tick in (96, 160, TRAIN):
                arm[str(tick)] = frozen(bank, held)
            value = selected["prediction"] if selected else row["b"][0]
            error = value - row["y"][0]
            arm.setdefault("errors", []).append(error*error)

    for arm in arms:
        errors = arm.pop("errors")
        arm["online_mse"] = fsum(errors)/len(errors)
        arm["online_exact"] = sum(e < 1e-18 for e in errors)
        arm["recovery_mse"] = fsum(errors[96:160])/64
    events = [e for e in properties.events if e["step"] > start]
    return dict(seed=seed, child=child, extension=parent, key=extension.key,
                local=arms[0], retained=arms[1], extra_slots=banks[1].learners[0].property_slots,
                library=properties.library.summary(), return_events=events, checks=checks)


def replay(seed, directory):
    dim, facts = read(directory, "PointMassGoal", seed)
    if dim != 1:
        raise ValueError("expected a single-coordinate replay")
    return compare(seed, facts)


def summarize(runs):
    summary = {}
    for arm in ("local", "retained"):
        rows = [r[arm] for r in runs]
        stats = summary[arm] = dict(
            online_mse=fsum(r["online_mse"] for r in rows)/len(rows),
            recovery_mse=fsum(r["recovery_mse"] for r in rows)/len(rows),
            online_exact=sum(r["online_exact"] for r in rows),
            property_uses=sum(r["property_uses"] for r in rows),
            evaluations=sum(r["cost"]["evaluations"] for r in rows),
            property_evaluations=sum(r["cost"]["property_evaluations"] for r in rows),
            seconds=fsum(r["cost"]["seconds"] for r in rows),
            first_property=Counter(r["first_property"]["tick"] for r in rows if "first_property" in r))
        for tick in ("96", "160", str(TRAIN)):
            stats[tick] = dict(exact=sum(r[tick]["exact"] for r in rows),
                               mse=fsum(r[tick]["mse"] for r in rows)/len(rows))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT/"upgrade_base")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, default=ROOT/"property_retention.json")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(partial(replay, directory=args.directory), args.seeds))
    summary = summarize(runs)
    data = dict(task="PointMassGoal", warm=WARM, interruption=3*BLOCK, archive_capacity=1,
                train=TRAIN, hold=HOLD, summary=summary, runs=runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(summary, allow_nan=False))
