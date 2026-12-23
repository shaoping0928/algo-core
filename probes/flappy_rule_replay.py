"""Audit raw arrival rules and action alternatives on verified training trajectories.

The simulator and labels are used here only after training. No frame from a
later episode is spliced onto a failed factual or counterfactual trajectory.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import hashlib
from pathlib import Path

import numpy as np

from core.arch.world import make_flappy_env
from probes.flappy_regression_lifecycle import DEFAULT_OUT, read, write


def match(rule, points, raw):
    if rule["kind"] != "boundary" or any(l[0] not in raw for l in rule["literals"]):
        return None
    hit = np.ones(len(points), dtype=bool)
    for col, magnitude, op, cutoff in rule["literals"]:
        values = points[:, raw.index(col)]
        if magnitude:
            values = np.abs(values)
        hit &= values > cutoff if op == ">" else values < cutoff
    return hit


def coverage(rules, points, labels, raw):
    """Check what actually remains covered when particular predicates disappear."""
    survivors = {}
    result = {}
    for item in rules:
        hit = match(item, points, raw)
        if hit is None:
            continue
        if item["state"] in ("active", "decayed"):
            survivors[item["id"]] = hit
    for item in rules:
        hit = match(item, points, raw)
        if hit is None:
            continue
        tp, fp = int((hit & labels).sum()), int((hit & ~labels).sum())
        assert tp == item["replay"]["tp"] and fp == item["replay"]["fp"]
        if item["state"] != "absent":
            continue
        alternatives = {k: int((v & hit & labels).sum()) for k, v in survivors.items()}
        covered = np.zeros_like(hit)
        for v in survivors.values():
            covered |= v
        result[item["id"]] = dict(old_tp=tp, old_fp=fp, covered=int((hit & labels & covered).sum()),
                                  alternatives={k: n for k, n in alternatives.items() if n})
    return result


def fork(env, controls, limit=20):
    """Flip only the issued command. Stop both branches at their first terminal."""
    left, right = deepcopy(env), deepcopy(env)
    diverged = None
    for t, control in enumerate(controls[:limit], 1):
        x, signal, done = left.step(int(control))
        y, alternative, stopped = right.step(1 - int(control) if t == 1 else int(control))
        if diverged is None and not np.array_equal(x, y):
            diverged = t
        if done or stopped:
            return dict(frames=t, divergence=diverged, factual_pain=bool(signal.pain),
                        alternative_pain=bool(alternative.pain))
    return dict(frames=min(limit, len(controls)), divergence=diverged,
                factual_pain=False, alternative_pain=False)


def audit(run):
    factory = make_flappy_env(max_t=2000, lag=3)
    next_seed = run["seed"]
    points, labels, result = [], [], []
    for idx, window in enumerate(run["rounds"]):
        samples = run["rounds"][idx - 1]["samples"] if idx else []
        probes = {sample["step"]: sample for sample in samples}
        observed, checks = [], []
        done = True
        for step, ch in enumerate(window["actions"], 1):
            if done:
                env = factory(next_seed)
                next_seed += 1
                x = env.reset()
            observed.append(x)
            sample = probes.get(step)
            if sample is not None:
                assert sample["action"] == int(ch)
                assert np.array_equal(x, sample["observed"])
                if sample["changed"] or sample["targeted"] or len({sample[k] for k in
                        ("both", "none", "zero", "ungated")}) > 1:
                    checks.append(dict(step=step, episode_seed=next_seed - 1,
                                       action=int(ch), altered=1 - int(ch),
                                       changed=sample["changed"], targeted=sample["targeted"],
                                       scheduled=sample["scheduled"], **fork(env, window["actions"][step-1:])))
            x, signal, done = env.step(int(ch))
            points.append(x)
            labels.append(signal.pain > .5)
        assert hashlib.sha256(np.array(observed, dtype="<f8").tobytes()).hexdigest() == window["obs_hash"]
        assert sum(labels[-500:]) == window["pains"]
        assert len(points) == window["replay_rows"]
        rules = window["rules"] + window["shadow_rules"]
        losses = coverage(rules, np.asarray(points), np.asarray(labels), run["core_cols"])
        result.append(dict(round=idx+1, losses=losses, command_tests=checks))
    return result


def table(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(folder):
    details, groups, rows, choices = {}, defaultdict(list), [], []
    for path in sorted(folder.glob("trace_*.json")):
        run = read(path)
        ref = run["ref"] + ":" + run["mode"]
        groups[ref].append(run)
        key = ref + ":" + str(run["seed"])
        detail = details[key] = audit(run)
        for q, check in zip(run["rounds"], detail, strict=True):
            head = dict(ref=run["ref"], mode=run["mode"], seed=run["seed"], fit_round=q["round"],
                        bank=q["bank"], source="shadow" if q["bank"] == "off" else "fitted")
            all_rows = q["rules"] + q["shadow_rules"]
            for t in all_rows:
                replay, new = t["replay"] or {}, t["forward"] or {}
                rows.append(dict(**head, **{k:t[k] for k in (
                    "kind","id","parent","expr","event","reason","previous_state","state",
                    "previous_credit","credit","support","positives","negatives","uses",
                    "batches","votes","flips","tested")},
                    uses_end=t.get("uses_end"), replay_tp=replay.get("tp"), replay_fp=replay.get("fp"),
                    next_tp=new.get("tp"), next_fp=new.get("fp"), next_fn=new.get("fn"),
                    next_tn=new.get("tn"), still_covered=check["losses"].get(t["id"],{}).get("covered")))
            for t in q["samples"]:
                choices.append(dict(**head, training_round=q["round"]+1, **{k:t[k] for k in
                                    ("step","action","both","zero","ungated","none","scheduled","targeted")},
                                    changed=" ".join(t["changed"])))
    summary = {}
    for ref, runs in groups.items():
        assert len({x["seed"] for x in runs}) == len(runs)
        rounds = [q for r in runs for q in r["rounds"]]
        real = [t for q in rounds for t in q["rules"]]
        shadow = [t for q in rounds for t in q["shadow_rules"]]
        samples = [t for q in rounds for t in q["samples"] if t["scheduled"]]
        short = [folder / f"eval160_{r['ref']}_{r['mode']}_{r['seed']}.json" for r in runs]
        scores = []
        if all(path.exists() for path in short):
            tests = [read(p) for p in short]
            for test, run in zip(tests, runs, strict=True):
                assert test["revision"] == run["revision"] and test["mode"] == run["mode"]
                for a, b in zip(test["rounds"], run["rounds"], strict=True):
                    assert a["actions"] == b["actions"] and a["obs_hash"] == b["obs_hash"]
            scores = [sum(t["rounds"][i]["survived"] for t in tests) for i in range(4)]
        summary[ref] = dict(seeds=[x["seed"] for x in runs], scores=[x["score"] for x in runs],
            verified=[x["verified"] for x in runs], survived160=scores,
            pains=[sum(r["rounds"][i]["pains"] for r in runs) for i in range(4)],
            statuses=Counter(x["event"] for x in real),
            shadow_statuses=Counter(x["event"] for x in shadow),
            scheduled=len(samples), individual=sum(bool(t["changed"]) for t in samples),
            policy_steps=sum(q["policy_steps"] for q in rounds),
            both_vs_none=sum(t["both"]!=t["none"] for t in samples),
            both_vs_zero=sum(t["both"]!=t["zero"] for t in samples),
            both_vs_ungated=sum(t["both"]!=t["ungated"] for t in samples),
            zero_vs_none=sum(t["zero"]!=t["none"] for t in samples))
    write(folder / "replay.json", details)
    write(folder / "summary.json", summary)
    table(folder / "rules.csv", rows)
    table(folder / "decisions.csv", choices)
    print(len(details), "runs,", len(rows), "rule observations,", len(choices), "decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DEFAULT_OUT)
    summarize(parser.parse_args().folder)
