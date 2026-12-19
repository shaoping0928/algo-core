"""Read-only audit of world rules around background refits.

All alternative readouts use only issued values and previously settled losses.
No alternative changes the trial pool or policy. 'fresh' truncates recent
gains only, keeping lifetime evidence for tied alternatives. 'without_old'
suppresses prior-version winners. 'veto' suppresses just old residuals when
the new version already has observations with nonpositive mean gain.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from unittest.mock import patch

from core.arch.world_rules import WorldRuleBank
from probes import property_concept_gain as experiment
from probes.rule_upgrade_audit import ROOT


def rank(learner, active, baseline):
    choices = [(learner._rank(rule), rule, value)
               for rule, value in active if value is not None]
    best = max(choices, key=lambda item: item[0], default=None)
    if best and best[0][0] > 0:
        return best[1], best[2]
    return None, baseline


def readout(m, age):
    _, base, _, issued, winner, trials = m.pending
    active = [(rule, value) for rule, _, value, _ in trials if rule.status == "active"]
    chosen, value = rank(m, active, base)
    assert (chosen.rule_id if chosen else None) == winner and value == issued
    # Use the exact production ranking on a detached view. All active rules
    # issued a trial on each observation. Resumption clears the recent deque.
    fresh = value
    current_mean = m._score(chosen) if chosen else 0.
    fresh_name = winner
    if age < m.window and active:
        proxy = object.__new__(type(m))
        proxy.__dict__ = dict(vars(m), recent={
            r.rule_id: list(m.recent.get(r.rule_id, ()))[-age:] if age else []
            for r, _ in active})
        alt, fresh = rank(proxy, active, base)
        fresh_name = alt.rule_id if alt else None
        current_mean = proxy._score(chosen) if chosen else 0.
    if not chosen:
        return dict(category="background", baseline=base, actual_readout=value,
                    fresh=fresh, without_old=value, veto=value)
    md = chosen.metadata
    old = md["verified_revision"] < m.archive.revision
    depends = "baseline" in [s.name for s in chosen.slots]
    category = "concept" if md.get("property", {}).get("concept") else (
        "other_property" if "property" in md else "ordinary")
    _, skip = rank(m, [(r, v) for r, v in active
                       if r.metadata["verified_revision"] == m.archive.revision], base)
    return dict(category=category, old=old, depends=depends, winner=winner,
                term=m.expressions[winner], verified=md["verified_step"],
                verified_revision=md["verified_revision"], actual_readout=value,
                full_mean=m._score(chosen), current_mean=current_mean,
                baseline=base, fresh=fresh, fresh_name=fresh_name, without_old=skip,
                veto=base if old and depends and age and current_mean <= 0 else value)


def summarize(rows):
    n = len(rows)
    if not n:
        return dict(n=0)
    losses = {k: [(r[k]-r["y"])**2 for r in rows]
              for k in ("baseline", "actual_readout", "fresh", "without_old", "veto")}
    main = losses["actual_readout"]
    out = dict(n=n, selected=sum(r["category"] != "background" for r in rows))
    for k, values in losses.items():
        out[k+"_mse"] = fsum(values)/n
        if k != "actual_readout":
            out[k+"_excess_sse"] = fsum(a-b for a, b in zip(values, main))
            out[k+"_wins"] = sum(a < b for a, b in zip(values, main))
            out[k+"_losses"] = sum(a > b for a, b in zip(values, main))
    return out


def breakdown(rows):
    old = [r for r in rows if r.get("old")]
    current = [r for r in rows if r.get("old") is False]
    early = [r for r in old if r["age"] < 32]
    oppose = [r for r in early if r["age"] and r["current_mean"] <= 0]
    scopes = dict(all=rows, carried=old, current=current, carried_first32=early,
                  carried_later=[r for r in old if r["age"] >= 32],
                  just_refit=[r for r in early if not r["age"]],
                  opposed=oppose,
                  early_changed=[r for r in early if r["fresh"] != r["actual_readout"]])
    for key, group in (("early", early), ("current", current), ("carried", old)):
        for kind in ("ordinary", "other_property", "concept"):
            scopes[key+"_"+kind] = [r for r in group if r["category"] == kind]
        for flag in (True, False):
            name = "residual" if flag else "standalone"
            scopes[key+"_"+name] = [r for r in group if r["depends"] == flag]
    return {k: summarize(v) for k, v in scopes.items()}


def run(job):
    task, seed = job
    rows, mixed, counters = [], [], Counter()
    original = WorldRuleBank.settle
    version, age = None, 0

    def snapshot(bank, observed, **kw):
        nonlocal version, age
        assert not bank.control.allowed()
        if bank.control.version != version:
            version, age = bank.control.version, 0
        step = bank.learners[0].clock + 1
        pending = []
        for i, m in enumerate(bank.learners):
            assert m.window == 32 and m.archive.revision == version
            r = readout(m, age)
            r.update(step=step, coord=i, version=version, age=age)
            pending.append(r)
        trials = [(i, r) for i, m in enumerate(bank.learners)
                  for r, *_ in m.pending[-1] if r.status == "candidate"]
        result = original(bank, observed, **kw)
        for r, y in zip(pending, observed, strict=True):
            r.update(y=float(y))
            rows.append(r)
        for i, rule in trials:
            if rule.metadata.get("verified_step") != step:
                continue
            counters["promotions"] += 1
            birth = rule.metadata["born"]
            if birth < step-age-1:
                counters["mixed_promotions"] += 1
                mixed.append(dict(step=step, coord=i, version=version,
                                  old_observations=step-age-1-birth, rule=rule.rule_id,
                                  expression=rule.metadata["expression"]))
        age += 1
        return result

    with patch.object(experiment, "TASK", task), patch.object(WorldRuleBank, "settle", snapshot):
        trace, forecasts, _, _ = experiment.train(seed, True)
    digest = sha256()
    for p, forecast in zip([t[:3] for t in trace if t[-1]], forecasts, strict=True):
        digest.update(repr((p, forecast[0])).encode())
    examples = [r for r in rows if r.get("old") and r["age"] < 32]
    for record in mixed:
        selected = [r for r in rows if r["coord"] == record["coord"] and
                    r.get("winner") == record["rule"]]
        record.update(selected=summarize(selected),
                      first=selected[:1], last=selected[-1:])
    report = dict(task=task, seed=seed, facts_hash=digest.hexdigest(),
                  promotions=counters["promotions"], mixed=mixed, stats=breakdown(rows),
                  boundary_trace=examples)
    return report, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--tasks", nargs="+", default=list(experiment.FACTORIES))
    parser.add_argument("--out", type=Path, default=ROOT/"property_refit_trace.json")
    args = parser.parse_args()
    jobs = [(task, seed) for task in args.tasks for seed in
            experiment.OLD + (experiment.FRESH if task == experiment.TASK else ())]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run, jobs))
    summary = {}
    for task in args.tasks:
        records = [r for model, rows in results if model["task"] == task for r in rows]
        summary[task] = breakdown(records)
        print(task, summary[task]["carried_first32"])
    data = dict(summary=summary, rows=[model for model, _ in results])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
