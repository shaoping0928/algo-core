"""Separate extra local trials, archived formulas, edits and competing explanations.

All arms issue predictions on one recorded stream before receiving the next fact.
The wide local arm matches the maximum number of live rules and new trials,
not the cost of screening a formula or the number of checks actually issued.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from numbers import Real
from pathlib import Path

from core.arch.property_library import PropertyLibrary
from core.arch.property_memory import PropertyMemory
from core.arch.residual_search import ResidualRuleSearch
from core.arch.rule_archive import StoredExpression, _slots
from core.arch.rule_numeric import numeric_values
from core.arch.world_rules import WorldRuleBank
from probes.property_transfer_audit import ROOT, START, STOP, TOL, issue, read


class _Unedited(PropertyMemory):
    def _operands(self, *args):
        return ()


class _OneAtATime(PropertyMemory):
    def _shortlist(self, *args):
        return (super()._shortlist(*args) or [])[:1]


ARMS = ("local", "wide", "flat", "own", "direct", "single", "transfer")


def make_bank(dim, width, name, library):
    enabled = name in ("own", "direct", "single", "transfer")
    bank = WorldRuleBank(dim, review=True, fit_baseline=True, properties=enabled)
    if name in ("wide", "flat"):
        # Give every extra proposal and execution slot to ordinary discovery.
        bank.learners = tuple(ResidualRuleSearch(
            target=i, width=6, trials=6, interval=32, capacity=15,
            context_selection=True, fit_baseline=True) for i in range(dim))
    if name == "flat":
        # Use the identical role mapping. Give the existing archive both
        # expressions separately, with no property links or donor credit.
        portable = PropertyLibrary()
        portable.merge(library)
        for learner in bank.learners:
            for link in portable.extensions(dim, width, learner.target):
                for term in (link.child, link.term):
                    archive = learner.archive.entries
                    slots = tuple((k, Real) for k in dict.fromkeys(_slots(term)))
                    archive[term] = StoredExpression(
                        (f"import_{len(archive)}", 1), 0, 0, term, slots, Real)
    if name == "direct":
        bank.properties = _Unedited(dim)
    if name == "single":
        bank.properties = _OneAtATime(dim)
    if enabled and name != "own":
        bank.import_properties(library)
    return bank


def replay(job, *, known_child=False):
    task, seed, directory, snapshot, arms, limit = job
    dim, facts = read(directory, task, seed)
    if limit:
        facts = facts[:limit]
    library = PropertyLibrary.restore(snapshot)
    banks = {arm: make_bank(dim, len(facts[0]["x"]), arm, library) for arm in arms}
    if known_child:
        link, = banks["transfer"].properties.library.extensions(dim, len(facts[0]["x"]), 0)
    totals = defaultdict(lambda: defaultdict(Counter))
    first = defaultdict(list)
    first_property, peak = {}, {}
    changes = []
    aliases = [(i, j) for i in range(len(facts[0]["x"])) for j in range(i)
               if all(f["x"][i] == f["x"][j] for f in facts)]
    for step, fact in enumerate(facts, 1):
        if known_child:
            b = list(fact["b"])
            b[0] = float(numeric_values(link.child, fact["x"], b[0]))
            fact = dict(fact, b=b)
        for bank in banks.values():
            issue(bank, fact)
        observed = fact["y"]
        if "local" in banks and "transfer" in banks:
            for i, y in enumerate(observed):
                a, b = (banks[k]._issued[i][0] for k in ("local", "transfer"))
                if abs(a-b) >= TOL:
                    changes.append(dict(step=step, target=i, local=a, transfer=b, actual=y))
        phase = "warm" if step < START else "late" if step <= STOP else "later"
        for arm, bank in banks.items():
            counts = Counter()
            for i, learner in enumerate(bank.learners):
                value, expr, winner = bank._issued[i]
                trials = learner.pending[-1]
                prop = learner.library.get_rule(winner).metadata.get("property") if winner else None
                if arm == "transfer":
                    simultaneous = sum("property" in trial[0].metadata for trial in trials)
                    peak[arm] = max(peak.get(arm, 0), simultaneous)
                    counts["property_trials"] += simultaneous
                    if prop and arm not in first_property:
                        first_property[arm] = dict(step=step, coordinate=i, expression=expr,
                                                   born=prop["born"],
                                                   verified=learner.library.get_rule(winner).metadata["verified_step"])
                err = value - observed[i]
                counts.update(n=1, exact=int(abs(err) < TOL), squared=err*err,
                              trials=len(trials), checks=sum(len(t[-1]) for t in trials),
                              selected=int(bool(winner)), property_uses=int(bool(prop)),
                              imported=int(bool(prop and prop["imported"])),
                              edited=int(bool(prop and prop["modified"])))
                if i == 0:
                    counts.update(first_axis_exact=int(abs(err) < TOL), steps=1)
                    if step in (97, 161, 257, 513, len(facts)):
                        first[arm].append(dict(step=step, winner=expr))
            report = bank.settle(observed)
            assert not any(v["applied"] for v in report["selected"].values())
            if step % 32 == 0:
                for learner in bank.learners:
                    born = [r for r in learner.library.macro_rules() if r.metadata["born"] == step]
                    assert len(born) <= learner.trials + learner.property_slots
                    counts.update(proposals=len(born),
                                  recalls=sum("recall" in r.metadata for r in born),
                                  from_property=sum("property" in r.metadata for r in born))
            for key in (phase, f"version_{fact['version']}", "all"):
                totals[key][arm].update(counts)
    return dict(task=task, seed=seed, facts=len(facts), first=dict(first), aliases=aliases,
                first_property=first_property, peak=peak,
                changed=len(changes), first_change=changes[:1], last_change=changes[-1:],
                totals={k: dict(v) for k, v in totals.items()})


def summarize(rows):
    pooled = {}
    for row in rows:
        task = pooled.setdefault(row["task"], {})
        for phase, group in row["totals"].items():
            values = task.setdefault(phase, {})
            for arm, counts in group.items():
                values.setdefault(arm, Counter()).update(counts)
    for task in pooled.values():
        for phase in task.values():
            for counts in phase.values():
                counts["mse"] = counts["squared"] / counts["n"]
    return pooled


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT/"property_transfer_final.json")
    parser.add_argument("--out", type=Path, default=ROOT/"property_budget.json")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    prior = json.loads(args.report.read_text(encoding="utf8"))
    jobs, check = [], {}
    for row in prior["rows"]:
        task, seed = row["task"], row["seed"]
        if args.tasks and task not in args.tasks:
            continue
        folder = "new_transfer_facts" if row["cohort"] == "initial" else "property_fresh"
        jobs.append((task, seed, ROOT/folder, prior["source"]["snapshot"], args.arms, args.limit))
        check[task, seed] = row["records"]
    if not jobs:
        parser.error("no matching traces")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(replay, jobs))
    for row in rows:
        if row["facts"] < STOP:
            continue
        for arm in {"local", "transfer"}.intersection(args.arms):
            records = check[row["task"], row["seed"]]
            for field in ("exact", "trials"):
                expected = sum(r["late"][arm+"_"+field] for r in records)
                assert row["totals"]["late"][arm][field] == expected
    summary = summarize(rows)
    for name, group in summary.items():
        for part in ("late", "later"):
            if part in group:
                print(name, part, {a: s["exact"] for a, s in group[part].items()})
    out = dict(source=prior["source"], arms=args.arms, summary=summary, rows=rows)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(out, allow_nan=False, indent=2), encoding="utf8")
