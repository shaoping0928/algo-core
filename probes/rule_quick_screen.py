"""Read-only trial allocation experiment. Run probes.rule_screen_facts first.

Use one already settled block strictly before discovery, then a short
prospective check. The evaluator never calls settle or gives a rule credit.
"""
from collections import Counter, defaultdict
import gzip
import json
from math import fsum, isfinite
from statistics import median
from time import perf_counter

from core.arch.residual_search import ResidualRuleSearch, _Fact, _show
from probes.rule_screen_facts import JOBS, ROOT


def unpack(term):
    return tuple(map(unpack, term)) if isinstance(term, list) else term


def score(learner, term, rows):
    """Measure gain against both the baseline and the then-current shadow winner."""
    primary, incumbent, changed = [], [], []
    missing = 0
    for clock, episode, fact in rows:
        prediction = learner._evaluate(term, fact)
        if prediction is None:
            missing += 1
            continue
        loss = learner.loss(prediction, fact.actual)
        gain = learner.loss(fact.baseline, fact.actual) - loss
        extra = fact.error - loss
        if not isfinite(gain) or not isfinite(extra):
            missing += 1
            continue
        primary.append(gain)
        incumbent.append(extra)
        if prediction != fact.baseline:
            changed.append((clock, episode))
    gain, extra = fsum(primary), fsum(incumbent)
    if not rows:
        flag = "unavailable"
    elif missing:
        flag = "unresolved"
    elif not changed:
        flag = "inactive"
    elif min(gain, extra) > 0:
        flag = "positive"
    elif min(gain, extra) < 0:
        flag = "negative"
    else:
        flag = "tie"
    return dict(n=len(rows), changed=len(changed), episodes=len({e for _, e in changed}),
                first=changed[0][0] if changed else None, unresolved=missing,
                wins=sum(g > 0 for g in primary), losses=sum(g < 0 for g in primary),
                gain=gain, incremental=extra, flag=flag)


def windows(rows, end, width, budget=8):
    """end is the exclusive settlement index within one fixed background."""
    if not 0 < budget < width or not width <= end <= len(rows):
        raise ValueError("require a full discovery window and a smaller check budget")
    prior = rows[end-2*width:end-width] if end >= 2*width else []
    # Uniform in time, including both endpoints. No sampling on observed loss.
    sampled = ([prior[i*(width-1)//(budget-1)] for i in range(budget)]
               if prior and budget > 1 else prior[-1:])
    return dict(past=sampled, discovery=rows[end-width:end], quick=rows[end:end+budget],
                later=rows[end+budget:end+2*width], remainder=rows[end+2*width:])


def rank(report, method):
    # A quick check only moves proposals between priority bands. A tie
    # keeps the discovery order; comparison never sees a later label.
    gain = report["discovery"]["gain"]
    if method == "discovery":
        return 0, gain
    if method not in ("past", "quick"):
        raise ValueError("only past or prospective check evidence can determine priority")
    flag = report[method]["flag"]
    return {"positive": 1, "negative": -1}.get(flag, 0), gain


def audit(record, timings=None):
    task, seed = record["task"], record["seed"]
    out = []
    learner = ResidualRuleSearch()
    for block in record["blocks"]:
        frames = block["frames"]
        cache = {}

        def inspect(item, term, target, source):
            stop, width = item["position"], item["window"]
            if stop < width:
                return  # Never cross a refit, even if the training bank kept its history.
            if target not in cache:
                cache[target] = [(r["clock"], r["episode"], _Fact(
                    {f"x{i}": x for i, x in enumerate(r["inputs"])},
                    r["baseline"][target], {}, r["actual"][target], r["error"][target]))
                    for r in frames]
            rows = cache[target]
            assert rows[stop-1][0] == item["clock"]
            parts = windows(rows, stop, width)
            # Online adjacent windows often share an episode. Check again on
            # just the later observations outside every episode used above.
            used = {ep for key in ("past", "discovery", "quick") for _, ep, _ in parts[key]}
            parts["other_episode"] = [row for row in parts["later"] if row[1] not in used]
            expr = unpack(term)
            scores = {}
            for name, data in parts.items():
                start = perf_counter()
                scores[name] = score(learner, expr, data)
                if timings is not None and source == "issued" and name == "past" and data:
                    timings.append((perf_counter() - start)*1e6)
            out.append(dict(task=task, seed=seed, revision=block["revision"], target=target,
                            clock=item["clock"], term=_show(expr), identity=item.get("identity"),
                            source=source, complete=stop+2*width <= len(rows), **scores))

        for item in block["proposals"]:
            inspect(item, item["term"], item["identity"][0], "issued")
        for item in block["routes"]:
            inspect(item, item["narrow"], item["target"], "narrow")
            if item["ordinary"]:
                inspect(item, item["ordinary"], item["target"], "ordinary")
    return out


def summarize(reports):
    issued = [r for r in reports if r["source"] == "issued" and r["complete"]]
    cohorts = defaultdict(list)
    for r in issued:
        cohorts[r["seed"], r["task"], r["revision"], r["clock"], r["target"]].append(r)
    groups = [items for items in cohorts.values() if len(items) > 1]
    agreement = defaultdict(Counter)
    for r in issued:
        agreement[r["past"]["flag"]+"/"+r["quick"]["flag"]][r["later"]["flag"]] += 1
    quiet = defaultdict(Counter)
    for r in reports:
        if r["complete"] and not r["quick"]["changed"] and not r["later"]["changed"]:
            quiet[r["source"]][r["remainder"]["flag"]] += 1
    comparison = {}
    for method in ("past", "quick"):
        classes = defaultdict(Counter)
        separate = defaultdict(Counter)
        for r in issued:
            classes[r[method]["flag"]][r["later"]["flag"]] += 1
            separate[r[method]["flag"]][r["other_episode"]["flag"]] += 1
        differences = Counter()
        moves = []
        for group in groups:
            old = max(group, key=lambda row: rank(row, "discovery"))
            new = max(group, key=lambda row: rank(row, method))
            if new is old:
                continue
            delta = new["later"]["gain"] - old["later"]["gain"]
            moves.append(delta)
            differences["win" if delta > 0 else "loss" if delta < 0 else "tie"] += 1
        comparison[method] = dict(outcomes=classes, other_episode=separate,
                                  switches=len(moves), pairs=differences,
                                  change=fsum(moves))
    return dict(complete=len(issued), cohorts=len(groups), comparison=comparison,
                agreement=agreement, inactive_64_then=quiet,
                later_gain_median=median(abs(r["later"]["gain"]) for r in issued) if issued else None,
                narrow=sum(r["source"] == "narrow" for r in reports))


def main():
    reports, digests, timings = [], [], []
    issued = 0
    for task, seed in JOBS:
        with gzip.open(ROOT/f"rule_screen_{task}_{seed}.json.gz", "rt", encoding="utf8") as stream:
            data = json.load(stream)
        issued += sum(len(b["proposals"]) for b in data["blocks"])
        digests.append(dict(task=task, seed=seed, digest=data["blocks"][-1]["digest"]))
        reports.extend(audit(data, timings))
    summary = {task: summarize([r for r in reports if r["task"] == task])
               for task in sorted({r["task"] for r in reports})}
    summary["overall"] = summarize(reports)
    summary["overall"]["issued"] = issued
    summary["overall"]["median_check_us"] = median(timings) if timings else None
    summary["overall"]["mixed_version"] = issued-sum(r["source"] == "issued" for r in reports)
    (ROOT/"rule_quick_screen.json").write_text(json.dumps(
        dict(digests=digests, summary=summary, rows=reports), allow_nan=False), encoding="utf8")
    print(json.dumps(summary["overall"]))


if __name__ == "__main__":
    main()
