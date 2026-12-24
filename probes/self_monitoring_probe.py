"""Paired changes to cache freshness and diagnostic availability.

Prepare one batch of version snapshots before any request. Only the scorer
knows which mirror addresses the requested record. A displaced mirror sees
a different replica with the same marginal lag. A last-minute write may
also make the expensive lookup wrong. No truth enters a provider.
"""
import json
from collections import Counter
from copy import copy, deepcopy
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from random import Random
from statistics import fmean

from core.arch import SelfMonitor
from probes import self_monitor_motion

PRICE, REVIEW_UNITS = .05, 4
UPDATE_PRICE = .005
STAGES = ("steady", "primary", "outage", "backup", "recovery")
FIXED = ("initial", "always_review", "fixed0", "fixed1", "alternate", "periodic")
LEARN = ("no_check", "shuffled", "no_history", "checks_only", "shift_pairs", "history")


class _ShiftPairs(SelfMonitor):
    """Break pairing only within already settled history, keeping today's bit."""

    def _summary(self):
        shadow = copy(self)
        shadow.history = tuple([(bit, records[i-1][1]) for i, (bit, _) in enumerate(records)]
                               for records in self.history)
        return SelfMonitor._summary(shadow)


@dataclass(frozen=True)
class Snapshot:
    key: int
    cached: int
    head: int
    mirrors: tuple


def _mapping(seed, offset):
    rng = Random(seed)
    # Disjoint objects and answer alphabets for source and destination.
    return {offset + i: rng.sample(range(offset, offset + 10000), 3) for i in range(64)}


def _batch(mapping, stage, first, rng, samples):
    if stage not in STAGES or samples < 2:
        raise ValueError("expected a known stage with at least two requests")
    source = dict(primary=first, backup=1-first, recovery=first).get(stage)
    lag = .02 if stage == "steady" else .30
    objects = tuple(mapping)
    rows = []
    for _ in range(samples):
        key, head = rng.choice(objects), rng.randrange(2)
        cached = head ^ int(rng.random() < lag)
        replicas = [head ^ int(rng.random() < lag) for _ in range(2)]
        if source is not None:
            replicas[source] = cached
        rows.append(Snapshot(key, cached, head, tuple(replicas)))
    # Pre-existing headers only. A random nonzero rotation preserves both
    # exact bit counts and joint frequencies, without permuting outcomes.
    shift = rng.randrange(1, samples)
    return rows, rows[shift:] + rows[:shift], source


def _forecast(arm, model, mapping, row, displaced, index, learn):
    initial = mapping[row.key][row.cached]
    checked, reading, reviewed = None, None, False
    header = displaced if arm == "shuffled" else row

    def inspect(i):
        nonlocal checked, reading
        if checked is not None:
            raise AssertionError("duplicate check")
        checked = i
        reading = int(header.mirrors[i] != header.head)
        return reading

    def review():
        nonlocal reviewed
        if reviewed:
            raise AssertionError("duplicate review")
        reviewed = True
        return mapping[row.key][row.head]

    report = None
    if model is None:
        which = {"fixed0": 0, "fixed1": 1, "alternate": index % 2}.get(arm)
        if arm == "periodic" and index % 2 == 0:
            which = (index // 2) % 2
        revise = arm == "always_review" or (which is not None and inspect(which))
        answer = review() if revise else initial
    else:
        checks = () if arm == "no_check" else (lambda: inspect(0), lambda: inspect(1))
        report = model.issue(initial, checks, review, learn=learn)
        answer = report.answer
        if ((checked, reading, reviewed) != (report.checked, report.reading, report.reviewed)
                or not isclose(report.trace.cost, PRICE * ((checked is not None) + REVIEW_UNITS * reviewed))):
            raise AssertionError("trace and actual calls disagree")
    return answer, checked, reading, reviewed, report


def _score(counts):
    n = counts["samples"]
    units = counts["checks"] + REVIEW_UNITS * counts["reviews"]
    cost = PRICE * units
    net = 1 - (counts["errors"] + cost) / n
    return dict(counts, units=units, cost=cost, net=net,
                after_training=net - UPDATE_PRICE * counts["updates"] / n)


def _example(row, report, actual, index):
    return dict(index=index, key=row.key, initial=report.initial, final=report.answer,
                actual=actual, cost=report.trace.cost,
                path=[dict(readings=s.action.readings, op=s.action.kind, result=s.result,
                           reason=s.reason, remaining=s.remaining,
                           estimates={o.kind: o.value for o in s.options})
                      for s in report.trace.steps])


def _block(models, mapping, stage, first, seed, samples, *, learn, fixed=True):
    rows, displaced, source = _batch(mapping, stage, first, Random(seed), samples)
    writes = Random(seed + 100_000_000)
    arms = (FIXED if fixed else ()) + tuple(models)
    totals, early, late = ({arm: Counter() for arm in arms} for _ in range(3))
    examples = {}
    for i, (row, wrong) in enumerate(zip(rows, displaced)):
        forecasts = {k: _forecast(k, models.get(k), mapping, row, wrong, i, learn) for k in arms}
        # A fresh write is resolved after every arm has committed.
        values = mapping[row.key]
        actual = values[2 if writes.random() < .01 else row.head]
        correctable = values[row.cached] != actual and values[row.head] == actual
        for arm, (answer, checked, reading, reviewed, report) in forecasts.items():
            transitions = ()
            if learn and report is not None:
                transitions = models[arm].settle(report, actual)
            taken = checked is not None
            events = dict(samples=1, errors=int(answer != actual), checks=int(taken),
                          checks0=int(checked == 0), checks1=int(checked == 1),
                          useful_source=int(taken and checked == source),
                          off_source=int(taken and checked != source), reviews=int(reviewed),
                          direct_reviews=int(reviewed and not taken),
                          false_stops=int(not reviewed and answer != actual),
                          missed_fixes=int(not reviewed and correctable),
                          updates=len(transitions))
            totals[arm].update(events)
            if i < 64:
                early[arm].update(events)
            if i >= samples - 64:
                late[arm].update(events)
            if arm == "history" and learn:
                label = ("wrong_stop" if not reviewed and correctable else
                         "fix" if reviewed and taken and correctable else
                         "direct" if reviewed and not taken else
                         "accept" if taken and not reviewed else None)
                if label and label not in examples and report.trace.steps[0].reason == "greedy":
                    examples[label] = _example(row, report, actual, i)
                if i >= samples - 64 and taken and checked == source and all(
                        s.reason == "greedy" for s in report.trace.steps[:2]):
                    label = "late_fix" if reviewed and correctable else "late_keep" if not reviewed else None
                    if label and label not in examples:
                        examples[label] = _example(row, report, actual, i)
    return dict(source=source, examples=examples, **{
        label: {k: _score(v) for k, v in table.items()}
        for label, table in (("full", totals), ("first64", early), ("last64", late))})


def _models(seed):
    models = {}
    for arm in LEARN:
        cls = _ShiftPairs if arm == "shift_pairs" else SelfMonitor
        models[arm] = cls(0 if arm == "no_check" else 2, seed=seed,
                          use_history=arm != "no_history", use_initial=arm != "checks_only",
                          cost=PRICE, review_units=REVIEW_UNITS)
    return models


def run(seed, *, cycles=2, train=512, test=128):
    """One online trajectory per arm. Test draws cannot affect future training."""
    if type(cycles) is not int or cycles < 1:
        raise ValueError("expected positive cycles")
    source, target = _mapping(seed, 0), _mapping(seed + 1000, 10000)
    first = seed % 2
    models = _models(seed)
    blocks = []
    for i, stage in enumerate(STAGES * cycles):
        stream_seed = seed * 10000 + 10 * i
        online = _block(models, source, stage, first, stream_seed, train, learn=True)
        frozen = _block(models, source, stage, first, stream_seed + 1, test, learn=False)
        if i == 0:
            original = deepcopy(models)
        blocks.append(dict(cycle=i // len(STAGES), stage=stage, online=online, frozen=frozen))
    # A new alphabet, keys and version mapping, and the other monitor is now
    # informative. Compare priors with a fresh learner on that exact stream.
    target_seed = seed + 500000
    transferred = models["history"].transfer(seed=target_seed)
    compare = {"cold": SelfMonitor(2, seed=target_seed), "transfer": transferred}
    transfer = _block(compare, target, "primary", 1-first, target_seed, train, learn=True, fixed=False)
    old = _block(models, source, "steady", first, seed * 10000 + 1, test, learn=False)
    # Evaluation only. Hold the original summary constant while replacing
    # the entire decision table. Never write this memory into a live policy.
    for arm in original:
        original[arm].policy = models[arm].policy
    matched = _block(original, source, "steady", first, seed * 10000 + 1, test, learn=False)
    return dict(seed=seed, blocks=blocks, transfer=transfer, old=old["full"], matched=matched["full"])


def _pool(tables):
    """Pool counts before computing rates. No updates on frozen queries."""
    tables = list(tables)
    totals = {}
    for arm in tables[0]:
        counts = Counter()
        for table in tables:
            counts.update({k: v for k, v in table[arm].items() if type(v) is int and k != "units"})
        totals[arm] = _score(counts)
    return totals


def _paired(tables, arm="history"):
    """One comparison per stream, so frames are never treated as independent."""
    tables = list(tables)
    result = {}
    for baseline in tables[0]:
        if baseline == arm:
            continue
        diffs = [t[arm]["after_training"] - t[baseline]["after_training"] for t in tables]
        result[baseline] = dict(mean=fmean(diffs), wins=sum(x > 1e-12 for x in diffs),
                                losses=sum(x < -1e-12 for x in diffs), differences=diffs)
    return result


def summarize(flows, motion):
    blocks = [b for f in flows for b in f["blocks"]]
    cache = {}
    physical = {}
    for split in ("online", "frozen"):
        overall = [_pool(b[split]["full"] for b in f["blocks"]) for f in flows]
        cache[split] = dict(all=_pool(overall), paired=_paired(overall))
        for stage in STAGES:
            cache[split][stage] = {part: _pool(b[split][part] for b in blocks if b["stage"] == stage)
                                   for part in ("full", "first64", "last64")}
        overall = [_pool(b[split] for b in f["stages"].values()) for f in motion]
        physical[split] = dict(all=_pool(overall), paired=_paired(overall))
        for stage in motion[0]["stages"]:
            physical[split][stage] = _pool(f["stages"][stage][split] for f in motion)
    cache["steady_before"] = _pool(f["blocks"][0]["frozen"]["full"] for f in flows)
    cache["steady_after"] = _pool(f["old"] for f in flows)
    cache["steady_matched"] = _pool(f["matched"] for f in flows)
    physical["motion_after"] = _pool(f["old"] for f in motion)
    physical["motion_matched"] = _pool(f["matched"] for f in motion)
    transfer = {}
    for part in ("first64", "full", "last64"):
        targets = [f["transfer"][part] for f in flows]
        transfer[part] = dict(scores=_pool(targets), paired=_paired(targets, "transfer"))
    return dict(cache=cache, motion=physical, transfer=transfer)


def _stream(seed):
    return run(seed), self_monitor_motion.run(seed)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    # Keep streams farther apart than the policy's seed + episode schedule.
    seeds = [101 + i * 10007 for i in range(16)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        flows, motion = zip(*pool.map(_stream, seeds))
    result = dict(seeds=seeds, price=PRICE, review_units=REVIEW_UNITS,
                  update_price=UPDATE_PRICE, summary=summarize(flows, motion),
                  cache=flows, motion=motion)
    output = Path("results/internal_decision/self_monitoring.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(output)
