"""Paired frozen decisions after one factual register exploration round.

python -m probes.register_delayed --out results/register_delayed --jobs 6
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import json
from pathlib import Path

import numpy as np

from core.arch.register_feedback import DelayedCredit
from probes.register_lineage import frozen, run


def compare(m, rows, offset, patterns, delay, rule, seed, out, *, joint=False):
    reg = m.value.state_map
    assert reg.config.feedback == "delayed" and not reg.feedback.settled
    last = [r.state.info["register_step"] for r in rows if r.step == delay]
    query = last[0].query
    assert all(e.query == query for e in last)
    sources, intervening, bindings = {}, {}, {}
    for row in rows:
        if row.step == delay:
            continue
        event = row.state.info["register_step"]
        binding = event.query
        table = sources if row.step < 5 else intervening
        key = f"{row.step}:{int(row.state.vector[0])}" if row.step < 5 else str(row.step)
        if key in table:
            continue
        bindings[key] = binding
        stat = reg.delayed.storage.get((query, binding))
        access = reg.delayed.access.get((query, binding))
        table[key] = dict(
            contrast=float(reg._contrast(binding, None)),
            read_contrast=float(reg._contrast(binding, query)),
            final_reads=sum(binding in (e.read, e.second_read) for e in last),
            supported=stat.support if stat else 0,
            improved=stat.improved if stat else 0,
            worsened=stat.worsened if stat else 0,
            storage=reg.delayed.writes.get(binding, 0.),
            access=access.correction if access else 0.)
    result = dict(seed=seed, rule=rule, delay=delay, sources=sources,
                  trained_together=sum({e.source, e.second_source} == {0, 4} for e in last),
                  intervening=intervening, policies={})
    assert len(sources) == 10
    # Same world, factual evidence head, concepts and exploration. Only the
    # decision view and its external Q weights change with the read policy.
    modes = ("delayed", "history", "joint", "observe") if joint else ("delayed", "delayed_write", "observe")
    for mode in modes:
        if mode != "delayed":
            reg.config = replace(reg.config, feedback=mode)
            if mode in ("history", "joint"):
                reg.delayed = DelayedCredit.review(rows, m._register_evidence, conditioning=mode)
                for key, binding in bindings.items():
                    info = sources[key] if key in sources else intervening[key]
                    stat = reg.delayed.storage.get((query, binding))
                    change = reg.delayed.pair_change.get((query, binding))
                    info[mode] = dict(storage=reg.delayed.writes.get(binding, 0.),
                                      support=stat.support if stat else 0,
                                      pairs=change.support if change else 0,
                                      difference=change.gain if change else 0.)
            m.value.weights = m.value.target_weights = None
            m.value.fit(reg.reinterpret(rows))
        events = []
        record = frozen(m, offset, patterns, delay, trace=events)
        record["writes"] = [
            [[e.before[1], e.evicted, float(e.write_effect), float(e.write_gain)]
             for e in events[start:start+delay] if e.written]
            for start in range(0, len(events), delay+1)]
        assert record["windows"] == 1
        result["policies"][mode] = record
    file = out / f"{rule}_{delay}_{seed}.json"
    file.write_text(json.dumps(result, allow_nan=False))
    return file.name, {k: v["wins"] for k, v in result["policies"].items()}


def available_ceiling(policy, position):
    """Offline only. Group histories by the unordered observed contents of
    both slots. The serial environment exposes phase and the current bit.
    No slot ID, past action, hidden history or test label enters the policy.
    """
    groups = {}
    for pair, pattern, label in zip(policy[position], policy["patterns"], policy["targets"]):
        contents = tuple(sorted((s, pattern[s] if s < len(pattern) else 0) for s in pair))
        groups.setdefault(contents, [0, 0])[label] += 1
    return sum(max(counts) for counts in groups.values())


def summarize(records):
    """All patterns from one fitted system stay in the same resampling unit."""
    base = [r["policies"]["observe"] for r in records]
    rule = records[0]["rule"]
    idx = 0 if rule == "first" else 4
    result = dict(seeds=[r["seed"] for r in records], n=sum(p["n"] for p in base))
    if rule == "xor":
        result["training"] = dict(together=[r["trained_together"] for r in records])
    if rule in ("first", "last"):
        cues = [r["sources"][f"{idx}:{b}"] for r in records for b in (0, 1)]
        result["training"] = {k: sum(s[k] for s in cues)
                              for k in ("final_reads", "supported", "improved", "worsened")}
        result["training"]["positive_write_keys"] = sum(s["storage"] > 0 for s in cues)
    for mode in records[0]["policies"]:
        policies = [r["policies"][mode] for r in records]
        stats = {k: sum(p[k] for p in policies) for k in ("wins", "operations", "design_ceiling")}
        stats["after_fifth_ceiling"] = sum(available_ceiling(p, "after_fifth") for p in policies)
        stats["kept_ceiling"] = sum(available_ceiling(p, "kept") for p in policies)
        stats["double_reads"] = sum(b is not None for p in policies for _, b in p["last_read"])
        for k in ("after_fifth", "kept", "last_read"):
            stats[k] = sum(({0, 4} == set(pair) if rule == "xor" else idx in pair)
                           for p in policies for pair in p[k])
        stats["filler_only"] = sum(all(s >= 5 for s in pair) for p in policies for pair in p["kept"])
        old = np.array([p["decisions"] for p in base])
        labels = np.array([p["targets"] for p in base])
        new = np.array([p["decisions"] for p in policies])
        stats["rescued"] = int(((old != labels) & (new == labels)).sum())
        stats["lost"] = int(((old == labels) & (new != labels)).sum())
        delta = (new == labels).sum(axis=1) - (old == labels).sum(axis=1)
        stats["seed_deltas"] = delta.tolist()
        sample = np.random.default_rng(314159).choice(delta, (20000, len(delta)))
        stats["delta_pp_ci95"] = np.percentile(
            sample.mean(axis=1)*100/labels.shape[1], [2.5, 97.5]).tolist()
        if mode == "joint":
            for part in ("sources", "intervening"):
                evidence = [s for r in records for s in r[part].values()]
                stats[part] = dict(
                    pairs=sum(s["joint"]["pairs"] for s in evidence),
                    changed=sum(s["joint"]["storage"] != s["history"]["storage"] for s in evidence),
                    positive={k: sum((s[k]["storage"] if k != "delayed" else s["storage"]) > 0
                                     for s in evidence) for k in ("delayed", "history", "joint")})
            for ref in ("history", "delayed"):
                other = [r["policies"][ref] for r in records]
                before = np.array([p["decisions"] for p in other])
                diff = (new == labels).sum(axis=1) - (before == labels).sum(axis=1)
                sample = np.random.default_rng(314159).choice(diff, (20000, len(diff)))
                stats["vs_"+ref] = dict(
                    delta=int(diff.sum()), changed=int((new != before).sum()),
                    retained_changed=sum(set(a) != set(b) for p, q in zip(policies, other)
                                         for a, b in zip(p["kept"], q["kept"])),
                    ci95_pp=np.percentile(sample.mean(axis=1)*100/labels.shape[1], [2.5, 97.5]).tolist())
        result[mode] = stats
    return result


def report(args, jobs):
    groups = {}
    for _, seed, _, rule, d, out in jobs:
        name = f"{rule}_{d}_{seed}.json"
        record = json.loads((out/name).read_text())
        assert (record["seed"], record["delay"], record["rule"]) == (seed, d, rule)
        if args.previous:
            original = json.loads((args.previous/f"delay_serial_{name}").read_text())[0]
            for key, value in record["policies"]["observe"].items():
                if key in original:
                    assert value == original[key], (name, key)
        groups.setdefault(f"{rule}_{d}", []).append(record)
    results = {key: summarize(records) for key, records in groups.items()}
    (args.out/"summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    for key, group in results.items():
        print(key, {k: s["wins"] for k, s in group.items() if isinstance(s, dict) and "wins" in s})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--start", type=int, default=4550001)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--summary", action="store_true", help="only summarize existing runs")
    parser.add_argument("--joint", action="store_true", help="compare prefix and double-read conditioning")
    parser.add_argument("--previous", type=Path, help="check matching baseline traces against earlier runs")
    parser.add_argument("--delays", type=int, nargs="+", default=[64, 32, 16])
    parser.add_argument("--rules", nargs="+", choices=("first", "last", "majority", "xor"),
                        default=["last", "first", "majority"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = [("credit", args.start+1000*i, "serial", rule, d, args.out)
            for i in range(args.seeds) for d in args.delays for rule in args.rules]
    if not args.summary:
        with ProcessPoolExecutor(args.jobs) as pool:
            for result in pool.map(partial(run, credit_probe=partial(compare, joint=args.joint)), jobs):
                print(result, flush=True)
    report(args, jobs)


if __name__ == "__main__":
    main()
