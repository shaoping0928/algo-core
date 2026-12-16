"""Two-slot factorial exploration and recursive reduction experiment."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import argparse
import json

from probes.register_lineage import frozen, run


MODES = ("base", "pairs", "sum", "both")


def audit(m, rows, offset, patterns, delay, rule, seed, out):
    reg = m.value.state_map
    cfg = reg.config
    mode = MODES[int(cfg.explore_pairs) + 2*int(cfg.accumulate)]
    if cfg.validate_accumulation:
        mode = "validated"
    events = []
    report = frozen(m, offset, patterns, delay, trace=events)
    digest = sha256()
    training = []
    for r in rows:
        digest.update(r.state.as_array().tobytes())
        digest.update(repr((r.action, r.signal)).encode())
        training.append(r.state.info["register_step"])
    report.update(seed=seed, delay=delay, rule=rule, mode=mode, experience=digest.hexdigest())
    if cfg.validate_accumulation:
        from probes.register_arch_audit import ceiling
        blocks = [events[i:i+delay+1] for i in range(0, len(events), delay+1)]
        report["validation"] = asdict(reg.accumulation_report)
        report["ceilings"] = [ceiling(blocks, report["targets"], t)
                              for t in (1, 2, 3, 4, delay-1)]
    assert report["windows"] == 1
    for label, trace in (("train", training), ("eval", events)):
        samples = []
        for start in range(0, len(trace), delay+1):
            block = trace[start:start+delay+1]
            assert all(e.operations <= 2 and len(e.retained) <= 2 for e in block)
            final = block[-1]
            leaves = {}
            reductions = []
            for i, e in enumerate(block):
                if e.written:
                    leaves[i] = [i] if not e.derived else leaves[e.source]+[i]
                if e.derived:
                    assert e.evicted == e.source and e.operations == 2
                    reductions.append([i, e.source, [x for _, _, x in e.derived]])
            ids = [s for s in (final.source, final.second_source) if s is not None]
            samples.append(dict(read=ids, reductions=reductions, pair_effect=final.pair_effect,
                                retained=[leaves[s] for s in block[-2].retained],
                                operands=[leaves[s] for s in ids],
                                read_values=[[x for _, _, x in block[s].payload] for s in ids]))
        report[label] = dict(
            double=sum(len(s["read"]) == 2 for s in samples),
            direct_pair=sum({0,4} == set(s["read"]) and all(len(v)==1 for v in s["operands"])
                            for s in samples),
            joint_used=sum(s["pair_effect"] > cfg.min_effect for s in samples),
            reductions=sum(len(s["reductions"]) for s in samples),
            summary_reads=sum(any(len(v)>1 for v in s["operands"]) for s in samples),
            recursive_reads=sum(any(len(v)>2 for v in s["operands"]) for s in samples),
            all_inputs=sum(set(range(5)).issubset(i for v in s["operands"] for i in v) for s in samples),
            operations=sum(e.operations for e in trace))
        if label == "eval":
            report["samples"] = samples
    dest = out/f"{rule}_{delay}_{seed}_{mode}.json"
    dest.write_text(json.dumps(report, allow_nan=False))
    return dest.name, report["wins"], report["train"]["direct_pair"], report["eval"]["summary_reads"]


def trial(job):
    mode, seed, rule, delay, out = job
    options = dict(explore_pairs=mode in ("pairs", "both", "validated"),
                   accumulate=mode in ("sum", "both", "validated"),
                   validate_accumulation=mode == "validated")
    return run(("credit", seed, "serial", rule, delay, out), credit_probe=audit,
               credit_mode="history", register_options=options)


def majority_audit(records):
    """Post-hoc only. Can a singleton change the majority of the retained operands?"""
    groups = {}
    for record in records:
        for bits, sample, target, decision in zip(record["patterns"], record["samples"],
                                                  record["targets"], record["decisions"]):
            parts = sorted(sample["retained"], key=len)
            key = "other"
            if (list(map(len, parts)) == [1, 4] and sorted(sum(parts, [])) == list(range(5))):
                subtotal = sum(bits[i] for i in parts[1])
                key = "decisive_singleton" if subtotal == 2 else "decisive_sum"
            stats = groups.setdefault(key, dict(n=0, double=0, wins=0, summary_only=0))
            stats["n"] += 1
            stats["wins"] += int(target == decision)
            stats["double"] += int(len(sample["read"]) == 2)
            stats["summary_only"] += int(len(sample["operands"]) == 1 and len(sample["operands"][0]) > 1)
    return groups


def report(jobs, out):
    result = {}
    for mode, seed, rule, delay, _ in jobs:
        record = json.loads((out/f"{rule}_{delay}_{seed}_{mode}.json").read_text())
        group = result.setdefault(f"{rule}_{delay}", {})
        group.setdefault(mode, []).append(record)
    stats = {}
    for key, group in result.items():
        for same in zip(*group.values(), strict=True):
            assert len({r["experience"] for r in same}) == 1, (key, same[0]["seed"])
        stats[key] = {}
        for mode, records in group.items():
            counts = {k:sum(p[k] for p in records) for k in ("wins", "n", "design_ceiling")}
            counts["wins_by_seed"] = [r["wins"] for r in records]
            if mode == "validated":
                counts["reports"] = [r["validation"] for r in records]
                counts["ceilings"] = [sum(col) for col in zip(*(r["ceilings"] for r in records))]
            if records[0]["rule"] == "majority":
                counts["majority_audit"] = majority_audit(records)
            for label in ("train", "eval"):
                counts[label] = {k:sum(p[label][k] for p in records) for k in records[0][label]}
            stats[key][mode] = counts
        print(key, {m: v["wins"] for m,v in stats[key].items()})
    (out/"summary.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=7410001)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--delays", type=int, nargs="+", default=[16,64])
    p.add_argument("--rules", nargs="+", default=["xor","majority","last","first"],
                   choices=["xor","majority","last","first"])
    p.add_argument("--summary", action="store_true")
    p.add_argument("--modes", nargs="+", choices=(*MODES, "validated"), default=MODES)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(m, args.start+1000*i, r, d, args.out)
            for i in range(args.seeds) for r in args.rules for d in args.delays for m in args.modes]
    if not args.summary:
        with ProcessPoolExecutor(args.jobs) as pool:
            for line in pool.map(trial, jobs):
                print(line, flush=True)
    report(jobs, args.out)
