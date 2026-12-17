"""Same-seed check of search monitoring and optional extra tied prefixes."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from probes.path_value_probe import evaluate
from probes.world_rule_probe import TASKS, train


def trajectory(system):
    rows = [(f.episode, f.step, f.before, f.action, f.after, f.reward, f.pain, f.done)
            for f in system.experience_tree.frames]
    return sha256(json.dumps(rows, allow_nan=False).encode()).hexdigest()


def run(job):
    task, seed, worlds = job
    start = 1_000_000 + seed * 10_000
    base = train(task, seed, True)[0]
    expected = evaluate(base, worlds, start)
    budget = len(base.policy.action_space)
    row = dict(task=task.__name__, seed=seed, training_hash=trajectory(base), baseline=expected)
    for name, reserve in (("shadow", 0), ("reserve", budget)):
        system = train(task, seed, True, monitor_operations=True, beam_tie_reserve=reserve)[0]
        beam, ops = system.beam_monitor, system.operation_monitor
        stats = beam.report(), ops.report()
        arm = evaluate(system, worlds, start, reserve=reserve)
        other = evaluate(system, worlds, start, reserve=budget - reserve)
        if stats != (beam.report(), ops.report()):
            raise RuntimeError("evaluation changed operation evidence")
        digest = trajectory(system)
        if not reserve and (arm != expected or digest != row["training_hash"]):
            raise RuntimeError(f"observation changed real trajectories in {task.__name__}/{seed}")
        row[name] = dict(training_hash=digest, evaluation=arm, switched=other,
                         beam=stats[0], operations=stats[1], witnesses=beam.examples())
    return row


def paired(deltas):
    draws = np.random.default_rng(17).choice(deltas, (10000, len(deltas))).mean(1)
    return dict(mean=float(np.mean(deltas)), interval=np.quantile(draws, [.025, .975]).tolist())


def summarize(rows):
    baseline = np.array([r["baseline"]["net"] for r in rows])
    result = dict(baseline=float(baseline.mean()))
    for name in ("shadow", "reserve"):
        arms = [r[name] for r in rows]
        by_layer = defaultdict(list)
        for arm in arms:
            for record in arm["beam"]:
                by_layer[(record["depth"], record["status"])].append(record)
        details = []
        for (depth, status), data in sorted(by_layer.items()):
            counts = {k: sum(d[k] for d in data)
                      for k in ("issued", "matched", "planned", "selected", "labeled")}
            for metric, weight in (("mse", "matched"), ("gain", "matched"),
                                   ("mae", "labeled"), ("residual", "labeled")):
                counts[metric] = (sum(d[weight] * d[metric] for d in data if d[weight]) / counts[weight]
                                  if counts[weight] else None)
            details.append(dict(depth=depth, status=status, **counts))
        rules = [a["operations"]["world_rule"] for a in arms]
        totals = {k: sum(r[k] for r in rules)
                  for k in ("count", "positive", "negative", "forecast_frames", "selected_frames", "frame_gain_sum")}
        result[name] = dict(beam=details, rules=totals)
        for key in ("evaluation", "switched"):
            nets = np.array([a[key]["net"] for a in arms])
            result[name][key] = dict(net=float(nets.mean()), delta=paired(nets - baseline))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1201, 1301, 10)))
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.jobs, args.worlds) < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("positive job and world counts and unique seeds required")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, product(TASKS, args.seeds, [args.worlds])))
    summary = {t.__name__: summarize([r for r in rows if r["task"] == t.__name__]) for t in TASKS}
    print(json.dumps(summary, indent=2, allow_nan=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(worlds=args.worlds, summary=summary, rows=rows),
                                       indent=2, allow_nan=False), encoding="utf8")
