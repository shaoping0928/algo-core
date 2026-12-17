"""Paired passive-monitor check on delayed cues, with one factual trajectory per run."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from core.arch import RegisterConfig, SystemConfig
from core.arch.factory import build_reference_q_system
from core.arch.toy import CueDelayWalk


def run(seed, enabled, worlds):
    system = build_reference_q_system(
        lambda i: CueDelayWalk(i, delay=5),
        SystemConfig(seed=seed, epsilon=.35, experience_tree=True, monitor_operations=enabled),
        registers=RegisterConfig(self_observed_control=True, slots=2, budget=2, exploration=.25),
    )
    history = []
    for _ in range(3):
        history.extend(system.collect_round(96))
        system.fit(history)
    decisions = [(row.action, row.info["register_step"]) for row in history]
    monitor = system.operation_monitor
    before = monitor.report() if monitor else None
    scores = system.evaluate(worlds=worlds, seed_base=8000 + 100 * seed, details=True)
    if monitor and before != monitor.report():
        raise RuntimeError("evaluation changed monitor evidence")
    return decisions, scores, monitor


def compare(seeds, worlds):
    rows = []
    gains = defaultdict(list)
    for seed in seeds:
        original, base, _ = run(seed, False, worlds)
        observed, active, monitor = run(seed, True, worlds)
        report = monitor.report()["register_read"]
        events = {ep.episode_id: ep for ep in monitor.kernel.episodes
                  if ep.transition_id == "operation.register_read"}
        if len(events) != report["count"]:
            raise RuntimeError("operation history does not cover the training window")
        for entry in monitor.kernel.feedback:
            if entry.episode_id in events:
                kind = events[entry.episode_id].state_before.values["kind"]
                gains[kind].append(entry.gain)
        rows.append(dict(seed=seed, eval_seed_base=8000 + 100 * seed, steps=len(original),
                         identical_actions=all(a == b for (a, _), (b, _) in zip(original, observed, strict=True)),
                         identical_registers=all(a == b for (_, a), (_, b) in zip(original, observed, strict=True)),
                         identical_returns=np.array_equal(base["world_net_returns"], active["world_net_returns"]),
                         baseline_success=base["success_rate"], monitored_success=active["success_rate"],
                         reads=report))
    all_gains = [g for group in gains.values() for g in group]
    summary = dict(steps=sum(r["steps"] for r in rows), worlds=len(rows) * worlds,
                   **{key: all(r[key] for r in rows) for key in (
                       "identical_actions", "identical_registers", "identical_returns")},
                   **{key: float(np.mean([r[key] for r in rows])) for key in (
                       "baseline_success", "monitored_success")})
    summary["read_gain"] = {
        kind: dict(count=len(group), positive=sum(g > 0 for g in group),
                   negative=sum(g < 0 for g in group), mean=float(np.mean(group)) if group else None)
        for kind, group in {**gains, "all": all_gains}.items()}
    return dict(task="CueDelayWalk", delay=5, rounds=3, steps_per_round=96, epsilon=.35,
                slots=2, budget=2, exploration=.25, worlds_per_seed=worlds, summary=summary, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 51, 61, 71, 81])
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("results/feedback_integrity/register_operations.json"))
    args = parser.parse_args()
    if args.worlds < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("positive world count and unique seeds required")
    report = compare(args.seeds, args.worlds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(report["summary"], indent=2, allow_nan=False))
