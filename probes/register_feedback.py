"""Matched evaluation of real trajectory residuals for register operations."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.arch import RegisterConfig, State, SystemConfig
from core.arch.factory import build_reference_q_system
from core.arch.toy import MultiCueWalk, LineWalk
from probes.decision_registers import MovingCue


def run(job):
    task, seed, modes, extra = job
    walk = task == "walk"
    length = {"walk": 12, "moving": 8, "five": 6, "multi": 4, "reverse": 4}[task]

    class Reversed(MultiCueWalk):
        def obs(self):
            return super().obs()[::-1].copy()

    def factory(i):
        if walk:
            return LineWalk(length=7, seed=i)
        if task == "moving":
            return MovingCue(i, 7)
        return (Reversed if task == "reverse" else MultiCueWalk)(i, cues=length-1)

    cfg = RegisterConfig(second="adaptive", reinterpret=True, feedback="observe")
    model = build_reference_q_system(
        factory, SystemConfig(seed=seed, epsilon=1., experience_tree=True,
                              max_episode_steps=length), registers=cfg)
    rows = model.collect_round(384*length)
    model.fit(rows)
    model.behavior.epsilon = .2
    rows.extend(model.collect_round(128*length))
    result = dict(task=task, seed=seed, examples={}, metrics={})
    start = seed + 300000
    for mode in modes:
        m = deepcopy(model)
        mapping = m.value.state_map
        mapping.config = replace(cfg, feedback=mode)
        history = list(rows)
        m.fit(history)
        for _ in range(extra):
            history.extend(m.collect_round(128*length))
            m.fit(history)
        stats = mapping.feedback
        trace = []
        metrics = m.evaluate(256, start, details=True, register_trace=trace.append)
        assert len(m.experience_tree.frames) == len(history)
        assert all(t.operations <= cfg.budget and not t.exploring for t in trace)
        wins = np.array(metrics["world_returns"])
        if mode == "observe":
            original, old = wins, trace
            result["evidence"] = dict(settled=stats.settled, incomplete=stats.incomplete,
                                      depth_counts=stats.depth_counts,
                                      depth_abs_error=stats.depth_abs_error,
                                      missing_first=stats.missing_first,
                                      missing_second=stats.missing_second)
            for name in ("first", "second", "writes"):
                totals = Counter()
                for entry in getattr(stats, name).values():
                    totals.update(asdict(entry))
                result["evidence"][name] = dict(totals)
        report = dict(wins=int(wins.sum()), fixed=int(sum(wins > original)),
                      lost=int(sum(wins < original)), operations=sum(t.operations for t in trace),
                      proposed=sum(t.proposed_victim is not None for t in trace),
                      supported=sum(t.matched_support > 0 for t in trace),
                      writes=sum(t.written for t in trace),
                      second=sum(bool(t.second_read) for t in trace),
                      displaced_writes=sum(t.write_gain > 0 and bool(t.second_read) for t in trace))
        result["metrics"][mode] = report
        if walk:
            continue
        assert len(old) == len(trace) == 256*length
        report["changed_retention"] = sum(set(t.retained) != set(o.retained)
                                          for t, o in zip(trace, old))
        counts = Counter()
        examples = {}
        by_prefix = {}
        for i in range(256):
            path = trace[i*length:(i+1)*length]
            prior = old[i*length:(i+1)*length]
            t = path[-1]
            if set(prior[-2].retained) != set(path[-2].retained):
                change = "storage"
            elif {prior[-1].source, prior[-1].second_source} != {t.source, t.second_source}:
                change = "read"
            else:
                change = "same"
            outcome = "fixed" if wins[i] > original[i] else (
                "lost" if wins[i] < original[i] else "unchanged")
            counts[change+"_"+outcome] += 1
            if task in ("multi", "reverse", "five"):
                bits = "".join(map(str, factory(start+i).cue))
                if bits not in by_prefix:
                    # Evaluation-only annotation. Nothing here is passed to fit.
                    op = path[-2]
                    x = State([v for _, _, v in t.query],
                              info=dict(register_read=t.read, register_second_read=t.second_read))
                    by_prefix[bits] = dict(
                        world=start+i, reward=int(wins[i]), retained=op.retained,
                        proposal=op.proposed_victim, evicted=op.evicted,
                        scores=[mapping.effect(s.query) for s in path[:-1]],
                        delta=op.replacement_delta, support=op.matched_support,
                        first=t.source, second=t.second_source, q=m.value.q_values(x).tolist())
            if outcome == "unchanged" or outcome in examples:
                continue
            x = State([v for _, _, v in t.query],
                      info=dict(register_read=t.read, register_second_read=t.second_read))
            examples[outcome] = dict(
                world=start+i, change=change, q=m.value.q_values(x).tolist(),
                old=[asdict(e) for e in prior], current=[asdict(e) for e in path],
                write_evidence=[asdict(stats.writes[e.query]) if e.query in stats.writes
                                else None for e in path])
        report.update(counts)
        result["examples"][mode] = examples
        if by_prefix:
            result.setdefault("prefixes", {})[mode] = by_prefix
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--start", type=int, default=505001)
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--extra", type=int, default=0, help="extra rounds of 128 episodes")
    p.add_argument("--tasks", nargs="+", choices=("multi", "moving", "reverse", "walk", "five"),
                   default=["multi", "reverse", "moving", "walk"])
    p.add_argument("--modes", nargs="+", choices=("read", "write", "both", "pooled", "paired"),
                   default=["read", "write", "both"])
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    modes = ["observe", *args.modes]
    with ProcessPoolExecutor(args.jobs) as pool:
        for task in args.tasks:
            jobs = [(task, args.start + i*1000, modes, args.extra) for i in range(args.seeds)]
            runs = list(pool.map(run, jobs))
            for result in runs:
                (args.output/f"{task}_{result['seed']}.json").write_text(json.dumps(result, indent=2))
            summary[task] = {}
            for mode in modes:
                totals = Counter()
                for result in runs:
                    totals.update(result["metrics"][mode])
                diff = np.array([r["metrics"][mode]["wins"] - r["metrics"]["observe"]["wins"]
                                 for r in runs])
                samples = np.random.default_rng(2015).choice(diff, (20000, len(diff)))
                ci = np.percentile(samples.mean(axis=1)/256, [2.5, 97.5]).tolist()
                summary[task][mode] = dict(totals, delta=diff.tolist(), paired_ci=ci)
                print(task, mode, totals["wins"], totals["fixed"], totals["lost"],
                      totals["operations"], diff, ci, flush=True)
            (args.output/"summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
