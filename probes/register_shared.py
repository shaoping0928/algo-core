"""Matched, from-scratch register ablations on separate train and test worlds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.arch import RegisterConfig, SystemConfig
from core.arch.factory import build_reference_q_system
from probes.register_transfer import CueControl


class NoisyCue(CueControl):
    """One extra continuous observation independent of the hidden sequence."""

    def reset(self):
        self.noise = np.random.default_rng([self.seed, 991]).normal(size=self.cues+2)
        return super().reset()

    def obs(self):
        x = super().obs()
        x[1] = self.noise[self.phase]
        return x


def pattern_split(seed):
    # Keep cue frequencies and the majority classes balanced by sampling
    # complementary pairs together. Neither set is visible to the learner.
    order = np.random.default_rng([seed, 431]).permutation(16)
    def patterns(keys):
        return np.array([[(int(v) >> j) & 1 for j in range(5)]
                         for n in keys for v in (n, 31-n)])
    return patterns(order[:12]), patterns(order[12:])


def run(job):
    seed, task, holdout = job
    layout, rule = task.split("_")
    if holdout:
        train_patterns, test_patterns = pattern_split(seed)

        class HeldOut(CueControl):
            def reset(self):
                super().reset()
                bank = test_patterns if self.seed >= seed+300000 else train_patterns
                self.cue = bank[(self.seed-seed) % len(bank)].copy()
                return self.obs()

        factory = lambda i: HeldOut(i, layout, rule)
    else:
        factory = (lambda i: NoisyCue(i, "serial", rule)) if layout == "noise" else (
            lambda i: CueControl(i, layout, rule))
    cfg = RegisterConfig(second="adaptive", reinterpret=True, feedback="observe", concept_lag=5)
    sys_cfg = SystemConfig(seed=seed, epsilon=1., max_episode_steps=6)
    source = build_reference_q_system(factory, sys_cfg, registers=cfg)
    rows = source.collect_round(512*6)
    result = {}
    world = None
    for name, scope, capacity in [
        ("node", "node", 0), ("record", "record", 0), ("adaptive", "adaptive", 0),
        ("value", "node", 4), ("both", "adaptive", 4),
    ]:
        m = deepcopy(source)
        reg = m.value.state_map
        reg.config = replace(cfg, scope=scope, value_concepts=capacity)
        m.fit(rows)
        if world is None:
            world = m.experience_tree.concept_rounds[-1]
        assert world == m.experience_tree.concept_rounds[-1]
        events = []
        wins = np.array(m.evaluate(256, seed+300000, details=True,
                                   register_trace=events.append)["world_returns"])
        assert all(e.operations <= 2 and not e.exploring for e in events)
        assert len(m.experience_tree.frames) == len(rows)
        if name == "node":
            old = wins
        reads = [(e.source, e.second_source) for e in events[5::6]]
        # Check evidence before the admission/eviction choice, including
        # cases where a supported key still loses to an incumbent.
        def evidence(binding):
            if scope != "adaptive":
                return any(k in reg.retention for k in reg._keys(binding))
            return any(reg.support.get(k, 0) >= 2 if k[0] in ("record", "pair")
                       else k in reg.retention for k in reg._keys(binding))

        result[name] = dict(wins=int(sum(wins)), fixed=int(sum(wins > old)), lost=int(sum(wins < old)),
                            operations=sum(e.operations for e in events),
                            last_supported=sum(evidence(e.query) for e in events[4::6]),
                            first_read=sum(0 in pair for pair in reads),
                            last_read=sum(4 in pair for pair in reads),
                            first_kept=sum(0 in e.retained for e in events[4::6]),
                            last_kept=sum(4 in e.retained for e in events[4::6]),
                            report=reg.value_report,
                            roots=reg.value_graph.roots if reg.value_graph else [])
    assert result["value"]["roots"] == result["both"]["roots"]
    return result


def summarize(runs):
    summary = {}
    ix = np.random.default_rng(2015).integers(len(runs), size=(20000, len(runs)))
    for name in runs[0]:
        totals = {key: sum(r[name][key] for r in runs)
                  for key in ("wins", "fixed", "lost", "operations", "first_kept", "last_kept",
                              "last_supported", "first_read", "last_read")}
        totals["accepted"] = sum(bool(r[name]["roots"]) for r in runs)
        for base in ("node", "record", "adaptive"):
            diff = np.array([r[name]["wins"]-r[base]["wins"] for r in runs])
            totals["vs_"+base] = np.percentile(diff[ix].mean(axis=1)/256, [2.5, 97.5]).tolist()
        summary[name] = totals
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--holdout", action="store_true")
    tasks = ["serial_last", "serial_first", "serial_majority", "separate_majority", "noise_last"]
    parser.add_argument("--tasks", nargs="+", choices=tasks, default=tasks)
    args = parser.parse_args()
    if args.holdout and "noise_last" in args.tasks:
        parser.error("use serial or separate layouts for the pattern holdout")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for task in args.tasks:
            jobs = [(args.start+1000*i, task, args.holdout) for i in range(args.seeds)]
            runs = []
            for (seed, _, _), trial in zip(jobs, pool.map(run, jobs)):
                (args.output/f"{task}_{seed}.json").write_text(json.dumps(trial, indent=2))
                runs.append(trial)
            summary[task] = summarize(runs)
            (args.output/"summary.json").write_text(json.dumps(summary, indent=2))
            print(task, {k:(v["wins"], v["accepted"]) for k,v in summary[task].items()}, flush=True)


if __name__ == "__main__":
    main()
