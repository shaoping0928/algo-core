"""Frozen read/write attribution for the two existing register evidence scopes."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.arch import RegisterConfig, SystemConfig
from core.arch.decision_registers import DecisionRegisters
from core.arch.factory import build_reference_q_system
from probes.register_transfer import CueControl


class SplitScope(DecisionRegisters):
    """Only the contrast lookup changes. Keep all operating budgets fixed."""
    def __init__(self, read, write):
        super().__init__(read.config, read.axes, read.quadratic)
        self.__dict__.update(vars(read))
        self.write = write

    def _contrast(self, binding, query):
        if query is None:
            return self.write._contrast(binding, query)
        return super()._contrast(binding, query)


def evaluate(model, train, read, write, seed):
    # Neither the factual head nor external labels change across the factorial.
    trial = copy(model)
    trial.policy = copy(model.policy)
    trial.policy.value = trial.value = copy(model.value)
    mapping = read if read is write else SplitScope(read, write)
    trial.value.state_map = mapping
    trial.value.weights = trial.value.target_weights = None
    trial.value.fit(mapping.reinterpret(train))
    events = []
    wins = trial.evaluate(256, seed+300000, details=True, register_trace=events.append)["world_returns"]
    assert len(events) == 256*6 and all(not e.exploring and e.operations <= 2 for e in events)
    kept = [e.retained for e in events[4::6]]
    reads = [(e.source, e.second_source) for e in events[5::6]]
    return dict(wins=int(sum(wins)), operations=sum(e.operations for e in events),
                first_kept=sum(0 in k for k in kept), last_kept=sum(4 in k for k in kept),
                first_read=sum(0 in k for k in reads), last_read=sum(4 in k for k in reads),
                example=[dict(score=float(e.write_effect), retained=e.retained,
                              victim=e.proposed_victim, read=[e.source, e.second_source],
                              second_gain=e.second_effect) for e in events[:6]])


def run(job):
    seed, layout, rule = job
    cfg = RegisterConfig(second="adaptive", reinterpret=True, feedback="observe")
    m = build_reference_q_system(lambda i: CueControl(i, layout, rule),
                                 SystemConfig(seed=seed, epsilon=1., experience_tree=True,
                                              max_episode_steps=6), registers=cfg)
    train = m.fit(m.collect_round(512*6))
    node = m.value.state_map
    record = DecisionRegisters(replace(cfg, scope="record"), node.axes, node.quadratic)
    record.review(m._register_evidence, train)
    assert record.second_effects == node.second_effects
    return {name: evaluate(m, train, r, w, seed)
            for name, r, w in (("node", node, node), ("read", record, node),
                               ("write", node, record), ("both", record, record))}


def summarize(runs):
    ix = np.random.default_rng(2015).integers(len(runs), size=(20000, len(runs)))
    summary = {}
    for mode, example in runs[0].items():
        row = {k: sum(r[mode][k] for r in runs) for k in example if k != "example"}
        diff = np.array([r[mode]["wins"] - r["node"]["wins"] for r in runs])
        row.update(better=int(sum(diff > 0)), worse=int(sum(diff < 0)),
                   ci=np.percentile(diff[ix].mean(axis=1)/256, [2.5, 97.5]).tolist())
        summary[mode] = row
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for layout, rule in (("serial", "last"), ("serial", "first"),
                             ("serial", "majority"), ("separate", "majority")):
            name = layout+"_"+rule
            jobs = [(args.start+1000*i, layout, rule) for i in range(args.seeds)]
            runs = []
            for job, result in zip(jobs, pool.map(run, jobs)):
                (args.output/f"{name}_{job[0]}.json").write_text(json.dumps(result, indent=2))
                runs.append(result)
            summary[name] = summarize(runs)
            print(name, {k:v["wins"] for k,v in summary[name].items()}, flush=True)
            (args.output/"summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
