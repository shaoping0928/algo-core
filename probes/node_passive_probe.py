"""Paired first-read ablation with frozen held-out values and causal co-change edges."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from math import atanh
from pathlib import Path
import pickle
from random import Random
from time import process_time

import numpy as np

from core.arch import ExperienceTree, Node, NodeBank, NodeReasoning
from core.arch.edges import EdgeBank
from core.arch.types import Signal, State, Transition
from probes.node_passive_control import ARMS, config
from probes.node_sensing_probe import GROUPS, describe, samples


WORLDS = ("positive", "negative", "padded", "neighbors")
CONFIRM = tuple(range(201, 209))


def episodes(seed, world, train):
    rng = Random(seed + (1000 if train else 2000))
    for x, y in samples(seed, train):
        need = (x > 0) != (world == "negative")
        gap, extra = 0, ()
        if world == "padded":
            # A zero vector can be either an intermediate pause or a query.
            gap = rng.randint(1, 3) if train else rng.randint(4, 8)
        if world in ("neighbors", "reversed"):
            # The summed drives are identical. Only the distribution of that
            # drive over the two neighbours distinguishes these contexts.
            need = bool(rng.randrange(4))
            uneven = need != (world == "reversed")
            low = (.25 if train else .20) if uneven else .5
            pair = [low, 1.-low]
            rng.shuffle(pair)
            extra = tuple(atanh(v)*rng.choice((-1, 1)) for v in pair)
        zeros = (0.,)*len(extra)
        blank = (0., 0., 0.) + zeros
        sequence = [(x, 0., 0.) + zeros, *([blank]*gap), (0., y, 0.) + zeros,
                    (0., 0., 0.) + extra, (0., 0., x*y if need else 0.) + extra]
        yield sequence, need


def run(seed, world, arm):
    start = process_time()
    cfg = replace(config(arm), seed=seed, window=64,
                  capacity=640 if world == "padded" else 256)
    ids = tuple(range(5 if world in ("neighbors", "reversed") else 3))
    brain = NodeReasoning(ids, cfg)
    bank = NodeBank([Node(i, str(i), "observed", i, i+1, True) for i in ids],
                    circuit_field=True)
    edges = EdgeBank()
    layout = brain.passive_layout(bank, edges)
    stats, examples = Counter(), {}
    for train in (True, False):
        tree = ExperienceTree()
        tree.enable_node_history(ids, capacity=cfg.capacity)
        if not train:
            frozen = pickle.dumps(brain)
        for ep, (sequence, required) in enumerate(episodes(seed, world, train)):
            bank.reset_circuit()
            if train and ep == 16:
                layout = brain.passive_layout(bank, edges)
            for step, (before, after) in enumerate(zip(sequence, sequence[1:])):
                last = step == len(sequence)-2
                bank.step_circuit(np.asarray(before), edges)
                out = brain.issue(tree, ep, before, 0, before, learn=train,
                                  layout=layout, circuit=bank.circuit_snapshot())
                row = Transition(before, 0, after, Signal(done=last), ep, step)
                if not tree.append(row, prediction=before):
                    raise AssertionError("uncommitted observation")
                if train:
                    brain.settle(tree)
                    if ep < 16:
                        edges.observe_state_transition(bank, State(np.asarray(before)),
                                                       State(np.asarray(after)), 0, row.signal,
                                                       associations_only=True)
                    continue
                work = out.workload()
                stats.update(work)
                stats["frames"] += 1
                stats["all_loss"] += sum((p-y)**2 for p, y in zip(out.prediction, after))
                trace = dict(out.decisions).get(2)
                reads = sum(s.action.kind not in ("stop", "compute")
                            for s in trace.steps) if trace else 0
                role = ("reset" if step == 0 else "ordinary" if not last else
                        "needed" if required else "unneeded")
                if trace and seed in (GROUPS["held"][0], CONFIRM[0]) and role not in examples:
                    examples[role] = dict(prefix=sequence[:step+1],
                                          steps=describe(brain, trace), prediction=out.prediction)
                if not last:
                    stats[role+"_operations"] += work["operations"]
                    stats["ordinary_changes"] += out.prediction != before
                    continue
                stats["queries"] += 1
                stats["needed"] += required
                stats["missed_first"] += required and reads == 0
                stats["missed_second"] += required and reads < 2
                stats["unnecessary_first"] += not required and reads > 0
                stats["unnecessary_second"] += not required and reads > 1
                stats["missed_correction"] += required and out.prediction[2] == before[2]
                stats["false_correction"] += not required and out.prediction[2] != before[2]
                stats["loss"] += (out.prediction[2]-after[2])**2
        if not train and pickle.dumps(brain) != frozen:
            raise AssertionError("changed a frozen policy")
    study = brain.studies.get(2)
    active = study is not None and study.policy is not None
    return dict(seed=seed, stats=dict(stats), cpu_seconds=process_time()-start,
                expression=str(study.proposal.expression) if active else None,
                cue=asdict(study.cue) if active and study.cue else None, examples=examples)


def summary(rows):
    totals = Counter()
    for row in rows:
        totals.update(row["stats"])
    totals["query_mse"] = totals.pop("loss") / totals["queries"]
    totals["all_loss_per_frame"] = totals.pop("all_loss") / totals["frames"]
    return dict(**totals, cpu_seconds=sum(r["cpu_seconds"] for r in rows),
                expressions=Counter(str(r["expression"]) for r in rows),
                cues=Counter(r["cue"]["name"] if r["cue"] else "none" for r in rows))


def paired(job):
    world, seed, i = job
    names = list(ARMS)
    return {a: run(seed, world, a) for a in names[i:] + names[:i]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    results = {}
    seeds = CONFIRM if args.confirm else GROUPS["held"]
    worlds = (*WORLDS, "reversed") if args.confirm else WORLDS
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for world in worlds:
            jobs = [(world, s, i % len(ARMS)) for i, s in enumerate(seeds)]
            runs = list(pool.map(paired, jobs))
            totals = {a: summary([r[a] for r in runs]) for a in ARMS}
            results[world] = dict(totals=totals, runs=runs)
            for a, r in totals.items():
                print(world, a, r["operations"], r["missed_second"],
                      round(r["query_mse"], 6), r["cues"], flush=True)
    filename = "node_passive_confirm.json" if args.confirm else "node_passive.json"
    path = Path("results/learning_trace") / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
