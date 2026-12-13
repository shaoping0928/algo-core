"""Measure the existing count-based exploration path on real joint training streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np

from probes.architecture_learning_trace import trace_system
from probes.benchmark_stage_entry import JOBS, REPLICATION


class Audit:
    """Read the first search to depth 12, before any local retry or shadow search."""

    def __init__(self, system):
        self.system = system
        self.steps = []
        self.samples = []
        novelty = system.novelty
        planner = system.planner
        original, score, observe = planner.plan, novelty.score_batch, novelty.observe
        assert planner.novelty_model is novelty and planner.horizon == 12

        def observed(x):
            self.samples.append(np.asarray(x).copy())
            return observe(x)

        def scored(x):
            y = score(x)
            assert planner.exploring
            if len(self.queries) < 24:
                self.queries.append(y)
            return y

        def plan(state, *args, **kwargs):
            self.queries = []
            result = original(state, *args, **kwargs)
            if not planner.exploring:
                assert planner.curiosity_weight == 0
                return result
            assert len(self.queries) == 24
            assert np.array_equal(state.as_array()[:novelty.feature_dim], self.samples[-1])
            root = float(self.queries[0][0])
            assert root < 1
            row = dict(index=len(system.experience_tree.frames), action=int(result.first_action),
                       root=root, at=[])
            for depth in (1, 4, 8, 12):
                y = self.queries[2*depth-1]
                row["at"].append([len(y), int(np.count_nonzero(y == 1.)), float(np.ptp(y))])
            self.steps.append(row)
            return result

        novelty.observe, novelty.score_batch, planner.plan = observed, scored, plan


def run(root, task, seed, weight, mask):
    system = trace_system(task, seed, joint=True)
    assert system.planner.curiosity_weight == 0 and system.entry_advisor is None
    system.planner.curiosity_weight = weight
    system.novelty.mask_drift = mask
    cfg = system.config
    audit = Audit(system)
    folder = root / ("masked" if mask else "raw") / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    report = dict(task=task, seed=seed, weight=weight, mask=mask, rounds=[],
                  world=2_000_000+seed*1000)

    def save():
        (folder / "report.json").write_text(json.dumps(report, allow_nan=False,
                                            default=lambda v: v.item()), encoding="utf8")

    rows = []
    for i in range(cfg.rounds):
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        n = system.novelty
        start = len(audit.samples)
        block = dict(masked=list(n.masked_cols), start=start)
        batch = system.collect_round(cfg.steps_per_round)
        actions = [int(b.action) for b in batch]
        assert all(actions[r["index"]-i*cfg.steps_per_round] == r["action"] for r in audit.steps)
        block.update(actions=actions, failures=sum(int(b.signal.pain > .5) for b in batch),
                     reward=sum(float(b.signal.dopamine) for b in batch), plans=audit.steps,
                     bins=len(n.counts), observations=len(audit.samples))
        audit.steps = []
        rows = (rows + batch)[-cfg.replay_size:]
        system.fit(rows)
        report["rounds"].append(block)
        save()
    np.save(folder / "observations.npy", np.stack(audit.samples))
    count = system.novelty._count
    metrics = system.evaluate(worlds=5, seed_base=report["world"], details=True)
    assert count == len(audit.samples) == system.novelty._count and not audit.steps
    assert system.planner.curiosity_weight == weight
    metrics.pop("stage_events", None)
    report["evaluation"] = metrics
    save()
    return task, seed, mask, metrics["mean_steps"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--mask", action="store_true")
    p.add_argument("--weight", default=.5, type=float)
    p.add_argument("--workers", default=10, type=int)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run, args.root, task, seed, args.weight, args.mask)
                for task, seed in JOBS + REPLICATION if not args.seeds or seed in args.seeds]
        for job in as_completed(jobs):
            print(job.result(), flush=True)
