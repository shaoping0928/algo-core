"""Compare search choices on identical real prefixes. Only the baseline action is committed."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json
from pathlib import Path

import numpy as np

from core.arch.novelty import InputNovelty
from core.arch.sequence_planner import SequenceSearchPlanner
from probes.architecture_learning_trace import trace_system


def reference(root, seed):
    for group in ("entry_repeat", "entry_live"):
        path = root.parent / group / "base" / str(seed) / "report.json"
        if path.exists():
            return json.loads(path.read_bytes())
    raise FileNotFoundError(seed)


def path_cost(n, state, path, plan, w):
    start = n.score(state.as_array()[:n.feature_dim])
    end = n.score(path[-1][1][:n.feature_dim])
    return dict(action=int(plan.first_action), horizon=len(path), start=start, end=end,
                curiosity=w*(start-end), cost=float(plan.cost))


def search(planner, density, weight, state, world, value, objective, actions, history):
    view = copy(planner)
    view.score_policy = copy(planner.score_policy)
    view.stage_bridge = copy(planner.stage_bridge)
    view.stage_bridge.read_only = True
    view.curiosity_weight = weight
    view.novelty_model = density
    paths = []
    view.selected_path_sink = paths.append
    plan = SequenceSearchPlanner.plan(view, state, world, value.shadow_readout(),
                                      objective, actions, history)
    assert len(paths) == 1
    return path_cost(density, state, paths[0], plan, weight)


def trace(root, seed, rounds, interval):
    base = reference(root, seed)
    task = base["task"]
    s = trace_system(task, seed, joint=True)
    cfg = s.config
    planner, masked = s.planner, s.novelty
    masked.mask_drift = True
    raw = InputNovelty(auto_scale=True)
    samples, blocks, rows = [], [], []
    observe, plan = masked.observe, planner.plan
    assert planner.curiosity_weight == 0 and not planner.decision_noise
    first = set()
    for mode in ("raw", "masked"):
        d = json.loads((root/mode/str(seed)/"report.json").read_bytes())
        assert d["weight"] == .5
        for j, (b, t) in enumerate(zip(base["rounds"], d["rounds"])):
            if b["actions"] != t["actions"]:
                first.add(j*cfg.steps_per_round + next(k for k, (x, y) in
                          enumerate(zip(b["actions"], t["actions"])) if x != y))
                break

    def log(x):
        samples.append(np.asarray(x).copy())
        raw.observe(x)
        return observe(x)

    def paired(state, *args):
        index = len(s.experience_tree.frames)
        if index % interval != 0 and index not in first:
            return plan(state, *args)
        row = dict(index=index, extra=bool(index % interval), mask=masked.masked_cols)
        aligned = copy(raw)
        aligned.counts = Counter(map(tuple, raw._quantized(np.stack(samples))))
        sources = (("raw", raw), ("masked", masked), ("aligned", aligned))
        for tag, n in sources:
            row[tag] = search(planner, n, .5, state, *args)
        paths = []
        planner.selected_path_sink = paths.append
        try:
            actual = plan(state, *args)
        finally:
            planner.selected_path_sink = None
        assert len(paths) == 1
        for tag, n in sources:
            row[tag]["base"] = path_cost(n, state, paths[0], actual, .5)
        events.append(row)
        return actual

    masked.observe, planner.plan = log, paired
    out = root/"paired"/str(seed)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(rounds):
        events = []
        s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        batch = s.collect_round(cfg.steps_per_round)
        assert [int(x.action) for x in batch] == base["rounds"][i]["actions"]
        # Same observed vectors under a single current coordinate system.
        keys = Counter(map(tuple, raw._quantized(np.stack(samples))))
        overlap = sum(min(v, raw.counts.get(k, 0)) for k, v in keys.items())
        assert raw._count == sum(raw.counts.values()) == len(samples)
        blocks.append(dict(events=events, observations=len(samples), bins=len(raw.counts),
                           rebinned=len(keys), overlap=overlap,
                           unmatched=sum(v for k, v in keys.items() if k not in raw.counts)))
        (out/"report.json").write_text(json.dumps(dict(task=task, seed=seed, rounds=blocks),
                                        allow_nan=False, default=lambda x: x.item()), encoding="utf8")
        if i+1 < rounds:
            rows = (rows + batch)[-cfg.replay_size:]
            s.fit(rows)
            raw.refresh_scale()
    return task, seed, sum(len(b["events"]) for b in blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[18021, 2701, 41])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--interval", type=int, default=5)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(trace, args.root, seed, args.rounds, args.interval) for seed in args.seeds]
        for job in jobs:
            print(job.result(), flush=True)
