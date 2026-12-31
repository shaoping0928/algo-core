"""Can V4 learn what and when to store, without intermediate write labels?

Each pair sees the same inputs and outputs. Only the extra search budget
differs. Flappy uses real transitions under a fixed random action stream,
with neither the queue nor the action delay supplied to the learner.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean

import numpy as np

from core.arch import make_flappy_env
from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent

OUT = Path(__file__).resolve().parents[2] / "results/self_growing/v4_register_growth.json"
TRAIN, TEST, TRIALS = 256, 256, 256
SEEDS = tuple(range(8))


def events(seed, depth, *, independent=False, upstream=False):
    """Only the data generator knows the permutation, dependencies and clocks."""
    rng = np.random.default_rng(seed + 123)
    noise = np.random.default_rng(seed + 977)
    perm = rng.permutation(5)
    cells = [0.] * depth
    for i in range(TRAIN + TEST):
        u, v = rng.normal(size=2)
        switches = rng.random(3) < (.5 if i < TRAIN else .13)
        x = np.asarray([u, v, *switches])[perm]
        source = u*v if upstream else u
        y = 1.6 * cells[-1] - .24
        labels = {"y": float(noise.normal() if independent else y)}
        if upstream:
            labels["other"] = float(source)
        yield x, labels, False
        before = [source, *cells]
        for j in range(depth):
            if switches[j]:
                cells[j] = before[j]


def flappy(seed, lag):
    env = make_flappy_env(lag=lag)(seed)
    rng = np.random.default_rng(seed + 719)
    obs = env.reset()
    for _ in range(TRAIN + TEST):
        action = int(rng.random() < .18)
        nxt, _, done = env.step(action)
        yield np.asarray([*obs, action]), {"y": float(nxt[1] - obs[1])}, env.world.t <= lag
        obs = env.reset() if done else nxt


def evaluate(agent, rows, clear=False):
    clone = deepcopy(agent)
    chosen = Counter()
    errors, interior = [], []
    for x, targets, reset_prefix in rows:
        if clear:
            for node in clone.graph.nodes.values():
                if node.canonical_key.startswith("wire_prev|register|"):
                    node.image = node.program.tape
        step = clone.predict(x)
        chosen[step.chosen_nodes["y"] or "fallback"] += 1
        error = abs(step.formal_preds["y"] - targets["y"])
        errors.append(error)
        if not reset_prefix:
            interior.append(error)
        clone.advance(step, targets)
    return dict(mae=mean(errors), interior_mae=mean(interior), interior=len(interior), chosen=chosen)


def trial(key):
    kind, depth, seed = key
    rows = list(flappy(seed, depth) if kind == "flappy"
                else events(seed, depth, independent=kind == "noise", upstream=kind == "reuse"))
    record = dict(kind=kind, depth=depth, seed=seed)
    for arm, budget in [("baseline", 0), ("growth", TRIALS)]:
        agent = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(len(rows[0][0]))], list(rows[0][1]),
            kernel_config=UnifiedKernelConfig(register_trials=budget), seed=seed)
        for x, targets, _ in rows[:TRAIN]:
            agent.settle(agent.predict(x), targets)
        selected = evaluate(agent, rows[TRAIN:])
        record[arm] = dict(**selected, train_cost=agent.kernel.total_cost_spent,
                           nodes={key: dict(program=n.display(), deps=n.deps, port=n.target_port,
                                           status=n.status, trial_step=n.created_step,
                                           live_uses=n.live_uses)
                                  for key, n in agent.graph.active_nodes().items()})
        if budget:
            record["cleared"] = evaluate(agent, rows[TRAIN:], clear=True)
    return record


def main():
    tasks = [("events", d) for d in (1, 2, 3)] + [("flappy", d) for d in (0, 1, 3, 5)]
    tasks.extend([("noise", 2), ("reuse", 2)])
    with ProcessPoolExecutor(max_workers=5) as pool:
        runs = list(pool.map(trial, [(k, d, seed) for k, d in tasks for seed in SEEDS]))
    summary = {}
    for k, d in tasks:
        group = [r for r in runs if (r["kind"], r["depth"]) == (k, d)]
        s = {arm: mean(r[arm]["mae"] for r in group) for arm in ("baseline", "growth", "cleared")}
        s.update(growth_interior=mean(r["growth"]["interior_mae"] for r in group),
                 better=sum(r["growth"]["mae"] < r["baseline"]["mae"] - 1e-8 for r in group),
                 worse=sum(r["growth"]["mae"] > r["baseline"]["mae"] + 1e-8 for r in group),
                 below_1e_5=sum(r["growth"]["mae"] < 1e-5 for r in group))
        summary[f"{k}_{d}"] = s
        print(k, d, s)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(train=TRAIN, test=TEST, budget=TRIALS, seeds=SEEDS,
                                  summary=summary, runs=runs), allow_nan=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
