"""Matched real simulator logs for passive V3 velocity-change prediction.

Actions are exogenous. Each evaluation stream starts with a private copy of
the training checkpoint and scores every forecast before online settlement.
The score measures dynamics prediction, never the controller's return.
Run with PYTHONHASHSEED=0 and single-threaded OpenBLAS, MKL and OpenMP.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from core.legacy.env.flappy import Flappy
from core.legacy.env.mountaincar_env import DelayedMountainCar
from core.legacy.env.pendulum_env import DelayedPendulum
from core.self_growing import GrowthConfig, SelfGrowingRuntime


TASKS = ("flappy", "mountaincar", "pendulum", "mountaincar_lag2", "pendulum_lag2")
TRAIN_SEEDS = (0, 1, 2)
EVAL_SEEDS = (9100, 9101, 9102, 9103)
CALIBRATION, TRAIN, EVAL = 128, 1200, 200
OUT = Path(__file__).resolve().parents[2] / "results/self_growing/real_transition_retention.json"


def transitions(task, seed, frames):
    """Rows contain only pre-action sensors, chosen action, and a separate label."""
    family, _, delay = task.partition("_")
    lag = 2 if delay else 0
    factory = dict(flappy=Flappy, mountaincar=DelayedMountainCar, pendulum=DelayedPendulum)[family]
    rng = np.random.default_rng(seed)
    rows, worlds = [], []
    while len(rows) < frames:
        world = seed + 10000 * len(worlds)
        worlds.append(world)
        env = factory(seed=world, max_t=500) if family == "flappy" else factory(seed=world, lag=lag)
        for _ in range(min(frames - len(rows), env.max_t)):
            obs = env.obs()
            # The last channel in the two delayed environments is just an episode clock.
            inputs = obs if family == "flappy" else obs[:-1]
            act = int(rng.random() < .08) if family == "flappy" else int(rng.integers(3))
            after, _, done = env.step(act)
            rows.append((*inputs, act, float(after[1]) - float(obs[1])))
            if done:
                break
    return np.asarray(rows, dtype=float), worlds


def run_stream(runtime, rows, center, scale):
    stats = Counter()
    start = runtime.kernel.total_cost_spent
    policy = runtime.retention
    previous_work = policy.shadow_cost if policy else 0.
    errors = []
    for row in rows:
        x = (row[:-1] - center[:-1]) / scale[:-1]
        receipt = runtime.predict(x)
        error = abs(receipt.formal_pred * scale[-1] + center[-1] - row[-1])
        errors.append(float(error))
        stats["rule_outputs"] += int(receipt.chosen_expr_id is not None)
        report = runtime.settle(receipt, float((row[-1] - center[-1]) / scale[-1]))
        stats["promotions"] += len(report["promoted"])
        stats["revisions"] += int(report["processor"]["instruction"] == "REVISE"
                                  and report["processor"].get("ran", False))
        for kind, decision in (("retention", "retention"), ("anchor", "anchor_decision")):
            item = report.get(decision)
            stats[kind + "_decisions"] += int(item is not None)
            stats[kind + "_overrides"] += int(item is not None and item["executed"] != item["initial"])
            stats[kind + "_pairs"] += int(kind + "_feedback" in report)
    return dict(frames=len(rows), mae=float(np.mean(errors)), first_32_mae=float(np.mean(errors[:32])),
                persistence_mae=float(np.mean(abs(rows[:, -1]))),
                main_cost=runtime.kernel.total_cost_spent - start,
                shadow_cost=policy.shadow_cost - previous_work if policy else 0.,
                **stats)


def paired(key):
    task, seed = key
    start = perf_counter()
    data, train_worlds = transitions(task, seed, CALIBRATION + TRAIN)
    center = data[:CALIBRATION].mean(axis=0)
    std = data[:CALIBRATION].std(axis=0)
    scale = np.where(std > 1e-8, std, 1.)
    tests = [transitions(task, s, EVAL) for s in EVAL_SEEDS]
    assert all(set(train_worlds).isdisjoint(worlds) for _, worlds in tests)
    result = dict(task=task, seed=seed, train_worlds=train_worlds,
                  test_worlds=[worlds for _, worlds in tests], train_sha256=sha256(data.tobytes()).hexdigest(),
                  test_sha256=[sha256(test.tobytes()).hexdigest() for test, _ in tests])
    for mode in ("off", "active"):
        rt = SelfGrowingRuntime([f"x{i}" for i in range(data.shape[1] - 1)],
                                growth_config=GrowthConfig.recommended(retention_mode=mode))
        train = run_stream(rt, data[CALIBRATION:], center, scale)
        if rt.retention:
            train["cancelled_at_split"] = int(rt.retention.pending is not None)
            rt.retention.cancel(rt, "new evaluation world")
            train["learned_rules"] = [g.active.expression if g.active else None
                                      for g in (rt.retention.gate, rt.retention.anchor_gate)]
        evaluation = [run_stream(deepcopy(rt), test, center, scale) for test, _ in tests]
        result[mode] = dict(training=train, evaluation=evaluation)
    result["elapsed_seconds"] = perf_counter() - start
    print(task, seed, "seconds", round(result["elapsed_seconds"], 2),
          "active training", result["active"]["training"], flush=True)
    return result


def summarize(runs):
    result = {}
    for task in TASKS:
        selected = [r for r in runs if r["task"] == task]
        result[task] = {}
        for mode in ("off", "active"):
            tests = [item for run in selected for item in run[mode]["evaluation"]]
            train = [run[mode]["training"] for run in selected]
            result[task][mode] = {
                phase: {k: float(np.mean([row[k] for row in group])) if "mae" in k
                        else sum(row[k] for row in group) for k in tests[0]}
                for phase, group in (("train", train), ("test", tests))
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT, help="New JSON file. Existing results stay untouched.")
    out = parser.parse_args().output
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(paired, [(t, s) for t in TASKS for s in TRAIN_SEEDS]))
    payload = dict(calibration_frames=CALIBRATION, train_frames=TRAIN, eval_frames=EVAL,
                   training_seeds=TRAIN_SEEDS, evaluation_seeds=EVAL_SEEDS,
                   target="obs[t+1,1] - obs[t,1], simulator observation units",
                   scoring="predict then settle online on each private evaluation world",
                   actions="uniform over 3 actions, except Flappy Bernoulli(0.08)",
                   summary=summarize(runs), runs=runs)
    with out.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
