"""Ablate verified rules at inference and compare independent training runs.

Closed-loop prediction errors follow each policy's own trajectory. A separate
random-action replay measures both predictors on identical held-out prefixes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from core.arch import SystemConfig, WindowMemory, build_search_system
from core.arch.toy import PointMassGoal, RegimePointMass
from core.arch.types import advance_action_history


TASKS = (PointMassGoal, RegimePointMass)


def feedback(rows, dimensions):
    facts = [t.info["rule_feedback"] for t in rows if "rule_feedback" in t.info]
    selected = sum(bool(f["selected"]) for f in facts)
    coordinates = sum(len(f["selected"]) for f in facts)
    return dict(steps=len(rows), settled=len(facts), selected=selected,
                coverage=selected / len(facts) if facts else None,
                coordinate_coverage=coordinates / (len(facts) * dimensions) if facts else None,
                baseline_mse=mean(f["baseline_mse"] for f in facts) if facts else None,
                mse=mean(f["mse"] for f in facts) if facts else None)


def replay(system, worlds, seed_base):
    """Regenerate the same actions and real observations with either predictor."""
    errors = []
    with system.evaluation_mode():
        for seed in range(seed_base, seed_base + worlds):
            env = system.env_factory(seed)
            rng = Random(seed)
            system.encoder.reset()
            system.memory.reset()
            obs = env.reset()
            system.memory.update(obs)
            history = np.empty(0)
            for _ in range(system.config.max_episode_steps):
                state = system.state(obs, history, annotate_inputs=False)
                action = rng.choice(env.action_space)
                prediction = system.world.predict(state, action, history)
                obs, signal, done = env.step(action)
                errors.append(float(np.mean((obs - prediction.as_array()[:env.obs_dim]) ** 2)))
                if done:
                    break
                system.memory.update(obs, signal)
                history = advance_action_history(history, action, system.config.max_history)
    return dict(steps=len(errors), mse=mean(errors))


def evaluate(system, worlds, seed_base):
    metrics = system.evaluate(worlds=worlds, seed_base=seed_base, details=True)
    return dict(mean_net_return=metrics["mean_net_return"],
                world_net_returns=metrics["world_net_returns"],
                mean_prediction_error=metrics["mean_prediction_error"],
                replay=replay(system, worlds, seed_base))


def train(task, seed, rules, *, fit_signals=False, monitor_operations=False, **planner_options):
    dimensions = task(seed).obs_dim
    config = SystemConfig(steps_per_round=256, rounds=3, max_episode_steps=30, horizon=3,
                          epsilon=.4, max_history=2, seed=seed, experience_tree=True,
                          monitor_operations=monitor_operations)
    system = build_search_system(task, config, memory=WindowMemory(dimensions, 2),
                                 node_circuit_gpu=False, n_trees=4, min_leaf=2, step_stride=1,
                                 beam_width=6, ensemble_rounds=1, residual_rules=rules, **planner_options)
    if fit_signals:
        # Shadow fit on the same factual rows. No change to the collection policy.
        system.world.outcomes = True
        system.world.positive_weight = 1.
    bank = system.world.rule_bank
    training, rounds = [], []
    for _ in range(config.rounds):
        system.begin_training_round()
        rows = system.collect_round()
        training.extend(rows)
        system.fit(training)
        if bank is not None:
            rounds.append(dict(**feedback(rows, dimensions), active=[r.active() for r in bank.learners]))
    return system, rounds, feedback(training, dimensions)


def run(job):
    task, seed, worlds = job
    system, rounds, training = train(task, seed, True)
    bank = system.world.rule_bank

    seed_base = 1_000_000 + seed * 10_000
    before = [(r.clock, r.feedback_count, r.active()) for r in bank.learners]
    try:
        system.world.rule_bank = None
        off = evaluate(system, worlds, seed_base)
    finally:
        system.world.rule_bank = bank
    on = evaluate(system, worlds, seed_base)
    if before != [(r.clock, r.feedback_count, r.active()) for r in bank.learners]:
        raise RuntimeError("frozen evaluation changed rule evidence")
    if on["replay"]["steps"] != off["replay"]["steps"]:
        raise RuntimeError("mismatched replay lengths")
    delta = np.subtract(on["world_net_returns"], off["world_net_returns"])
    independent, _, _ = train(task, seed, False)
    original = evaluate(independent, worlds, seed_base)
    return dict(task=task.__name__, seed=seed, seed_base=seed_base, training=training, original=original,
                rounds=rounds, off=off, on=on, wins=int(sum(delta > 1e-9)),
                ties=int(sum(abs(delta) <= 1e-9)), losses=int(sum(delta < -1e-9)))


def summarize(rows):
    training = [row["training"] for row in rows]
    n = sum(t["settled"] for t in training)
    selected = sum(t["selected"] for t in training)
    summary = dict(settled=n, selected=selected, coverage=selected / n)
    for key in ("baseline_mse", "mse", "coordinate_coverage"):
        summary[key] = sum(t[key] * t["settled"] for t in training) / n
    for arm in ("original", "off", "on"):
        replay = [row[arm]["replay"] for row in rows]
        steps = sum(r["steps"] for r in replay)
        summary[arm] = dict(mean_net_return=mean(row[arm]["mean_net_return"] for row in rows),
                            mean_prediction_error=mean(row[arm]["mean_prediction_error"] for row in rows),
                            replay_steps=steps, replay_mse=sum(r["steps"] * r["mse"] for r in replay) / steps)
    for key in ("wins", "ties", "losses"):
        summary[key] = sum(row[key] for row in rows)
    diffs = np.array([np.subtract(row["on"]["world_net_returns"], row["original"]["world_net_returns"])
                      for row in rows])
    summary["vs_original"] = dict(wins=int((diffs > 1e-9).sum()), ties=int((abs(diffs) <= 1e-9).sum()),
                                  losses=int((diffs < -1e-9).sum()),
                                  gain_per_seed=diffs.mean(axis=1).tolist())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[307, 317, 327, 337, 347])
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.worlds < 1 or args.jobs < 1:
        parser.error("--worlds and --jobs must be positive")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, product(TASKS, args.seeds, [args.worlds])))
    summary = {t.__name__: summarize([r for r in rows if r["task"] == t.__name__]) for t in TASKS}
    print(json.dumps(summary, indent=2))
    for row in rows:
        print(row["task"], row["seed"], row["rounds"][-1]["active"])
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(dict(worlds=args.worlds, summary=summary, rows=rows),
                                       indent=2, allow_nan=False), encoding="utf8")
