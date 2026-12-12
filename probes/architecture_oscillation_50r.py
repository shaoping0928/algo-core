"""50-round oscillation audit with per-round independent-process evaluation.

Trains each task with the best-known configuration (td + bootstrap + blend .25,
replay 4000, epsilon -> 0) for a single seed and 50 rounds.  From
``--eval-from`` on, every round's system is pickled to disk; a second phase
evaluates every checkpoint in an independent worker process on a fixed
validation set, so the evaluation cannot perturb training and round-to-round
oscillation is measured on identical worlds.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world, make_flappy_env
from core.arch.loop import FailurePreservingReplay
from core.legacy.env.cartpole_env import DelayedCartPole
from core.legacy.env.pendulum_env import DelayedPendulum

ROOT = Path(__file__).resolve().parents[1]

CAPS = {
    "cartpole": 500,
    "flappy": 2000,
    "pendulum": 400,
    "cartpole_lag2": 500,
}


def _flappy_factory(seed):
    return make_flappy_env(max_t=CAPS["flappy"], lag=3)(int(seed))


def _cartpole_factory(seed):
    return connect_world(
        DelayedCartPole(seed=int(seed), lag=0, cap=CAPS["cartpole"]),
        action_space=(0, 1), lag=0,
    )


def _cartpole_lag2_factory(seed):
    return connect_world(
        DelayedCartPole(seed=int(seed), lag=2, cap=CAPS["cartpole_lag2"]),
        action_space=(0, 1), lag=0,
    )


def _pendulum_factory(seed):
    return connect_world(
        DelayedPendulum(seed=int(seed), lag=0, cap=CAPS["pendulum"]),
        action_space=(0, 1, 2), lag=0,
    )


FACTORIES = {
    "cartpole": _cartpole_factory,
    "flappy": _flappy_factory,
    "pendulum": _pendulum_factory,
    "cartpole_lag2": _cartpole_lag2_factory,
}


def _build(task, seed, value_model="forest", quality_gate=True, rules_scale=1.0, rules_confidence=False, min_streak=0, td_refit_leaves=False, feature_readout="state", node_include_edges=False, node_include_input_edges=False, node_include_circuit=False, node_circuit_gpu=False, node_select_features=False, node_include_rbf=False, node_rbf_centers=64, node_normalize=False, fast_value=False, fast_value_lr=1e-3, fast_value_scale=0.5, fast_value_clip=10.0, fast_value_cap_abs=1.0, fast_value_cap_frac=0.05, fast_value_gate=False, fast_value_gate_alpha=0.02, fast_value_gate_deadzone=0.01, fast_value_gate_warmup=64, fast_value_gate_cap_scale=10.0, fast_risk=False, fast_risk_lr=1e-3, fast_risk_scale=0.5, fast_risk_clip=2.0, risk_ensemble_uncertainty_weight=0.0, value_uncertainty_bonus=0.0, curiosity_weight=0.0, circuit_memory=False):
    cap = CAPS[task]
    config = SystemConfig(
        rounds=1, steps_per_round=500,
        max_episode_steps=cap, horizon=12, gamma=0.98,
        epsilon=0.25, epsilon_decay=0.65, min_epsilon=0.0,
        max_history=4, replay_size=4000, seed=int(seed),
    )
    return build_search_system(
        FACTORIES[task], config,
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=0.01, risk_weight=100.0, sum_pain_weight=0.5,
        n_trees=24, max_depth=6, ensemble_rounds=3, max_pos_weight=150.0,
        risk_target="horizon", td_iters=0, td_damping=1.0,
        risk_model="forest", risk_combine="gated",
        risk_forest_threshold=0.8,
        value_target="td", value_td_truncated="bootstrap",
        value_aggregation="blend", value_blend=0.25,
        value_model=value_model,
        value_rules_quality_gate=bool(quality_gate),
        value_rules_scale=float(rules_scale),
        value_rules_confidence=bool(rules_confidence),
        value_rules_min_streak=int(min_streak),
        value_td_refit_leaves=bool(td_refit_leaves),
        feature_readout=str(feature_readout),
        node_include_edges=bool(node_include_edges),
        node_include_input_edges=bool(node_include_input_edges),
        node_include_circuit=bool(node_include_circuit),
        node_circuit_gpu=bool(node_circuit_gpu),
        node_select_features=bool(node_select_features),
        node_include_rbf=bool(node_include_rbf),
        node_rbf_centers=int(node_rbf_centers),
        node_normalize=bool(node_normalize),
        fast_value=bool(fast_value),
        fast_value_lr=float(fast_value_lr),
        fast_value_scale=float(fast_value_scale),
        fast_value_clip=float(fast_value_clip),
        fast_value_cap_abs=float(fast_value_cap_abs),
        fast_value_cap_frac=float(fast_value_cap_frac),
        fast_value_gate=bool(fast_value_gate),
        fast_value_gate_alpha=float(fast_value_gate_alpha),
        fast_value_gate_deadzone=float(fast_value_gate_deadzone),
        fast_value_gate_warmup=int(fast_value_gate_warmup),
        fast_value_gate_cap_scale=float(fast_value_gate_cap_scale),
        fast_risk=bool(fast_risk),
        fast_risk_lr=float(fast_risk_lr),
        fast_risk_scale=float(fast_risk_scale),
        fast_risk_clip=float(fast_risk_clip),
        risk_ensemble_uncertainty_weight=float(risk_ensemble_uncertainty_weight),
        value_uncertainty_bonus=float(value_uncertainty_bonus),
        curiosity_weight=float(curiosity_weight),
        circuit_memory=bool(circuit_memory),
    )


def train_task(job):
    (
        task, seed, rounds, eval_from, checkpoint_dir,
        value_model, quality_gate, rules_scale, rules_confidence,
        min_streak, failure_replay_fraction, td_refit_leaves,
    ) = job
    system = _build(task, seed, value_model, quality_gate, rules_scale, rules_confidence, min_streak, td_refit_leaves)
    replay = []
    fail_replay = (
        FailurePreservingReplay(
            system.config.replay_size,
            failure_fraction=float(failure_replay_fraction),
            tail_steps=32,
            seed=100 + int(seed),
        )
        if float(failure_replay_fraction) > 0.0 else None
    )
    log = []
    out_dir = Path(checkpoint_dir) / task
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for round_index in range(int(rounds)):
        if round_index > 0:
            system.behavior.epsilon = max(
                system.config.min_epsilon,
                system.config.epsilon
                * (system.config.epsilon_decay ** round_index),
            )
        rows = system.collect_round(500)
        if fail_replay is not None:
            replay = fail_replay.update(rows)
        else:
            replay.extend(rows)
            replay = replay[-system.config.replay_size:]
        system.fit(replay)
        round_number = round_index + 1
        residual = (
            float(system._value_residual(replay))
            if round_number >= int(eval_from) else None
        )
        if round_number >= int(eval_from):
            path = out_dir / ("r%03d.pkl" % round_number)
            temp = path.with_suffix(".tmp")
            with open(temp, "wb") as handle:
                pickle.dump(system, handle, protocol=pickle.HIGHEST_PROTOCOL)
            temp.replace(path)
        log.append({
            "round": round_number,
            "residual": residual,
            "checkpointed": round_number >= int(eval_from),
        })
        if round_number % 10 == 0:
            print(
                "train %-14s round=%2d elapsed=%.0fs"
                % (task, round_number, time.time() - started),
                flush=True,
            )
    return {
        "task": task,
        "seed": int(seed),
        "value_model": value_model,
        "log": log,
        "train_seconds": time.time() - started,
    }


def evaluate_checkpoint(path):
    path = Path(path)
    with open(path, "rb") as handle:
        system = pickle.load(handle)
    task = path.parent.name
    round_number = int(path.stem[1:])
    metrics = system.evaluate(worlds=5, seed_base=2_000_000)
    return {
        "task": task,
        "round": round_number,
        "mean_steps": float(metrics["mean_steps"]),
        "pain_rate": float(metrics["pain_rate"]),
        "timeout_rate": float(metrics["timeout_rate"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="cartpole,flappy,pendulum,cartpole_lag2")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--eval-from", type=int, default=10)
    parser.add_argument("--train-workers", type=int, default=4)
    parser.add_argument("--eval-workers", type=int, default=16)
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--value-model", default="forest")
    parser.add_argument("--quality-gate", default="on", choices=("on", "off"))
    parser.add_argument("--rules-scale", type=float, default=1.0)
    parser.add_argument("--rules-confidence", default="off", choices=("on", "off"))
    parser.add_argument("--min-streak", type=int, default=0)
    parser.add_argument("--failure-replay-fraction", type=float, default=0.0)
    parser.add_argument("--td-refit-leaves", default="off", choices=("on", "off"))
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    names = [item.strip() for item in args.tasks.split(",") if item.strip()]
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (
        ROOT / "results" / "oscillation_ckpt"
    )
    jobs = [
        (
            task, args.seed, args.rounds, args.eval_from,
            str(checkpoint_dir), args.value_model,
            args.quality_gate == "on", args.rules_scale,
            args.rules_confidence == "on", args.min_streak,
            args.failure_replay_fraction,
            args.td_refit_leaves == "on",
        )
        for task in names
    ]
    started = time.time()
    training = []
    evaluations = []
    seen = set()
    train_pool = ProcessPoolExecutor(
        max_workers=max(1, min(args.train_workers, len(jobs))),
    )
    eval_pool = ProcessPoolExecutor(
        max_workers=max(1, int(args.eval_workers)),
    )
    pending = {train_pool.submit(train_task, job): job[0] for job in jobs}
    eval_futures = {}
    try:
        while pending or eval_futures:
            for future in list(pending):
                if future.done():
                    result = future.result()
                    training.append(result)
                    pending.pop(future)
                    print(
                        "trained %-14s in %.0fs"
                        % (result["task"], result["train_seconds"]),
                        flush=True,
                    )
            for task in names:
                for path in sorted((checkpoint_dir / task).glob("r*.pkl")):
                    key = str(path)
                    if key in seen:
                        continue
                    seen.add(key)
                    eval_futures[eval_pool.submit(
                        evaluate_checkpoint, key,
                    )] = key
            for future in list(eval_futures):
                if future.done():
                    evaluations.append(future.result())
                    eval_futures.pop(future)
            if pending or eval_futures:
                time.sleep(0.5)
    finally:
        train_pool.shutdown(wait=True)
        eval_pool.shutdown(wait=True)
    report = {
        "seed": int(args.seed),
        "rounds": int(args.rounds),
        "eval_from": int(args.eval_from),
        "training": training,
        "evaluations": evaluations,
        "total_seconds": time.time() - started,
    }
    path = Path(args.out) if args.out else (
        ROOT / "results" / "oscillation_50r.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")
    print("report=%s total=%.0fs" % (path, report["total_seconds"]))
    for task in names:
        series = [
            e for e in evaluations if e["task"] == task
        ]
        series.sort(key=lambda e: e["round"])
        points = " ".join(
            "r%d:%.0f" % (e["round"], e["mean_steps"]) for e in series
        )
        print("%-14s %s" % (task, points), flush=True)


if __name__ == "__main__":
    main()
