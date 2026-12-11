"""Short-horizon probe for transition-level prediction-failure memory.

This keeps the existing oscillation probe untouched while the current
multi-task evaluations are still running.  It reuses the same system builder
and evaluation protocol, but adds an external replay layer:

    recent / failure replay  +  PredictionFailureMemory

The memory observes pre-fit value/world errors, then contributes surprising
transitions to the next fit.
"""
from __future__ import annotations

import argparse
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.arch.loop import FailurePreservingReplay
from core.arch.prediction_memory import PredictionFailureMemory
from probes.architecture_oscillation_50r import _build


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


def train_task(job):
    (
        task, seed, rounds, eval_from, checkpoint_dir, mode,
        failure_fraction, prediction_fraction, threshold, context_steps,
        warmup, value_model, quality_gate, rules_scale, rules_confidence,
        min_streak, td_refit_leaves,
    ) = job
    system = _build(
        task, seed, value_model, quality_gate, rules_scale,
        rules_confidence, min_streak, td_refit_leaves,
    )
    replay_size = int(getattr(system.config, "replay_size", 4000))
    fail_replay = (
        FailurePreservingReplay(
            replay_size,
            failure_fraction=float(failure_fraction),
            tail_steps=32,
            seed=100 + int(seed),
        )
        if mode in ("failure", "hybrid") and float(failure_fraction) > 0.0
        else None
    )
    memory = (
        PredictionFailureMemory(
            replay_size,
            surprise_fraction=float(prediction_fraction),
            threshold=float(threshold),
            warmup=int(warmup),
            context_steps=int(context_steps),
        )
        if mode in ("prediction", "hybrid")
        else None
    )
    recent: list = []
    out_dir = Path(checkpoint_dir) / task
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    started = time.time()
    for round_index in range(int(rounds)):
        if round_index > 0:
            system.behavior.epsilon = max(
                system.config.min_epsilon,
                system.config.epsilon
                * (system.config.epsilon_decay ** round_index),
            )
        rows = system.collect_round(500)
        if memory is not None:
            memory.observe(rows, system, round_index)
        if fail_replay is not None:
            base = fail_replay.update(rows)
        else:
            recent.extend(rows)
            recent = recent[-replay_size:]
            base = recent
        replay = memory.compose(base) if memory is not None else base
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
            "replay_rows": int(len(replay)),
            "memory": memory.stats() if memory is not None else None,
        })
        if round_number % 5 == 0 or round_number == int(rounds):
            print(
                "train %-14s round=%2d elapsed=%.0fs replay=%d"
                % (task, round_number, time.time() - started, len(replay)),
                flush=True,
            )
    return {
        "task": task,
        "seed": int(seed),
        "mode": mode,
        "log": log,
        "train_seconds": time.time() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="flappy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--eval-from", type=int, default=5)
    parser.add_argument("--train-workers", type=int, default=4)
    parser.add_argument("--eval-workers", type=int, default=6)
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--mode", default="prediction",
                        choices=("recent", "failure", "prediction", "hybrid"))
    parser.add_argument("--failure-replay-fraction", type=float, default=0.25)
    parser.add_argument("--prediction-memory-fraction", type=float, default=0.25)
    parser.add_argument("--prediction-threshold", type=float, default=2.5)
    parser.add_argument("--prediction-context-steps", type=int, default=2)
    parser.add_argument("--prediction-warmup", type=int, default=64)
    parser.add_argument("--value-model", default="forest")
    parser.add_argument("--quality-gate", default="on", choices=("on", "off"))
    parser.add_argument("--rules-scale", type=float, default=1.0)
    parser.add_argument("--rules-confidence", default="off", choices=("on", "off"))
    parser.add_argument("--min-streak", type=int, default=0)
    parser.add_argument("--td-refit-leaves", default="off", choices=("on", "off"))
    args = parser.parse_args()
    names = [item.strip() for item in args.tasks.split(",") if item.strip()]
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (
        Path(__file__).resolve().parents[1] / "results" / "prediction_memory_ckpt"
    )
    jobs = [
        (
            task, args.seed, args.rounds, args.eval_from, str(checkpoint_dir),
            args.mode, args.failure_replay_fraction,
            args.prediction_memory_fraction, args.prediction_threshold,
            args.prediction_context_steps, args.prediction_warmup,
            args.value_model, args.quality_gate == "on", args.rules_scale,
            args.rules_confidence == "on", args.min_streak,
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
        "mode": args.mode,
        "prediction_memory_fraction": float(args.prediction_memory_fraction),
        "prediction_threshold": float(args.prediction_threshold),
        "prediction_context_steps": int(args.prediction_context_steps),
        "training": training,
        "evaluations": evaluations,
        "total_seconds": time.time() - started,
    }
    text = __import__("json").dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    print(
        "report=%s total=%.0fs"
        % (args.out or "<stdout>", report["total_seconds"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
