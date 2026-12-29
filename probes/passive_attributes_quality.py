"""Quality check for passive attributes driven by V2's RidgeWorldModel.

This isolates prediction quality from the planner: V2's own world model is fit
on a warmup stream, then the passive field freezes each forecast before the
real next observation and settles every step.  Multiple seeds and predictable
vs noisy streams are compared against persistence, with confidence/error
correlation reported.

Usage:
    python -B -m probes.passive_attributes_quality
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from core.arch import (
    Node,
    NodeBank,
    PassiveAttributeConfig,
    PassiveAttributeField,
    RidgeWorldModel,
    Signal,
    State,
    StateTransition,
)


def _walk_bits(rng, length, p=0.5, sticky=0.0):
    values = np.zeros(length, dtype=float)
    current = float(rng.randint(2))
    for index in range(length):
        if index and sticky and rng.random_sample() < sticky:
            current = 1.0 - current
        elif index:
            current = float(rng.random_sample() < p)
        values[index] = current
    return values


def _noisy_alternating(seed, length, noise=0.15):
    rng = np.random.RandomState(seed)
    values = np.asarray([float(index % 2) for index in range(length)])
    flips = rng.random_sample(length) < noise
    values[flips] = 1.0 - values[flips]
    return values


def _random_walk(seed, length, scale=0.25):
    rng = np.random.RandomState(seed)
    values = np.zeros(length, dtype=float)
    for index in range(1, length):
        values[index] = np.clip(
            values[index - 1] + rng.normal(0.0, scale), -2.0, 2.0,
        )
    return values


def _coupled(seed, length):
    values = np.zeros((length, 3), dtype=float)
    for index in range(length):
        bit = float(index % 2)
        values[index] = [bit, 1.0 - bit, float((index // 2) % 2)]
    return values


TASKS = {
    "alternating": lambda seed, n: np.column_stack([
        np.asarray([float(i % 2) for i in range(n)]),
    ]),
    "period3": lambda seed, n: np.column_stack([
        np.asarray([float(i % 3) for i in range(n)]),
    ]),
    "noisy_alternating": lambda seed, n: np.column_stack([
        _noisy_alternating(seed, n),
    ]),
    "random_bits": lambda seed, n: np.column_stack([
        _walk_bits(np.random.RandomState(seed), n, p=0.5),
    ]),
    "biased_bits": lambda seed, n: np.column_stack([
        _walk_bits(np.random.RandomState(seed), n, p=0.8),
    ]),
    "sticky_bits": lambda seed, n: np.column_stack([
        _walk_bits(np.random.RandomState(seed), n, p=0.5, sticky=0.2),
    ]),
    "random_walk": lambda seed, n: np.column_stack([
        _random_walk(seed, n),
    ]),
    "coupled": lambda seed, n: _coupled(seed, n),
}


def _bank(dimension):
    return NodeBank([
        Node(index, f"x{index}", "observed", index, index + 1, True)
        for index in range(dimension)
    ])


def run_case(name, factory, seed, *, warmup=160, steps=160,
             config=None):
    observations = np.asarray(factory(seed, warmup + steps + 1), dtype=float)
    if observations.ndim == 1:
        observations = observations[:, None]
    dimension = observations.shape[1]
    bank = _bank(dimension)
    world = RidgeWorldModel(
        dimension, (0, 1), ridge=1e-4, history_dim=0,
    )
    actions = np.asarray([index % 2 for index in range(len(observations) - 1)])
    rows = [
        StateTransition(
            State(observations[index]),
            int(actions[index]),
            State(observations[index + 1]),
            Signal(),
        )
        for index in range(warmup)
    ]
    world.fit(rows)
    field = PassiveAttributeField(
        bank, config or PassiveAttributeConfig(), predictor=world,
    )
    history = np.zeros(0, dtype=float)
    for index in range(warmup, warmup + steps):
        state = bank.annotate(State(observations[index]))
        intended = world.predict(state, int(actions[index]), history)
        field.issue(
            state, episode=0, step=index - warmup,
            action=int(actions[index]), history=history,
            prediction=intended,
        )
        field.settle(bank.annotate(State(observations[index + 1])))
    feedback = list(field.feedback)
    errors = np.asarray([row["prediction_mae"] for row in feedback])
    persistence = np.asarray([row["persistence_mae"] for row in feedback])
    memory = np.asarray([row["memory_mae"] for row in feedback])
    confidence = np.asarray([row["confidence_before"] for row in feedback])
    gains = persistence - errors
    if np.std(confidence) > 1e-12 and np.std(errors) > 1e-12:
        correlation = float(np.corrcoef(confidence, errors)[0, 1])
    else:
        correlation = 0.0
    return {
        "task": name,
        "seed": int(seed),
        "dimension": int(dimension),
        "warmup": int(warmup),
        "steps": int(steps),
        "comparisons": int(field.stats["comparisons"]),
        "prediction_mae": float(np.mean(errors)),
        "memory_mae": float(np.mean(memory)),
        "persistence_mae": float(np.mean(persistence)),
        "skill_vs_persistence": (
            float(1.0 - np.mean(errors) / np.mean(persistence))
            if float(np.mean(persistence)) > 1e-12 else 0.0
        ),
        "improved_step_fraction": float(np.mean(gains > 1e-12)),
        "mean_confidence": float(np.mean(confidence)),
        "confidence_error_correlation": correlation,
    }


def run(seeds=(0, 1, 2, 3, 4), *, warmup=160, steps=160):
    config = PassiveAttributeConfig(memory_capacity=64, feedback_capacity=256)
    cases = []
    for name, factory in TASKS.items():
        for seed in seeds:
            cases.append(run_case(
                name, factory, seed, warmup=warmup, steps=steps, config=config,
            ))
    summary = {}
    for name in TASKS:
        rows = [row for row in cases if row["task"] == name]
        summary[name] = {
            "dimension": rows[0]["dimension"],
            "seeds": len(rows),
            "prediction_mae": float(np.mean([r["prediction_mae"] for r in rows])),
            "memory_mae": float(np.mean([r["memory_mae"] for r in rows])),
            "persistence_mae": float(np.mean([r["persistence_mae"] for r in rows])),
            "skill_vs_persistence": float(np.mean(
                [r["skill_vs_persistence"] for r in rows]
            )),
            "improved_step_fraction": float(np.mean(
                [r["improved_step_fraction"] for r in rows]
            )),
            "mean_confidence": float(np.mean([r["mean_confidence"] for r in rows])),
            "confidence_error_correlation": float(np.mean(
                [r["confidence_error_correlation"] for r in rows]
            )),
            "comparisons_per_seed": int(rows[0]["comparisons"]),
        }
    return {
        "config": asdict(config),
        "warmup": int(warmup),
        "steps": int(steps),
        "summary": summary,
        "cases": cases,
    }


def main():
    report = run()
    output = Path("results/passive_attributes/quality.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "config": report["config"],
        "warmup": report["warmup"],
        "steps": report["steps"],
        "summary": report["summary"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
