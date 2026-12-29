"""Evaluate layered passive node attributes on a small diverse task family.

Each task runs a real System stream with ``passive_attributes`` enabled.  We
report how often passive predictions are compared with the real next state,
their error relative to persistence, and the typed attributes published beside
each core node.  A paired no-passive reference checks that the passive layer
does not change actions or observations.

Usage:
    python -B -m probes.passive_attributes_probe
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from core.arch import (
    PassiveAttributeConfig,
    SystemConfig,
    build_search_system,
)
from probes.unified_self_diverse_probe import TASKS as BASE_TASKS, _Task


class CoupledPair(_Task):
    """Two coordinates with opposite co-change plus a slow periodic channel."""

    obs_dim = 3

    def reset(self):
        self.t = 0
        return self.observe()

    def observe(self):
        bit = float(self.t % 2)
        return np.asarray([bit, 1.0 - bit, float((self.t // 2) % 2)], dtype=float)


TASKS = dict(BASE_TASKS)
TASKS["coupled_pair"] = CoupledPair


def _build(task_factory, passive):
    config = SystemConfig(
        max_episode_steps=6, horizon=1, epsilon=0.1, seed=0,
    )
    return build_search_system(
        task_factory, config, passive_attributes=passive,
        node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
        beam_width=4, step_stride=1,
    )


def _json_value(value):
    if isinstance(value, np.ndarray):
        return [round(float(item), 6) for item in value.reshape(-1)]
    return round(float(value), 6)


def _attr_snapshot(field):
    result = {}
    for kind in field.KINDS:
        layer = field.layer(kind)
        if not layer:
            continue
        result[kind] = {
            str(node_id): _json_value(record.value)
            for node_id, record in layer.items()
        }
    return result


def run_task(name, task_factory, *, steps=96, warmup=64, config=None):
    config = config or PassiveAttributeConfig(
        memory_capacity=32, feedback_capacity=64, similarity_floor=0.0,
    )
    passive = _build(task_factory, config)
    # Train V2's own predictor first; then evaluate the passive layer on its
    # real forecasts.  The passive attribute layer itself does not fit a
    # separate forecasting model.
    passive.fit(passive.collect_round(int(warmup)))
    passive.passive_attributes.reset()
    passive_rows = passive.collect_round(int(steps))
    field = passive.passive_attributes
    feedback = list(field.feedback)

    reference = _build(task_factory, None)
    reference.fit(reference.collect_round(int(warmup)))
    reference_rows = reference.collect_round(int(steps))
    reference_match = [
        (int(a.action), np.asarray(a.obs).tolist(), np.asarray(a.next_obs).tolist())
        for a in passive_rows
    ] == [
        (int(a.action), np.asarray(a.obs).tolist(), np.asarray(a.next_obs).tolist())
        for a in reference_rows
    ]

    def mean(key):
        return float(np.mean([row[key] for row in feedback])) if feedback else 0.0

    prediction_mae = mean("prediction_mae")
    memory_mae = mean("memory_mae")
    persistence_mae = mean("persistence_mae")
    return {
        "task": name,
        "obs_dim": int(task_factory(0).obs_dim),
        "steps": len(passive_rows),
        "warmup_steps": int(warmup),
        "predictor": type(passive.world).__name__,
        "reference_actions_match": bool(reference_match),
        "stats": dict(field.stats),
        "feedback_samples": len(feedback),
        "mean_prediction_mae": prediction_mae,
        "mean_memory_mae": memory_mae,
        "mean_persistence_mae": persistence_mae,
        "mean_prediction_gain_vs_persistence": persistence_mae - prediction_mae,
        "mean_memory_gain_vs_persistence": persistence_mae - memory_mae,
        "max_memory_match": float(max((row["memory_match"] for row in feedback), default=0.0)),
        "attributes": _attr_snapshot(field),
        "last_feedback": feedback[-1] if feedback else None,
    }


def run(*, steps=96, warmup=64):
    config = PassiveAttributeConfig(
        memory_capacity=32, feedback_capacity=64,
        similarity_floor=0.0,
    )
    reports = []
    for name, factory in TASKS.items():
        report = run_task(name, factory, steps=steps, warmup=warmup, config=config)
        reports.append(report)
        print(
            f"{name}: pas_mae={report['mean_prediction_mae']:.4f} "
            f"mem_mae={report['mean_memory_mae']:.4f} "
            f"persist={report['mean_persistence_mae']:.4f} "
            f"gain={report['mean_prediction_gain_vs_persistence']:+.4f} "
            f"cmp={report['stats']['comparisons']} "
            f"match={report['reference_actions_match']}",
            flush=True,
        )
    return {
        "config": asdict(config),
        "steps": int(steps),
        "warmup_steps": int(warmup),
        "tasks": reports,
    }


def main():
    report = run()
    output = Path("results/passive_attributes/probe.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "config": report["config"],
        "tasks": {
            row["task"]: {
                "obs_dim": row["obs_dim"],
                "mean_prediction_mae": row["mean_prediction_mae"],
                "mean_memory_mae": row["mean_memory_mae"],
                "mean_persistence_mae": row["mean_persistence_mae"],
                "mean_prediction_gain_vs_persistence":
                    row["mean_prediction_gain_vs_persistence"],
                "mean_memory_gain_vs_persistence":
                    row["mean_memory_gain_vs_persistence"],
                "max_memory_match": row["max_memory_match"],
                "reference_actions_match": row["reference_actions_match"],
                "stats": row["stats"],
            }
            for row in report["tasks"]
        },
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
