"""Whole single-graph multi-port growth probe with shared computation + lifted ops."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from core.self_growing.v4 import (
    ActivityConfig,
    UnifiedKernelConfig,
    UnifiedSelfGrowingAgent,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--test-steps", type=int, default=200)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n = args.steps + args.test_steps
    x = rng.uniform(-2.0, 2.0, (n, 4))
    u = x[:, 0] * x[:, 1]
    y = u + x[:, 2]
    z = 2.0 * u + x[:, 3]
    agent = UnifiedSelfGrowingAgent(
        ["x0", "x1", "x2", "x3"],
        ("y", "z"),
        kernel_config=UnifiedKernelConfig(
            enable_shared_computations=True,
            enable_lifted_operators=True,
            max_active_nodes=32,
            max_active_per_port=6,
            min_shadow_trials=5,
            min_shadow_util_gain=0.01,
            min_shadow_rel_err_drop=0.05,
            min_shadow_win_rate=0.60,
        ),
        activity_config=ActivityConfig(independent_growth=True, adaptive_history=True),
        min_history=20,
        max_history=200,
        memory_max_slots=0,
        seed=args.seed,
    )
    t0 = time.perf_counter()
    for i in range(args.steps):
        obs = {f"x{k}": float(x[i, k]) for k in range(4)}
        frame = agent.predict(obs)
        agent.settle(frame, {"y": float(y[i]), "z": float(z[i])})
    train_s = time.perf_counter() - t0

    errors = {"y": [], "z": []}
    for i in range(args.steps, n):
        obs = {f"x{k}": float(x[i, k]) for k in range(4)}
        frame = agent.preview(obs)
        errors["y"].append(abs(float(frame.formal_preds["y"]) - float(y[i])))
        errors["z"].append(abs(float(frame.formal_preds["z"]) - float(z[i])))
    active = agent.graph.active_nodes()
    result = {
        "seed": args.seed,
        "train_steps": args.steps,
        "test_steps": args.test_steps,
        "train_seconds": round(train_s, 3),
        "mae": {k: round(float(np.mean(v)), 6) for k, v in errors.items()},
        "active_nodes": len(active),
        "shared_active": [
            {"id": nid, "status": nd.status, "expr": nd.display()}
            for nid, nd in active.items() if nd.target_port is None
        ],
        "lifted_operators": [
            {
                "id": op.op_id,
                "status": op.status,
                "arity": op.arity,
                "body": op.body.format(),
                "wins": op.shadow_wins,
                "trials": op.shadow_trials,
            }
            for op in agent.editor.lifted_bank.operators.values()
        ],
        "total_cost": round(float(agent.kernel.total_cost_spent), 4),
    }
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
