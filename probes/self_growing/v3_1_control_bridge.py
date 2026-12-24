"""v3.1 Real Control World Bridge Benchmark (ZERO physics hardcoding!).

Tests ``SelfGrowingControlAgent`` (``core/self_growing/control.py``: UnifiedNodeStore +
ImmutableKernel + ExperienceProcessor + v2 RidgeWorldModel) head-to-head against a pure
v2 Linear Predictor + Rollout baseline (``enable_growth=False``) on real control worlds:

  1. ``DelayedCartPole(lag=0, cap=500)``
  2. ``DelayedCartPole(lag=2, cap=500)``
  3. ``DelayedPendulum(lag=0, cap=400)``

Also verifies **cross-world LiftedOperator transfer** (CartPole lag=0 -> CartPole lag=2,
zero concrete expressions or weights transferred).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch import connect_world  # noqa: E402
from core.legacy.env.cartpole_env import DelayedCartPole  # noqa: E402
from core.legacy.env.pendulum_env import DelayedPendulum  # noqa: E402
from core.self_growing import ControlConfig, SelfGrowingControlAgent  # noqa: E402

OUT_JSON = ROOT / "results" / "self_growing" / "v3_1_control_bridge.json"


def make_env(task: str, seed: int):
    if task == "cartpole_lag0":
        return connect_world(DelayedCartPole(seed=int(seed), lag=0, cap=500), action_space=(0, 1)), 500, 0
    if task == "cartpole_lag2":
        return connect_world(DelayedCartPole(seed=int(seed), lag=2, cap=500), action_space=(0, 1)), 500, 2
    if task == "pendulum_lag0":
        return connect_world(DelayedPendulum(seed=int(seed), lag=0, cap=400), action_space=(0, 1, 2)), 400, 0
    raise ValueError(f"unknown task: {task}")


def run_task_arm(
    task: str,
    enable_growth: bool,
    *,
    train_episodes: int = 36,
    eval_worlds: int = 10,
    seed: int = 0,
    transferred_ops=(),
) -> Dict[str, Any]:
    env0, cap, lag = make_env(task, seed)
    horizon = 4 if len(env0.action_space) >= 3 else 5
    agent = SelfGrowingControlAgent(
        env0.obs_dim,
        env0.action_space,
        config=ControlConfig(
            horizon=horizon,
            lag=lag,
            enable_growth=enable_growth,
            cold_start_steps=100,
            seed=seed,
        ),
        stream=f"v31_{task}_{'grow' if enable_growth else 'lin'}_{seed}",
    )
    if transferred_ops:
        agent.import_lifted_operators(transferred_ops)

    for ep in range(train_episodes):
        env_tr, _, _ = make_env(task, seed * 100 + ep)
        agent.run_episode(env_tr, max_steps=cap, train=True)

    eval_steps: List[int] = []
    for wi in range(eval_worlds):
        env_ev, _, _ = make_env(task, 10000 + seed * 100 + wi)
        res = agent.run_episode(env_ev, max_steps=cap, train=False)
        eval_steps.append(int(res["steps"]))

    return {
        "task": task,
        "enable_growth": enable_growth,
        "seed": seed,
        "cap": cap,
        "eval_mean_steps": round(float(np.mean(eval_steps)), 1),
        "eval_min_steps": int(min(eval_steps)),
        "eval_max_steps": int(max(eval_steps)),
        "active_hazard_exprs": [be.format_calibrated() for be in agent.risk_engine.store.active_exprs().values()],
        "lifted_ops": {k: v.body.format() for k, v in agent.risk_engine.store.op_pool.active_operators().items()},
        "studies": agent.risk_engine.total_studies,
        "exported_ops": agent.export_lifted_operators(),
    }


def main() -> None:
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}
    exported_cp0 = []

    for task in ("cartpole_lag0", "cartpole_lag2", "pendulum_lag0"):
        lin_runs = [run_task_arm(task, False, seed=s) for s in (0, 1, 2)]
        grow_runs = [run_task_arm(task, True, seed=s) for s in (0, 1, 2)]
        if task == "cartpole_lag0":
            exported_cp0 = grow_runs[0]["exported_ops"]
        # Strip non-JSON-serializable exported_ops before saving
        for r in lin_runs + grow_runs:
            r.pop("exported_ops", None)
        results[task] = {"linear_baseline": lin_runs, "v3_self_growing": grow_runs}
        lin_m = float(np.mean([r["eval_mean_steps"] for r in lin_runs]))
        grw_m = float(np.mean([r["eval_mean_steps"] for r in grow_runs]))
        cap = lin_runs[0]["cap"]
        print(
            f"  [{task:14s} cap={cap}] LinearBaseline={lin_m:5.1f} -> v3_SelfGrowing={grw_m:5.1f} "
            f"(delta={grw_m - lin_m:+5.1f}) | exprs={grow_runs[0]['active_hazard_exprs']} | lifted={grow_runs[0]['lifted_ops']}",
            flush=True,
        )

    # Cross-world LiftedOperator transfer: CartPole lag=0 -> CartPole lag=2 (0 weights/exprs transferred!)
    tx_runs = [run_task_arm("cartpole_lag2", True, seed=s, transferred_ops=exported_cp0) for s in (0, 1, 2)]
    for r in tx_runs:
        r.pop("exported_ops", None)
    results["cartpole_lag2_transferred_ops"] = tx_runs
    print(
        f"  [lag0->lag2 tx  cap=500] TransferredLiftedOps={np.mean([r['eval_mean_steps'] for r in tx_runs]):5.1f} "
        f"| exprs={tx_runs[0]['active_hazard_exprs']}",
        flush=True,
    )

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({results['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
