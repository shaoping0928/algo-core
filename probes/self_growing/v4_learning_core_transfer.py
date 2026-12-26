"""Two-stage LearningCore benchmark: pre-grow foundational rules, save/load, then blind-transfer.

Stage 1 (Pre-growth Curriculum on ONE LearningCore, then .save() -> .load()):
  - Bilinear/polynomial composition: 1.4*x0 - 0.9*x1 + 0.8*sq(x2) (140 steps)
  - Difference magnitude structure : 1.8*abs(x0 - x3) - 0.6*x2    (180 steps)
  - Piecewise regime switching     : select(x4 < 0, 1.5*x0*x1, -1.2*x3 + 0.7*x5) (220 steps)
  - Temporal drift tracking        : 1.2*x0*x2 + piecewise_drift_t (180 steps)
  - Pure Gaussian noise            : N(0, 1) (120 steps)

Stage 2 (Blind Transfer: Cold Start vs Loaded LearningCore on completely UNSEEN tasks & 8D slots):
  1. Unseen 8D abs_diff_lin   : 2.1*abs(x5 - x2) - 0.8*x7 (120 steps)
  2. Unseen 8D bilinear_combo : -1.5*x1*x4 + 0.9*x3       (120 steps)
  3. Unseen 8D temporal_drift : 1.3*x2*x6 + drift_t       (160 steps)
  4. Unseen 3-task interleaved: onehot_ctx (450 steps)
  5. Unseen 8D pure_noise     : N(0, 1) (120 steps) -> must keep 0 false promotions
  6. Unseen DelayedCartPole   : lag=2 (30 train eps -> 5 eval eps)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

for _env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch import connect_world
from core.legacy.env.cartpole_env import DelayedCartPole
from core.self_growing.v4 import (
    LearningCore,
    SelfPlasticityConfig,
    UnifiedControlAgent,
    UnifiedControlConfig,
    UnifiedSelfGrowingAgent,
)
from probes.self_growing.v4_multitask_single_system import _encode_sample, _frozen_task_maes, _input_names


def pregrow_learning_core(seed: int = 0) -> LearningCore:
    """Grow foundational Meta-Plasticity, ContextualStrategy, and LiftedMotifBank from zero."""
    core = LearningCore()
    rng = np.random.default_rng(2026 + seed)
    in_names = [f"x{i}" for i in range(6)]
    ag = UnifiedSelfGrowingAgent(
        in_names,
        ("y",),
        max_history=180,
        enable_self_meta=True,
        plasticity_config=SelfPlasticityConfig(seed=seed),
        seed=seed,
        learning_core=core,
        stream="pregrow_core",
    )

    curriculum = [
        ("poly", 140),
        ("abs_diff", 180),
        ("piecewise", 220),
        ("drift", 180),
        ("noise", 120),
    ]
    drift = 1.0
    for phase_idx, (kind, steps) in enumerate(curriculum, start=1):
        for t in range(steps):
            x = rng.uniform(-1.3, 1.3, size=6)
            if kind == "poly":
                y = float(1.4 * x[0] - 0.9 * x[1] + 0.8 * (x[2] ** 2))
            elif kind == "abs_diff":
                y = float(1.8 * abs(x[0] - x[3]) - 0.6 * x[2])
            elif kind == "piecewise":
                y = float(1.5 * x[0] * x[1]) if x[4] < 0.0 else float(-1.2 * x[3] + 0.7 * x[5])
            elif kind == "drift":
                if t > 0 and t % 35 == 0:
                    drift = float(rng.uniform(-3.0, 3.0))
                y = float(1.2 * x[0] * x[2] + drift)
            else:
                x = rng.normal(0.0, 1.0, size=6)
                y = float(rng.normal(0.0, 1.0))
            ag.settle(ag.predict(x), y)
        core.tasks_trained = phase_idx
    return core


def _run_stream_benchmark(
    name: str,
    seed: int,
    core: Optional[LearningCore],
    steps: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(4000 + seed)
    ag = UnifiedSelfGrowingAgent(
        [f"x{i}" for i in range(8)],
        ("y",),
        max_history=160,
        enable_self_meta=True,
        plasticity_config=SelfPlasticityConfig(seed=seed),
        seed=seed,
        learning_core=core,
        stream=f"xfer_{name}_{'lc' if core else 'cold'}_{seed}",
    )
    errs: List[float] = []
    promoted = 0
    drift = 0.8
    for t in range(steps):
        x = rng.normal(0.0, 1.0, size=8) if name == "pure_noise" else rng.uniform(-1.3, 1.3, size=8)
        if name == "abs_diff_lin":
            y = float(2.1 * abs(x[5] - x[2]) - 0.8 * x[7])
        elif name == "bilinear_combo":
            y = float(-1.5 * x[1] * x[4] + 0.9 * x[3])
        elif name == "temporal_drift":
            if t > 0 and t % 35 == 0:
                drift = float(rng.uniform(-3.0, 3.0))
            y = float(1.3 * x[2] * x[6] + drift)
        elif name == "pure_noise":
            y = float(rng.normal(0.0, 1.0))
        else:
            raise ValueError(name)
        rep = ag.settle(ag.predict(x), y)
        errs.append(float(rep["formal_errs"]["y"]))
        promoted += len(rep.get("promoted", ()))

    converged_step = None
    for idx in range(19, len(errs)):
        if float(mean(errs[idx - 9 : idx + 1])) < 0.15:
            converged_step = idx + 1
            break

    return {
        "mid_mae": round(float(mean(errs[35:65])), 4) if len(errs) >= 65 else round(float(mean(errs)), 4),
        "tail_mae": round(float(mean(errs[-40:])), 4),
        "converged_step": converged_step,
        "promoted": promoted,
        "active": len(ag.graph.active_nodes("y")),
        "cost": round(float(ag.kernel.total_cost_spent), 3),
        "idle_frac": round(ag.plasticity_ctrl.summary()["idle_frac"], 3) if ag.plasticity_ctrl else 0.0,
    }


def _run_interleaved_benchmark(seed: int, core: Optional[LearningCore]) -> Dict[str, Any]:
    enc = "onehot_ctx"
    in_names = _input_names(enc)
    rng = np.random.default_rng(500 + seed)
    eval_xs = np.random.default_rng(9999 + seed).uniform(-1.3, 1.3, size=(48, 6))
    ag = UnifiedSelfGrowingAgent(
        in_names,
        ("y",),
        max_history=240,
        enable_self_meta=True,
        plasticity_config=SelfPlasticityConfig(seed=500 + seed),
        seed=500 + seed,
        learning_core=core,
        stream=f"xfer_mix_{'lc' if core else 'cold'}_{seed}",
    )
    for _ in range(450):
        tid = int(rng.integers(0, 3))
        vec, y = _encode_sample(rng.uniform(-1.3, 1.3, size=6), tid, enc)
        ag.settle(ag.predict(vec), y)
    maes = _frozen_task_maes(ag, enc, eval_xs)
    return {**maes, "cost": round(float(ag.kernel.total_cost_spent), 3)}


def _run_cartpole_benchmark(seed: int, core: Optional[LearningCore]) -> Dict[str, Any]:
    env = connect_world(DelayedCartPole(seed=seed, lag=2, cap=500))
    ag = UnifiedControlAgent(
        obs_dim=5,
        action_space=(0, 1),
        config=UnifiedControlConfig(horizon=7, lag=2, max_rollout_seqs=32, cold_start_steps=80, enable_self_meta=True, seed=seed),
        stream=f"xfer_cp_{'lc' if core else 'cold'}_{seed}",
        learning_core=core,
    )
    for _ in range(30):
        ag.run_episode(env, max_steps=500, train=True)
    eval_steps = [ag.run_episode(env, max_steps=500, train=False)["steps"] for _ in range(5)]
    return {
        "eval_mean_steps": round(float(mean(eval_steps)), 2),
        "cost": round(float(ag.agent.kernel.total_cost_spent), 3),
    }


def main() -> None:
    core_raw = pregrow_learning_core(seed=0)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "foundational_learning_core.json"
        core_raw.save(ckpt_path)
        core = LearningCore.load(ckpt_path)

    print("=== Stage 1: Pre-Grown Persistent LearningCore Summary ===")
    lc_sum = core.summary()
    print(f"Meta Rules     : {lc_sum['meta_rules']}")
    print(f"Meta Health    : {lc_sum['meta_health']}")
    print(f"Strategy Pulls : {lc_sum['strategy_pulls']}")
    for act, st in lc_sum["strategy"].items():
        print(f"  {act:16s} pulls={st['pulls']:2d} wins={st['wins']:2d} w={st['weights']}")
    print("Top Lifted Motifs:")
    for m in lc_sum["top_motifs"][:6]:
        print(f"  {m['id']} (arity={m['arity']}, harvested={m['harvested']}): {m['expr']}")

    print("\n=== Stage 2: Blind Transfer (Cold Start vs Loaded LearningCore across seeds 10, 11, 12) ===")
    seeds = (10, 11, 12)
    report: Dict[str, Any] = {"learning_core": lc_sum, "comparisons": {}}

    for task, steps in (("abs_diff_lin", 120), ("bilinear_combo", 120), ("temporal_drift", 160), ("pure_noise", 120)):
        cold_rows = [_run_stream_benchmark(task, s, None, steps) for s in seeds]
        lc_rows = [_run_stream_benchmark(task, s, core.clone(seed_offset=s), steps) for s in seeds]
        report["comparisons"][task] = {"cold": cold_rows, "learning_core": lc_rows}
        c_mid = round(float(mean(r["mid_mae"] for r in cold_rows)), 4)
        l_mid = round(float(mean(r["mid_mae"] for r in lc_rows)), 4)
        c_tail = round(float(mean(r["tail_mae"] for r in cold_rows)), 4)
        l_tail = round(float(mean(r["tail_mae"] for r in lc_rows)), 4)
        c_cost = round(float(mean(r["cost"] for r in cold_rows)), 3)
        l_cost = round(float(mean(r["cost"] for r in lc_rows)), 3)
        c_conv = [r["converged_step"] for r in cold_rows]
        l_conv = [r["converged_step"] for r in lc_rows]
        print(
            f"[{task:14s}] mid_mae: {c_mid:.4f} -> {l_mid:.4f} | "
            f"tail_mae: {c_tail:.4f} -> {l_tail:.4f} | "
            f"conv_step: {c_conv} -> {l_conv} | cost: {c_cost:.2f} -> {l_cost:.2f}"
        )

    mix_cold = [_run_interleaved_benchmark(s, None) for s in seeds]
    mix_lc = [_run_interleaved_benchmark(s, core.clone(seed_offset=s)) for s in seeds]
    report["comparisons"]["interleaved_3task"] = {"cold": mix_cold, "learning_core": mix_lc}
    print(
        f"[{'interleaved_3':14s}] avg_mae: {mean(r['avg'] for r in mix_cold):.4f} -> {mean(r['avg'] for r in mix_lc):.4f} | "
        f"T2: {mean(r['T2'] for r in mix_cold):.4f} -> {mean(r['T2'] for r in mix_lc):.4f} | "
        f"cost: {mean(r['cost'] for r in mix_cold):.2f} -> {mean(r['cost'] for r in mix_lc):.2f}"
    )

    cp_cold = [_run_cartpole_benchmark(s, None) for s in (0, 1)]
    cp_lc = [_run_cartpole_benchmark(s, core.clone(seed_offset=s)) for s in (0, 1)]
    report["comparisons"]["cartpole_lag2"] = {"cold": cp_cold, "learning_core": cp_lc}
    print(
        f"[{'cartpole_lag2':14s}] eval_steps: {mean(r['eval_mean_steps'] for r in cp_cold):.1f} -> "
        f"{mean(r['eval_mean_steps'] for r in cp_lc):.1f} | "
        f"cost: {mean(r['cost'] for r in cp_cold):.2f} -> {mean(r['cost'] for r in cp_lc):.2f}"
    )

    out_path = ROOT / "results/self_growing/v4_learning_core_transfer.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved transfer benchmark to {out_path}")


if __name__ == "__main__":
    main()
