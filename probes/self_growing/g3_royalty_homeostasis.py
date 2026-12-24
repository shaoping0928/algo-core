"""Falsifiable Experiment G3: Experience-Driven Processor Discipline (Royalty Credit on Noise)
& Homeostasis Active-Cap + Zero-Forgetting Old-Task Archive Wake-Up.

Tests two core properties of the Cognitive Von Neumann architecture
(``UnifiedNodeStore`` + ``ImmutableKernel`` + ``ExperienceProcessor``):

  - **G3-A (Royalty Discipline on Unlearnable Random Noise)**:
      Stream of 160 steps where ``y ~ Uniform(-2, 2)`` is pure unlearnable noise independent of ``x``.
      Paired A/B under the EXACT same kernel costs:
        * Fixed-schedule Study (``enable_experience_dispatch=False``): keeps burning search
          budget every cooldown forever!
        * ExperienceProcessor (``enable_experience_dispatch=True``): tries ``STUDY``, gets 0
          royalty and negative immediate cost -> ``Q((high_surprise, ..., stagnant=True), STUDY) < 0``
          -> autonomously switches to ``NOOP_STOP`` and cuts wasted search cost dramatically!

  - **G3-B (Multi-Stage Homeostasis Cap + Old-Task Archive Wake-Up / Zero Forgetting)**:
      Hard active cap: ``max_active_ops = 2, max_active_exprs = 1``.
        * Phase 1 (60 steps): ``y = x0 * x1 + x2`` -> discovers & promotes ``E0001`` + ``OP001``.
        * Phase 2 (60 steps): ``y = x3 * x4`` -> regime shifts, ``E0001`` demotes cleanly to archive,
          system discovers ``E0002`` + ``OP002``.
        * Phase 3 (60 steps): **returns to Phase 1 task** ``y = x0 * x1 + x2``!
      Paired A/B:
        * Without archive wake-up (``enable_archive_wake=False``): has to re-search from scratch.
        * With ``WAKE_ARCHIVE`` instruction (``enable_archive_wake=True``): processor executes
          cheap ``WAKE_ARCHIVE`` (cost 0.005 vs STUDY ~0.30), wakes archived ``E0001`` & ``OP001``
          immediately with near-zero re-search trials and zero forgetting!
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing import GrowthConfig, KernelConfig, SelfGrowingRuntime  # noqa: E402

OUT_JSON = ROOT / "results" / "self_growing" / "g3_royalty_homeostasis.json"


def run_g3a_noise(enable_experience_dispatch: bool, seed: int = 71) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rt = SelfGrowingRuntime(
        [f"x{i}" for i in range(8)],
        kernel_config=KernelConfig(max_search_trials=160, trial_cost=0.002),
        growth_config=GrowthConfig(
            enable_lifting=True,
            enable_coverage_nomination=True,
            enable_experience_dispatch=enable_experience_dispatch,
            min_facts_to_study=12,
            study_cooldown=5,
            stagnation_threshold=2,
            min_ctx_trials=2,
        ),
        stream=f"g3a_{'exp' if enable_experience_dispatch else 'fix'}_{seed}",
    )
    for _ in range(160):
        x = rng.uniform(-2.0, 2.0, size=8)
        y = float(rng.uniform(-2.0, 2.0))  # Pure unlearnable noise!
        rec = rt.predict(x)
        rt.settle(rec, y)
    return {
        "enable_experience_dispatch": enable_experience_dispatch,
        "total_studies": rt.total_studies,
        "total_search_trials": rt.total_search_trials,
        "total_cost_spent": round(rt.kernel.total_cost_spent, 3),
        "dispatch_counts": dict(rt.processor.dispatch_counts),
    }


def run_g3b_return_to_old_task(enable_archive_wake: bool, seed: int = 81) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rt = SelfGrowingRuntime(
        [f"x{i}" for i in range(8)],
        kernel_config=KernelConfig(
            max_search_trials=180,
            max_active_ops=2,
            max_active_exprs=1,
            min_shadow_trials=5,
            trial_cost=0.002,
            wake_cost=0.005,
        ),
        growth_config=GrowthConfig(
            enable_lifting=True,
            enable_coverage_nomination=True,
            enable_archive_wake=enable_archive_wake,
            enable_experience_dispatch=True,
            min_facts_to_study=12,
            study_cooldown=5,
            top_k_operands=6,
            max_depth=2,
            history_window=36,
        ),
        stream=f"g3b_{'wake' if enable_archive_wake else 'nowake'}_{seed}",
    )

    p1_errs, p2_errs, p3_errs = [], [], []
    # Phase 1: y = x0 * x1 + x2 (60 steps)
    for _ in range(60):
        x = rng.uniform(-2.0, 2.0, size=8)
        rec = rt.predict(x)
        rep = rt.settle(rec, float(x[0] * x[1] + x[2]))
        p1_errs.append(rep["formal_err"])

    # Phase 2: y = x3 * x4 (60 steps -> forces Phase 1 expr into archive!)
    for _ in range(60):
        x = rng.uniform(-2.0, 2.0, size=8)
        rec = rt.predict(x)
        rep = rt.settle(rec, float(x[3] * x[4]))
        p2_errs.append(rep["formal_err"])

    trials_before_p3 = rt.total_search_trials
    studies_before_p3 = rt.total_studies
    cost_before_p3 = rt.kernel.total_cost_spent
    archived_entering_p3 = len(rt.store.archived_exprs())

    # Phase 3: RETURN to Phase 1 task y = x0 * x1 + x2 (50 steps)!
    for _ in range(50):
        x = rng.uniform(-2.0, 2.0, size=8)
        rec = rt.predict(x)
        rep = rt.settle(rec, float(x[0] * x[1] + x[2]))
        p3_errs.append(rep["formal_err"])

    return {
        "enable_archive_wake": enable_archive_wake,
        "p1_tail_mae": round(float(np.mean(p1_errs[-15:])), 4),
        "p2_tail_mae": round(float(np.mean(p2_errs[-15:])), 4),
        "p3_full_mae": round(float(np.mean(p3_errs)), 4),
        "p3_tail_mae": round(float(np.mean(p3_errs[-20:])), 4),
        "p3_studies": rt.total_studies - studies_before_p3,
        "p3_search_trials": rt.total_search_trials - trials_before_p3,
        "p3_cost": round(rt.kernel.total_cost_spent - cost_before_p3, 3),
        "archived_entering_p3": archived_entering_p3,
        "total_wakes": rt.total_wakes,
        "expr_wakeups": rt.store.expr_wakeups,
        "final_active_ops": len(rt.store.op_pool.active_operators()),
        "final_archived_ops": len(rt.store.op_pool.archived_operators()),
        "cap_respected": len(rt.store.op_pool.active_operators()) <= 2 and len(rt.store.active_exprs()) <= 1,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [G3-A] ExperienceProcessor Royalty Discipline on Pure Unlearnable Noise (160 steps, 3 seeds) ===", flush=True)
    g3a_fix = [run_g3a_noise(False, seed=s) for s in (71, 72, 73)]
    g3a_exp = [run_g3a_noise(True, seed=s) for s in (71, 72, 73)]
    print(
        f"  Fixed-Schedule Study: mean studies={np.mean([r['total_studies'] for r in g3a_fix]):.1f} | "
        f"mean trials={np.mean([r['total_search_trials'] for r in g3a_fix]):.0f} | "
        f"mean cost={np.mean([r['total_cost_spent'] for r in g3a_fix]):.3f}",
        flush=True,
    )
    print(
        f"  ExperienceProcessor:  mean studies={np.mean([r['total_studies'] for r in g3a_exp]):.1f} | "
        f"mean trials={np.mean([r['total_search_trials'] for r in g3a_exp]):.0f} | "
        f"mean cost={np.mean([r['total_cost_spent'] for r in g3a_exp]):.3f} | "
        f"dispatch={g3a_exp[0]['dispatch_counts']}",
        flush=True,
    )

    print("\n=== [G3-B] Homeostasis Cap (max_ops=2, max_expr=1) + Return to Old Task Archive Wake-Up ===", flush=True)
    g3b_no = [run_g3b_return_to_old_task(False, seed=s) for s in (81, 82, 83)]
    g3b_wk = [run_g3b_return_to_old_task(True, seed=s) for s in (81, 82, 83)]
    print(
        f"  No Archive Wake:   P3 full MAE={np.mean([r['p3_full_mae'] for r in g3b_no]):.4f} "
        f"(tail={np.mean([r['p3_tail_mae'] for r in g3b_no]):.4f}) | "
        f"P3 studies={np.mean([r['p3_studies'] for r in g3b_no]):.1f} | "
        f"P3 trials={np.mean([r['p3_search_trials'] for r in g3b_no]):.0f} | "
        f"P3 cost={np.mean([r['p3_cost'] for r in g3b_no]):.3f} | cap_ok={all(r['cap_respected'] for r in g3b_no)}",
        flush=True,
    )
    print(
        f"  With WAKE_ARCHIVE: P3 full MAE={np.mean([r['p3_full_mae'] for r in g3b_wk]):.4f} "
        f"(tail={np.mean([r['p3_tail_mae'] for r in g3b_wk]):.4f}) | "
        f"P3 studies={np.mean([r['p3_studies'] for r in g3b_wk]):.1f} | "
        f"P3 trials={np.mean([r['p3_search_trials'] for r in g3b_wk]):.0f} | "
        f"P3 cost={np.mean([r['p3_cost'] for r in g3b_wk]):.3f} | "
        f"wakes={np.mean([r['total_wakes'] for r in g3b_wk]):.1f} | cap_ok={all(r['cap_respected'] for r in g3b_wk)}",
        flush=True,
    )

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "g3a_fixed": g3a_fix,
        "g3a_experience_processor": g3a_exp,
        "g3b_no_wake": g3b_no,
        "g3b_wake_archive": g3b_wk,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
