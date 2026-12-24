"""Falsifiable Experiments G1 (Recursive Compounding Growth) & G2 (48/96-Col Starvation).

Tests the core theoretical predictions of ``docs/self-growing/design-spec-2026-12-24.md``
strictly inside ``core/self_growing/`` (v2 NodeBank + v2 RidgeWorldModel + ImmutableKernel):

  - **G1 (Recursive Operator Compounding)**:
      Stage 1 (steps 0..59):  y = (x0 * x1) + x2           (Depth-2 over 10 anonymous cols)
      Stage 2 (steps 60..139): y = ((x5 * x6) + x7) * x8   (Depth-3 on BRAND-NEW cols!)
      Paired A/B under the EXACT same budget (``max_depth=2, max_search_trials=180``):
        * Control (``enable_lifting=False``): cannot lift Stage-1 sub-structure into operator pool.
        * Self-Growing (``enable_lifting=True``): lifts ``OP($0,$1,$2) = add(mul($0,$1),$2)`` in
          Stage 1 -> discovers ``mul(OP(x5,x6,x7), x8)`` in Stage 2 at Depth 2, with cross-round
          Royalty Credit flowing back to the Stage-1 lift origin!

  - **G2 (High-Dimensional 48-Col & 96-Col Coverage vs Fixed-Order Starvation)**:
      Hidden nonlinear target on late columns:
        * 48 cols: ``y = x41 * x45``
        * 96 cols: ``y = x83 * x91``
      Paired A/B under the EXACT same budget:
        * Legacy fixed column order (``enable_coverage_nomination=False``)
        * 3-Way Coverage + Attention Nomination (``enable_coverage_nomination=True``)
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

from core.self_growing import GrowthConfig, KernelConfig, SelfGrowingRuntime  # noqa: E402

OUT_JSON = ROOT / "results" / "self_growing" / "g1_g2_benchmark.json"


def run_g1_arm(enable_lifting: bool, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    obs_names = [f"x{i}" for i in range(10)]
    rt = SelfGrowingRuntime(
        obs_names,
        kernel_config=KernelConfig(
            max_search_trials=320,
            max_active_ops=6,
            min_shadow_trials=5,
            min_shadow_mae_gain=0.10,
            trial_cost=0.002,
            lift_cost=0.08,
            eval_cost=0.001,
        ),
        growth_config=GrowthConfig(
            enable_lifting=enable_lifting,
            enable_coverage_nomination=True,
            min_facts_to_study=16,
            study_cooldown=5,
            study_surprise_threshold=0.15,
            top_k_operands=7,
            max_depth=2,
            min_holdout_rel_gain=0.35,
            history_window=48,
            min_ctx_trials=5,
        ),
        stream=f"g1_{'lift' if enable_lifting else 'ctrl'}_{seed}",
    )

    s1_base_err, s1_form_err = [], []
    s2_base_err, s2_form_err = [], []
    # Stage 1: y = x0 * x1 + x2 (60 steps)
    for _ in range(60):
        x = rng.uniform(-2.0, 2.0, size=10)
        y = float(x[0] * x[1] + x[2])
        rec = rt.predict(x)
        rep = rt.settle(rec, y)
        s1_base_err.append(rep["baseline_err"])
        s1_form_err.append(rep["formal_err"])

    # Stage 2: y = (x5 * x6 + x7) * x8 (110 steps, brand-new columns, Depth-3!)
    for _ in range(110):
        x = rng.uniform(-2.0, 2.0, size=10)
        y = float((x[5] * x[6] + x[7]) * x[8])
        rec = rt.predict(x)
        rep = rt.settle(rec, y)
        s2_base_err.append(rep["baseline_err"])
        s2_form_err.append(rep["formal_err"])

    s2_tail_base = float(np.mean(s2_base_err[-20:]))
    s2_tail_form = float(np.mean(s2_form_err[-20:]))
    cum_mae_saved = float(sum(b - f for b, f in zip(s1_base_err + s2_base_err, s1_form_err + s2_form_err)))
    net_utility = cum_mae_saved - rt.kernel.total_cost_spent
    lift_royalties = {
        op_id: {
            "body": op.body.format(),
            "status": op.status,
            "live_uses": op.live_uses,
            "royalty_earned": round(rt.kernel.ledger.growth_stats[op.origin_ref].royalty_earned, 3),
            "origin_net_value": round(rt.kernel.ledger.growth_stats[op.origin_ref].net_value, 3),
        }
        for op_id, op in rt.kernel.pool.operators.items()
        if op.origin_ref in rt.kernel.ledger.growth_stats
    }
    return {
        "enable_lifting": enable_lifting,
        "s1_tail_base_mae": round(float(np.mean(s1_base_err[-20:])), 4),
        "s1_tail_formal_mae": round(float(np.mean(s1_form_err[-20:])), 4),
        "s2_tail_base_mae": round(s2_tail_base, 4),
        "s2_tail_formal_mae": round(s2_tail_form, 4),
        "s2_solved": bool(s2_tail_form < 0.05),
        "total_studies": rt.total_studies,
        "total_search_trials": rt.total_search_trials,
        "total_cost_spent": round(rt.kernel.total_cost_spent, 3),
        "cum_mae_saved": round(cum_mae_saved, 2),
        "net_utility_after_cost": round(net_utility, 2),
        "active_exprs": [be.expr.format() for be in rt.bound_exprs.values() if be.status == "active"],
        "lifted_ops": lift_royalties,
    }


def run_g2_arm(dim: int, col_a: int, col_b: int, enable_coverage: bool, seed: int = 101) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    obs_names = [f"x{i}" for i in range(dim)]
    rt = SelfGrowingRuntime(
        obs_names,
        kernel_config=KernelConfig(
            max_search_trials=160,
            max_active_ops=4,
            min_shadow_trials=5,
            min_shadow_mae_gain=0.10,
        ),
        growth_config=GrowthConfig(
            enable_lifting=False,
            enable_coverage_nomination=enable_coverage,
            min_facts_to_study=16,
            study_cooldown=5,
            study_surprise_threshold=0.15,
            top_k_operands=8,
            max_depth=1,
            min_holdout_rel_gain=0.35,
        ),
        stream=f"g2_d{dim}_{'cov' if enable_coverage else 'fix'}_{seed}",
    )
    base_errs, form_errs = [], []
    for _ in range(90):
        x = rng.uniform(-2.0, 2.0, size=dim)
        y = float(x[col_a] * x[col_b])
        rec = rt.predict(x)
        rep = rt.settle(rec, y)
        base_errs.append(rep["baseline_err"])
        form_errs.append(rep["formal_err"])
    tail_base = float(np.mean(base_errs[-25:]))
    tail_form = float(np.mean(form_errs[-25:]))
    return {
        "dim": dim,
        "target": f"x{col_a}*x{col_b}",
        "enable_coverage": enable_coverage,
        "tail_base_mae": round(tail_base, 4),
        "tail_formal_mae": round(tail_form, 4),
        "solved": bool(tail_form < 0.05),
        "total_search_trials": rt.total_search_trials,
        "total_cost_spent": round(rt.kernel.total_cost_spent, 3),
        "active_exprs": [be.expr.format() for be in rt.bound_exprs.values() if be.status == "active"],
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [G1] Recursive Operator Compounding (Depth-2 Stage 1 -> Depth-3 Stage 2 on brand-new cols) ===", flush=True)
    g1_ctrl = [run_g1_arm(False, seed=s) for s in (11, 22, 33)]
    g1_lift = [run_g1_arm(True, seed=s) for s in (11, 22, 33)]
    print(
        f"  Control (no lift):    S2 solved={sum(r['s2_solved'] for r in g1_ctrl)}/3 | "
        f"mean S2 MAE={np.mean([r['s2_tail_formal_mae'] for r in g1_ctrl]):.4f} | "
        f"mean trials={np.mean([r['total_search_trials'] for r in g1_ctrl]):.0f} | "
        f"mean net_util={np.mean([r['net_utility_after_cost'] for r in g1_ctrl]):+.2f}",
        flush=True,
    )
    print(
        f"  Self-Growing (lift):  S2 solved={sum(r['s2_solved'] for r in g1_lift)}/3 | "
        f"mean S2 MAE={np.mean([r['s2_tail_formal_mae'] for r in g1_lift]):.4f} | "
        f"mean trials={np.mean([r['total_search_trials'] for r in g1_lift]):.0f} | "
        f"mean net_util={np.mean([r['net_utility_after_cost'] for r in g1_lift]):+.2f}",
        flush=True,
    )
    print(f"  Sample G1 Self-Growing active_exprs={g1_lift[0]['active_exprs']} | lifted_ops={g1_lift[0]['lifted_ops']}", flush=True)

    print("\n=== [G2] High-Dimensional 48-Col & 96-Col Starvation Test ===", flush=True)
    g2_results: Dict[str, Any] = {}
    for dim, ca, cb in ((48, 41, 45), (96, 83, 91)):
        fix_r = [run_g2_arm(dim, ca, cb, False, seed=s) for s in (101, 202, 303)]
        cov_r = [run_g2_arm(dim, ca, cb, True, seed=s) for s in (101, 202, 303)]
        g2_results[f"d{dim}"] = {"fixed_order": fix_r, "coverage_nomination": cov_r}
        print(
            f"  D={dim:2d} (x{ca}*x{cb}) | FixedOrder: solved={sum(r['solved'] for r in fix_r)}/3 "
            f"(MAE={np.mean([r['tail_formal_mae'] for r in fix_r]):.3f}) | "
            f"CoverageNom: solved={sum(r['solved'] for r in cov_r)}/3 "
            f"(MAE={np.mean([r['tail_formal_mae'] for r in cov_r]):.4f}, expr={cov_r[0]['active_exprs']})",
            flush=True,
        )

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "g1_control": g1_ctrl,
        "g1_self_growing": g1_lift,
        "g2_highdim": g2_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
