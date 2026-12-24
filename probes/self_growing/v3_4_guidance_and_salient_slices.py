"""v3.4 Paired Benchmark: Co-occurrence Graph + Salient Extreme-Intensity Slicing Guidance.

Tests the 3 Guidance Pillars directly against the exact boundaries exposed in v3.3:
  - G4-1: Non-injective B2c ``y = sq(x2*x4 + x5)`` (12-dim, 3 seeds) — previously 0/3 in v3.3!
  - G4-2: High-dim 64-col sparse composite ``y = (x11*x29) + (x42*x57)`` (3 seeds, NO warm-up!)
          — verifies CooccurrenceGraph + Salient Node filtering breaks high-dim branching explosion!
  - G4-3: Pure Noise Safety Control (64-dim, 3 seeds) — 0/3 false promotions & NOOP_STOP!
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from core.self_growing import GrowthConfig, KernelConfig, SelfGrowingRuntime

OUT_JSON = Path("results/self_growing/v3_4_guidance_and_salient_slices.json")


def _run_trial(
    dim: int,
    fn: Callable[[np.ndarray], float],
    *,
    enable_bridge: bool,
    seed: int,
    steps: int = 140,
    max_search_trials: int = 240,
    top_k: int = 10,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rt = SelfGrowingRuntime(
        [f"x{i}" for i in range(dim)],
        kernel_config=KernelConfig(max_search_trials=max_search_trials, min_shadow_trials=4),
        growth_config=GrowthConfig(
            enable_bidirectional_bridge=enable_bridge,
            top_k_operands=top_k,
            history_window=64,
        ),
        stream=f"g4_{'v34' if enable_bridge else 'ctrl'}_{seed}",
    )
    tail_errs: List[float] = []
    for t in range(steps):
        x = rng.uniform(-2.0, 2.0, size=dim)
        y = float(fn(x))
        f = rt.predict(x)
        rt.settle(f, y)
        if t >= steps - 30:
            tail_errs.append(abs(f.formal_pred - y))
    active = [be.expr.format() for be in rt.store.bound_exprs.values() if be.status == "active"]
    tail_mae = float(np.mean(tail_errs))
    return {
        "tail_mae": round(tail_mae, 6),
        "solved": tail_mae < 0.05,
        "studies": rt.total_studies,
        "trials": rt.total_search_trials,
        "top_salient": rt.store.cooccurrence.top_salient_names(k=6),
        "top_pairs": rt.store.cooccurrence.top_cooccurring_pairs(k=3),
        "active": active[:2],
    }


def run_paired(
    name: str,
    dim: int,
    fn: Callable[[np.ndarray], float],
    *,
    seeds: Tuple[int, ...] = (11, 22, 33),
    steps: int = 140,
    max_search_trials: int = 240,
    top_k: int = 10,
) -> Dict[str, Any]:
    ctrl = [
        _run_trial(dim, fn, enable_bridge=False, seed=s, steps=steps, max_search_trials=max_search_trials, top_k=top_k)
        for s in seeds
    ]
    v34 = [
        _run_trial(dim, fn, enable_bridge=True, seed=s, steps=steps, max_search_trials=max_search_trials, top_k=top_k)
        for s in seeds
    ]
    return {
        "name": name,
        "dim": dim,
        "control": {
            "solved": f"{sum(r['solved'] for r in ctrl)}/{len(ctrl)}",
            "mean_tail_mae": round(float(np.mean([r["tail_mae"] for r in ctrl])), 4),
            "mean_trials": round(float(np.mean([r["trials"] for r in ctrl])), 1),
        },
        "v3_4": {
            "solved": f"{sum(r['solved'] for r in v34)}/{len(v34)}",
            "mean_tail_mae": round(float(np.mean([r["tail_mae"] for r in v34])), 4),
            "mean_trials": round(float(np.mean([r["trials"] for r in v34])), 1),
            "sample_expr": next((r["active"][-1] for r in v34 if r["active"]), "none"),
            "sample_salient": v34[0]["top_salient"],
            "sample_pairs": v34[0]["top_pairs"],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [G4-1] Non-Injective B2c: sq(x2*x4 + x5) (12-dim, previously 0/3 in v3.3!) ===", flush=True)
    g1 = run_paired("G4_1_non_injective_sq_12d", 12, lambda x: (x[2] * x[4] + x[5]) ** 2, steps=120)
    print(
        f"  Control: {g1['control']['solved']} (MAE {g1['control']['mean_tail_mae']:.4f})  ->  "
        f"v3.4: {g1['v3_4']['solved']} (MAE {g1['v3_4']['mean_tail_mae']:.4f}) | expr={g1['v3_4']['sample_expr']}",
        flush=True,
    )

    print("\n=== [G4-2] High-Dim 64-Col Sparse Deep Composite: (x11*x29) + (x42*x57) (NO warm-up!) ===", flush=True)
    g2 = run_paired("G4_2_sparse_64d_two_products", 64, lambda x: x[11] * x[29] + x[42] * x[57], steps=180, top_k=10)
    print(
        f"  Control: {g2['control']['solved']} (MAE {g2['control']['mean_tail_mae']:.4f})  ->  "
        f"v3.4: {g2['v3_4']['solved']} (MAE {g2['v3_4']['mean_tail_mae']:.4f}) | expr={g2['v3_4']['sample_expr']}\n"
        f"  Co-occurrence salient nodes={g2['v3_4']['sample_salient']} | pairs={g2['v3_4']['sample_pairs']}",
        flush=True,
    )

    print("\n=== [G4-3] Pure Noise Safety Control in 64-Dim (v3.4 Guidance + Salient Slicing Enabled) ===", flush=True)
    noise_runs = []
    for s in (101, 202, 303):
        rng = np.random.default_rng(s)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(64)],
            kernel_config=KernelConfig(max_search_trials=240, min_shadow_trials=4),
            growth_config=GrowthConfig(enable_bidirectional_bridge=True, top_k_operands=10),
            stream=f"g4_noise_{s}",
        )
        for _ in range(140):
            x = rng.uniform(-2.0, 2.0, size=64)
            y = float(rng.normal(0.0, 2.0))
            f = rt.predict(x)
            rt.settle(f, y)
        active = [be.expr.format() for be in rt.store.bound_exprs.values() if be.status == "active"]
        noise_runs.append(
            {"false_promotions": len(active), "studies": rt.total_studies, "noop": rt.processor.dispatch_counts.get("NOOP_STOP", 0)}
        )
    g3 = {
        "total_false_promotions": sum(r["false_promotions"] for r in noise_runs),
        "mean_studies": round(float(np.mean([r["studies"] for r in noise_runs])), 1),
        "mean_noop": round(float(np.mean([r["noop"] for r in noise_runs])), 1),
    }
    print(
        f"  false_promotions={g3['total_false_promotions']}/3 | mean_studies={g3['mean_studies']} | mean_NOOP={g3['mean_noop']}/140",
        flush=True,
    )

    summary = {"elapsed_sec": round(time.perf_counter() - t0, 1), "g4_1": g1, "g4_2": g2, "g4_3_noise": g3}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
