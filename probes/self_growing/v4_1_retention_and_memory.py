"""v4.1 Capability Retention & Autonomous Case-Storage Benchmark (M1-M3).

Tests the two core pillars of a self-hypothesizing, retain-only-capability system:
  - M1 (Rule + Discrete Exceptions): main law ``y = x0*x1`` on normal frames + 5 recurring
       discrete exception landmarks violating the formula -> verifies autonomous Rule +
       Residual-Exception Memory collaboration (normal ~0.0, exceptions ~3.5 -> ~0.0,
       compact stored case count, positive cross-time F3 royalty).
  - M2 (Formula-Free One-Shot Key-Value Recall + Pure Noise Control): 10 arbitrary discrete
       (x0, x1) -> val mappings buried in 4 distractor noise dims -> verifies autonomous
       key discovery + direct case memory earning positive F3 net ROI, while pure noise
       cultivates 0 policies and stores 0 lasting junk cases.
  - M3 (A -> Pure Noise -> B -> A Continual Dormant Wakeup): verifies 0 consolidation during
       pure noise, hibernation of Law A into ``dormant`` during B, and fast low-F2 wakeup
       of Law A upon returning to A (vs initial cold start).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from core.self_growing.v4 import UnifiedSelfGrowingAgent


def _run_m1_rule_plus_exceptions(seeds=(0, 1, 2)) -> Dict[str, Any]:
    norm_maes, exc_maes_early, exc_maes_late, case_counts, royalties = [], [], [], [], []
    # 5 recurring discrete exception landmarks in (x0, x1) with large formula violations
    landmarks = [
        (-1.2, -1.2, +3.6),
        (-1.2, +1.2, -3.4),
        (+1.2, -1.2, +3.8),
        (+1.2, +1.2, -3.5),
        (0.0, 0.0, +4.0),
    ]
    for seed in seeds:
        rng = np.random.default_rng(700 + seed)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), max_history=160, seed=seed, stream=f"v41_m1_{seed}")
        n_tail, e_early, e_late = [], [], []
        for t in range(280):
            x = rng.uniform(-1.5, 1.5, size=6)
            is_exc = (t % 5 == 4)  # 20% recurring exception landmarks
            if is_exc:
                k0, k1, delta = landmarks[(t // 5) % len(landmarks)]
                x[0], x[1] = k0, k1
                y = float(x[0] * x[1] + delta)
            else:
                y = float(x[0] * x[1])
            rep = ag.settle(ag.predict(x), y)
            err = rep["formal_errs"]["y"]
            if is_exc:
                if 50 <= t < 110:
                    e_early.append(err)
                elif t >= 220:
                    e_late.append(err)
            elif t >= 220:
                n_tail.append(err)

        norm_maes.append(float(np.mean(n_tail)))
        exc_maes_early.append(float(np.mean(e_early)))
        exc_maes_late.append(float(np.mean(e_late)))
        act_pols = ag.graph.memory.active_policies("y")
        case_counts.append(len(ag.graph.memory.cases))
        royalties.append(sum(p.royalty_earned for p in act_pols.values()))

    return {
        "normal_mae": round(float(np.mean(norm_maes)), 4),
        "exception_mae_before": round(float(np.mean(exc_maes_early)), 4),
        "exception_mae_after": round(float(np.mean(exc_maes_late)), 4),
        "mean_stored_cases": round(float(np.mean(case_counts)), 1),
        "mean_policy_royalty": round(float(np.mean(royalties)), 3),
    }


def _run_m2_oneshot_kv_and_noise(seeds=(0, 1, 2)) -> Dict[str, Any]:
    kv_maes, kv_rois, kv_solved = [], [], 0
    for seed in seeds:
        rng = np.random.default_rng(800 + seed)
        # 10 arbitrary discrete (x0, x1) -> val pairs (NO algebraic formula!) + 4 noise distractors
        keys = [
            (-1.5, -1.5), (-1.5, 0.0), (-1.5, 1.5),
            (-0.5, -1.0), (-0.5, 1.0),
            (0.5, -1.0), (0.5, 1.0),
            (1.5, -1.5), (1.5, 0.0), (1.5, 1.5),
        ]
        vals = rng.uniform(-5.0, 5.0, size=len(keys))
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), max_history=160, seed=seed, stream=f"v41_m2_{seed}")
        tail = []
        for t in range(220):
            idx = int(rng.integers(0, len(keys)))
            x = rng.uniform(-1.5, 1.5, size=6)
            x[0], x[1] = keys[idx]
            rep = ag.settle(ag.predict(x), float(vals[idx]))
            if t >= 170:
                tail.append(rep["formal_errs"]["y"])
        m = float(np.mean(tail))
        kv_maes.append(m)
        if m < 0.15:
            kv_solved += 1
        act_pols = ag.graph.memory.active_policies("y")
        kv_rois.append(sum(p.net_roi for p in act_pols.values()))

    # Pure-noise safety control: 10 seeds -> must cultivate 0 policies & retain 0 junk cases
    noise_pols, noise_cases, noise_cons = 0, 0, 0
    for s in range(10):
        rng_n = np.random.default_rng(850 + s)
        ag_n = UnifiedSelfGrowingAgent([f"x{i}" for i in range(8)], ("y",), seed=s, stream=f"v41_m2n_{s}")
        for _ in range(130):
            x = rng_n.normal(0.0, 1.0, size=8)
            ag_n.settle(ag_n.predict(x), float(rng_n.normal(0.0, 1.0)))
        if ag_n.graph.memory.active_policies("y"):
            noise_pols += 1
        noise_cases += len(ag_n.graph.memory.cases)
        if ag_n.graph.consolidated_nodes("y"):
            noise_cons += 1

    return {
        "kv_mae": round(float(np.mean(kv_maes)), 4),
        "kv_solved": f"{kv_solved}/{len(seeds)}",
        "kv_mean_net_roi": round(float(np.mean(kv_rois)), 3),
        "noise_active_policies": f"{noise_pols}/10",
        "noise_consolidated_rules": f"{noise_cons}/10",
        "noise_remaining_cases": noise_cases,
    }


def _run_m3_continual_dormant_wakeup(seeds=(0, 1, 2)) -> Dict[str, Any]:
    p1_steps_to_solve, p4_steps_to_recover = [], []
    p1_costs, p4_costs = [], []
    noise_new_cons, wake_hits = 0, 0
    p4_tail_maes = []

    for seed in seeds:
        rng = np.random.default_rng(900 + seed)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), max_history=128, seed=seed, stream=f"v41_m3_{seed}")

        # Phase 1: Law A (y = x0 * x1) — cold start
        c0 = ag.kernel.total_cost_spent
        solve_t1 = 90
        for t in range(90):
            x = rng.uniform(-1.5, 1.5, size=6)
            rep = ag.settle(ag.predict(x), float(x[0] * x[1]))
            if solve_t1 == 90 and rep["formal_errs"]["y"] < 0.05 and ag.graph.active_nodes("y"):
                solve_t1 = t + 1
        p1_steps_to_solve.append(solve_t1)
        p1_costs.append(ag.kernel.total_cost_spent - c0)
        cons_before_noise = set(ag.graph.consolidated_nodes("y").keys())

        # Phase 2: Pure noise (70 steps) -> Law A should hibernate to dormant; 0 new consolidations!
        for _ in range(70):
            x = rng.uniform(-1.5, 1.5, size=6)
            ag.settle(ag.predict(x), float(rng.normal(0.0, 1.5)))
        new_in_noise = set(ag.graph.consolidated_nodes("y").keys()) - cons_before_noise
        if new_in_noise:
            noise_new_cons += 1

        # Phase 3: Law B (y = sq(x2) - x3, 90 steps)
        for _ in range(90):
            x = rng.uniform(-1.5, 1.5, size=6)
            ag.settle(ag.predict(x), float(x[2] ** 2 - x[3]))

        # Phase 4: Return to Law A (60 steps) -> Dormant wakeup should recover much faster & cheaper!
        c4 = ag.kernel.total_cost_spent
        rec_t4 = 60
        woke_any = False
        tail4 = []
        for t in range(60):
            x = rng.uniform(-1.5, 1.5, size=6)
            rep = ag.settle(ag.predict(x), float(x[0] * x[1]))
            if rep["woken"]:
                woke_any = True
            if rec_t4 == 60 and rep["formal_errs"]["y"] < 0.05 and ag.graph.active_nodes("y"):
                rec_t4 = t + 1
            if t >= 30:
                tail4.append(rep["formal_errs"]["y"])
        if woke_any:
            wake_hits += 1
        p4_steps_to_recover.append(rec_t4)
        p4_costs.append(ag.kernel.total_cost_spent - c4)
        p4_tail_maes.append(float(np.mean(tail4)))

    return {
        "p1_cold_steps": round(float(np.mean(p1_steps_to_solve)), 1),
        "p4_wake_steps": round(float(np.mean(p4_steps_to_recover)), 1),
        "p1_cold_cost": round(float(np.mean(p1_costs)), 3),
        "p4_wake_cost": round(float(np.mean(p4_costs)), 3),
        "noise_false_consolidations": f"{noise_new_cons}/{len(seeds)}",
        "dormant_woken": f"{wake_hits}/{len(seeds)}",
        "p4_tail_mae": round(float(np.mean(p4_tail_maes)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== v4.1 Capability Retention & Autonomous Case-Storage Benchmark (M1-M3) ===")
    m1 = _run_m1_rule_plus_exceptions()
    print("  [M1 Rule+Except ]", m1)
    m2 = _run_m2_oneshot_kv_and_noise()
    print("  [M2 OneShot KV  ]", m2)
    m3 = _run_m3_continual_dormant_wakeup()
    print("  [M3 A->N->B->A  ]", m3)

    out = {"M1": m1, "M2": m2, "M3": m3, "elapsed_s": round(time.perf_counter() - t0, 2)}
    out_path = Path(__file__).resolve().parents[2] / "results" / "self_growing" / "v4_1_retention_and_memory.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
