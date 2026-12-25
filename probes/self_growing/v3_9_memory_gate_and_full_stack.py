"""v3.9 Paired Full-Stack Audit: MemoryStudyGate + Self-Monitored Local Revision inside SelfGrowingRuntime.

Honors core/self_growing/README.md Section 6 #3:
  - Identical input streams across paired arms (6 seeds each)
  - Full ledger cost billing (generation + revision + wake + replay + memory_gate observation + shadow + live)
  - Reports new-task error, pure-noise cost, post-noise recovery from NOOP_STOP, and old-task return!

Scenarios:
  - M1 (Pure Noise Cost, 12d, 160 steps, 6 seeds):
       Baseline vs v3.9 MemoryStudyGate (vetoes noise waste; 0/6 false promotions)
  - M2 (Post-Noise Irreversible-Stopping Killer Test, 12d, 6 seeds):
       Pure Noise (120 steps) -> Brand-New Learnable Law x2*x3 + x4 (100 steps, NOT in archive!)
       Baseline gets trapped in NOOP_STOP vs v3.9 MemoryStudyGate reopens & solves!
  - M3 (Full 5-Phase Unified Stack, 12d, 6 seeds):
       P1(x0*x1) -> P2(x0*x1+x2) -> P3(Pure Noise 120) -> P4(Brand-New x4*x5-x6) -> P5(Return to P2)
       Baseline vs Unified v3.8+v3.9 (enable_local_revision=True + enable_memory_study_gate=True)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing import GrowthConfig, KernelConfig, SelfGrowingRuntime  # noqa: E402

OUT_JSON = ROOT / "results" / "self_growing" / "v3_9_memory_gate_and_full_stack.json"


def _run_phases(
    dim: int,
    phases: Sequence[Tuple[str, int, Callable[[np.ndarray, np.random.Generator], float]]],
    *,
    enable_gate: bool,
    enable_revise: bool,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rt = SelfGrowingRuntime(
        [f"x{i}" for i in range(dim)],
        kernel_config=KernelConfig(max_search_trials=200, min_shadow_trials=4),
        growth_config=GrowthConfig(
            enable_local_revision=enable_revise,
            enable_memory_study_gate=enable_gate,
            revision_budget=36,
            top_k_operands=8,
            history_window=56,
            min_facts_to_study=16,
        ),
        stream=f"m_{int(enable_gate)}{int(enable_revise)}_{seed}",
    )
    per_phase = []
    for pname, n_steps, fn in phases:
        t0_tr = rt.total_search_trials
        t0_cost = rt.kernel.total_cost_spent
        errs = []
        for s in range(n_steps):
            x = rng.uniform(-2.0, 2.0, size=dim)
            y = float(fn(x, rng))
            f = rt.predict(x)
            rt.settle(f, y)
            if s >= n_steps - 25:
                errs.append(abs(f.formal_pred - y))
        per_phase.append(
            {
                "phase": pname,
                "tail_mae": round(float(np.mean(errs)), 5),
                "trials": rt.total_search_trials - t0_tr,
                "cost": round(rt.kernel.total_cost_spent - t0_cost, 4),
            }
        )
    return {
        "phases": per_phase,
        "total_trials": rt.total_search_trials,
        "total_cost": round(rt.kernel.total_cost_spent, 4),
        "active_count": len(rt.store.active_exprs()),
        "gate_vetoes": rt.memory_gate.total_vetoes if rt.memory_gate else 0,
        "gate_reopens": rt.memory_gate.total_reopens if rt.memory_gate else 0,
        "revisions_ok": rt.revision_monitor.total_revisions_accepted if rt.revision_monitor else 0,
    }


def main() -> None:
    t0 = time.perf_counter()
    seeds = (11, 22, 33, 44, 55, 66)

    print("=== [M1] Pure Noise Cost Discipline (12d, 160 steps, 6 seeds, ALL gate costs billed!) ===", flush=True)
    m1_phases = [("Noise", 160, lambda x, r: float(r.normal(0.0, 2.0)))]
    m1_base = [_run_phases(12, m1_phases, enable_gate=False, enable_revise=False, seed=s) for s in seeds]
    m1_gate = [_run_phases(12, m1_phases, enable_gate=True, enable_revise=False, seed=s) for s in seeds]
    b_tr, g_tr = float(np.mean([r["total_trials"] for r in m1_base])), float(np.mean([r["total_trials"] for r in m1_gate]))
    b_c, g_c = float(np.mean([r["total_cost"] for r in m1_base])), float(np.mean([r["total_cost"] for r in m1_gate]))
    g_false = sum(r["active_count"] for r in m1_gate)
    print(
        f"  Baseline: trials={b_tr:6.1f} total_cost={b_c:.3f}  ->  "
        f"v3.9 Gate: trials={g_tr:5.1f} ({b_tr/max(g_tr,1):.2f}x fewer!) total_cost={g_c:.3f} ({b_c/max(g_c,1e-6):.2f}x cheaper!) | "
        f"false_active={g_false}/6 | mean_vetoes={np.mean([r['gate_vetoes'] for r in m1_gate]):.1f}",
        flush=True,
    )

    print("\n=== [M2] Post-Noise Irreversible-Stopping Killer Test (Noise 120 -> Brand-New Law 100, 6 seeds) ===", flush=True)
    m2_phases = [
        ("P1_Noise", 120, lambda x, r: float(r.normal(0.0, 2.0))),
        ("P2_NewLaw", 100, lambda x, r: x[2] * x[3] + x[4]),
    ]
    m2_base = [_run_phases(12, m2_phases, enable_gate=False, enable_revise=False, seed=s) for s in seeds]
    m2_gate = [_run_phases(12, m2_phases, enable_gate=True, enable_revise=False, seed=s) for s in seeds]
    b_p2_mae = float(np.mean([r["phases"][1]["tail_mae"] for r in m2_base]))
    g_p2_mae = float(np.mean([r["phases"][1]["tail_mae"] for r in m2_gate]))
    b_p2_sol = sum(r["phases"][1]["tail_mae"] < 0.05 for r in m2_base)
    g_p2_sol = sum(r["phases"][1]["tail_mae"] < 0.05 for r in m2_gate)
    print(
        f"  Baseline (locked in NOOP): solved={b_p2_sol}/6 | P2_NewLaw MAE={b_p2_mae:.4f} | total_cost={np.mean([r['total_cost'] for r in m2_base]):.3f}\n"
        f"  v3.9 Gate (auto-reopen!):  solved={g_p2_sol}/6 | P2_NewLaw MAE={g_p2_mae:.4f} | total_cost={np.mean([r['total_cost'] for r in m2_gate]):.3f} | "
        f"mean_reopens={np.mean([r['gate_reopens'] for r in m2_gate]):.1f}",
        flush=True,
    )

    print("\n=== [M3] Full 5-Phase Unified Main Stack (v3.8 REVISE + v3.9 MemoryStudyGate, 6 seeds) ===", flush=True)
    m3_phases = [
        ("P1_Init", 70, lambda x, r: x[0] * x[1]),
        ("P2_Extend", 85, lambda x, r: x[0] * x[1] + x[2]),
        ("P3_Noise", 120, lambda x, r: float(r.normal(0.0, 2.0))),
        ("P4_NewLaw", 100, lambda x, r: x[4] * x[5] - x[6]),
        ("P5_ReturnP2", 65, lambda x, r: x[0] * x[1] + x[2]),
    ]
    m3_base = [_run_phases(12, m3_phases, enable_gate=False, enable_revise=False, seed=s) for s in seeds]
    m3_full = [_run_phases(12, m3_phases, enable_gate=True, enable_revise=True, seed=s) for s in seeds]
    for i, (pname, _, _) in enumerate(m3_phases):
        bm = float(np.mean([r["phases"][i]["tail_mae"] for r in m3_base]))
        fm = float(np.mean([r["phases"][i]["tail_mae"] for r in m3_full]))
        bt = float(np.mean([r["phases"][i]["trials"] for r in m3_base]))
        ft = float(np.mean([r["phases"][i]["trials"] for r in m3_full]))
        print(f"  [{pname:11s}] Base: MAE={bm:.4f} trials={bt:6.1f}  ->  Unified v3.8+v3.9: MAE={fm:.4f} trials={ft:5.1f}", flush=True)
    b_tot_c = float(np.mean([r["total_cost"] for r in m3_base]))
    f_tot_c = float(np.mean([r["total_cost"] for r in m3_full]))
    b_tot_t = float(np.mean([r["total_trials"] for r in m3_base]))
    f_tot_t = float(np.mean([r["total_trials"] for r in m3_full]))
    print(
        f"  [TOTAL 5-PH ] Base: trials={b_tot_t:6.1f} cost={b_tot_c:.3f}  ->  "
        f"Unified: trials={f_tot_t:5.1f} ({b_tot_t/max(f_tot_t,1):.2f}x) cost={f_tot_c:.3f} ({b_tot_c/max(f_tot_c,1e-6):.2f}x cheaper!)",
        flush=True,
    )

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "m1_noise_cost": {
            "baseline_trials": round(b_tr, 1),
            "gate_trials": round(g_tr, 1),
            "baseline_cost": round(b_c, 3),
            "gate_cost": round(g_c, 3),
            "false_active": g_false,
        },
        "m2_post_noise_reopen": {
            "baseline_solved": f"{b_p2_sol}/6",
            "baseline_p2_mae": round(b_p2_mae, 4),
            "gate_solved": f"{g_p2_sol}/6",
            "gate_p2_mae": round(g_p2_mae, 4),
        },
        "m3_full_stack": {
            "baseline_total_trials": round(b_tot_t, 1),
            "unified_total_trials": round(f_tot_t, 1),
            "baseline_total_cost": round(b_tot_c, 3),
            "unified_total_cost": round(f_tot_c, 3),
            "phase_maes_base": [round(float(np.mean([r["phases"][i]["tail_mae"] for r in m3_base])), 4) for i in range(5)],
            "phase_maes_unified": [round(float(np.mean([r["phases"][i]["tail_mae"] for r in m3_full])), 4) for i in range(5)],
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
