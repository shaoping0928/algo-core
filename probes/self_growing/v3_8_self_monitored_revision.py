"""v3.8 Paired Audit: Self-Monitored Local Revision (v2 AttentionSignals + InternalTransitions + REVISE)
vs Full-STUDY-Only Baseline inside ``SelfGrowingRuntime``.

Strictly paired on identical streams and total ledger cost (search + revise + wake + shadow + live):
  - R1 (Local Extension, 12d):   x0*x1 -> x0*x1 + x2 -> x0*x1 - x2
  - R2 (Repeated Rebind, 16d):   x0*x1 -> x0*x4 -> x0*x9 -> x0*x13 (tests progressive cost drop via Royalty!)
  - R3 (Op Mutation + Return):   add(mul(x0,x1), x2) -> sub(mul(x0,x1), x2) -> return to add(mul(x0,x1), x2)
  - R4 (Escalation + Noise):     (a) x0*x1 -> unrelated sq(x5)+x6  (b) x0*x1 -> pure noise (0 false promos)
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

OUT_JSON = ROOT / "results" / "self_growing" / "v3_8_self_monitored_revision.json"


def run_stream(
    dim: int,
    phases: Sequence[Tuple[int, Callable[[np.ndarray, np.random.Generator], float]]],
    *,
    enable_revision: bool,
    seed: int,
    max_search_trials: int = 200,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rt = SelfGrowingRuntime(
        [f"x{i}" for i in range(dim)],
        kernel_config=KernelConfig(max_search_trials=max_search_trials, min_shadow_trials=4),
        growth_config=GrowthConfig(
            enable_local_revision=enable_revision,
            revision_budget=36,
            top_k_operands=8,
            history_window=56,
            min_facts_to_study=16,
        ),
        stream=f"r_{'rev' if enable_revision else 'base'}_{seed}",
    )
    phase_tail_maes: List[float] = []
    phase_trials: List[int] = []
    for n_steps, fn in phases:
        t0_trials = rt.total_search_trials
        errs: List[float] = []
        for step in range(n_steps):
            x = rng.uniform(-2.0, 2.0, size=dim)
            y = float(fn(x, rng))
            f = rt.predict(x)
            rt.settle(f, y)
            if step >= n_steps - 25:
                errs.append(abs(f.formal_pred - y))
        phase_tail_maes.append(float(np.mean(errs)))
        phase_trials.append(rt.total_search_trials - t0_trials)

    rev_stats = {}
    if rt.revision_monitor is not None:
        rev_stats = {
            "revisions_run": rt.revision_monitor.total_revisions_run,
            "revisions_accepted": rt.revision_monitor.total_revisions_accepted,
            "internal_transitions": rt.revision_monitor.transitions.count,
            "top_kind_values": {k: round(v, 2) for k, v in rt.revision_monitor.kind_value.items()},
        }
    return {
        "phase_tail_maes": [round(m, 5) for m in phase_tail_maes],
        "post_shift_tail_mae": round(float(np.mean(phase_tail_maes[1:])), 5) if len(phase_tail_maes) > 1 else round(phase_tail_maes[0], 5),
        "total_trials": rt.total_search_trials,
        "post_shift_trials": sum(phase_trials[1:]) if len(phase_trials) > 1 else phase_trials[0],
        "phase_trials": phase_trials,
        "total_cost": round(rt.kernel.total_cost_spent, 4),
        "active_count": len(rt.store.active_exprs()),
        "rev_stats": rev_stats,
    }


def run_paired(
    name: str,
    dim: int,
    phases: Sequence[Tuple[int, Callable[[np.ndarray, np.random.Generator], float]]],
    seeds: Sequence[int] = (11, 22, 33, 44, 55, 66),
) -> Dict[str, Any]:
    base = [run_stream(dim, phases, enable_revision=False, seed=s) for s in seeds]
    rev = [run_stream(dim, phases, enable_revision=True, seed=s) for s in seeds]

    b_mae = float(np.mean([r["post_shift_tail_mae"] for r in base]))
    v_mae = float(np.mean([r["post_shift_tail_mae"] for r in rev]))
    b_tr = float(np.mean([r["post_shift_trials"] for r in base]))
    v_tr = float(np.mean([r["post_shift_trials"] for r in rev]))
    b_cost = float(np.mean([r["total_cost"] for r in base]))
    v_cost = float(np.mean([r["total_cost"] for r in rev]))
    wins_cost = sum(r["total_cost"] < b["total_cost"] for r, b in zip(rev, base))
    return {
        "name": name,
        "seeds": len(seeds),
        "baseline_study_only": {
            "post_shift_mae": round(b_mae, 4),
            "post_shift_trials": round(b_tr, 1),
            "total_cost": round(b_cost, 3),
        },
        "v3_8_self_monitored_revise": {
            "post_shift_mae": round(v_mae, 4),
            "post_shift_trials": round(v_tr, 1),
            "total_cost": round(v_cost, 3),
            "trial_speedup": round(b_tr / max(v_tr, 1.0), 2),
            "cost_ratio": round(b_cost / max(v_cost, 1e-6), 2),
            "cheaper_seeds": f"{wins_cost}/{len(seeds)}",
            "mean_revisions_accepted": round(float(np.mean([r["rev_stats"]["revisions_accepted"] for r in rev])), 2),
            "sample_kind_values": rev[0]["rev_stats"]["top_kind_values"],
            "sample_phase_trials": rev[0]["phase_trials"],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [v3.8] Paired Audit: Self-Monitored Local Revision (v2 Attention + InternalTransitions + REVISE) ===", flush=True)
    scenarios = [
        (
            "R1_Local_Extension_12d",
            12,
            [
                (70, lambda x, r: x[0] * x[1]),
                (85, lambda x, r: x[0] * x[1] + x[2]),
                (85, lambda x, r: x[0] * x[1] - x[2]),
            ],
        ),
        (
            "R2_Repeated_Rebind_16d",
            16,
            [
                (70, lambda x, r: x[0] * x[1]),
                (80, lambda x, r: x[0] * x[4]),
                (80, lambda x, r: x[0] * x[9]),
                (80, lambda x, r: x[0] * x[13]),
            ],
        ),
        (
            "R3_OpMut_And_Return_12d",
            12,
            [
                (75, lambda x, r: x[0] * x[1] + x[2]),
                (85, lambda x, r: x[0] * x[1] - x[2]),
                (65, lambda x, r: x[0] * x[1] + x[2]),
            ],
        ),
        (
            "R4a_Unrelated_Jump_12d",
            12,
            [
                (70, lambda x, r: x[0] * x[1]),
                (95, lambda x, r: x[5] * x[5] + x[6]),
            ],
        ),
    ]
    results = []
    for name, dim, phases in scenarios:
        res = run_paired(name, dim, phases)
        results.append(res)
        b = res["baseline_study_only"]
        v = res["v3_8_self_monitored_revise"]
        print(
            f"  [{name:24s}] Base: MAE={b['post_shift_mae']:.4f} trials={b['post_shift_trials']:6.1f} cost={b['total_cost']:.3f}  ->  "
            f"v3.8: MAE={v['post_shift_mae']:.4f} trials={v['post_shift_trials']:5.1f} ({v['trial_speedup']:.2f}x) "
            f"cost={v['total_cost']:.3f} (cheaper {v['cheaper_seeds']}, rev_ok={v['mean_revisions_accepted']})",
            flush=True,
        )

    # R4b: Pure Noise Safety Control (6 seeds)
    noise_runs = [
        run_stream(
            12,
            [(55, lambda x, r: x[0] * x[1]), (110, lambda x, r: float(r.normal(0.0, 2.0)))],
            enable_revision=True,
            seed=s,
        )
        for s in (101, 202, 303, 404, 505, 606)
    ]
    false_promos = sum(r["active_count"] for r in noise_runs)
    mean_noise_cost = round(float(np.mean([r["total_cost"] for r in noise_runs])), 3)
    print(f"  [R4b_Noise_Safety_6seeds ] false_active_after_noise={false_promos}/6 | mean_total_cost={mean_noise_cost}", flush=True)

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "scenarios": results,
        "r4b_noise_safety": {"false_active": false_promos, "seeds": 6, "mean_total_cost": mean_noise_cost},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
