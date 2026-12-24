"""v3.6 Paired Benchmark: Self-Optimizing Meta-Thinking Instructions & RuntimeRoutine Folding.

Tests whether the system can learn **HOW to think** (selecting among fine-grained meta-instructions
{META_SHALLOW, META_BIDIR_SPLICE, META_LOCAL_REFINE, META_SALIENT_SLICE} purely from real trial
cost + cross-round Royalty Credit, with ZERO hardcoded routing) and fold winning strategies into
``RuntimeRoutine``s that transfer zero-shot to brand-new unseen tasks:

  - M1: Multi-Shape Meta-Learning Curriculum (3 problem shapes x 3 training tasks)
        -> Held-out evaluation on 9 brand-new unseen tasks (3 per shape, fresh variables & seeds)
        — Monolithic Fixed Pipeline (SelfGrowingRuntime) vs v3.6 MetaStrategyRuntime
  - M2: Pure Noise Safety Control WITH folded RuntimeRoutines active (0/3 false promotions & NOOP_STOP)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from core.self_growing import (
    GrowthConfig,
    KernelConfig,
    MetaKnowledgeBank,
    MetaStrategyConfig,
    MetaStrategyRuntime,
    SelfGrowingRuntime,
)

OUT_JSON = Path("results/self_growing/v3_6_meta_strategy_and_routines.json")


def _eval_monolithic(dim: int, fn: Callable[[np.ndarray], float], seed: int, steps: int = 110) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rt = SelfGrowingRuntime(
        [f"x{i}" for i in range(dim)],
        kernel_config=KernelConfig(max_search_trials=240, min_shadow_trials=4),
        growth_config=GrowthConfig(enable_bidirectional_bridge=True, top_k_operands=10, history_window=60, min_facts_to_study=24),
        stream=f"mono_{seed}",
    )
    errs = []
    for t in range(steps):
        x = rng.uniform(-2.0, 2.0, size=dim)
        y = float(fn(x))
        f = rt.predict(x)
        rt.settle(f, y)
        if t >= steps - 25:
            errs.append(abs(f.formal_pred - y))
    mae = float(np.mean(errs))
    return {
        "tail_mae": round(mae, 6),
        "solved": mae < 0.05,
        "trials": rt.total_search_trials,
        "cost": round(rt.kernel.total_cost_spent, 4),
    }


def _eval_meta(
    dim: int,
    fn: Callable[[np.ndarray], float],
    seed: int,
    bank: MetaKnowledgeBank,
    steps: int = 110,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rt = MetaStrategyRuntime(
        [f"x{i}" for i in range(dim)],
        kernel_config=KernelConfig(min_shadow_trials=4),
        growth_config=GrowthConfig(top_k_operands=10, history_window=60, min_facts_to_study=24),
        meta_config=MetaStrategyConfig(routine_fold_min_wins=2, routine_fold_min_royalty=8.0),
        meta_bank=bank,
        stream=f"meta_{seed}",
    )
    errs = []
    for t in range(steps):
        x = rng.uniform(-2.0, 2.0, size=dim)
        y = float(fn(x))
        f = rt.predict(x)
        rt.settle(f, y)
        if t >= steps - 25:
            errs.append(abs(f.formal_pred - y))
    mae = float(np.mean(errs))
    return {
        "tail_mae": round(mae, 6),
        "solved": mae < 0.05,
        "trials": rt.total_search_trials,
        "cost": round(rt.kernel.total_cost_spent, 4),
        "routine_hits": rt.routine_hits,
    }


def main() -> None:
    t0 = time.perf_counter()
    dim = 12
    bank = MetaKnowledgeBank(min_ctx_trials=1)

    # 1. Meta-Training Curriculum (9 tasks across 3 distinct problem shapes — ZERO task labels!)
    train_tasks: List[Tuple[str, Callable[[np.ndarray], float], int]] = [
        # Shape A: Non-negative non-injective sq(a*b + c)
        ("train_sq_1", lambda x: (x[0] * x[1] + x[2]) ** 2, 101),
        ("train_sq_2", lambda x: (x[3] * x[4] + x[5]) ** 2, 102),
        ("train_sq_3", lambda x: (x[6] * x[7] + x[8]) ** 2, 103),
        # Shape B: Deep symmetric two-product / product-of-sums (zero strong D1, signed target)
        ("train_deep_1", lambda x: x[0] * x[1] + x[2] * x[3], 201),
        ("train_deep_2", lambda x: (x[4] + x[5]) * (x[6] - x[7]), 202),
        ("train_deep_3", lambda x: x[1] * x[5] + x[8] * x[9], 203),
        # Shape C: Strong D1 nonlinear (sq(a) + b)
        ("train_d1_1", lambda x: x[0] * x[0] + x[1], 301),
        ("train_d1_2", lambda x: x[2] * x[2] - x[3], 302),
        ("train_d1_3", lambda x: x[4] * x[4] + x[5], 303),
    ]
    for name, fn, seed in train_tasks:
        _eval_meta(dim, fn, seed, bank, steps=105)

    print("=== [M1] Learned Folded RuntimeRoutines (from Empirical Cost + Royalty Credit ONLY!) ===", flush=True)
    folded_summary = {}
    for skey, r in bank.routines.items():
        folded_summary[str(skey)] = {"routine_id": r.routine_id, "instr": r.steps[0][0], "royalty": round(r.net_gain, 2)}
        print(f"  shape(nonneg={skey[0]}, strong_d1={skey[1]}) -> {r.routine_id}: {r.steps[0][0]} (royalty=+{r.net_gain:.1f})", flush=True)

    # 2. Held-Out Evaluation on 9 Brand-New Unseen Tasks (fresh variables & seeds!)
    test_groups: List[Tuple[str, List[Tuple[Callable[[np.ndarray], float], int]]]] = [
        (
            "Unseen_NonInjective_Sq",
            [
                (lambda x: (x[9] * x[10] + x[11]) ** 2, 701),
                (lambda x: (x[2] * x[8] + x[11]) ** 2, 702),
                (lambda x: (x[1] * x[7] + x[10]) ** 2, 703),
            ],
        ),
        (
            "Unseen_Deep_Composite",
            [
                (lambda x: x[7] * x[8] + x[9] * x[10], 801),
                (lambda x: (x[2] + x[9]) * (x[10] - x[11]), 802),
                (lambda x: x[3] * x[11] + x[6] * x[9], 803),
            ],
        ),
        (
            "Unseen_Strong_D1",
            [
                (lambda x: x[8] * x[8] + x[9], 901),
                (lambda x: x[10] * x[10] - x[11], 902),
                (lambda x: x[6] * x[6] + x[11], 903),
            ],
        ),
    ]

    print("\n=== [M1] Held-Out Transfer on 9 Brand-New Unseen Tasks: Monolithic vs v3.6 Meta-Strategy ===", flush=True)
    m1_groups = []
    tot_mono_trials, tot_meta_trials = [], []
    tot_mono_cost, tot_meta_cost = [], []
    tot_mono_solved, tot_meta_solved = 0, 0
    for gname, tasks in test_groups:
        m_res = [_eval_monolithic(dim, fn, s) for fn, s in tasks]
        v_res = [_eval_meta(dim, fn, s, bank) for fn, s in tasks]
        ms = sum(r["solved"] for r in m_res)
        vs = sum(r["solved"] for r in v_res)
        mt = float(np.mean([r["trials"] for r in m_res]))
        vt = float(np.mean([r["trials"] for r in v_res]))
        mc = float(np.mean([r["cost"] for r in m_res]))
        vc = float(np.mean([r["cost"] for r in v_res]))
        tot_mono_trials.append(mt)
        tot_meta_trials.append(vt)
        tot_mono_cost.append(mc)
        tot_meta_cost.append(vc)
        tot_mono_solved += ms
        tot_meta_solved += vs
        m1_groups.append(
            {
                "group": gname,
                "monolithic": {"solved": f"{ms}/3", "mean_trials": round(mt, 1), "mean_cost": round(mc, 3)},
                "v3_6_meta": {
                    "solved": f"{vs}/3",
                    "mean_trials": round(vt, 1),
                    "mean_cost": round(vc, 3),
                    "trial_reduction": f"{mt / max(vt, 1.0):.2f}x",
                    "routine_hits": sum(r["routine_hits"] for r in v_res),
                },
            }
        )
        print(
            f"  [{gname:23s}] Mono: {ms}/3 (trials={mt:6.1f}, cost={mc:.3f})  ->  "
            f"v3.6: {vs}/3 (trials={vt:5.1f}, cost={vc:.3f}, {mt/max(vt,1.0):.2f}x fewer trials!, rt_hits={sum(r['routine_hits'] for r in v_res)})",
            flush=True,
        )

    overall_ratio = float(np.mean(tot_mono_trials)) / max(float(np.mean(tot_meta_trials)), 1.0)
    print(
        f"  [OVERALL 9 UNSEEN TASKS ] Mono: {tot_mono_solved}/9 (trials={np.mean(tot_mono_trials):.1f}, cost={np.mean(tot_mono_cost):.3f})  ->  "
        f"v3.6: {tot_meta_solved}/9 (trials={np.mean(tot_meta_trials):.1f}, cost={np.mean(tot_meta_cost):.3f}, {overall_ratio:.2f}x fewer trials!)",
        flush=True,
    )

    # 3. M2: Pure Noise Safety Control WITH learned MetaKnowledgeBank & folded routines!
    print("\n=== [M2] Pure Noise Safety Control WITH Folded RuntimeRoutines Active ===", flush=True)
    noise_false = 0
    noise_noops = []
    for s in (501, 502, 503):
        rng = np.random.default_rng(s)
        rt = MetaStrategyRuntime(
            [f"x{i}" for i in range(dim)],
            kernel_config=KernelConfig(min_shadow_trials=4),
            growth_config=GrowthConfig(top_k_operands=10, history_window=60, min_facts_to_study=24),
            meta_bank=bank,
            stream=f"m2_noise_{s}",
        )
        for _ in range(130):
            x = rng.uniform(-2.0, 2.0, size=dim)
            y = float(rng.normal(0.0, 2.0))
            f = rt.predict(x)
            rt.settle(f, y)
        active = [be for be in rt.store.bound_exprs.values() if be.status == "active"]
        noise_false += len(active)
        noise_noops.append(rt.processor.dispatch_counts.get("NOOP_STOP", 0))
    print(f"  false_promotions={noise_false}/3 | mean_NOOP_total={np.mean(noise_noops):.1f}", flush=True)

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "folded_routines": folded_summary,
        "m1_unseen_transfer": m1_groups,
        "m1_overall": {
            "monolithic_solved": f"{tot_mono_solved}/9",
            "v3_6_solved": f"{tot_meta_solved}/9",
            "monolithic_mean_trials": round(float(np.mean(tot_mono_trials)), 1),
            "v3_6_mean_trials": round(float(np.mean(tot_meta_trials)), 1),
            "trial_speedup": round(overall_ratio, 2),
        },
        "m2_noise_safety": {"false_promotions": noise_false},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
