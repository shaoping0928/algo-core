"""v3.3 Paired Verification Benchmark: Progressive Refinement + Bidirectional Crack-Meeting Bridge.

Tests BOTH core learning scenarios articulated for the v3 self-growing substrate — strictly
within ImmutableKernel (F1-F5) and with ZERO warm-up tasks:
  - B1 (Scenario 1): Single-task 3-term composite ``(x1*x2) + (x4*x5) + sq(x7)`` in 12-dim space
                     — Control (all-or-nothing shallow) vs v3.3 (local self-acceptance + refinement)
  - B2 (Scenario 2): Three deep single-task laws in 12-16 dim space (no warm-up task!):
                     (a) ``(x2*x5) + (x7*x9)``
                     (b) ``(x1+x3) * (x6-x8)``
                     (c) ``sq(x2*x4 + x5)``
                     — Control (forward-only, same F2 trial budget) vs v3.3 (bidirectional crack-meeting)
  - B3 (Discrete):   (a) Coarse-to-Fine symbolic rule refinement via Hit vs Miss error slicing
                     (b) Multi-hop branching state-transition graph: Unidirectional vs Bidirectional
  - B4 (Safety):     Pure unlearnable noise with v3.3 bridge enabled -> 0 false promotions & NOOP_STOP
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
    SelfGrowingRuntime,
    SymbolicBidirectionalBridge,
    SymbolicPointerRule,
)

OUT_JSON = Path("results/self_growing/v3_3_refinement_and_bidirectional_bridge.json")


def _run_online_law(
    dim: int,
    fn: Callable[[np.ndarray], float],
    *,
    enable_bridge: bool,
    seed: int,
    steps: int = 120,
    max_search_trials: int = 200,
    top_k: int = 10,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rt = SelfGrowingRuntime(
        [f"x{i}" for i in range(dim)],
        kernel_config=KernelConfig(max_search_trials=max_search_trials, min_shadow_trials=4),
        growth_config=GrowthConfig(
            enable_bidirectional_bridge=enable_bridge,
            top_k_operands=top_k,
            history_window=56,
        ),
        stream=f"b_{'v33' if enable_bridge else 'ctrl'}_{seed}",
    )
    tail_errs: List[float] = []
    for t in range(steps):
        x = rng.uniform(-2.0, 2.0, size=dim)
        # Keep factors away from 0 only when natural; here uniform[-2,2] is completely raw!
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
        "cost": round(rt.kernel.total_cost_spent, 4),
        "active": active[:2],
        "instrs": dict(rt.processor.dispatch_counts),
    }


def run_paired_continuous(
    name: str,
    dim: int,
    fn: Callable[[np.ndarray], float],
    *,
    seeds: Tuple[int, ...] = (11, 22, 33),
    steps: int = 120,
    max_search_trials: int = 220,
    top_k: int = 10,
) -> Dict[str, Any]:
    ctrl = [
        _run_online_law(dim, fn, enable_bridge=False, seed=s, steps=steps, max_search_trials=max_search_trials, top_k=top_k)
        for s in seeds
    ]
    v33 = [
        _run_online_law(dim, fn, enable_bridge=True, seed=s, steps=steps, max_search_trials=max_search_trials, top_k=top_k)
        for s in seeds
    ]
    return {
        "name": name,
        "dim": dim,
        "control": {
            "solved": f"{sum(r['solved'] for r in ctrl)}/{len(ctrl)}",
            "mean_tail_mae": round(float(np.mean([r["tail_mae"] for r in ctrl])), 4),
            "mean_trials": round(float(np.mean([r["trials"] for r in ctrl])), 1),
            "runs": ctrl,
        },
        "v3_3": {
            "solved": f"{sum(r['solved'] for r in v33)}/{len(v33)}",
            "mean_tail_mae": round(float(np.mean([r["tail_mae"] for r in v33])), 4),
            "mean_trials": round(float(np.mean([r["trials"] for r in v33])), 1),
            "sample_expr": next((r["active"][0] for r in v33 if r["active"]), "none"),
            "runs": v33,
        },
    }


def run_b3_discrete() -> Dict[str, Any]:
    # B3-a: Coarse-to-Fine symbolic rule refinement (50% coarse -> 100% refined on unseen entities)
    coarse = SymbolicPointerRule(query_offset=-1, memory_offset=1, guards=())
    train_frames = []
    for i in range(20):
        val = f"ANS_{i}"
        wrong = f"DIST_{i}"
        train_frames.append((("CITY", "IS"), (("CITY", "IS", val),), val))
        train_frames.append((("CITY", "IS"), (("HOTEL", "IS", wrong),), val))

    # Measure coarse on held-out unseen entities
    test_frames = []
    for i in range(100, 140):
        val = f"UNSEEN_ANS_{i}"
        wrong = f"UNSEEN_DIST_{i}"
        test_frames.append((("CITY", "IS"), (("CITY", "IS", val),), val))
        test_frames.append((("CITY", "IS"), (("HOTEL", "IS", wrong),), val))

    coarse_fires = sum(1 for c, r, _ in test_frames if coarse.resolve(c, r) is not None)
    coarse_hits = sum(1 for c, r, y in test_frames if coarse.resolve(c, r) == y)

    refined_list = SymbolicBidirectionalBridge.refine_coarse_rule(coarse, train_frames)
    best_ref = refined_list[0]
    ref_fires = sum(1 for c, r, _ in test_frames if best_ref.resolve(c, r) is not None)
    ref_hits = sum(1 for c, r, y in test_frames if best_ref.resolve(c, r) == y)

    # B3-b: Multi-hop branching state-transition graph (depth 6, branching 4 -> ~5400 forward nodes vs ~60 bidirectional!)
    uni_exp, bi_exp, bi_solved, uni_solved = [], [], 0, 0
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        transitions: List[Tuple[str, str, str]] = []
        # Forward branching tree from S0 (depth 3, b=4 -> 1+4+16+64 nodes)
        l3_nodes = []
        for a in range(4):
            transitions.append(("S0", f"f1_{a}", f"F1_{a}"))
            for b in range(4):
                transitions.append((f"F1_{a}", f"f2_{b}", f"F2_{a}_{b}"))
                for c in range(4):
                    n3 = f"F3_{a}_{b}_{c}"
                    l3_nodes.append(n3)
                    transitions.append((f"F2_{a}_{b}", f"f3_{c}", n3))
                    for d in range(4):
                        transitions.append((n3, f"f4_{d}", f"F4_{a}_{b}_{c}_{d}"))
        # Backward branching tree into GOAL (depth 3, b=4)
        b3_nodes = []
        for a in range(4):
            transitions.append((f"B1_{a}", f"b1_{a}", "GOAL"))
            for b in range(4):
                transitions.append((f"B2_{a}_{b}", f"b2_{b}", f"B1_{a}"))
                for c in range(4):
                    nb = f"B3_{a}_{b}_{c}"
                    b3_nodes.append(nb)
                    transitions.append((nb, f"b3_{c}", f"B2_{a}_{b}"))
        # Single hidden bridge connecting one F3 node to one B3 node (total path = 7 hops!)
        bridge_f = str(rng.choice(l3_nodes))
        bridge_b = str(rng.choice(b3_nodes))
        transitions.append((bridge_f, "crack_bridge", bridge_b))

        u = SymbolicBidirectionalBridge.search_unidirectional(transitions, "S0", "GOAL", max_expansions=2000)
        b = SymbolicBidirectionalBridge.search_bidirectional(transitions, "S0", "GOAL", max_expansions=2000)
        uni_exp.append(u.nodes_expanded)
        bi_exp.append(b.nodes_expanded)
        uni_solved += int(u.found)
        bi_solved += int(b.found)

    return {
        "b3_a_coarse_to_fine": {
            "coarse_rule": coarse.format(),
            "coarse_unseen_prec": round(coarse_hits / max(coarse_fires, 1), 4),
            "refined_rule": best_ref.format(),
            "refined_unseen_prec": round(ref_hits / max(ref_fires, 1), 4),
            "refined_fires": ref_fires,
        },
        "b3_b_multihop_transitions": {
            "unidirectional_solved": f"{uni_solved}/3",
            "unidirectional_mean_expansions": round(float(np.mean(uni_exp)), 1),
            "bidirectional_solved": f"{bi_solved}/3",
            "bidirectional_mean_expansions": round(float(np.mean(bi_exp)), 1),
            "speedup_ratio": round(float(np.mean(uni_exp)) / max(float(np.mean(bi_exp)), 1.0), 2),
        },
    }


def run_b4_noise_safety(seeds: Tuple[int, ...] = (101, 202, 303)) -> Dict[str, Any]:
    runs = []
    for s in seeds:
        rng = np.random.default_rng(s)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(12)],
            kernel_config=KernelConfig(max_search_trials=200, min_shadow_trials=4),
            growth_config=GrowthConfig(enable_bidirectional_bridge=True, top_k_operands=10),
            stream=f"b4_noise_{s}",
        )
        for _ in range(140):
            x = rng.uniform(-2.0, 2.0, size=12)
            y = float(rng.normal(0.0, 2.0))
            f = rt.predict(x)
            rt.settle(f, y)
        active = [be.expr.format() for be in rt.store.bound_exprs.values() if be.status == "active"]
        runs.append(
            {
                "active_false_promotions": len(active),
                "studies": rt.total_studies,
                "cost": round(rt.kernel.total_cost_spent, 3),
                "noop_count": rt.processor.dispatch_counts.get("NOOP_STOP", 0),
            }
        )
    return {
        "total_false_promotions": sum(r["active_false_promotions"] for r in runs),
        "mean_studies": round(float(np.mean([r["studies"] for r in runs])), 1),
        "mean_cost": round(float(np.mean([r["cost"] for r in runs])), 3),
        "mean_noop_steps": round(float(np.mean([r["noop_count"] for r in runs])), 1),
        "runs": runs,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [B1] Scenario 1: Single-Task 3-Term Progressive Refinement (NO warm-up task!) ===", flush=True)
    b1 = run_paired_continuous(
        "B1_3term_progressive",
        dim=12,
        fn=lambda x: x[1] * x[2] + x[4] * x[5] + x[7] * x[7],
        top_k=10,
        max_search_trials=240,
    )
    print(
        f"  Control (shallow): solved={b1['control']['solved']} | MAE={b1['control']['mean_tail_mae']:.4f} | trials={b1['control']['mean_trials']}\n"
        f"  v3.3 (refinement): solved={b1['v3_3']['solved']} | MAE={b1['v3_3']['mean_tail_mae']:.4f} | trials={b1['v3_3']['mean_trials']} | expr={b1['v3_3']['sample_expr']}",
        flush=True,
    )

    print("\n=== [B2] Scenario 2: Deep Single-Task Laws via Bidirectional Crack-Meeting (NO warm-up task!) ===", flush=True)
    b2_laws = [
        ("B2a_two_products_16d", 16, lambda x: x[2] * x[5] + x[7] * x[9], 10),
        ("B2b_product_of_sums_12d", 12, lambda x: (x[1] + x[3]) * (x[6] - x[8]), 10),
        ("B2c_sq_of_depth2_12d", 12, lambda x: (x[2] * x[4] + x[5]) ** 2, 10),
    ]
    b2 = []
    for name, dim, fn, tk in b2_laws:
        r = run_paired_continuous(name, dim=dim, fn=fn, top_k=tk, max_search_trials=240)
        b2.append(r)
        print(
            f"  [{name:23s}] Ctrl: {r['control']['solved']} (MAE {r['control']['mean_tail_mae']:.4f})  ->  "
            f"v3.3: {r['v3_3']['solved']} (MAE {r['v3_3']['mean_tail_mae']:.4f}) | {r['v3_3']['sample_expr']}",
            flush=True,
        )

    print("\n=== [B3] Discrete Symbolic Refinement & Multi-Hop Bidirectional Transitions ===", flush=True)
    b3 = run_b3_discrete()
    a = b3["b3_a_coarse_to_fine"]
    b = b3["b3_b_multihop_transitions"]
    print(
        f"  [B3-a Coarse->Fine] {a['coarse_rule']} (unseen prec={a['coarse_unseen_prec']:.3f})  ->  "
        f"{a['refined_rule']} (unseen prec={a['refined_unseen_prec']:.3f}, fires={a['refined_fires']})",
        flush=True,
    )
    print(
        f"  [B3-b Multi-Hop 7d] Unidirectional: {b['unidirectional_solved']} ({b['unidirectional_mean_expansions']} exp)  ->  "
        f"Bidirectional: {b['bidirectional_solved']} ({b['bidirectional_mean_expansions']} exp, {b['speedup_ratio']}x fewer!)",
        flush=True,
    )

    print("\n=== [B4] Pure Noise Safety Control (v3.3 Bridge Enabled) ===", flush=True)
    b4 = run_b4_noise_safety()
    print(
        f"  false_promotions={b4['total_false_promotions']}/3 | mean_studies={b4['mean_studies']} | "
        f"mean_cost={b4['mean_cost']} | mean_NOOP={b4['mean_noop_steps']}/140",
        flush=True,
    )

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "b1_progressive_refinement": b1,
        "b2_bidirectional_crack_meeting": b2,
        "b3_discrete": b3,
        "b4_noise_safety": b4,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
