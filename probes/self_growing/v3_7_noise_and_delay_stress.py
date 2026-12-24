"""v3.7 Stress Benchmark: Observation-Noise Composite Laws + Long-Delay Control (lag=2).

Tests the two hard real-world stress regimes:
  - N1 (Observation Noise Stress, 3 seeds x sigma in {0.0, 0.25, 0.50}):
       Law A: (x2*x5) + (x7*x9) + Normal(0, sigma)   (12-dim depth-4)
       Law B: (x1*x2) + (x4*x5) + sq(x7) + Normal(0, sigma)  (12-dim 3-term progressive)
       Measures BOTH observed MAE (vs theoretical noise floor ~0.8*sigma) AND true noiseless MAE!
  - N2 (Long-Delay Control Stress, 3 seeds x 10 held-out eval episodes):
       DelayedPendulum (lag=2, cap=400) & DelayedCartPole (lag=2, cap=500)
       — Baseline (enable_growth=False) vs v3.7 Delay-Aware Self-Growing Control (enable_growth=True)
  - N3 (Pure Noise Safety Control): 16-dim pure noise -> 0/3 false promotions & NOOP_STOP
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch import connect_world  # noqa: E402
from core.legacy.env.cartpole_env import DelayedCartPole  # noqa: E402
from core.legacy.env.pendulum_env import DelayedPendulum  # noqa: E402
from core.self_growing import (  # noqa: E402
    ControlConfig,
    GrowthConfig,
    KernelConfig,
    SelfGrowingControlAgent,
    SelfGrowingRuntime,
)

OUT_JSON = ROOT / "results" / "self_growing" / "v3_7_noise_and_delay_stress.json"


def run_n1_noisy_law(
    name: str,
    fn: Callable[[np.ndarray], float],
    sigmas: Tuple[float, ...] = (0.0, 0.25, 0.50),
    seeds: Tuple[int, ...] = (11, 22, 33),
) -> Dict[str, Any]:
    rows = []
    for sig in sigmas:
        true_maes, obs_maes, base_maes = [], [], []
        recovered = 0
        for s in seeds:
            rng = np.random.default_rng(s + int(sig * 100))
            rt = SelfGrowingRuntime(
                [f"x{i}" for i in range(12)],
                kernel_config=KernelConfig(max_search_trials=240, min_shadow_trials=4),
                growth_config=GrowthConfig(enable_bidirectional_bridge=True, top_k_operands=10, history_window=64),
                stream=f"n1_{name}_{sig}_{s}",
            )
            t_err, o_err, b_err = [], [], []
            for t in range(140):
                x = rng.uniform(-2.0, 2.0, size=12)
                ty = float(fn(x))
                oy = ty + (float(rng.normal(0.0, sig)) if sig > 0.0 else 0.0)
                f = rt.predict(x)
                rt.settle(f, oy)
                if t >= 110:
                    t_err.append(abs(f.formal_pred - ty))
                    o_err.append(abs(f.formal_pred - oy))
                    b_err.append(abs(f.baseline_pred - ty))
            tm = float(np.mean(t_err))
            true_maes.append(tm)
            obs_maes.append(float(np.mean(o_err)))
            base_maes.append(float(np.mean(b_err)))
            if tm < 0.20:
                recovered += 1
        rows.append(
            {
                "sigma": sig,
                "noise_floor_mae": round(0.7979 * sig, 4),
                "baseline_true_mae": round(float(np.mean(base_maes)), 4),
                "v3_7_true_mae": round(float(np.mean(true_maes)), 4),
                "v3_7_obs_mae": round(float(np.mean(obs_maes)), 4),
                "recovered": f"{recovered}/{len(seeds)}",
            }
        )
    return {"law": name, "levels": rows}


def run_n2_delayed_control(
    env_name: str,
    make_env: Callable[[int], Any],
    *,
    lag: int = 2,
    train_eps: int = 25,
    eval_eps: int = 8,
    max_steps: int = 500,
    seeds: Tuple[int, ...] = (0, 1, 2),
) -> Dict[str, Any]:
    res = {}
    for enable_growth in (False, True):
        key = "v3_7_growth" if enable_growth else "baseline_linear"
        ep_lens = []
        sample_exprs = []
        for s in seeds:
            env = make_env(s)
            obs0 = np.asarray(env.reset(), dtype=np.float64).reshape(-1)
            agent = SelfGrowingControlAgent(
                obs_dim=len(obs0),
                action_space=env.action_space,
                config=ControlConfig(horizon=5, lag=lag, enable_growth=enable_growth, max_rollout_seqs=32, seed=s),
                stream=f"n2_{env_name}_{key}_{s}",
            )
            for _ in range(train_eps):
                agent.run_episode(env, max_steps=max_steps, train=True)
            for _ in range(eval_eps):
                out = agent.run_episode(env, max_steps=max_steps, train=False)
                ep_lens.append(out["steps"])
            if enable_growth and not sample_exprs:
                sample_exprs = [be.expr.format() for be in agent.risk_engine.store.active_exprs().values()]
        res[key] = {
            "mean_steps": round(float(np.mean(ep_lens)), 1),
            "max_steps": int(max(ep_lens)),
            "sample_exprs": sample_exprs[:2],
        }
    return {"env": f"{env_name} (lag={lag}, cap={max_steps})", **res}


def main() -> None:
    t0 = time.perf_counter()
    print("=== [N1] Observation-Noise Stress on Deep Composite Laws (NO warm-up!) ===", flush=True)
    n1_a = run_n1_noisy_law("two_products_12d", lambda x: x[2] * x[5] + x[7] * x[9])
    n1_b = run_n1_noisy_law("three_term_12d", lambda x: x[1] * x[2] + x[4] * x[5] + x[7] * x[7])
    for blk in (n1_a, n1_b):
        print(f"  Law: {blk['law']}", flush=True)
        for lv in blk["levels"]:
            print(
                f"    sigma={lv['sigma']:.2f} (floor={lv['noise_floor_mae']:.3f}) | "
                f"base_true_MAE={lv['baseline_true_mae']:.4f} -> v3.7_true_MAE={lv['v3_7_true_mae']:.4f} "
                f"(obs_MAE={lv['v3_7_obs_mae']:.4f}) | recovered={lv['recovered']}",
                flush=True,
            )

    print("\n=== [N2] Long-Delay Control Stress (lag=2, ZERO physics hardcoding!) ===", flush=True)
    n2_cart = run_n2_delayed_control(
        "DelayedCartPole",
        lambda s: connect_world(DelayedCartPole(lag=2, seed=s)),
        lag=2,
        train_eps=35,
        eval_eps=10,
        max_steps=500,
    )
    b, g = n2_cart["baseline_linear"], n2_cart["v3_7_growth"]
    print(
        f"  [{n2_cart['env']:34s}] Baseline: {b['mean_steps']:5.1f}  ->  "
        f"v3.7: {g['mean_steps']:5.1f} (max={g['max_steps']}) | exprs={g['sample_exprs']}",
        flush=True,
    )
    n2_pend = run_n2_delayed_control(
        "DelayedPendulum",
        lambda s: connect_world(DelayedPendulum(lag=2, seed=s)),
        lag=2,
        train_eps=20,
        eval_eps=8,
        max_steps=400,
    )
    b, g = n2_pend["baseline_linear"], n2_pend["v3_7_growth"]
    print(
        f"  [{n2_pend['env']:34s}] Baseline: {b['mean_steps']:5.1f}  ->  "
        f"v3.7: {g['mean_steps']:5.1f} (max={g['max_steps']}) | exprs={g['sample_exprs']}",
        flush=True,
    )

    print("\n=== [N3] Pure Noise Safety Control (16-dim, 3 seeds) ===", flush=True)
    n3_false = 0
    for s in (101, 202, 303):
        rng = np.random.default_rng(s)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(16)],
            kernel_config=KernelConfig(max_search_trials=240, min_shadow_trials=4),
            growth_config=GrowthConfig(enable_bidirectional_bridge=True, top_k_operands=10),
            stream=f"n3_noise_{s}",
        )
        for _ in range(140):
            x = rng.uniform(-2.0, 2.0, size=16)
            rt.settle(rt.predict(x), float(rng.normal(0.0, 2.0)))
        n3_false += len([be for be in rt.store.bound_exprs.values() if be.status == "active"])
    print(f"  false_promotions={n3_false}/3", flush=True)

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n1_observation_noise": [n1_a, n1_b],
        "n2_delayed_control": [n2_pend, n2_cart],
        "n3_noise_safety": {"false_promotions": n3_false},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
