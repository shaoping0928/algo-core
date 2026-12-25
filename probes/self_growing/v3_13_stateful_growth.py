"""v3.13 Benchmark: Hidden-State Diagnostic Routing & Online Stateful RuleProgram Growth (S1-S6).

Evaluates full unified stack (GrowthConfig.recommended()) with ZERO external code_growth search:
  - S1: 6D additive accumulator            y_t = y_{t-1} + x1
  - S2: 5D nonlinear hidden-bias drift     y_t = x0*x1 + bias_t (jumps every 20 steps)
  - S3: 4D guarded hidden-scale drift      y_t = k_t * x0 (switches sign & scale, incl. x0=0)
  - S4: 4D linear-ramp momentum + drive    y_t = s_t + x0, s_t = s_{t-1} + 0.75
  - S5: Noise (80 steps) -> Stateful (90)  post-noise MemoryStudyGate + temporal reopen
  - S6: Pure noise safety (10 seeds x 10D) -> 0/10 false stateful/stateless promotions
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing import GrowthConfig, KernelConfig, RuleProgram, SelfGrowingRuntime  # noqa: E402

OUT_JSON = ROOT / "results" / "self_growing" / "v3_13_stateful_growth.json"


def _eval_task(name: str, seeds=(11, 22, 33)) -> Dict[str, Any]:
    maes: List[float] = []
    base_maes: List[float] = []
    stateful_ok = 0
    active_n = 0
    for s in seeds:
        rng = np.random.default_rng(s)
        d = 10 if name == "S6_pure_noise" else (6 if name in ("S1_accum_6D", "S5_noise_to_accum") else (5 if name == "S2_bias_drift" else 4))
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(d)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig.recommended(history_window=48),
            stream=f"v313_{name}_{s}",
        )
        te: List[float] = []
        be: List[float] = []
        if name == "S1_accum_6D":
            y = 1.0
            for t in range(90):
                x = rng.uniform(-1.5, 1.5, size=d)
                y = float(y + x[1])
                rep = rt.settle(rt.predict(x), y)
                if t >= 60:
                    te.append(float(rep["formal_err"]))
                    be.append(float(rep["baseline_err"]))
        elif name == "S2_bias_drift":
            bias = 3.0
            for t in range(110):
                if t > 0 and t % 20 == 0:
                    bias = float(bias + rng.choice([-4.0, 5.0]))
                x = rng.uniform(-1.5, 1.5, size=d)
                y = float(x[0] * x[1] + bias)
                rep = rt.settle(rt.predict(x), y)
                if t >= 65 and (t % 20 != 0):
                    te.append(float(rep["formal_err"]))
                    be.append(float(rep["baseline_err"]))
        elif name == "S3_scale_drift":
            sc = 2.5
            for t in range(110):
                if t in (35, 75):
                    sc = -1.75 if t == 35 else 3.25
                x = rng.uniform(-2.0, 2.0, size=d)
                if t == 85:
                    x[0] = 0.0
                y = float(sc * x[0])
                rep = rt.settle(rt.predict(x), y)
                if t >= 65 and t != 75:
                    te.append(float(rep["formal_err"]))
                    be.append(float(rep["baseline_err"]))
        elif name == "S4_momentum_ramp":
            st = 1.0
            for t in range(95):
                st += 0.75
                x = rng.uniform(-1.5, 1.5, size=d)
                y = float(st + x[0])
                rep = rt.settle(rt.predict(x), y)
                if t >= 60:
                    te.append(float(rep["formal_err"]))
                    be.append(float(rep["baseline_err"]))
        elif name == "S5_noise_to_accum":
            for _ in range(80):
                x = rng.normal(0.0, 1.0, size=d)
                rt.settle(rt.predict(x), float(rng.normal(0.0, 1.0)))
            y = 0.0
            for t in range(95):
                x = rng.uniform(-1.0, 1.0, size=d)
                y = float(y + x[0])
                rep = rt.settle(rt.predict(x), y)
                if t >= 65:
                    te.append(float(rep["formal_err"]))
                    be.append(float(rep["baseline_err"]))
        else:  # S6_pure_noise
            for t in range(120):
                x = rng.normal(0.0, 1.0, size=d)
                rep = rt.settle(rt.predict(x), float(rng.normal(0.0, 1.0)))
                if t >= 90:
                    te.append(float(rep["formal_err"]))
                    be.append(float(rep["baseline_err"]))
        maes.append(float(np.mean(te)))
        base_maes.append(float(np.mean(be)))
        act = list(rt.store.active_exprs().values())
        if any(isinstance(a.expr, RuleProgram) for a in act):
            stateful_ok += 1
        if act:
            active_n += 1
    return {
        "baseline_mae": round(float(np.mean(base_maes)), 4),
        "v313_mae": round(float(np.mean(maes)), 4),
        "stateful": f"{stateful_ok}/{len(seeds)}",
        "active": f"{active_n}/{len(seeds)}",
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== v3.13 Hidden-State Diagnosis & Online Stateful RuleProgram Growth ===", flush=True)
    results = {}
    for name in ("S1_accum_6D", "S2_bias_drift", "S3_scale_drift", "S4_momentum_ramp", "S5_noise_to_accum", "S6_pure_noise"):
        seeds = tuple(range(10, 20)) if name == "S6_pure_noise" else (11, 22, 33)
        r = _eval_task(name, seeds=seeds)
        results[name] = r
        print(
            f"  [{name:18s}] base={r['baseline_mae']:7.4f} -> v3.13={r['v313_mae']:7.4f} | "
            f"stateful={r['stateful']} active={r['active']}",
            flush=True,
        )
    summary = {"elapsed_sec": round(time.perf_counter() - t0, 2), "tasks": results}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
