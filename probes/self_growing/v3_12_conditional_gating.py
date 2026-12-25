"""v3.12 Benchmark: Continuous Conditional Gating / Piecewise Rule Growth (G1-G6).

Verifies full unified stack (GrowthConfig.recommended()) on:
  - G1: Symmetric 8D continuous switch  x0 < 0 ? sq(x1) : sq(x2)  (identical left/right mean & var!)
  - G2: Non-zero arbitrary threshold 6D x0 < 0.65 ? sq(x1) : abs(x2)
  - G3: One-sided dead-zone 6D          x0 < 0 ? 0 : abs(x1)
  - G4: Read-only context gate 4D+1ctx  c0 < 0 ? sq(x0) : abs(x1) (c0 isolated from drive leaves & v2_ridge)
  - G5: Noisy piecewise 6D (sigma=0.15) (x0 < 0 ? sq(x1) : abs(x2)) + Normal(0, 0.15)
  - G6: Pure noise safety (10 seeds x 10D Gaussian noise -> 0/10 false promotions)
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

from core.self_growing import GrowthConfig, KernelConfig, SelfGrowingRuntime  # noqa: E402

OUT_JSON = ROOT / "results" / "self_growing" / "v3_12_conditional_gating.json"


def run_benchmark() -> Dict[str, Any]:
    t0 = time.perf_counter()
    tasks: List[Tuple[str, int, bool, int, Tuple[int, ...], Callable[..., float]]] = [
        ("G1_sym_8D", 8, False, 120, (11, 22, 33), lambda x, c, r: float(x[1] ** 2 if x[0] < 0.0 else x[2] ** 2)),
        ("G2_nonzero_6D", 6, False, 130, (11, 22, 33), lambda x, c, r: float(x[1] ** 2 if x[0] < 0.65 else abs(x[2]))),
        ("G3_deadzone_6D", 6, False, 110, (11, 22, 33), lambda x, c, r: 0.0 if x[0] < 0.0 else float(abs(x[1]))),
        ("G4_ctx_gate", 4, True, 110, (11, 22, 33), lambda x, c, r: float(x[0] ** 2 if c < 0.0 else abs(x[1]))),
        ("G5_noisy_sig015", 6, False, 140, (11, 22, 33), lambda x, c, r: float((x[1] ** 2 if x[0] < 0.0 else abs(x[2])) + r.normal(0.0, 0.15))),
        ("G6_pure_noise_10D", 10, False, 120, tuple(range(10, 20)), lambda x, c, r: float(r.normal(0.0, 1.0))),
    ]
    out: Dict[str, Any] = {}
    print("=== v3.12 Continuous Conditional Gating Benchmark (GrowthConfig.recommended) ===", flush=True)
    for name, d, use_ctx, T, seeds, fn in tasks:
        maes: List[float] = []
        base_maes: List[float] = []
        gated = 0
        active_n = 0
        sample_exprs: List[str] = []
        for s in seeds:
            rng = np.random.default_rng(s)
            rt = SelfGrowingRuntime(
                [f"x{i}" for i in range(d)],
                context_names=("c0",) if use_ctx else (),
                kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
                growth_config=GrowthConfig.recommended(history_window=64),
                stream=f"v312_{name}_{s}",
            )
            te: List[float] = []
            be: List[float] = []
            for t in range(T):
                x = rng.normal(0.0, 1.0, size=d) if "noise" in name else rng.uniform(-2.0, 2.0, size=d)
                c0 = float(rng.uniform(-2.0, 2.0))
                y = fn(x, c0, rng)
                rep = rt.settle(rt.predict(x, context={"c0": c0} if use_ctx else None), y)
                if t >= T - 30:
                    te.append(float(rep["formal_err"]))
                    be.append(float(rep["baseline_err"]))
            maes.append(float(np.mean(te)))
            base_maes.append(float(np.mean(be)))
            act = list(rt.store.active_exprs().values())
            if any("select(lt(" in a.expr.format() for a in act):
                gated += 1
            if act:
                active_n += 1
                sample_exprs.append(act[-1].expr.format())
        rec = {
            "baseline_mae": round(float(np.mean(base_maes)), 4),
            "v312_mae": round(float(np.mean(maes)), 4),
            "gated": f"{gated}/{len(seeds)}",
            "active": f"{active_n}/{len(seeds)}",
            "sample_exprs": sample_exprs[:2],
        }
        out[name] = rec
        print(
            f"  [{name:18s}] base={rec['baseline_mae']:.4f} -> v3.12={rec['v312_mae']:.4f} | "
            f"gated={rec['gated']} active={rec['active']} | {rec['sample_exprs']}",
            flush=True,
        )
    summary = {"elapsed_sec": round(time.perf_counter() - t0, 2), "tasks": out}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)
    return summary


if __name__ == "__main__":
    run_benchmark()
