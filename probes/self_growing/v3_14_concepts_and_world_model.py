"""v3.14 Benchmark: Autonomous DerivedNode Concept Reuse + SelfGrowingWorldModel (Nonlinear & Contact Control).

Evaluates:
  - C1 (Concept Crystallization & Reuse, 3 seeds):
      Phase 1: y = x0 * x1 -> crystallizes concept d0
      Phase 2: y = sq(x0 * x1) + x3 (6D depth-3) — paired ablation: enable_derived_concepts=False vs True
  - W1 (Nonlinear + Piecewise Contact Dynamics Accuracy, 3 seeds):
      3D transition world: linear coord + bilinear a*s0 coord + piecewise contact wall (s0 < 0 ? sq(s1) : -abs(s1))
      Compares v2 RidgeWorldModel vs v3.14 SelfGrowingWorldModel on held-out transitions
  - W2 (Closed-Loop Nonlinear Bilinear Control, 3 seeds x 10 eval eps, cap=120):
      Action polarity reverses with hidden/observed polarity coordinate x1 (dx0 = 0.12*sign(x0) + 0.35*(2a-1)*x1)
      Compares RidgeWorldModel vs SelfGrowingWorldModel inside SelfGrowingControlAgent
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

from core.arch.reference import RidgeWorldModel  # noqa: E402
from core.arch.types import Signal, State, StateTransition  # noqa: E402
from core.self_growing import (  # noqa: E402
    ControlConfig,
    ExprNode,
    GrowthConfig,
    KernelConfig,
    SelfGrowingControlAgent,
    SelfGrowingRuntime,
    SelfGrowingWorldModel,
)

OUT_JSON = ROOT / "results" / "self_growing" / "v3_14_concepts_and_world_model.json"


class _BilinearPolarityWorld:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(2, dtype=np.float64)

    def reset(self) -> np.ndarray:
        x0 = float(self.rng.uniform(-0.9, 0.9))
        mag = float(self.rng.uniform(0.0, 0.4)) if self.rng.random() < 0.5 else float(self.rng.uniform(1.35, 1.55))
        x1 = float(self.rng.choice([-1.0, 1.0]) * mag)
        self.state = np.array([x0, x1], dtype=np.float64)
        return self.state.copy()

    def step(self, action: int):
        u = 1.0 if int(action) == 1 else -1.0
        x0, x1 = float(self.state[0]), float(self.state[1])
        x0_next = x0 + 0.14 * np.sign(x0 + 1e-6) + 0.45 * u * (1.0 - x1 * x1)
        self.state = np.array([x0_next, x1], dtype=np.float64)
        failed = abs(x0_next) > 2.0
        return self.state.copy(), Signal(dopamine=0.0 if failed else 1.0, pain=1.0 if failed else 0.0), failed


def run_c1(seeds=(11, 22, 33)) -> Dict[str, Any]:
    out = {}
    for flag in (False, True):
        maes, trials, reuses = [], [], 0
        for s in seeds:
            rng = np.random.default_rng(s)
            rt = SelfGrowingRuntime(
                [f"x{i}" for i in range(6)],
                kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
                growth_config=GrowthConfig.recommended(enable_derived_concepts=flag, history_window=56),
                stream=f"c1_{flag}_{s}",
            )
            for _ in range(70):
                x = rng.uniform(-1.5, 1.5, size=6)
                rt.settle(rt.predict(x), float(x[0] * x[1]))
            t_before = rt.total_search_trials
            te = []
            for t in range(110):
                x = rng.uniform(-1.5, 1.5, size=6)
                rep = rt.settle(rt.predict(x), float((x[0] * x[1]) ** 2 + x[3]))
                if t >= 80:
                    te.append(float(rep["formal_err"]))
            maes.append(float(np.mean(te)))
            trials.append(rt.total_search_trials - t_before)
            if flag and any(sp.uses > 0 for sp in rt.store.derived_nodes.values()):
                reuses += 1
        key = "with_concepts" if flag else "without_concepts"
        out[key] = {
            "p2_mae": round(float(np.mean(maes)), 4),
            "p2_trials": round(float(np.mean(trials)), 1),
            "reused_seeds": f"{reuses}/{len(seeds)}",
        }
    return out


def run_w1(seeds=(11, 22, 33)) -> Dict[str, Any]:
    lin_all, sg_all = [], []
    exprs_sample: Dict[int, str] = {}
    for s in seeds:
        rng = np.random.default_rng(s)
        trans = []
        for t in range(160):
            s0, s1, s2 = float(rng.uniform(-2, 2)), float(rng.uniform(-2, 2)), float(rng.uniform(-1.5, 1.5))
            a = int(rng.choice([-1, 1]))
            ns = np.array([s0 + 0.5 * s1 + 0.2 * a, s1 + 0.6 * a * s0, s2 + (0.5 * s1 ** 2 if s0 < 0 else -0.5 * abs(s1))])
            trans.append(StateTransition(State(np.array([s0, s1, s2])), a, State(ns), Signal(0.0, 0.0), 0, t, np.zeros(0)))
        tr, te = trans[:120], trans[120:]
        lin = RidgeWorldModel(state_dim=3, action_space=(-1, 1), ridge=1e-4, outcomes=False)
        lin.fit(tr)
        sg = SelfGrowingWorldModel(state_dim=3, action_space=(-1, 1), ridge=1e-4, outcomes=False)
        sg.fit(tr)
        lin_all.append(np.mean([np.abs(t.next_state.vector - lin.predict(t.state, t.action, t.history).vector) for t in te], axis=0))
        sg_all.append(np.mean([np.abs(t.next_state.vector - sg.predict(t.state, t.action, t.history).vector) for t in te], axis=0))
        if not exprs_sample:
            exprs_sample = sg.grown_dynamics_exprs()
    lm = np.mean(lin_all, axis=0)
    sm = np.mean(sg_all, axis=0)
    return {
        "linear_mae_per_coord": [round(float(v), 4) for v in lm],
        "grown_mae_per_coord": [round(float(v), 4) for v in sm],
        "sample_dynamics": exprs_sample,
    }


def run_w2(seeds=(0, 1, 2)) -> Dict[str, Any]:
    out = {}
    for flag in (False, True):
        steps_all: List[int] = []
        dyn_sample = {}
        for s in seeds:
            env = _BilinearPolarityWorld(seed=s)
            ag = SelfGrowingControlAgent(
                obs_dim=2,
                action_space=(0, 1),
                config=ControlConfig(horizon=4, lag=0, enable_growth=True, use_growing_world_model=flag, cold_start_steps=80, seed=s),
                stream=f"w2_{flag}_{s}",
            )
            for _ in range(35):
                ag.run_episode(env, max_steps=120, train=True)
            for _ in range(10):
                steps_all.append(int(ag.run_episode(env, max_steps=120, train=False)["steps"]))
            if flag and not dyn_sample and hasattr(ag.world_model, "grown_dynamics_exprs"):
                dyn_sample = ag.world_model.grown_dynamics_exprs()
        key = "growing_world_model" if flag else "linear_ridge_world_model"
        out[key] = {
            "mean_steps": round(float(np.mean(steps_all)), 1),
            "max_steps": int(max(steps_all)),
            "sample_dynamics": dyn_sample,
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=== v3.14 DerivedNode Concept Reuse + SelfGrowingWorldModel Benchmark ===", flush=True)
    c1 = run_c1()
    print(f"  [C1 Concepts ] without={c1['without_concepts']} | with={c1['with_concepts']}", flush=True)
    w1 = run_w1()
    print(f"  [W1 Dynamics ] linear={w1['linear_mae_per_coord']} -> grown={w1['grown_mae_per_coord']} | {w1['sample_dynamics']}", flush=True)
    w2 = run_w2()
    print(f"  [W2 Control  ] linear={w2['linear_ridge_world_model']} -> grown={w2['growing_world_model']}", flush=True)
    summary = {"elapsed_sec": round(time.perf_counter() - t0, 2), "C1": c1, "W1": w1, "W2": w2}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
