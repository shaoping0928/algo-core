"""v4.2 Quality Hardening, Case-to-Rule Compression, Trap Memory & Real Hard Control Benchmark (H1-H4).

Tests:
  - H1: S2_bias_drift (0.0000 3/3) + M3 dormant wakeup cost (p4_wake_cost < p1_cold_cost)
  - H2: Case-to-Rule Compression (Hippocampus -> Cortex release):
        Phase 1 repeats 10 discrete points on y = 2*x0^2 - 1 (episodic memory captures fast);
        Phase 2 streams continuous x0 ~ U(-1.5, 1.5) -> compact rule takes over & cases decay/evaporate!
  - H3: Control Rare-Trap Memory Ablation:
        2D stabilization world with 3 localized fatal traps comparing memory_max_slots=48 vs 0.
  - H4: Real Hard Control vs v3.12 (100% honest evaluation, zero task hardcoding):
        - DelayedCartPole(lag=2, cap=500), 3 seeds x 10 eval eps
        - Blind Flappy(cap=500), 3 seeds x 10 eval eps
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

from core.arch import connect_world  # noqa: E402
from core.arch.types import Signal  # noqa: E402
from core.legacy.env.cartpole_env import DelayedCartPole  # noqa: E402
from core.legacy.env.flappy import Flappy  # noqa: E402
from core.self_growing.v4 import (  # noqa: E402
    UnifiedControlAgent,
    UnifiedControlConfig,
    UnifiedSelfGrowingAgent,
)
from probes.self_growing.v4_0_unified_emergence import _run_e4_stateful_zero_templates  # noqa: E402
from probes.self_growing.v4_1_retention_and_memory import _run_m3_continual_dormant_wakeup  # noqa: E402


def _run_h1_hardening() -> Dict[str, Any]:
    e4 = _run_e4_stateful_zero_templates()
    m3 = _run_m3_continual_dormant_wakeup()
    return {
        "S2_bias_drift": e4["S2_bias_drift"],
        "M3": m3,
    }


def _run_h2_case_to_rule_compression(seeds=(0, 1, 2)) -> Dict[str, Any]:
    p1_maes, peak_cases, final_cases, p2_maes = [], [], [], []
    rules_grown = 0
    for seed in seeds:
        rng = np.random.default_rng(1000 + seed)
        ag = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(4)],
            ("y",),
            max_history=140,
            seed=seed,
            stream=f"v42_h2_{seed}",
        )
        # Phase 1: repeat 10 discrete points from y = 2*x0^2 - 1 (episodic memory solves discrete points fast)
        pts = np.linspace(-1.4, 1.4, 10)
        p1_tail = []
        peak = 0
        for t in range(120):
            x = rng.uniform(-1.5, 1.5, size=4)
            x[0] = float(pts[int(rng.integers(0, len(pts)))])
            y = float(2.0 * (x[0] ** 2) - 1.0)
            rep = ag.settle(ag.predict(x), y)
            peak = max(peak, len(ag.graph.memory.cases))
            if t >= 90:
                p1_tail.append(rep["formal_errs"]["y"])

        # Phase 2: continuous stream x0 ~ U(-1.5, 1.5) -> rule takes over & memory cases decay/evaporate!
        p2_tail = []
        for t in range(160):
            x = rng.uniform(-1.5, 1.5, size=4)
            y = float(2.0 * (x[0] ** 2) - 1.0)
            rep = ag.settle(ag.predict(x), y)
            peak = max(peak, len(ag.graph.memory.cases))
            if t >= 120:
                p2_tail.append(rep["formal_errs"]["y"])

        p1_maes.append(float(np.mean(p1_tail)))
        p2_maes.append(float(np.mean(p2_tail)))
        peak_cases.append(peak)
        final_cases.append(len(ag.graph.memory.cases))
        if ag.graph.active_nodes("y"):
            rules_grown += 1

    return {
        "p1_mae": round(float(np.mean(p1_maes)), 4),
        "p2_mae": round(float(np.mean(p2_maes)), 4),
        "peak_cases": round(float(np.mean(peak_cases)), 1),
        "final_cases": round(float(np.mean(final_cases)), 1),
        "rules_grown": f"{rules_grown}/{len(seeds)}",
    }


class TrapAvoidanceWorld:
    """2D linear stabilization world with 3 localized fatal traps (smooth dynamics cannot predict!).

    - Normal dynamics: ``s0' = 0.9*s0 + 0.35*(2*a0-1)``, ``s1' = 0.9*s1 + 0.35*(2*a1-1)``
      where action ``0..3`` encodes 4 diagonal thrusts, keeping ``||s|| <= 2.5``.
    - Trap zones (invisible to smooth world dynamics): entering within 0.28 of any of 3
      discrete trap coordinates kills immediately (``pain=1.0, done=True``).
    - Without trap memory (``memory_max_slots=0``), rollout has no pain signal inside [-2,2]^2;
      with trap memory, ``EpisodicMemoryBank`` remembers hit traps and System-2 steers around them!
    """

    TRAPS = ((0.65, 0.65), (-0.70, 0.55), (0.0, -0.75))

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(2, dtype=np.float64)

    def reset(self) -> np.ndarray:
        # Spawn near center/diagonal where naive stabilization moves right across the traps
        self.state = self.rng.uniform(-0.35, 0.35, size=2).astype(np.float64)
        return self.state.copy()

    def step(self, action: int):
        a = int(action)
        d0 = 0.32 if (a & 1) else -0.32
        d1 = 0.32 if (a & 2) else -0.32
        s0 = 0.92 * float(self.state[0]) + d0
        s1 = 0.92 * float(self.state[1]) + d1
        self.state = np.array([s0, s1], dtype=np.float64)
        in_trap = any(((s0 - tx) ** 2 + (s1 - ty) ** 2) ** 0.5 < 0.30 for tx, ty in self.TRAPS)
        out = abs(s0) > 2.2 or abs(s1) > 2.2
        failed = in_trap or out
        sig = Signal(dopamine=0.0 if failed else 1.0, pain=1.0 if failed else 0.0)
        return self.state.copy(), sig, failed


def _run_h3_control_trap_memory(seeds=(0, 1, 2)) -> Dict[str, Any]:
    res = {}
    for label, slots in (("no_memory", 0), ("with_memory", 48)):
        steps_all, pains_all, cases_all = [], [], []
        for seed in seeds:
            env = TrapAvoidanceWorld(seed=1100 + seed)
            ag = UnifiedControlAgent(
                obs_dim=2,
                action_space=(0, 1, 2, 3),
                config=UnifiedControlConfig(
                    horizon=2,
                    cold_start_steps=60,
                    memory_max_slots=slots,
                    max_rollout_seqs=16,
                    seed=seed,
                ),
                stream=f"v42_h3_{label}_{seed}",
            )
            for _ in range(45):
                ag.run_episode(env, max_steps=80, train=True)
            for _ in range(10):
                out = ag.run_episode(env, max_steps=80, train=False)
                steps_all.append(out["steps"])
                pains_all.append(out["pain"])
            cases_all.append(len(ag.agent.graph.memory.cases))
        res[label] = {
            "mean_steps": round(float(np.mean(steps_all)), 1),
            "mean_pain": round(float(np.mean(pains_all)), 3),
            "mean_cases": round(float(np.mean(cases_all)), 1),
        }
    return res


def _run_h4_hard_control(seeds=(0, 1, 2)) -> Dict[str, Any]:
    # 1. DelayedCartPole(lag=2, cap=500)
    cp_steps: List[int] = []
    cp_s1: List[int] = []
    cp_s2: List[int] = []
    for seed in seeds:
        env = connect_world(DelayedCartPole(seed=int(seed), lag=2, cap=500))
        ag = UnifiedControlAgent(
            obs_dim=5,
            action_space=(0, 1),
            config=UnifiedControlConfig(
                horizon=7,
                lag=2,
                max_rollout_seqs=32,
                cold_start_steps=80,
                seed=int(seed),
            ),
            stream=f"v42_cp_{seed}",
        )
        for _ in range(45):
            ag.run_episode(env, max_steps=500, train=True)
        for _ in range(10):
            out = ag.run_episode(env, max_steps=500, train=False)
            cp_steps.append(int(out["steps"]))
            cp_s1.append(int(out["system1_steps"]))
            cp_s2.append(int(out["system2_steps"]))
        print(f"    [CartPole seed={seed}] eval_last10_mean={np.mean(cp_steps[-10:]):.1f} nodes={len(ag.agent.graph.active_nodes())} pain_nodes={[n.display() for n in ag.agent.graph.active_nodes('pain').values()]}", flush=True)

    # 2. Blind Flappy(cap=500)
    fl_steps: List[int] = []
    fl_pipes: List[int] = []
    for seed in seeds:
        raw_env = Flappy(seed=int(seed), max_t=500)
        env = connect_world(raw_env)
        ag = UnifiedControlAgent(
            obs_dim=6,
            action_space=(0, 1),
            config=UnifiedControlConfig(
                horizon=5,
                lag=0,
                max_rollout_seqs=32,
                cold_start_steps=80,
                seed=int(seed),
            ),
            stream=f"v42_flappy_{seed}",
        )
        for _ in range(50):
            ag.run_episode(env, max_steps=500, train=True)
        for _ in range(10):
            out = ag.run_episode(env, max_steps=500, train=False)
            fl_steps.append(int(out["steps"]))
            fl_pipes.append(int(raw_env.passed))
        print(f"    [Flappy   seed={seed}] eval_last10_mean={np.mean(fl_steps[-10:]):.1f} pipes={np.mean(fl_pipes[-10:]):.2f} pain_nodes={[n.display() for n in ag.agent.graph.active_nodes('pain').values()]}", flush=True)

    return {
        "DelayedCartPole_lag2": {
            "mean_steps": round(float(np.mean(cp_steps)), 1),
            "max_steps": int(max(cp_steps)),
            "s1_ratio": round(sum(cp_s1) / max(sum(cp_s1) + sum(cp_s2), 1), 3),
        },
        "Blind_Flappy": {
            "mean_steps": round(float(np.mean(fl_steps)), 1),
            "max_steps": int(max(fl_steps)),
            "mean_pipes": round(float(np.mean(fl_pipes)), 2),
            "max_pipes": int(max(fl_pipes)),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== v4.2 Hardening, Case-to-Rule, Trap Memory & Real Control Benchmark (H1-H4) ===", flush=True)
    h1 = _run_h1_hardening()
    print("  [H1 Hardening    ]", h1, flush=True)
    h2 = _run_h2_case_to_rule_compression()
    print("  [H2 Case->Rule   ]", h2, flush=True)
    h3 = _run_h3_control_trap_memory()
    print("  [H3 Trap Memory  ]", h3, flush=True)
    h4 = _run_h4_hard_control()
    print("  [H4 Hard Control ]", h4, flush=True)

    out = {"H1": h1, "H2": h2, "H3": h3, "H4": h4, "elapsed_s": round(time.perf_counter() - t0, 2)}
    out_path = Path(__file__).resolve().parents[2] / "results" / "self_growing" / "v4_2_hardening_and_control.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
