"""v4.0 Minimal Unified Substrate Emergence Benchmark (E1-E6).

Tests whether ALL capabilities that previously required hand-crafted modules/templates
in v3.12-v3.14 genuinely EMERGE from v4.0's 4 irreducible primitives:
  - E1: 10D pure Gaussian noise (10 seeds) -> 0 false promotions + self-learned idling
  - E2: 64D sparse bilinear (2 causal dims buried in 62 noise dims)
  - E3: Conditional branching + multi-layer concept stacking (raw -> n0 -> n1)
  - E4: Zero-template stateful emergence (S1 accum, S2 bias drift, S3 scale drift w/ x0=0,
        S4 momentum ramp, S5 pure-noise -> accum self-unlock)
  - E5: Cross-head concept sharing & F3 royalty inside ONE unified multi-port graph
  - E6: Single-graph closed-loop nonlinear control + System-2 -> System-1 reflex
        emergence (F2 cost drop) + mid-life physics flip System-2 automatic reclaim
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from core.arch.types import Signal
from core.self_growing.v4 import (
    UnifiedControlAgent,
    UnifiedControlConfig,
    UnifiedSelfGrowingAgent,
)


def _run_e1_pure_noise(seeds: int = 10) -> Dict[str, Any]:
    fp = 0
    idle_probs: List[float] = []
    for seed in range(seeds):
        rng = np.random.default_rng(100 + seed)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(10)], ("y",), seed=seed, stream=f"v4_e1_{seed}")
        for _ in range(110):
            x = rng.normal(0.0, 1.0, size=10)
            ag.settle(ag.predict(x), float(rng.normal(0.0, 1.0)))
        if ag.graph.active_nodes("y"):
            fp += 1
        idle_probs.append(ag.scheduler.action_probs("y")["idle"])
    return {
        "false_promotions": f"{fp}/{seeds}",
        "mean_idle_prob": round(float(np.mean(idle_probs)), 3),
    }


def _run_e2_sparse_64d(seeds=(0, 1, 2)) -> Dict[str, Any]:
    maes, solved = [], 0
    for seed in seeds:
        rng = np.random.default_rng(200 + seed)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(64)], ("y",), seed=seed, stream=f"v4_e2_{seed}")
        tail = []
        for t in range(150):
            x = rng.uniform(-1.5, 1.5, size=64)
            y = float(x[7] * x[41])
            rep = ag.settle(ag.predict(x), y)
            if t >= 120:
                tail.append(rep["formal_errs"]["y"])
        m = float(np.mean(tail))
        maes.append(m)
        if m < 0.05:
            solved += 1
    return {"mean_mae": round(float(np.mean(maes)), 4), "solved": f"{solved}/{len(seeds)}"}


def _run_e3_branch_and_multilayer(seeds=(0, 1, 2)) -> Dict[str, Any]:
    br_maes, br_solved = [], 0
    ml_maes, ml_reused = [], 0
    for seed in seeds:
        # Part A: Conditional branch y = (x0 < 0 ? x1^2 : -|x1|) in 6D
        rng = np.random.default_rng(300 + seed)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), seed=seed, stream=f"v4_e3a_{seed}")
        tail = []
        for t in range(140):
            x = rng.uniform(-2.0, 2.0, size=6)
            y = float(x[1] ** 2) if x[0] < 0.0 else float(-abs(x[1]))
            rep = ag.settle(ag.predict(x), y)
            if t >= 110:
                tail.append(rep["formal_errs"]["y"])
        m = float(np.mean(tail))
        br_maes.append(m)
        if m < 0.05:
            br_solved += 1

        # Part B: Multi-layer concept stacking inside ONE graph:
        # Phase 1: port y0 learns x0*x1 -> n0; Phase 2: port y1 learns sq(x0*x1) + x3 by wiring n0!
        rng2 = np.random.default_rng(350 + seed)
        ag2 = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(6)],
            ("y0", "y1"),
            seed=seed,
            stream=f"v4_e3b_{seed}",
        )
        for _ in range(70):
            x = rng2.uniform(-1.5, 1.5, size=6)
            ag2.settle(ag2.predict(x), {"y0": float(x[0] * x[1])})
        p0_nodes = set(ag2.graph.active_nodes("y0").keys())
        tail2 = []
        for t in range(100):
            x = rng2.uniform(-1.5, 1.5, size=6)
            y0 = float(x[0] * x[1])
            y1 = float(y0 ** 2 + x[3])
            rep2 = ag2.settle(ag2.predict(x), {"y0": y0, "y1": y1})
            if t >= 75:
                tail2.append(rep2["formal_errs"]["y1"])
        ml_maes.append(float(np.mean(tail2)))
        reused = any(
            any(d in p0_nodes for d in nd.deps)
            for nd in ag2.graph.active_nodes("y1").values()
        )
        if reused:
            ml_reused += 1

    return {
        "branch_mae": round(float(np.mean(br_maes)), 4),
        "branch_solved": f"{br_solved}/{len(seeds)}",
        "multilayer_p2_mae": round(float(np.mean(ml_maes)), 4),
        "multilayer_reused": f"{ml_reused}/{len(seeds)}",
    }


def _run_e4_stateful_zero_templates(seeds=(0, 1, 2)) -> Dict[str, Any]:
    results: Dict[str, Any] = {}

    # S1: 6D additive accumulator y_t = y_{t-1} + x1
    maes, solved = [], 0
    for seed in seeds:
        rng = np.random.default_rng(410 + seed)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), seed=seed, stream=f"v4_s1_{seed}")
        state, tail = 0.0, []
        for t in range(120):
            x = rng.uniform(-1.0, 1.0, size=6)
            state += float(x[1])
            rep = ag.settle(ag.predict(x), state)
            if t >= 95:
                tail.append(rep["formal_errs"]["y"])
        m = float(np.mean(tail))
        maes.append(m)
        if m < 0.05:
            solved += 1
    results["S1_accum"] = {"mae": round(float(np.mean(maes)), 4), "solved": f"{solved}/{len(seeds)}"}

    # S2: 5D nonlinear bias drift y_t = x0*x1 + bias_t (jumps every 25 steps)
    maes, solved = [], 0
    for seed in seeds:
        rng = np.random.default_rng(420 + seed)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(5)], ("y",), seed=seed, stream=f"v4_s2_{seed}")
        bias, tail = 1.0, []
        for t in range(160):
            if t > 0 and t % 25 == 0:
                bias = float(rng.uniform(-4.0, 4.0))
            x = rng.uniform(-1.5, 1.5, size=5)
            y = float(x[0] * x[1] + bias)
            rep = ag.settle(ag.predict(x), y)
            if t >= 120 and (t % 25 != 0):
                tail.append(rep["formal_errs"]["y"])
        m = float(np.mean(tail))
        maes.append(m)
        if m < 0.05:
            solved += 1
    results["S2_bias_drift"] = {"mae": round(float(np.mean(maes)), 4), "solved": f"{solved}/{len(seeds)}"}

    # S3: 4D multiplicative scale drift y_t = k_t * x0 (with x0==0 traps!)
    maes, solved = [], 0
    for seed in seeds:
        rng = np.random.default_rng(430 + seed)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(4)], ("y",), seed=seed, stream=f"v4_s3_{seed}")
        scale, tail = 2.5, []
        for t in range(130):
            if t > 0 and t % 30 == 0:
                scale = -2.0 if scale > 0 else 3.0
            x = rng.uniform(-1.5, 1.5, size=4)
            if t % 17 == 10:
                x[0] = 0.0
            y = float(scale * x[0])
            rep = ag.settle(ag.predict(x), y)
            if t >= 95 and (t % 30 != 0):
                tail.append(rep["formal_errs"]["y"])
        m = float(np.mean(tail))
        maes.append(m)
        if m < 0.05:
            solved += 1
    results["S3_scale_drift"] = {"mae": round(float(np.mean(maes)), 4), "solved": f"{solved}/{len(seeds)}"}

    # S4: 4D linear ramp/momentum s_t = s_{t-1} + 0.75, y_t = s_t + x0
    maes, solved = [], 0
    for seed in seeds:
        rng = np.random.default_rng(440 + seed)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(4)], ("y",), seed=seed, stream=f"v4_s4_{seed}")
        s, tail = 0.0, []
        for t in range(120):
            s += 0.75
            x = rng.uniform(-1.0, 1.0, size=4)
            y = float(s + x[0])
            rep = ag.settle(ag.predict(x), y)
            if t >= 95:
                tail.append(rep["formal_errs"]["y"])
        m = float(np.mean(tail))
        maes.append(m)
        if m < 0.05:
            solved += 1
    results["S4_momentum"] = {"mae": round(float(np.mean(maes)), 4), "solved": f"{solved}/{len(seeds)}"}

    # S5: 60 steps pure noise -> 100 steps accumulator self-unlock
    maes, solved = [], 0
    for seed in seeds:
        rng = np.random.default_rng(450 + seed)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(5)], ("y",), seed=seed, stream=f"v4_s5_{seed}")
        state, tail = 0.0, []
        for t in range(160):
            x = rng.uniform(-1.0, 1.0, size=5)
            if t < 60:
                y = float(rng.normal(0.0, 1.0))
            else:
                state += float(x[2])
                y = state
            rep = ag.settle(ag.predict(x), y)
            if t >= 135:
                tail.append(rep["formal_errs"]["y"])
        m = float(np.mean(tail))
        maes.append(m)
        if m < 0.05:
            solved += 1
    results["S5_noise_to_accum"] = {"mae": round(float(np.mean(maes)), 4), "solved": f"{solved}/{len(seeds)}"}
    return results


def _run_e5_cross_head_royalty(seeds=(0, 1, 2)) -> Dict[str, Any]:
    shared_cnt, royalty_sum, pain_maes = 0, 0.0, []
    for seed in seeds:
        rng = np.random.default_rng(500 + seed)
        ag = UnifiedSelfGrowingAgent(
            ["s0", "s1", "s2", "a"],
            ("dx0", "pain"),
            seed=seed,
            stream=f"v4_e5_{seed}",
        )
        tail_p = []
        for t in range(150):
            s0, s1, s2 = rng.uniform(-1.5, 1.5, size=3)
            a = float(rng.choice([-1.0, 1.0]))
            dx0 = float(0.6 * s0 * a)
            pain = float((0.6 * s0 * a) ** 2 + 0.5 * s2)
            # First 60 steps settle dx0 alone so dx0 grows first, then settle both!
            tmap = {"dx0": dx0} if t < 50 else {"dx0": dx0, "pain": pain}
            rep = ag.settle(ag.predict([s0, s1, s2, a]), tmap)
            if t >= 120 and "pain" in rep["formal_errs"]:
                tail_p.append(rep["formal_errs"]["pain"])
        dx0_ids = set(ag.graph.active_nodes("dx0").keys())
        pain_nodes = ag.graph.active_nodes("pain").values()
        if any(any(d in dx0_ids for d in nd.deps) for nd in pain_nodes):
            shared_cnt += 1
        royalty_sum += sum(ag.graph.nodes[nid].royalty_gain for nid in dx0_ids)
        pain_maes.append(float(np.mean(tail_p)))
    return {
        "pain_mae": round(float(np.mean(pain_maes)), 4),
        "cross_head_shared": f"{shared_cnt}/{len(seeds)}",
        "mean_upstream_royalty": round(royalty_sum / len(seeds), 3),
    }


class _PolarityFlipWorld:
    """Nonlinear quadratic-polarity control world with optional mid-life polarity inversion."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(2, dtype=np.float64)
        self._ep = 0
        self.polarity = 1.0

    def reset(self) -> np.ndarray:
        x0 = float(self.rng.uniform(-0.85, 0.85))
        mag = float(self.rng.uniform(0.0, 0.4)) if (self._ep % 2 == 0) else float(self.rng.uniform(1.35, 1.55))
        self._ep += 1
        x1 = float(self.rng.choice([-1.0, 1.0]) * mag)
        self.state = np.array([x0, x1], dtype=np.float64)
        return self.state.copy()

    def step(self, action: int):
        u = 1.0 if int(action) == 1 else -1.0
        x0, x1 = float(self.state[0]), float(self.state[1])
        x0_next = x0 + 0.12 * np.sign(x0 + 1e-6) + self.polarity * 0.45 * u * (1.0 - x1 * x1)
        self.state = np.array([x0_next, x1], dtype=np.float64)
        failed = abs(x0_next) > 2.0
        return self.state.copy(), Signal(dopamine=0.0 if failed else 1.0, pain=1.0 if failed else 0.0), failed


def _run_e6_unified_control_and_reflex(seeds=(0, 1, 2)) -> Dict[str, Any]:
    pre_steps, s1_ratios, post_flip_s2_reclaims, post_flip_steps = [], [], 0, []
    for seed in seeds:
        env = _PolarityFlipWorld(seed=600 + seed)
        ag = UnifiedControlAgent(
            obs_dim=2,
            action_space=(0, 1),
            config=UnifiedControlConfig(horizon=2, cold_start_steps=40, seed=seed),
            stream=f"v4_e6_{seed}",
        )
        for _ in range(35):
            ag.run_episode(env, max_steps=120, train=True)
        eval_pre = [ag.run_episode(env, max_steps=120, train=False) for _ in range(8)]
        pre_steps.append(float(np.mean([r["steps"] for r in eval_pre])))
        tot_s1 = sum(r["system1_steps"] for r in eval_pre)
        tot_s2 = sum(r["system2_steps"] for r in eval_pre)
        s1_ratios.append(tot_s1 / max(tot_s1 + tot_s2, 1))

        # Mid-life physics polarity flip: check if System-2 automatically reclaims control and adapts!
        env.polarity = -1.0
        flip_s2_before = ag.system2_steps
        for _ in range(20):
            ag.run_episode(env, max_steps=120, train=True)
        if ag.system2_steps > flip_s2_before + 10:
            post_flip_s2_reclaims += 1
        eval_post = [ag.run_episode(env, max_steps=120, train=False) for _ in range(8)]
        post_flip_steps.append(float(np.mean([r["steps"] for r in eval_post])))

    return {
        "pre_flip_mean_steps": round(float(np.mean(pre_steps)), 1),
        "system1_takeover_ratio": round(float(np.mean(s1_ratios)), 3),
        "post_flip_s2_reclaimed": f"{post_flip_s2_reclaims}/{len(seeds)}",
        "post_flip_mean_steps": round(float(np.mean(post_flip_steps)), 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== v4.0 Minimal Unified Substrate Emergence Benchmark (E1-E6) ===")
    e1 = _run_e1_pure_noise()
    print("  [E1 Noise+Idle   ]", e1)
    e2 = _run_e2_sparse_64d()
    print("  [E2 Sparse 64D   ]", e2)
    e3 = _run_e3_branch_and_multilayer()
    print("  [E3 Branch+Stack ]", e3)
    e4 = _run_e4_stateful_zero_templates()
    print("  [E4 Stateful 0Tmp]", e4)
    e5 = _run_e5_cross_head_royalty()
    print("  [E5 Cross-Head   ]", e5)
    e6 = _run_e6_unified_control_and_reflex()
    print("  [E6 Control+S1/S2]", e6)

    out = {"E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6, "elapsed_s": round(time.perf_counter() - t0, 2)}
    out_path = Path(__file__).resolve().parents[2] / "results" / "self_growing" / "v4_0_unified_emergence.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
