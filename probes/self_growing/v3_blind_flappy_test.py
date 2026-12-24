"""Blind Zero-Shot Real-Task Test: Unmodified v3.7 SelfGrowingControlAgent on Flappy Bird!

Flappy Bird has NEVER been seen or tuned for by v3:
  - 6 anonymous coordinates x0..x5 (height, velocity, pipe dx/dy, next pipe dx/dy)
  - Binary action (coast vs flap), death on pipe edge / ceiling / floor
  - Compares Random vs Linear Baseline (enable_growth=False) vs v3.7 Self-Growing (enable_growth=True)
    on survival frames (cap=500) AND pipes passed across 3 seeds x 10 held-out eval episodes!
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
from core.legacy.env.flappy import Flappy  # noqa: E402
from core.self_growing import ControlConfig, SelfGrowingControlAgent  # noqa: E402

OUT_JSON = ROOT / "results" / "self_growing" / "v3_blind_flappy_test.json"


def eval_mode(mode: str, *, seeds=(0, 1, 2), train_eps: int = 60, eval_eps: int = 10, cap: int = 500) -> Dict[str, Any]:
    steps_all: List[int] = []
    pipes_all: List[int] = []
    exprs_found: List[str] = []

    for s in seeds:
        raw_env = Flappy(seed=s, max_t=cap)
        env = connect_world(raw_env)
        obs0 = np.asarray(env.reset(), dtype=np.float64).reshape(-1)
        if mode == "random":
            rng = np.random.default_rng(s)
            for _ in range(eval_eps):
                env.reset()
                st = 0
                for _ in range(cap):
                    _, _, done = env.step(int(rng.integers(0, 2)))
                    st += 1
                    if done:
                        break
                steps_all.append(st)
                pipes_all.append(int(raw_env.passed))
            continue

        enable_growth = (mode == "v3_7_self_growing")
        agent = SelfGrowingControlAgent(
            obs_dim=len(obs0),
            action_space=(0, 1),
            config=ControlConfig(horizon=5, lag=0, enable_growth=enable_growth, max_rollout_seqs=32, seed=s),
            stream=f"flappy_{mode}_{s}",
        )
        for _ in range(train_eps):
            agent.run_episode(env, max_steps=cap, train=True)
        for _ in range(eval_eps):
            out = agent.run_episode(env, max_steps=cap, train=False)
            steps_all.append(int(out["steps"]))
            pipes_all.append(int(raw_env.passed))
        if enable_growth:
            active = [be.expr.format() for be in agent.risk_engine.store.active_exprs().values()]
            if active:
                exprs_found.append(f"seed{s}: {active[0]}")

    return {
        "mode": mode,
        "mean_steps": round(float(np.mean(steps_all)), 1),
        "max_steps": int(max(steps_all)),
        "mean_pipes": round(float(np.mean(pipes_all)), 2),
        "max_pipes": int(max(pipes_all)),
        "discovered_hazard_exprs": exprs_found,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Blind Zero-Shot Test on Flappy Bird (cap=500, 3 seeds x 10 eval eps, ZERO Flappy code!) ===", flush=True)
    results = {}
    for mode in ("random", "baseline_linear", "v3_7_self_growing"):
        r = eval_mode(mode)
        results[mode] = r
        print(
            f"  [{mode:18s}] mean_steps={r['mean_steps']:5.1f} (max={r['max_steps']:3d}) | "
            f"mean_pipes={r['mean_pipes']:4.2f} (max={r['max_pipes']:2d}) | exprs={r['discovered_hazard_exprs']}",
            flush=True,
        )
    summary = {"elapsed_sec": round(time.perf_counter() - t0, 1), "flappy": results}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
