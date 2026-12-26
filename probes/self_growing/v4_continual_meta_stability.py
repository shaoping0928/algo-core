"""Long-horizon cyclic continual meta-learning stability probe (3 cycles x 6 stages = 18 stages).

Evaluates whether ONE persistent ``MetaControlAgent`` (with second-order steady-state surprise-gating
and 4-quadrant coverage retention) converges toward a stable, self-protecting learning system across
repeated cycles of:
  1. ``novel_shift``       : new learnable formula (100 steps)
  2. ``familiar_converged``: continuing the same formula on the same agent (100 steps)
  3. ``pure_noise``        : unlearnable white noise (100 steps, same agent)
  4. ``deep_formula``      : compositional depth-4 formula (160 steps)
  5. ``tail_shock``        : rare high-magnitude shock exceptions (120 steps)
  6. ``trap_control``      : closed-loop TrapAvoidanceWorld (30 eps)
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Tuple

for _env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing.v4 import (
    SelfPlasticityConfig,
    UnifiedControlAgent,
    UnifiedControlConfig,
    UnifiedSelfGrowingAgent,
    audit_meta_rules,
)
from core.self_growing.v4.metacontrol import _meta_frame_quadrant
from probes.self_growing.v4_2_hardening_and_control import TrapAvoidanceWorld


def _shift_y(cycle: int, x: np.ndarray) -> float:
    if cycle == 1:
        return float(x[0] * x[1] + 0.7 * x[2])
    if cycle == 2:
        return float(x[3] ** 2 - 0.8 * x[4] + 0.5 * x[0])
    return float(x[1] * x[5] - 0.9 * x[2] + 0.4 * x[3])


def _frozen_mae(ag: UnifiedSelfGrowingAgent, xs: np.ndarray, ys: np.ndarray) -> float:
    clone = copy.deepcopy(ag)
    errs = []
    for x, y in zip(xs, ys):
        fr = clone.predict(x)
        errs.append(abs(float(y) - float(fr.formal_preds["y"])))
        clone.settle(fr, float(y), allow_edits=False)
    return float(mean(errs))


def _run_seed(seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 1000)
    boot = UnifiedSelfGrowingAgent(
        ["x0"],
        ("y",),
        enable_self_meta=True,
        plasticity_config=SelfPlasticityConfig(steady_state_gate=True, seed=seed),
        seed=seed,
    )
    assert boot.plasticity_ctrl is not None
    shared_meta = boot.plasticity_ctrl.meta

    cycles_out: List[Dict[str, Any]] = []
    for cycle in (1, 2, 3):
        # Stage 1-3: nonstationary stream agent (novel -> familiar -> pure_noise)
        ag_stream = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(6)],
            ("y",),
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(steady_state_gate=True, seed=seed + cycle * 17),
            shared_meta=shared_meta,
            seed=seed + cycle * 17,
            stream=f"cm_stream_{seed}_{cycle}",
        )
        ctrl_s = ag_stream.plasticity_ctrl
        assert ctrl_s is not None

        def _snap_fracs() -> Tuple[int, int, int]:
            return ctrl_s.idle_steps, ctrl_s.local_steps, ctrl_s.deep_steps

        def _delta_idle(prev: Tuple[int, int, int]) -> float:
            di = ctrl_s.idle_steps - prev[0]
            dl = ctrl_s.local_steps - prev[1]
            dd = ctrl_s.deep_steps - prev[2]
            return round(di / max(di + dl + dd, 1), 3)

        p0 = _snap_fracs()
        errs_nov = []
        for _ in range(100):
            x = rng.uniform(-1.0, 1.0, size=6)
            rep = ag_stream.settle(ag_stream.predict(x), _shift_y(cycle, x))
            errs_nov.append(rep["formal_errs"]["y"])
        idle_nov = _delta_idle(p0)

        p1 = _snap_fracs()
        errs_fam = []
        for _ in range(100):
            x = rng.uniform(-1.0, 1.0, size=6)
            rep = ag_stream.settle(ag_stream.predict(x), _shift_y(cycle, x))
            errs_fam.append(rep["formal_errs"]["y"])
        idle_fam = _delta_idle(p1)

        p2 = _snap_fracs()
        for _ in range(100):
            x = rng.uniform(-1.0, 1.0, size=6)
            ag_stream.settle(ag_stream.predict(x), float(rng.normal(0.0, 1.0)))
        idle_noise = _delta_idle(p2)
        noise_active = len(ag_stream.graph.active_nodes("y")) + len(ag_stream.graph.memory.active_policies("y"))

        # Stage 4: deep_formula with permuted dims per cycle
        perm = np.roll(np.arange(6), cycle - 1)
        ag_deep = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(6)],
            ("y",),
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(steady_state_gate=True, seed=seed + 100 + cycle),
            shared_meta=shared_meta,
            seed=seed + 100 + cycle,
            stream=f"cm_deep_{seed}_{cycle}",
        )
        for _ in range(160):
            x = rng.uniform(-1.4, 1.4, size=6)
            xp = x[perm]
            y = float(((xp[0] * xp[1]) ** 2 + xp[3]) * xp[2] + xp[4])
            ag_deep.settle(ag_deep.predict(x), y)
        xe = rng.uniform(-1.4, 1.4, size=(48, 6))
        ye = np.array([((r[perm][0] * r[perm][1]) ** 2 + r[perm][3]) * r[perm][2] + r[perm][4] for r in xe])
        deep_mae = _frozen_mae(ag_deep, xe, ye)

        # Stage 5: rare tail-shock task
        ag_tail = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(4)],
            ("y",),
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(steady_state_gate=True, seed=seed + 200 + cycle),
            shared_meta=shared_meta,
            seed=seed + 200 + cycle,
            stream=f"cm_tail_{seed}_{cycle}",
        )
        tail_errs = []
        for _ in range(120):
            x = rng.uniform(-1.2, 1.2, size=4)
            y = float(0.8 * x[0] - 0.5 * x[1] + (3.0 if x[2] > 0.95 else 0.0))
            rep = ag_tail.settle(ag_tail.predict(x), y)
            if x[2] > 0.95:
                tail_errs.append(rep["formal_errs"]["y"])

        # Stage 6: TrapAvoidanceWorld closed-loop control (30 eps)
        env = TrapAvoidanceWorld(seed=1100 + seed * 10 + cycle)
        ag_ctrl = UnifiedControlAgent(
            obs_dim=2,
            action_space=(0, 1, 2, 3),
            config=UnifiedControlConfig(
                horizon=2,
                cold_start_steps=60,
                memory_max_slots=48,
                max_rollout_seqs=16,
                enable_self_meta=True,
                seed=seed + cycle,
            ),
            stream=f"cm_trap_{seed}_{cycle}",
            shared_meta=shared_meta,
        )
        for _ in range(30):
            ag_ctrl.run_episode(env, max_steps=80, train=True)
        eval_clone = copy.deepcopy(ag_ctrl)
        st_eval, pn_eval = [], []
        for k in range(6):
            out = eval_clone.run_episode(TrapAvoidanceWorld(seed=9300 + seed * 30 + cycle * 6 + k), max_steps=80, train=False)
            st_eval.append(int(out["steps"]))
            pn_eval.append(float(out["pain"]))

        quads = dict(Counter(_meta_frame_quadrant(f) for f in shared_meta.meta_agent.graph.history if "meta_voc" in f.targets))
        health = audit_meta_rules(shared_meta)
        rules = shared_meta.active_meta_rules()
        cycles_out.append(
            {
                "cycle": cycle,
                "novel_tail_mae": round(float(mean(errs_nov[-30:])), 4),
                "familiar_tail_mae": round(float(mean(errs_fam[-30:])), 4),
                "idle_novel": idle_nov,
                "idle_familiar": idle_fam,
                "idle_noise": idle_noise,
                "noise_active": noise_active,
                "deep_mae": round(deep_mae, 4),
                "tail_shock_mae": round(float(mean(tail_errs)), 4) if tail_errs else 0.0,
                "trap_steps": round(float(mean(st_eval)), 1),
                "trap_pain": round(float(mean(pn_eval)), 3),
                "meta_rules": [(r["status"], r["expr"], r["live_uses"]) for r in rules],
                "health": health,
                "quadrant_counts": quads,
                "meta_pos": shared_meta.pos_count,
                "meta_neg": shared_meta.neg_count,
                "meta_steady": shared_meta._in_steady_state,
                "meta_edits_suppressed": shared_meta.meta_edits_suppressed,
                "meta_edits_woken": shared_meta.meta_edits_woken,
            }
        )

    return {"seed": seed, "cycles": cycles_out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "results/self_growing/v4_continual_meta_stability.json")
    args = parser.parse_args()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_run_seed, (0, 1, 2)))

    print("=== Long-Horizon Cyclic Continual Meta-Learning Stability (3 cycles x 6 stages = 18 stages/seed) ===")
    for cyc in (1, 2, 3):
        crows = [r["cycles"][cyc - 1] for r in rows]
        h_sign = sum(1 for c in crows if c["health"].get("healthy_sign"))
        h_4q = sum(1 for c in crows if c["health"].get("healthy_4quad"))
        sup = round(mean(c["meta_edits_suppressed"] for c in crows), 1)
        woke = round(mean(c["meta_edits_woken"] for c in crows), 1)
        fam_mae = round(mean(c["familiar_tail_mae"] for c in crows), 4)
        deep_mae = round(mean(c["deep_mae"] for c in crows), 4)
        trap_st = round(mean(c["trap_steps"] for c in crows), 1)
        print(
            f"\n[Cycle {cyc}] fam_MAE={fam_mae} deep_MAE={deep_mae} trap_steps={trap_st} "
            f"| idle(nov={round(mean(c['idle_novel'] for c in crows), 3)}, fam={round(mean(c['idle_familiar'] for c in crows), 3)}, noise={round(mean(c['idle_noise'] for c in crows), 3)}) "
            f"| healthy_sign={h_sign}/3 healthy_4quad={h_4q}/3 | suppressed={sup} woken={woke}"
        )
        for r in rows:
            c = r["cycles"][cyc - 1]
            h = c["health"]
            print(
                f"  seed={r['seed']} steady={c['meta_steady']} sup={c['meta_edits_suppressed']} woke={c['meta_edits_woken']} "
                f"quads={c['quadrant_counts']} voc=({h.get('voc_familiar')}, {h.get('voc_novel')}, {h.get('voc_tail')}, {h.get('voc_noise')}) "
                f"4q={h.get('healthy_4quad')} | {c['meta_rules']}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": rows}, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved continual stability report to {args.output}")


if __name__ == "__main__":
    main()
