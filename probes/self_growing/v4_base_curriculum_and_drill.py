"""Stage 1 foundational LearningCore curriculum + Stage 2 3-line progressive drill (v4.7).

Workflow validated:
  Stage 1 (Train ONE general-purpose LearningCore -> save -> load):
    - Cycle 1 (continual multi-regime stream, 6D):
        poly(140) -> abs_diff(180) -> piecewise(200) -> drift(160) -> noise(120)
    - Cycle 2 (fresh-agent task onsets & revisits sharing the same LearningCore):
        poly(100) -> abs_diff(100) -> noise(120) -> poly(80)
    - Closed-loop control warmup:
        DelayedPendulum(seed=0, lag=1, cap=200), obs_dim=3, actions=(0, 1, 2), 15 train episodes
    -> Saves to ``results/self_growing/base_learning_core.json`` and reloads via ``LearningCore.load(...)``.

  Stage 2 (Parallelized 3-line progressive drill across seeds 10, 11):
    Lines:
      - ``cold``        : learning_core=None per drill (no shared base, no cross-drill evolution)
      - ``static_base`` : fresh clone of loaded base_core per drill (isolates pure Stage 1 transfer)
      - ``evolving``    : ONE clone of loaded base_core carried sequentially through all 5 drills
    Drills:
      1. Unseen 8D abs_diff_lin (120 steps): 2.1 * abs(x5 - x2) - 0.8 * x7
      2. Unseen 3-task interleaved onehot_ctx (450 steps + frozen eval)
      3. Unseen DelayedCartPole(lag=2, cap=500): 25 train + 5 eval episodes
      4. Unseen blind Flappy(max_t=400): 25 train + 5 eval episodes
      5. Audit: 8D pure_noise(120 steps) -> revisit 8D abs_diff(seed+100, 120 steps) -> audit_meta_rules
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

for _env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch import connect_world
from core.legacy.env.cartpole_env import DelayedCartPole
from core.legacy.env.flappy import Flappy
from core.legacy.env.pendulum_env import DelayedPendulum
from core.self_growing.v4 import (
    LearningCore,
    SelfPlasticityConfig,
    UnifiedControlAgent,
    UnifiedControlConfig,
    UnifiedSelfGrowingAgent,
    audit_meta_rules,
)
from probes.self_growing.v4_multitask_single_system import (
    _encode_sample,
    _frozen_task_maes,
    _input_names,
)

BASE_CORE_PATH = ROOT / "results/self_growing/base_learning_core.json"
REPORT_PATH = ROOT / "results/self_growing/v4_base_curriculum_and_drill.json"


def _step_6d_sample(kind: str, t: int, rng: np.random.Generator, drift_state: List[float]) -> Tuple[np.ndarray, float]:
    if kind == "noise":
        x = rng.normal(0.0, 1.0, size=6)
        return x, float(rng.normal(0.0, 1.0))
    x = rng.uniform(-1.3, 1.3, size=6)
    if kind == "poly":
        y = float(1.4 * x[0] - 0.9 * x[1] + 0.8 * (x[2] ** 2))
    elif kind == "abs_diff":
        y = float(1.8 * abs(x[0] - x[3]) - 0.6 * x[2])
    elif kind == "piecewise":
        y = float(1.5 * x[0] * x[1]) if x[4] < 0.0 else float(-1.2 * x[3] + 0.7 * x[5])
    elif kind == "drift":
        if t > 0 and t % 35 == 0:
            drift_state[0] = float(rng.uniform(-3.0, 3.0))
        y = float(1.2 * x[0] * x[2] + drift_state[0])
    elif kind == "rare_exception":
        y = float(1.2 * x[0] - 0.7 * x[1] + (3.5 if (x[2] > 1.0 and x[3] > 0.8) else 0.0))
    else:
        raise ValueError(f"Unknown curriculum kind: {kind!r}")
    return x, y


def _record_cycle_snapshot(cycle_name: str, core: LearningCore, cycle_log: Optional[List[Dict[str, Any]]]) -> None:
    s = core.summary()
    snap = {
        "cycle": cycle_name,
        "tasks_trained": s["tasks_trained"],
        "meta_health": s["meta_health"],
        "meta_rules_count": len(s["meta_rules"]),
        "meta_rules": s["meta_rules"],
        "strategy_pulls": s["strategy_pulls"],
        "strategy_rules": s["strategy_rules"],
        "top_motifs": s["top_motifs"][:6],
    }
    print(
        f"[Stage 1 {cycle_name}] tasks={s['tasks_trained']} health={s['meta_health']} "
        f"strat_pulls={s['strategy_pulls']} strat_rules={list(s['strategy_rules'].keys())}",
        flush=True,
    )
    if cycle_log is not None:
        cycle_log.append(snap)


def train_base_learning_core(
    seed: int = 0,
    cycle_log: Optional[List[Dict[str, Any]]] = None,
) -> LearningCore:
    """Grow a foundational LearningCore across 3 multi-domain cycles (streams + exceptions + control)."""
    core = LearningCore()
    rng = np.random.default_rng(2026 + seed)
    in_names = [f"x{i}" for i in range(6)]

    # Cycle 1: continual multi-regime stream + DelayedPendulum warmup
    ag_c1 = UnifiedSelfGrowingAgent(
        in_names,
        ("y",),
        max_history=180,
        enable_self_meta=True,
        plasticity_config=SelfPlasticityConfig(seed=seed),
        seed=seed,
        learning_core=core,
        stream="base_cycle1",
    )
    cycle1 = [
        ("poly", 160),
        ("abs_diff", 180),
        ("piecewise", 200),
        ("rare_exception", 200),
        ("drift", 180),
        ("noise", 180),
    ]
    drift_state = [1.0]
    for kind, steps in cycle1:
        for t in range(steps):
            x, y = _step_6d_sample(kind, t, rng, drift_state)
            ag_c1.settle(ag_c1.predict(x), y)
        core.tasks_trained += 1

    pend1_env = connect_world(DelayedPendulum(seed=seed, lag=1, cap=200))
    pend1_ag = UnifiedControlAgent(
        obs_dim=3,
        action_space=(0, 1, 2),
        config=UnifiedControlConfig(
            horizon=5,
            lag=1,
            max_rollout_seqs=27,
            cold_start_steps=40,
            enable_self_meta=True,
            seed=seed,
        ),
        stream="base_pendulum_c1",
        learning_core=core,
    )
    pend1_steps = [int(pend1_ag.run_episode(pend1_env, max_steps=200, train=True)["steps"]) for _ in range(15)]
    core.tasks_trained += 1
    print(
        f"[Stage 1 c1 Pendulum] mean_steps={mean(pend1_steps):.1f} last5={mean(pend1_steps[-5:]):.1f}",
        flush=True,
    )
    _record_cycle_snapshot("cycle_1", core, cycle_log)

    # Cycle 2: fresh-onset diverse tasks including rare_exception & noise
    cycle2 = [
        ("poly", 160),
        ("abs_diff", 160),
        ("drift", 180),
        ("piecewise", 200),
        ("rare_exception", 180),
        ("noise", 180),
    ]
    for idx, (kind, steps) in enumerate(cycle2):
        ag_c2 = UnifiedSelfGrowingAgent(
            in_names,
            ("y",),
            max_history=180,
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(seed=seed + 100 + idx),
            seed=seed + 100 + idx,
            learning_core=core,
            stream=f"base_cycle2_{idx}_{kind}",
        )
        drift_c2 = [0.5]
        for t in range(steps):
            x, y = _step_6d_sample(kind, t, rng, drift_c2)
            ag_c2.settle(ag_c2.predict(x), y)
        core.tasks_trained += 1
    _record_cycle_snapshot("cycle_2", core, cycle_log)

    # Cycle 3: DelayedPendulum (seed=1) + fresh-onset consolidation across regimes
    pend3_env = connect_world(DelayedPendulum(seed=seed + 1, lag=1, cap=200))
    pend3_ag = UnifiedControlAgent(
        obs_dim=3,
        action_space=(0, 1, 2),
        config=UnifiedControlConfig(
            horizon=5,
            lag=1,
            max_rollout_seqs=27,
            cold_start_steps=40,
            enable_self_meta=True,
            seed=seed + 1,
        ),
        stream="base_pendulum_c3",
        learning_core=core,
    )
    pend3_steps = [int(pend3_ag.run_episode(pend3_env, max_steps=200, train=True)["steps"]) for _ in range(15)]
    core.tasks_trained += 1
    print(
        f"[Stage 1 c3 Pendulum] mean_steps={mean(pend3_steps):.1f} last5={mean(pend3_steps[-5:]):.1f}",
        flush=True,
    )

    cycle3 = [("poly", 160), ("abs_diff", 160), ("drift", 180), ("piecewise", 180), ("noise", 180)]
    for idx, (kind, steps) in enumerate(cycle3):
        ag_c3 = UnifiedSelfGrowingAgent(
            in_names,
            ("y",),
            max_history=180,
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(seed=seed + 200 + idx),
            seed=seed + 200 + idx,
            learning_core=core,
            stream=f"base_cycle3_{idx}_{kind}",
        )
        drift_c3 = [-0.8]
        for t in range(steps):
            x, y = _step_6d_sample(kind, t, rng, drift_c3)
            ag_c3.settle(ag_c3.predict(x), y)
        core.tasks_trained += 1
    _record_cycle_snapshot("cycle_3", core, cycle_log)
    return core


def _run_8d_stream(
    kind: str,
    seed: int,
    core: Optional[LearningCore],
    steps: int,
    tag: str,
) -> Tuple[Dict[str, Any], UnifiedSelfGrowingAgent]:
    rng = np.random.default_rng(4000 + seed if kind == "abs_diff_lin" else 7000 + seed)
    ag = UnifiedSelfGrowingAgent(
        [f"x{i}" for i in range(8)],
        ("y",),
        max_history=160,
        enable_self_meta=True,
        plasticity_config=SelfPlasticityConfig(seed=seed),
        seed=seed,
        learning_core=core,
        stream=tag,
    )
    errs: List[float] = []
    promoted = 0
    for _ in range(steps):
        if kind == "pure_noise":
            x = rng.normal(0.0, 1.0, size=8)
            y = float(rng.normal(0.0, 1.0))
        elif kind == "abs_diff_lin":
            x = rng.uniform(-1.3, 1.3, size=8)
            y = float(2.1 * abs(x[5] - x[2]) - 0.8 * x[7])
        else:
            raise ValueError(kind)
        rep = ag.settle(ag.predict(x), y)
        errs.append(float(rep["formal_errs"]["y"]))
        promoted += len(rep.get("promoted", ()))

    converged_step = None
    for idx in range(19, len(errs)):
        if float(mean(errs[idx - 9 : idx + 1])) < 0.15:
            converged_step = idx + 1
            break

    return (
        {
            "mid_mae": round(float(mean(errs[35:65])), 4) if len(errs) >= 65 else round(float(mean(errs)), 4),
            "tail_mae": round(float(mean(errs[-40:])), 4),
            "converged_step": converged_step,
            "promoted": promoted,
            "active": len(ag.graph.active_nodes("y")),
            "cost": round(float(ag.kernel.total_cost_spent), 3),
            "idle_frac": round(ag.plasticity_ctrl.summary()["idle_frac"], 3) if ag.plasticity_ctrl else 0.0,
        },
        ag,
    )


def _run_drill2_mix(seed: int, core: Optional[LearningCore], tag: str) -> Dict[str, Any]:
    enc = "onehot_ctx"
    in_names = _input_names(enc)
    rng = np.random.default_rng(500 + seed)
    eval_xs = np.random.default_rng(9999 + seed).uniform(-1.3, 1.3, size=(48, 6))
    ag = UnifiedSelfGrowingAgent(
        in_names,
        ("y",),
        max_history=240,
        enable_self_meta=True,
        plasticity_config=SelfPlasticityConfig(seed=500 + seed),
        seed=500 + seed,
        learning_core=core,
        stream=tag,
    )
    for _ in range(450):
        tid = int(rng.integers(0, 3))
        vec, y = _encode_sample(rng.uniform(-1.3, 1.3, size=6), tid, enc)
        ag.settle(ag.predict(vec), y)
    maes = _frozen_task_maes(ag, enc, eval_xs)
    return {
        **maes,
        "cost": round(float(ag.kernel.total_cost_spent), 3),
        "idle_frac": round(ag.plasticity_ctrl.summary()["idle_frac"], 3) if ag.plasticity_ctrl else 0.0,
    }


def _run_drill3_cartpole(seed: int, core: Optional[LearningCore], tag: str) -> Dict[str, Any]:
    env = connect_world(DelayedCartPole(seed=seed, lag=2, cap=500))
    ag = UnifiedControlAgent(
        obs_dim=5,
        action_space=(0, 1),
        config=UnifiedControlConfig(
            horizon=7,
            lag=2,
            max_rollout_seqs=32,
            cold_start_steps=80,
            enable_self_meta=True,
            seed=seed,
        ),
        stream=tag,
        learning_core=core,
    )
    for _ in range(45):
        ag.run_episode(env, max_steps=500, train=True)
    # DelayedCartPole.reset() restarts its seeded RNG. Evaluate on five distinct
    # unseen starts shared by all arms instead of repeating the training start.
    eval_seeds = list(range(4000, 4005))
    eval_outs = [
        ag.run_episode(connect_world(DelayedCartPole(seed=s, lag=2, cap=500)), max_steps=500, train=False)
        for s in eval_seeds
    ]
    eval_steps = [int(o["steps"]) for o in eval_outs]
    s1 = sum(int(o.get("system1_steps", 0)) for o in eval_outs)
    s2 = sum(int(o.get("system2_steps", 0)) for o in eval_outs)
    return {
        "eval_mean_steps": round(float(mean(eval_steps)), 2),
        "eval_seeds": eval_seeds,
        "eval_steps": eval_steps,
        "eval_max_steps": int(max(eval_steps)),
        "s1_ratio": round(s1 / max(s1 + s2, 1), 3),
        "cost": round(float(ag.agent.kernel.total_cost_spent), 3),
    }


def _run_drill4_flappy(seed: int, core: Optional[LearningCore], tag: str) -> Dict[str, Any]:
    raw_env = Flappy(seed=seed, max_t=400)
    env = connect_world(raw_env)
    ag = UnifiedControlAgent(
        obs_dim=6,
        action_space=(0, 1),
        config=UnifiedControlConfig(
            horizon=5,
            lag=0,
            max_rollout_seqs=32,
            cold_start_steps=80,
            enable_self_meta=True,
            seed=seed,
        ),
        stream=tag,
        learning_core=core,
    )
    for _ in range(45):
        ag.run_episode(env, max_steps=400, train=True)
    eval_steps: List[int] = []
    eval_pipes: List[int] = []
    s1, s2 = 0, 0
    for _ in range(5):
        out = ag.run_episode(env, max_steps=400, train=False)
        eval_steps.append(int(out["steps"]))
        eval_pipes.append(int(raw_env.passed))
        s1 += int(out.get("system1_steps", 0))
        s2 += int(out.get("system2_steps", 0))
    return {
        "eval_mean_steps": round(float(mean(eval_steps)), 2),
        "eval_max_steps": int(max(eval_steps)),
        "eval_mean_pipes": round(float(mean(eval_pipes)), 2),
        "eval_max_pipes": int(max(eval_pipes)),
        "s1_ratio": round(s1 / max(s1 + s2, 1), 3),
        "cost": round(float(ag.agent.kernel.total_cost_spent), 3),
    }


def _run_worker(args: Tuple[str, int, str]) -> Dict[str, Any]:
    line, seed, base_core_path = args
    t0 = time.perf_counter()
    base_loaded = LearningCore.load(base_core_path) if line != "cold" else None
    evolving_core = base_loaded.clone(seed_offset=seed * 100) if (line == "evolving" and base_loaded is not None) else None

    def _pick_core(drill_idx: int) -> Optional[LearningCore]:
        if line == "cold":
            return None
        if line == "static_base":
            assert base_loaded is not None
            return base_loaded.clone(seed_offset=seed * 100 + drill_idx)
        return evolving_core

    d1_res, _ = _run_8d_stream("abs_diff_lin", seed, _pick_core(1), 120, f"{line}_d1_{seed}")
    if evolving_core is not None:
        evolving_core.tasks_trained += 1

    d2_res = _run_drill2_mix(seed, _pick_core(2), f"{line}_d2_{seed}")
    if evolving_core is not None:
        evolving_core.tasks_trained += 1

    d3_res = _run_drill3_cartpole(seed, _pick_core(3), f"{line}_d3_{seed}")
    if evolving_core is not None:
        evolving_core.tasks_trained += 1

    d4_res = _run_drill4_flappy(seed, _pick_core(4), f"{line}_d4_{seed}")
    if evolving_core is not None:
        evolving_core.tasks_trained += 1

    d5_core = _pick_core(5)
    noise_res, _ = _run_8d_stream("pure_noise", seed, d5_core, 120, f"{line}_d5_noise_{seed}")
    revisit_res, revisit_ag = _run_8d_stream("abs_diff_lin", seed + 100, d5_core, 120, f"{line}_d5_revisit_{seed}")
    if evolving_core is not None:
        evolving_core.tasks_trained += 2

    if evolving_core is not None:
        meta_health = audit_meta_rules(evolving_core.meta)
        core_summary: Optional[Dict[str, Any]] = evolving_core.summary()
    elif d5_core is not None:
        meta_health = audit_meta_rules(d5_core.meta)
        core_summary = d5_core.summary()
    else:
        ctrl = revisit_ag.plasticity_ctrl
        meta_health = audit_meta_rules(ctrl.meta) if ctrl is not None else {}
        core_summary = None

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[Worker done] line={line:11s} seed={seed} ({elapsed:.1f}s) | "
        f"d1_tail={d1_res['tail_mae']:.4f} d2_avg={d2_res['avg']:.4f} "
        f"d3_cp={d3_res['eval_mean_steps']:.1f} d4_fl={d4_res['eval_mean_steps']:.1f} "
        f"d5_noise_prom={noise_res['promoted']} d5_rev_tail={revisit_res['tail_mae']:.4f}",
        flush=True,
    )
    return {
        "line": line,
        "seed": seed,
        "elapsed_s": elapsed,
        "drill1_8d_abs_diff": d1_res,
        "drill2_3task_mix": d2_res,
        "drill3_cartpole": d3_res,
        "drill4_flappy": d4_res,
        "drill5_audit": {
            "pure_noise": noise_res,
            "revisit_8d_abs_diff": revisit_res,
            "meta_health": meta_health,
            "core_summary": core_summary,
        },
    }


def _agg(rows: List[Dict[str, Any]], key: str, metric: str) -> float:
    return round(float(mean(r[key][metric] for r in rows)), 4)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Stage 1: Growing Foundational LearningCore (3 Multi-Domain Cycles) ===", flush=True)
    cycle_snapshots: List[Dict[str, Any]] = []
    raw_core = train_base_learning_core(seed=0, cycle_log=cycle_snapshots)
    raw_core.save(BASE_CORE_PATH)
    loaded_core = LearningCore.load(BASE_CORE_PATH)
    base_summary = loaded_core.summary()

    print(f"Saved & reloaded base LearningCore -> {BASE_CORE_PATH}", flush=True)
    print(f"Meta Rules     : {base_summary['meta_rules']}", flush=True)
    print(f"Meta Health    : {base_summary['meta_health']}", flush=True)
    print(f"Strategy Pulls : {base_summary['strategy_pulls']}", flush=True)
    for act, st in base_summary["strategy"].items():
        print(
            f"  {act:16s} pulls={st['pulls']:2d} wins={st['wins']:2d} "
            f"rules={len(st.get('rules', []))} w={st['weights']}",
            flush=True,
        )
    if base_summary.get("strategy_rules"):
        print(f"Strategy Rules : {base_summary['strategy_rules']}", flush=True)
    print("Top Lifted Motifs:", flush=True)
    for m in base_summary["top_motifs"][:8]:
        print(
            f"  {m['id']} [{m.get('status', '?')}] (arity={m['arity']}, harvested={m['harvested']}, wins={m['wins']}): {m['expr']}",
            flush=True,
        )

    print("\n=== Stage 2: 3-Line Progressive Drill (cold vs static_base vs evolving, seeds 10, 11) ===", flush=True)
    lines = ("cold", "static_base", "evolving")
    seeds = (10, 11)
    jobs = [(line, s, str(BASE_CORE_PATH)) for line in lines for s in seeds]
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        worker_results = list(ex.map(_run_worker, jobs))

    by_line: Dict[str, List[Dict[str, Any]]] = {line: [r for r in worker_results if r["line"] == line] for line in lines}
    aggregate: Dict[str, Any] = {}
    for line in lines:
        rows = by_line[line]
        aggregate[line] = {
            "drill1_mid_mae": _agg(rows, "drill1_8d_abs_diff", "mid_mae"),
            "drill1_tail_mae": _agg(rows, "drill1_8d_abs_diff", "tail_mae"),
            "drill1_conv_steps": [r["drill1_8d_abs_diff"]["converged_step"] for r in rows],
            "drill1_cost": _agg(rows, "drill1_8d_abs_diff", "cost"),
            "drill2_avg_mae": _agg(rows, "drill2_3task_mix", "avg"),
            "drill2_t2_mae": _agg(rows, "drill2_3task_mix", "T2"),
            "drill2_cost": _agg(rows, "drill2_3task_mix", "cost"),
            "drill3_cp_eval_steps": _agg(rows, "drill3_cartpole", "eval_mean_steps"),
            "drill3_cp_cost": _agg(rows, "drill3_cartpole", "cost"),
            "drill4_fl_eval_steps": _agg(rows, "drill4_flappy", "eval_mean_steps"),
            "drill4_fl_eval_pipes": _agg(rows, "drill4_flappy", "eval_mean_pipes"),
            "drill4_fl_cost": _agg(rows, "drill4_flappy", "cost"),
            "drill5_noise_promoted": sum(int(r["drill5_audit"]["pure_noise"]["promoted"]) for r in rows),
            "drill5_revisit_mid_mae": round(float(mean(r["drill5_audit"]["revisit_8d_abs_diff"]["mid_mae"] for r in rows)), 4),
            "drill5_revisit_tail_mae": round(float(mean(r["drill5_audit"]["revisit_8d_abs_diff"]["tail_mae"] for r in rows)), 4),
            "drill5_revisit_conv_steps": [r["drill5_audit"]["revisit_8d_abs_diff"]["converged_step"] for r in rows],
        }

    print("\n=== Stage 2 Aggregate Comparison (mean across seeds 10, 11) ===", flush=True)
    for line in lines:
        a = aggregate[line]
        print(
            f"[{line:11s}] "
            f"D1(8D abs): mid={a['drill1_mid_mae']:.4f} tail={a['drill1_tail_mae']:.4f} conv={a['drill1_conv_steps']} | "
            f"D2(3mix): avg={a['drill2_avg_mae']:.4f} T2={a['drill2_t2_mae']:.4f} | "
            f"D3(CP): steps={a['drill3_cp_eval_steps']:.1f} | "
            f"D4(Flappy): steps={a['drill4_fl_eval_steps']:.1f} pipes={a['drill4_fl_eval_pipes']:.2f} | "
            f"D5(NoiseProm={a['drill5_noise_promoted']}, Revisit tail={a['drill5_revisit_tail_mae']:.4f} conv={a['drill5_revisit_conv_steps']})",
            flush=True,
        )

    payload = {
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "base_core_path": str(BASE_CORE_PATH),
        "stage1_cycle_progression": cycle_snapshots,
        "stage1_base_summary": base_summary,
        "stage2_aggregate": aggregate,
        "stage2_workers": worker_results,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved full report -> {REPORT_PATH} (total {payload['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
