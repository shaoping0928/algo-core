"""Cross-task progressive convergence benchmark under ONE uniform self-referential Tape meta-loop.

Compares ``fixed_default`` (``enable_self_meta=False``) vs
``self_meta`` (``enable_self_meta=True``, identical defaults across all 5 tasks)
on progressive checkpoints:
  1. ``deep_formula``: ladder-free B = ((a*b)^2 + d)*c + e (checkpoints 120/220/320)
  2. ``nonstationary_shift``: U_A -> fam_A -> noise -> U_B -> return_A (500 steps)
  3. ``delayed_cartpole``: DelayedCartPole(lag=2) (checkpoints 15/30/50 eps)
  4. ``blind_flappy``: Blind Flappy (checkpoints 25/55/90 eps)
  5. ``trap_world``: H3 TrapAvoidanceWorld (checkpoints 20/50/80 eps + no_memory ref)
"""
from __future__ import annotations

import argparse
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

from core.arch import connect_world
from core.legacy.env.cartpole_env import DelayedCartPole
from core.legacy.env.flappy import Flappy
from core.self_growing.v4 import (
    MetaControlAgent,
    SelfPlasticityConfig,
    UnifiedControlAgent,
    UnifiedControlConfig,
    UnifiedSelfGrowingAgent,
    audit_meta_rules,
)
from probes.self_growing.v4_2_hardening_and_control import TrapAvoidanceWorld


def _self_meta_summary(ag: UnifiedSelfGrowingAgent) -> Dict[str, Any]:
    if ag.plasticity_ctrl is None:
        return {}
    return ag.plasticity_ctrl.summary()


def _frozen_mae(ag: UnifiedSelfGrowingAgent, xs: np.ndarray, ys: np.ndarray) -> float:
    clone = copy.deepcopy(ag)
    errs = []
    for x, y in zip(xs, ys):
        fr = clone.predict(x)
        errs.append(abs(float(y) - float(fr.formal_preds["y"])))
        clone.settle(fr, float(y), allow_edits=False)
    return float(mean(errs))


def _run_deep_formula(job: Tuple[int, str], *, shared_meta: MetaControlAgent | None = None) -> Dict[str, Any]:
    seed, arm = job
    use_meta = arm == "self_meta" or shared_meta is not None
    rng = np.random.default_rng(seed)
    ag = UnifiedSelfGrowingAgent(
        [f"x{i}" for i in range(6)],
        ("y",),
        enable_self_meta=use_meta,
        plasticity_config=SelfPlasticityConfig(seed=seed),
        shared_meta=shared_meta,
        seed=seed,
        stream=f"uc_deep_{arm}_{seed}",
    )
    rng_eval = np.random.default_rng(seed + 9000)
    x_eval = rng_eval.uniform(-1.5, 1.5, size=(64, 6))
    y_eval = np.array([((r[0] * r[1]) ** 2 + r[3]) * r[2] + r[4] for r in x_eval], dtype=np.float64)

    ckpts: Dict[str, float] = {}
    for t in range(1, 321):
        x = rng.uniform(-1.5, 1.5, size=6)
        y = float(((x[0] * x[1]) ** 2 + x[3]) * x[2] + x[4])
        ag.settle(ag.predict(x), y)
        if t in (120, 220, 320):
            ckpts[str(t)] = _frozen_mae(ag, x_eval, y_eval)

    return {
        "task": "deep_formula",
        "seed": seed,
        "arm": arm,
        "checkpoints": ckpts,
        "total_cost": float(ag.kernel.total_cost_spent),
        "self_meta": _self_meta_summary(ag),
    }


def _shift_eval(kind: str, x: np.ndarray, rng: np.random.Generator) -> float:
    if kind == "U_A":
        return float(x[3] * x[4] + 0.75 * x[0])
    if kind == "U_B":
        return float(x[1] ** 2 + 0.8 * x[5] - 0.5 * x[2])
    if kind == "noise":
        return float(rng.normal(0.0, 1.0))
    raise ValueError(kind)


def _run_nonstationary(job: Tuple[int, str], *, shared_meta: MetaControlAgent | None = None) -> Dict[str, Any]:
    seed, arm = job
    use_meta = arm == "self_meta" or shared_meta is not None
    rng = np.random.default_rng(seed)
    ag = UnifiedSelfGrowingAgent(
        [f"x{i}" for i in range(6)],
        ("y",),
        enable_self_meta=use_meta,
        plasticity_config=SelfPlasticityConfig(seed=seed),
        shared_meta=shared_meta,
        seed=seed,
        stream=f"uc_shift_{arm}_{seed}",
    )
    phases = [
        ("U_A", "U_A", 100),
        ("fam_A", "U_A", 100),
        ("noise", "noise", 100),
        ("U_B", "U_B", 100),
        ("return_A", "U_A", 100),
    ]
    phase_maes: Dict[str, float] = {}
    noise_false_active = 0
    for pname, kind, steps in phases:
        errs = []
        for _ in range(steps):
            x = rng.uniform(-1.0, 1.0, size=6)
            y = _shift_eval(kind, x, rng)
            rep = ag.settle(ag.predict(x), y)
            errs.append(rep["formal_errs"]["y"])
        phase_maes[pname] = float(mean(errs[-40:]))
        if pname == "noise":
            noise_false_active = len(ag.graph.active_nodes("y")) + len(ag.graph.memory.active_policies("y"))

    return {
        "task": "nonstationary_shift",
        "seed": seed,
        "arm": arm,
        "phase_maes": phase_maes,
        "noise_false_active": noise_false_active,
        "total_cost": float(ag.kernel.total_cost_spent),
        "self_meta": _self_meta_summary(ag),
    }


def _eval_control_clone(
    ag: UnifiedControlAgent,
    env_factory,
    *,
    max_steps: int,
    n_eps: int = 8,
    is_flappy: bool = False,
) -> Dict[str, float]:
    clone = copy.deepcopy(ag)
    steps, pains, s1s, s2s, pipes = [], [], [], [], []
    for k in range(n_eps):
        raw = None
        if is_flappy:
            raw = env_factory(k)
            env = connect_world(raw)
        else:
            env = env_factory(k)
        out = clone.run_episode(env, max_steps=max_steps, train=False)
        steps.append(int(out["steps"]))
        pains.append(float(out["pain"]))
        s1s.append(int(out["system1_steps"]))
        s2s.append(int(out["system2_steps"]))
        if is_flappy and raw is not None:
            pipes.append(int(raw.passed))
    res = {
        "mean_steps": float(mean(steps)),
        "mean_pain": float(mean(pains)),
        "s1_ratio": float(sum(s1s) / max(sum(s1s) + sum(s2s), 1)),
    }
    if is_flappy:
        res["mean_pipes"] = float(mean(pipes))
    return res


def _run_cartpole(job: Tuple[int, str], *, shared_meta: MetaControlAgent | None = None) -> Dict[str, Any]:
    seed, arm = job
    use_meta = arm == "self_meta" or shared_meta is not None
    env = connect_world(DelayedCartPole(seed=seed, lag=2, cap=500))
    ag = UnifiedControlAgent(
        obs_dim=5,
        action_space=(0, 1),
        config=UnifiedControlConfig(
            horizon=7,
            lag=2,
            max_rollout_seqs=32,
            cold_start_steps=80,
            enable_self_meta=use_meta,
            seed=seed,
        ),
        stream=f"uc_cp_{arm}_{seed}",
        shared_meta=shared_meta,
    )
    ckpts: Dict[str, Any] = {}
    for ep in range(1, 51):
        ag.run_episode(env, max_steps=500, train=True)
        if ep in (15, 30, 50):
            ckpts[str(ep)] = _eval_control_clone(
                ag,
                lambda k: connect_world(DelayedCartPole(seed=9000 + seed * 20 + k, lag=2, cap=500)),
                max_steps=500,
            )
    return {
        "task": "delayed_cartpole",
        "seed": seed,
        "arm": arm,
        "checkpoints": ckpts,
        "ratchet_demotions": list(ag._ratchet_demotions),
        "self_meta": _self_meta_summary(ag.agent),
    }


def _run_flappy(job: Tuple[int, str], *, shared_meta: MetaControlAgent | None = None) -> Dict[str, Any]:
    seed, arm = job
    use_meta = arm == "self_meta" or shared_meta is not None
    raw = Flappy(seed=seed, max_t=500)
    env = connect_world(raw)
    ag = UnifiedControlAgent(
        obs_dim=6,
        action_space=(0, 1),
        config=UnifiedControlConfig(
            horizon=5,
            lag=0,
            max_rollout_seqs=32,
            cold_start_steps=80,
            enable_self_meta=use_meta,
            seed=seed,
        ),
        stream=f"uc_flappy_{arm}_{seed}",
        shared_meta=shared_meta,
    )
    ckpts: Dict[str, Any] = {}
    for ep in range(1, 91):
        ag.run_episode(env, max_steps=500, train=True)
        if ep in (25, 55, 90):
            ckpts[str(ep)] = _eval_control_clone(
                ag,
                lambda k: Flappy(seed=9100 + seed * 20 + k, max_t=500),
                max_steps=500,
                is_flappy=True,
            )
    return {
        "task": "blind_flappy",
        "seed": seed,
        "arm": arm,
        "checkpoints": ckpts,
        "pain_nodes": [n.display() for n in ag.agent.graph.active_nodes("pain").values()],
        "ratchet_demotions": list(ag._ratchet_demotions),
        "self_meta": _self_meta_summary(ag.agent),
    }


def _run_trap(job: Tuple[int, str], *, shared_meta: MetaControlAgent | None = None) -> Dict[str, Any]:
    seed, arm = job
    use_meta = arm == "self_meta" or shared_meta is not None
    slots = 0 if arm == "no_memory" else 48
    env = TrapAvoidanceWorld(seed=1100 + seed)
    ag = UnifiedControlAgent(
        obs_dim=2,
        action_space=(0, 1, 2, 3),
        config=UnifiedControlConfig(
            horizon=2,
            cold_start_steps=60,
            memory_max_slots=slots,
            max_rollout_seqs=16,
            enable_self_meta=use_meta,
            seed=seed,
        ),
        stream=f"uc_trap_{arm}_{seed}",
        shared_meta=shared_meta,
    )
    ckpts: Dict[str, Any] = {}
    for ep in range(1, 81):
        ag.run_episode(env, max_steps=80, train=True)
        if ep in (20, 50, 80):
            ckpts[str(ep)] = _eval_control_clone(
                ag,
                lambda k: TrapAvoidanceWorld(seed=9200 + seed * 20 + k),
                max_steps=80,
            )
    return {
        "task": "trap_world",
        "seed": seed,
        "arm": arm,
        "checkpoints": ckpts,
        "final_cases": len(ag.agent.graph.memory.cases),
        "pain_policies": len(ag.agent.graph.memory.active_policies("pain")),
        "ratchet_demotions": list(ag._ratchet_demotions),
        "self_meta": _self_meta_summary(ag.agent),
    }


def _run_job(spec: Tuple[str, int, str]) -> Dict[str, Any]:
    task, seed, arm = spec
    if task == "deep_formula":
        return _run_deep_formula((seed, arm))
    if task == "nonstationary_shift":
        return _run_nonstationary((seed, arm))
    if task == "delayed_cartpole":
        return _run_cartpole((seed, arm))
    if task == "blind_flappy":
        return _run_flappy((seed, arm))
    if task == "trap_world":
        return _run_trap((seed, arm))
    raise ValueError(task)


def _run_persistent_lifetime(seed: int) -> Dict[str, Any]:
    """Run one persistent ``MetaControlAgent`` sequentially across all 5 diverse tasks."""
    dummy = UnifiedSelfGrowingAgent(["x0"], ("y",), enable_self_meta=True, plasticity_config=SelfPlasticityConfig(seed=seed), seed=seed)
    assert dummy.plasticity_ctrl is not None
    shared_meta = dummy.plasticity_ctrl.meta

    shift_res = _run_nonstationary((211 + seed, "persistent_meta"), shared_meta=shared_meta)
    deep_res = _run_deep_formula((171 + seed, "persistent_meta"), shared_meta=shared_meta)
    cp_res = _run_cartpole((seed, "persistent_meta"), shared_meta=shared_meta)
    flappy_res = _run_flappy((seed, "persistent_meta"), shared_meta=shared_meta)
    trap_res = _run_trap((seed, "persistent_meta"), shared_meta=shared_meta)

    return {
        "seed": seed,
        "tasks": {
            "nonstationary_shift": shift_res,
            "deep_formula": deep_res,
            "delayed_cartpole": cp_res,
            "blind_flappy": flappy_res,
            "trap_world": trap_res,
        },
        "final_meta_rules": shared_meta.active_meta_rules(),
        "final_health": audit_meta_rules(shared_meta),
        "meta_pos": shared_meta.pos_count,
        "meta_neg": shared_meta.neg_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "results/self_growing/v4_universal_convergence.json")
    args = parser.parse_args()

    jobs: List[Tuple[str, int, str]] = []
    for s in (171, 172, 173):
        for arm in ("fixed_default", "self_meta"):
            jobs.append(("deep_formula", s, arm))
    for s in (211, 212, 213):
        for arm in ("fixed_default", "self_meta"):
            jobs.append(("nonstationary_shift", s, arm))
    for s in (0, 1, 2):
        for arm in ("fixed_default", "self_meta"):
            jobs.append(("delayed_cartpole", s, arm))
            jobs.append(("blind_flappy", s, arm))
        for arm in ("no_memory", "fixed_default", "self_meta"):
            jobs.append(("trap_world", s, arm))

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_run_job, jobs))
        persistent_rows = list(pool.map(_run_persistent_lifetime, (0, 1, 2)))

    summary: Dict[str, Any] = {}
    for task in ("deep_formula", "nonstationary_shift", "delayed_cartpole", "blind_flappy", "trap_world"):
        t_rows = [r for r in rows if r["task"] == task]
        arms = sorted({r["arm"] for r in t_rows})
        summary[task] = {}
        print(f"\n=== {task} ===")
        for arm in arms:
            arows = [r for r in t_rows if r["arm"] == arm]
            if task == "deep_formula":
                ck = {k: round(mean(r["checkpoints"][k] for r in arows), 4) for k in ("120", "220", "320")}
                cost = round(mean(r["total_cost"] for r in arows), 2)
                summary[task][arm] = {"checkpoints_mae": ck, "mean_cost": cost}
                print(f"  {arm:14s} | MAE@{ck} | cost={cost}")
            elif task == "nonstationary_shift":
                pm = {p: round(mean(r["phase_maes"][p] for r in arows), 4) for p in arows[0]["phase_maes"]}
                n_act = round(mean(r["noise_false_active"] for r in arows), 2)
                cost = round(mean(r["total_cost"] for r in arows), 2)
                summary[task][arm] = {"phase_maes": pm, "noise_false_active": n_act, "mean_cost": cost}
                print(f"  {arm:14s} | tail_MAEs={pm} | noise_active={n_act} | cost={cost}")
            elif task == "delayed_cartpole":
                ck = {k: round(mean(r["checkpoints"][k]["mean_steps"] for r in arows), 1) for k in ("15", "30", "50")}
                s1 = round(mean(r["checkpoints"]["50"]["s1_ratio"] for r in arows), 3)
                summary[task][arm] = {"checkpoints_steps": ck, "s1_ratio_50": s1}
                print(f"  {arm:14s} | steps@{ck} | s1_ratio@50={s1}")
            elif task == "blind_flappy":
                ck_s = {k: round(mean(r["checkpoints"][k]["mean_steps"] for r in arows), 1) for k in ("25", "55", "90")}
                ck_p = {k: round(mean(r["checkpoints"][k]["mean_pipes"] for r in arows), 2) for k in ("25", "55", "90")}
                summary[task][arm] = {"checkpoints_steps": ck_s, "checkpoints_pipes": ck_p}
                print(f"  {arm:14s} | steps@{ck_s} | pipes@{ck_p}")
            elif task == "trap_world":
                ck_s = {k: round(mean(r["checkpoints"][k]["mean_steps"] for r in arows), 1) for k in ("20", "50", "80")}
                ck_p = {k: round(mean(r["checkpoints"][k]["mean_pain"] for r in arows), 3) for k in ("20", "50", "80")}
                cases = round(mean(r["final_cases"] for r in arows), 1)
                ppol = round(mean(r["pain_policies"] for r in arows), 2)
                summary[task][arm] = {"checkpoints_steps": ck_s, "checkpoints_pain": ck_p, "final_cases": cases, "pain_policies": ppol}
                print(f"  {arm:14s} | steps@{ck_s} | pain@{ck_p} | cases={cases} pain_pol={ppol}")

            if arm == "self_meta" and arows[0].get("self_meta"):
                sm_list = [r["self_meta"] for r in arows]
                prof = {
                    k: round(mean(sm[k] for sm in sm_list), 3)
                    for k in ("idle_frac", "local_frac", "deep_frac")
                }
                meta_rules = [
                    {
                        "seed": r["seed"],
                        "rules": [(x["status"], x["expr"]) for x in r["self_meta"]["meta_rules"]],
                        "health": r["self_meta"].get("health", {}),
                        "pos": r["self_meta"].get("meta_pos", 0),
                        "neg": r["self_meta"].get("meta_neg", 0),
                        "promos": r["self_meta"].get("promotions_credited", 0),
                    }
                    for r in arows
                    if r["self_meta"].get("meta_rules")
                ]
                healthy_cnt = sum(1 for m in meta_rules if m["health"].get("healthy_sign"))
                ratchets = sum(len(r.get("ratchet_demotions", [])) for r in arows)
                summary[task][arm]["plasticity_profile"] = prof
                summary[task][arm]["meta_rules_seeds"] = len(meta_rules)
                summary[task][arm]["healthy_meta_seeds"] = healthy_cnt
                summary[task][arm]["ratchet_demotions"] = ratchets
                print(
                    f"    -> plasticity={prof} | tape_meta_seeds={len(meta_rules)}/{len(arows)}"
                    f" | healthy_sign={healthy_cnt}/{len(meta_rules)} | ratchets={ratchets}"
                )
                for m in meta_rules:
                    h = m["health"]
                    print(
                        f"       seed {m['seed']}: healthy={h.get('healthy_sign')} "
                        f"voc(fam={h.get('voc_familiar')}, nov={h.get('voc_novel')}, "
                        f"tail={h.get('voc_tail')}, noise={h.get('voc_noise')}) "
                        f"| pos/neg={m['pos']}/{m['neg']} promos={m['promos']} | {m['rules']}"
                    )

    print("\n=== persistent_meta (cross-task transfer: shift -> deep -> cartpole -> flappy -> trap) ===")
    p_shift = [pr["tasks"]["nonstationary_shift"] for pr in persistent_rows]
    p_deep = [pr["tasks"]["deep_formula"] for pr in persistent_rows]
    p_cp = [pr["tasks"]["delayed_cartpole"] for pr in persistent_rows]
    p_fl = [pr["tasks"]["blind_flappy"] for pr in persistent_rows]
    p_tr = [pr["tasks"]["trap_world"] for pr in persistent_rows]
    p_sum = {
        "nonstationary_shift": {
            "phase_maes": {p: round(mean(r["phase_maes"][p] for r in p_shift), 4) for p in p_shift[0]["phase_maes"]},
            "noise_false_active": round(mean(r["noise_false_active"] for r in p_shift), 2),
        },
        "deep_formula": {"checkpoints_mae": {k: round(mean(r["checkpoints"][k] for r in p_deep), 4) for k in ("120", "220", "320")}},
        "delayed_cartpole": {"checkpoints_steps": {k: round(mean(r["checkpoints"][k]["mean_steps"] for r in p_cp), 1) for k in ("15", "30", "50")}},
        "blind_flappy": {
            "checkpoints_steps": {k: round(mean(r["checkpoints"][k]["mean_steps"] for r in p_fl), 1) for k in ("25", "55", "90")},
            "checkpoints_pipes": {k: round(mean(r["checkpoints"][k]["mean_pipes"] for r in p_fl), 2) for k in ("25", "55", "90")},
        },
        "trap_world": {
            "checkpoints_steps": {k: round(mean(r["checkpoints"][k]["mean_steps"] for r in p_tr), 1) for k in ("20", "50", "80")},
            "checkpoints_pain": {k: round(mean(r["checkpoints"][k]["mean_pain"] for r in p_tr), 3) for k in ("20", "50", "80")},
        },
        "healthy_final_seeds": sum(1 for pr in persistent_rows if pr["final_health"].get("healthy_sign")),
    }
    summary["persistent_meta"] = p_sum
    print(f"  shift={p_sum['nonstationary_shift']}")
    print(f"  deep={p_sum['deep_formula']}")
    print(f"  cartpole={p_sum['delayed_cartpole']}")
    print(f"  flappy={p_sum['blind_flappy']}")
    print(f"  trap={p_sum['trap_world']}")
    print(f"  final healthy_sign={p_sum['healthy_final_seeds']}/{len(persistent_rows)}")
    for pr in persistent_rows:
        h = pr["final_health"]
        rules_str = [(r["status"], r["expr"]) for r in pr["final_meta_rules"]]
        print(
            f"    seed {pr['seed']}: healthy={h.get('healthy_sign')} "
            f"voc(fam={h.get('voc_familiar')}, nov={h.get('voc_novel')}, tail={h.get('voc_tail')}, noise={h.get('voc_noise')}) "
            f"| pos/neg={pr['meta_pos']}/{pr['meta_neg']} | {rules_str}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "rows": rows, "persistent_meta": persistent_rows}, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved universal convergence report to {args.output}")


if __name__ == "__main__":
    main()
