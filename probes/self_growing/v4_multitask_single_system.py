"""Multi-task single-system probe with explicit task-cue inputs and checkpoint save/load resume.

Trains ONE single ``UnifiedSelfGrowingAgent`` (``enable_self_meta=True``) across 3 distinct tasks:
  - Task 0: y = 1.4*x0 - 0.9*x1 + 0.8*sq(x2)
  - Task 1: y = 1.6*x3*x4 - 0.7*x5
  - Task 2: y = 1.8*abs(x0 - x3) - 0.6*x2

Compares 3 task-indicator encodings across seeds (10, 11, 12):
  - ``no_cue``    : inputs x0..x5
  - ``scalar_id`` : inputs x0..x5, task_id (0.0, 1.0, 2.0)
  - ``onehot_ctx``: inputs x0..x5, ctx0, ctx1, ctx2

Schedules per (encoding, seed):
  A) Sequential with checkpoint save/load between phases:
     T0 (150 steps) -> save/load -> T1 (150) -> save/load -> T2 (150) -> save/load
     + 20-step online T0 revisit test (dormant wakeup)
     -> Interleaved T0/T1/T2 (300 steps) -> save/load -> final eval
  B) Pure Interleaved from scratch (450 steps) -> eval
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Sequence, Tuple

for _env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing.v4 import (
    SelfPlasticityConfig,
    UnifiedSelfGrowingAgent,
    audit_meta_rules,
)


def _input_names(encoding: str) -> Tuple[str, ...]:
    base = tuple(f"x{i}" for i in range(6))
    if encoding == "no_cue":
        return base
    if encoding == "scalar_id":
        return (*base, "task_id")
    if encoding == "onehot_ctx":
        return (*base, "ctx0", "ctx1", "ctx2")
    raise ValueError(encoding)


def _encode_sample(x: np.ndarray, task_id: int, encoding: str) -> Tuple[np.ndarray, float]:
    if task_id == 0:
        y = float(1.4 * x[0] - 0.9 * x[1] + 0.8 * (x[2] ** 2))
    elif task_id == 1:
        y = float(1.6 * x[3] * x[4] - 0.7 * x[5])
    elif task_id == 2:
        y = float(1.8 * abs(x[0] - x[3]) - 0.6 * x[2])
    else:
        raise ValueError(task_id)

    if encoding == "no_cue":
        vec = x
    elif encoding == "scalar_id":
        vec = np.concatenate([x, np.array([float(task_id)], dtype=np.float64)])
    elif encoding == "onehot_ctx":
        ctx = np.zeros(3, dtype=np.float64)
        ctx[task_id] = 1.0
        vec = np.concatenate([x, ctx])
    else:
        raise ValueError(encoding)
    return vec, y


def _frozen_task_maes(
    ag: UnifiedSelfGrowingAgent,
    encoding: str,
    eval_xs: np.ndarray,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    all_errs: List[float] = []
    for tid in (0, 1, 2):
        clone = copy.deepcopy(ag)
        errs: List[float] = []
        for x in eval_xs:
            vec, y = _encode_sample(x, tid, encoding)
            fr = clone.predict(vec)
            errs.append(abs(y - float(fr.formal_preds["y"])))
            clone.settle(fr, y, allow_edits=False)
        m = round(float(mean(errs)), 4)
        out[f"T{tid}"] = m
        all_errs.extend(errs)
    out["avg"] = round(float(mean(all_errs)), 4)
    return out


def _inspect_rules(ag: UnifiedSelfGrowingAgent, cue_names: Sequence[str]) -> Dict[str, Any]:
    cue_set = set(cue_names)

    def _depends_on_cue(nid: str, seen: set[str] | None = None) -> bool:
        if seen is None:
            seen = set()
        if nid in seen:
            return False
        seen.add(nid)
        if nid in cue_set:
            return True
        nd = ag.graph.nodes.get(nid)
        if nd is None:
            return False
        return any(_depends_on_cue(d, seen) for d in nd.deps)

    active = [
        {
            "nid": nid,
            "status": nd.status,
            "edit": nd.edit_kind,
            "uses": nd.live_uses,
            "deps": list(nd.deps),
            "expr": nd.display(),
            "uses_cue": _depends_on_cue(nid),
        }
        for nid, nd in ag.graph.active_nodes("y").items()
    ]
    dormant = [
        {
            "nid": nid,
            "deps": list(nd.deps),
            "expr": nd.display(),
            "wakes": nd.wake_count,
            "uses_cue": _depends_on_cue(nid),
        }
        for nid, nd in ag.graph.dormant_nodes("y").items()
    ]
    meta_rules = ag.plasticity_ctrl.meta.active_meta_rules() if ag.plasticity_ctrl is not None else []
    meta_health = audit_meta_rules(ag.plasticity_ctrl.meta) if ag.plasticity_ctrl is not None else {}
    return {
        "active": active,
        "dormant": dormant,
        "uses_task_cue": any(a["uses_cue"] for a in active),
        "n_cases": len(ag.graph.memory.cases),
        "active_policies": [p.format() for p in ag.graph.memory.active_policies("y").values()],
        "meta_rules": [(r["status"], r["expr"], r["live_uses"]) for r in meta_rules],
        "meta_health": meta_health,
    }


def _run_job(job: Tuple[str, int]) -> Dict[str, Any]:
    encoding, seed = job
    cue_names = () if encoding == "no_cue" else (("task_id",) if encoding == "scalar_id" else ("ctx0", "ctx1", "ctx2"))
    in_names = _input_names(encoding)
    rng = np.random.default_rng(seed + 100)
    rng_eval = np.random.default_rng(9999 + seed)
    eval_xs = rng_eval.uniform(-1.3, 1.3, size=(48, 6))

    # ---------------- Schedule A: Sequential + Save/Load + Revisit + Interleaved ----------------
    ag_a = UnifiedSelfGrowingAgent(
        in_names,
        ("y",),
        max_history=240,
        enable_self_meta=True,
        plasticity_config=SelfPlasticityConfig(seed=seed),
        seed=seed,
        stream=f"mt_seq_{encoding}_{seed}",
    )
    seq_phases: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for p_idx, tid in enumerate((0, 1, 2), start=1):
            for _ in range(150):
                x = rng.uniform(-1.3, 1.3, size=6)
                vec, y = _encode_sample(x, tid, encoding)
                ag_a.settle(ag_a.predict(vec), y)
            ckpt = tmp_dir / f"phase_{p_idx}_T{tid}.json"
            ag_a.save(ckpt)
            maes = _frozen_task_maes(ag_a, encoding, eval_xs)
            seq_phases[f"after_T{tid}"] = maes
            ag_a = UnifiedSelfGrowingAgent.load(ckpt)

        # Online 20-step revisit of Task 0 on a clone after Phase 3 (checks dormant wakeup)
        revisit_ag = copy.deepcopy(ag_a)
        revisit_errs: List[float] = []
        woke_any = 0
        for _ in range(20):
            x = rng.uniform(-1.3, 1.3, size=6)
            vec, y = _encode_sample(x, 0, encoding)
            fr = revisit_ag.predict(vec)
            rep = revisit_ag.settle(fr, y)
            revisit_errs.append(rep["formal_errs"]["y"])
            woke_any += len(rep.get("woken", ()))
        revisit_info = {
            "first_5_mae": round(float(mean(revisit_errs[:5])), 4),
            "last_10_mae": round(float(mean(revisit_errs[-10:])), 4),
            "woken_count": woke_any,
        }

        # Phase 4: 300 randomly interleaved steps across T0/T1/T2
        for _ in range(300):
            tid = int(rng.integers(0, 3))
            x = rng.uniform(-1.3, 1.3, size=6)
            vec, y = _encode_sample(x, tid, encoding)
            ag_a.settle(ag_a.predict(vec), y)
        ckpt_fin = tmp_dir / "phase_4_mixed.json"
        ag_a.save(ckpt_fin)
        ag_a = UnifiedSelfGrowingAgent.load(ckpt_fin)
        seq_phases["after_mixed"] = _frozen_task_maes(ag_a, encoding, eval_xs)

    seq_inspect = _inspect_rules(ag_a, cue_names)

    # ---------------- Schedule B: Pure Interleaved from Scratch (450 steps) ----------------
    rng_b = np.random.default_rng(seed + 500)
    ag_b = UnifiedSelfGrowingAgent(
        in_names,
        ("y",),
        max_history=240,
        enable_self_meta=True,
        plasticity_config=SelfPlasticityConfig(seed=seed + 500),
        seed=seed + 500,
        stream=f"mt_mix_{encoding}_{seed}",
    )
    for _ in range(450):
        tid = int(rng_b.integers(0, 3))
        x = rng_b.uniform(-1.3, 1.3, size=6)
        vec, y = _encode_sample(x, tid, encoding)
        ag_b.settle(ag_b.predict(vec), y)
    mix_maes = _frozen_task_maes(ag_b, encoding, eval_xs)
    mix_inspect = _inspect_rules(ag_b, cue_names)

    return {
        "encoding": encoding,
        "seed": seed,
        "seq_phases": seq_phases,
        "revisit_T0_after_T2": revisit_info,
        "seq_inspect": seq_inspect,
        "interleaved_maes": mix_maes,
        "interleaved_inspect": mix_inspect,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "results/self_growing/v4_multitask_single_system.json")
    args = parser.parse_args()

    jobs = [(enc, s) for enc in ("no_cue", "scalar_id", "onehot_ctx") for s in (10, 11, 12)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_run_job, jobs))

    summary: Dict[str, Any] = {}
    print("=== Single-System Multi-Task Probe (3 tasks on ONE UnifiedSelfGrowingAgent) ===")
    for enc in ("no_cue", "scalar_id", "onehot_ctx"):
        erows = [r for r in rows if r["encoding"] == enc]
        seq_after_t0 = {k: round(mean(r["seq_phases"]["after_T0"][k] for r in erows), 4) for k in ("T0", "T1", "T2", "avg")}
        seq_after_t2 = {k: round(mean(r["seq_phases"]["after_T2"][k] for r in erows), 4) for k in ("T0", "T1", "T2", "avg")}
        seq_after_mix = {k: round(mean(r["seq_phases"]["after_mixed"][k] for r in erows), 4) for k in ("T0", "T1", "T2", "avg")}
        rev_last10 = round(mean(r["revisit_T0_after_T2"]["last_10_mae"] for r in erows), 4)
        rev_woke = round(mean(r["revisit_T0_after_T2"]["woken_count"] for r in erows), 2)
        pure_mix = {k: round(mean(r["interleaved_maes"][k] for r in erows), 4) for k in ("T0", "T1", "T2", "avg")}
        cue_seq = sum(1 for r in erows if r["seq_inspect"]["uses_task_cue"])
        cue_mix = sum(1 for r in erows if r["interleaved_inspect"]["uses_task_cue"])
        summary[enc] = {
            "seq_after_T0": seq_after_t0,
            "seq_after_T2": seq_after_t2,
            "seq_after_mixed": seq_after_mix,
            "revisit_T0_last10_mae": rev_last10,
            "revisit_woken_mean": rev_woke,
            "pure_interleaved": pure_mix,
            "uses_cue_seq_seeds": cue_seq,
            "uses_cue_mix_seeds": cue_mix,
        }
        print(f"\n[{enc}]")
        print(f"  Schedule A after_T0   : {seq_after_t0}")
        print(f"  Schedule A after_T2   : {seq_after_t2} | 20-step revisit_T0 last10={rev_last10} (woke={rev_woke})")
        print(f"  Schedule A after_mixed: {seq_after_mix} | uses_cue={cue_seq}/3")
        print(f"  Schedule B interleaved: {pure_mix} | uses_cue={cue_mix}/3")
        for r in erows:
            print(
                f"    seed={r['seed']} seq_active={[(a['status'], a['uses_cue'], a['expr']) for a in r['seq_inspect']['active']]} "
                f"| dormant={[d['expr'] for d in r['seq_inspect']['dormant']]}"
            )
            print(
                f"           mix_active={[(a['status'], a['uses_cue'], a['expr']) for a in r['interleaved_inspect']['active']]} "
                f"| mix_cases={r['interleaved_inspect']['n_cases']} mix_pol={r['interleaved_inspect']['active_policies']}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved multi-task probe report to {args.output}")


if __name__ == "__main__":
    main()
