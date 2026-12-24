"""Runtime Self-Analysis & Progressive Learning Audit for v3 Minimal Prototype.

Instead of judging only by a final task score, this audit inspects step-by-step how the
system progressively analyzes BOTH the task AND its own runtime across a 5-phase lifecycle:

  Phase 1 (steps   0.. 39): Linear regime      y = 2*x0 - x1      (v2 Ridge alone solves -> should NOT waste STUDY!)
  Phase 2 (steps  40.. 99): Nonlinear D2       y = x2*x3 + x4     (v2 Ridge fails -> STUDY discovers & lifts OP001)
  Phase 3 (steps 100..179): Composed D3        y = (x5*x6+x7)*x8  (Reuses OP001 -> recursive growth + Royalty Credit!)
  Phase 4 (steps 180..259): Pure Noise         y ~ Uniform(-2, 2) (Self-diagnosis sees holdout_overfit/no_signal -> NOOP_STOP!)
  Phase 5 (steps 260..309): Return to Phase 2  y = x2*x3 + x4     (Processor chooses cheap WAKE_ARCHIVE -> zero re-search!)

Prints a clean, human-readable timeline of:
  - What the system observed (self-monitoring signals)
  - What the ExperienceProcessor chose & how its Q(ctx, instr) evolved
  - Why each STUDY succeeded or failed (StudyDiagnosis)
  - What grew in UnifiedNodeStore (active / shadow / archived / woken / lifted)
  - Where cross-round Royalty Credit flowed
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing import GrowthConfig, KernelConfig, SelfGrowingRuntime  # noqa: E402

OUT_JSON = ROOT / "results" / "self_growing" / "runtime_self_analysis_audit.json"


def main() -> None:
    rng = np.random.default_rng(22)
    obs_names = [f"x{i}" for i in range(10)]
    rt = SelfGrowingRuntime(
        obs_names,
        kernel_config=KernelConfig(
            max_search_trials=320,
            max_active_ops=4,
            max_active_exprs=2,
            min_shadow_trials=5,
            min_shadow_mae_gain=0.10,
            trial_cost=0.002,
            lift_cost=0.08,
            wake_cost=0.005,
            eval_cost=0.001,
        ),
        growth_config=GrowthConfig(
            enable_lifting=True,
            enable_coverage_nomination=True,
            enable_archive_wake=True,
            enable_experience_dispatch=True,
            calibrate_linear=False,
            min_facts_to_study=16,
            study_cooldown=5,
            wake_cooldown=4,
            top_k_operands=7,
            max_depth=2,
            min_holdout_rel_gain=0.35,
            history_window=48,
            stagnation_threshold=3,
            min_ctx_trials=4,
        ),
        stream="self_analysis_audit",
    )

    phases = [
        ("P1_Linear", 40, lambda x, r: float(2.0 * x[0] - x[1])),
        ("P2_Nonlin_D2", 60, lambda x, r: float(x[2] * x[3] + x[4])),
        ("P3_Composed_D3", 80, lambda x, r: float((x[5] * x[6] + x[7]) * x[8])),
        ("P4_Pure_Noise", 80, lambda x, r: float(r.uniform(-2.0, 2.0))),
        ("P5_Return_P2", 50, lambda x, r: float(x[2] * x[3] + x[4])),
    ]

    timeline: List[Dict[str, Any]] = []
    phase_summaries: List[Dict[str, Any]] = []
    step_idx = 0

    for pname, n_steps, fn in phases:
        p_errs: List[float] = []
        p_base_errs: List[float] = []
        p_instrs: Dict[str, int] = {}
        p_diags: Dict[str, int] = {}
        p_cost0 = rt.kernel.total_cost_spent
        p_trials0 = rt.total_search_trials

        for _ in range(n_steps):
            x = rng.uniform(-2.0, 2.0, size=10)
            y = fn(x, rng)
            rec = rt.predict(x)
            rep = rt.settle(rec, y)

            p_errs.append(rep["formal_err"])
            p_base_errs.append(rep["baseline_err"])
            proc = rep["processor"]
            instr = proc["instruction"]
            p_instrs[instr] = p_instrs.get(instr, 0) + 1
            if "diagnosis" in proc:
                d = proc["diagnosis"]
                p_diags[d] = p_diags.get(d, 0) + 1

            # Log key milestone events (promotions, demotions, wakes, studies)
            if rep["promoted"] or rep["demoted"] or proc.get("woken") or proc.get("ran"):
                timeline.append(
                    {
                        "step": step_idx,
                        "phase": pname,
                        "formal_err": round(rep["formal_err"], 4),
                        "base_err": round(rep["baseline_err"], 4),
                        "instr": instr,
                        "diagnosis": proc.get("diagnosis"),
                        "installed": proc.get("installed"),
                        "expr": proc.get("expr"),
                        "lifted": proc.get("lifted"),
                        "woken": proc.get("woken"),
                        "promoted": rep["promoted"],
                        "demoted": rep["demoted"],
                    }
                )
            step_idx += 1

        q_snapshot = {
            str(k): {ik: round(iv, 3) for ik, iv in v.items()}
            for k, v in rt.processor.ctx_value.items()
        }
        p_sum = {
            "phase": pname,
            "steps": n_steps,
            "base_tail_mae": round(float(np.mean(p_base_errs[-15:])), 4),
            "formal_tail_mae": round(float(np.mean(p_errs[-15:])), 4),
            "instructions": p_instrs,
            "study_diagnoses": p_diags,
            "phase_trials": rt.total_search_trials - p_trials0,
            "phase_cost": round(rt.kernel.total_cost_spent - p_cost0, 3),
            "active_exprs": [be.expr.format() for be in rt.store.active_exprs().values()],
            "archived_exprs": [be.expr.format() for be in rt.store.archived_exprs().values()],
            "active_ops": {k: v.body.format() for k, v in rt.store.op_pool.active_operators().items()},
            "processor_q": q_snapshot,
        }
        phase_summaries.append(p_sum)
        print(
            f"\n[{pname:14s}] tail MAE: base={p_sum['base_tail_mae']:.4f} -> formal={p_sum['formal_tail_mae']:.4f} | "
            f"instr={p_instrs} | diag={p_diags} | trials={p_sum['phase_trials']} cost={p_sum['phase_cost']}",
            flush=True,
        )
        print(
            f"  Store: active_expr={p_sum['active_exprs']} | archived={p_sum['archived_exprs']} | active_ops={p_sum['active_ops']}",
            flush=True,
        )

    print("\n=== Final Processor Experience Table Q(ctx=(high_surp, has_arch, stagnant), instr) ===", flush=True)
    for k, v in sorted(rt.processor.ctx_value.items()):
        print(f"  ctx={k}: { {ik: round(iv, 3) for ik, iv in v.items()} } (counts={dict(rt.processor.ctx_counts[k])})", flush=True)

    print("\n=== Cross-Round Royalty Flow to Growth Origins ===", flush=True)
    for ref, st in rt.kernel.ledger.growth_stats.items():
        if st.royalty_earned > 0 or st.growth_kind == "lift_operator":
            print(
                f"  {ref} [{st.growth_kind:13s}] init_cost={st.initial_cost:.3f} royalty={st.royalty_earned:7.3f} "
                f"net={st.net_value:+7.3f} (facts={st.unique_facts_credited})",
                flush=True,
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps({"phases": phase_summaries, "timeline": timeline}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
