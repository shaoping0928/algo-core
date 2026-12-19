"""Read-only monitor checking whether the 6-stage learning-process theory is realized on Flappy Bird.

All geometric labels (ceiling/floor vs pipe collision, pipe passage) are strictly
post-hoc diagnostics inside this probe and are NEVER passed to the core learner.

Usage:
    python -B -m probes.flappy_theory_monitor --seeds 18701 22101 118701 --rounds 9 --worlds 24
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from probes.stage_guidance_transfer import build_transfer_system

OUT = Path("results/feedback_integrity/rule_context/flappy_theory_monitor.json")


def _classify_terminal(obs: np.ndarray, next_obs: np.ndarray) -> str:
    """Post-hoc semantic label ONLY for monitoring: boundary vs pipe vs other."""
    # Flappy obs: [y-0.5, 10*vy, dx1, dy1, dx2, dy2]
    y_after = float(next_obs[0])
    y_before = float(obs[0])
    if abs(y_after) >= 0.495 or abs(y_before) >= 0.495:
        return "boundary"
    dx1 = float(next_obs[2])
    dy1 = float(next_obs[3])
    if abs(dx1) <= 0.08 or abs(float(obs[2])) <= 0.08:
        return "pipe"
    return "other"


def _is_pipe_pass(obs: np.ndarray, next_obs: np.ndarray) -> bool:
    """Detect leaving the first pipe collision zone safely (post-hoc label only)."""
    return float(obs[2]) >= -0.06 and float(next_obs[2]) < -0.06


def _is_pipe_switch(obs: np.ndarray, next_obs: np.ndarray) -> bool:
    """Detect pipe queue shift where dx2 jumps sharply (post-hoc label only)."""
    return abs(float(next_obs[4]) - float(obs[4])) > 0.4


def monitor_seed(job) -> dict:
    seed, rounds, worlds, active_inq, event_control, opp_windows = job
    t0 = perf_counter()
    s = build_transfer_system(
        "Flappy", seed, "review",
        stage_value_mode="validated",
        stage_event_horizons=(6, 16, 32, 64),
        world_rule_quick_screen=True,
        world_rule_opportunity_windows=opp_windows,
        event_rule_shadow=True,
        dyadic_shadow=True,
        event_inquiry_shadow=True,
        event_scene_shadow=True,
        active_inquiry_explore=active_inq,
        event_rule_control_review=event_control,
    )

    rows = []
    round_logs = []
    for r_idx in range(rounds):
        s.begin_training_round()
        cfg = s.config
        s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay ** r_idx)
        batch = s.collect_round()
        rows.extend(batch)

        # Post-hoc tally of real environment events experienced in this round
        ev_counts = Counter()
        pred_errs = []
        flap_dv, glide_dv = [], []
        for tr in batch:
            obs, nxt = np.asarray(tr.obs, dtype=float), np.asarray(tr.next_obs, dtype=float)
            if tr.signal.done:
                ev_counts["term_" + _classify_terminal(obs, nxt)] += 1
            else:
                if _is_pipe_pass(obs, nxt):
                    ev_counts["pipe_pass"] += 1
                if _is_pipe_switch(obs, nxt):
                    ev_counts["pipe_switch"] += 1
                dv = float(nxt[1] - obs[1])
                (flap_dv if int(tr.action) == 1 else glide_dv).append(dv)
            if tr.prediction_error > 0:
                pred_errs.append(float(tr.prediction_error))

        s.fit(rows)

        # Inspect learning state right after round fit
        sh = s.transition_shadow.report()
        sc = sh.get("scenes") or {}
        scope_vers = (sc.get("scope") or {}).get("versions") or []
        v0 = scope_vers[0] if scope_vers else None
        out_scenes = [item for item in sc.get("scenes", []) if not item.get("inside")]
        latest_scene = out_scenes[-1] if out_scenes else None
        supported_scene_props = (
            [p["condition"] for p in latest_scene.get("proposals", []) if p.get("status") == "supported"]
            if latest_scene else []
        )
        all_supported_any_ver = [
            (item["version"], p["condition"])
            for item in out_scenes
            for p in item.get("proposals", [])
            if p.get("status") == "supported"
        ]
        inq = sh.get("inquiry") or {}
        jumps = (sh.get("jumps") or {}).get("tracks") or {}
        rep16 = (jumps.get("replay") or {}).get("16") or {}
        rec16 = (jumps.get("recalled") or {}).get("16") or {}

        stage_diag = s.stage_bridge.diagnostics() if s.stage_bridge is not None else {}
        round_logs.append({
            "round": r_idx + 1,
            "events": dict(ev_counts),
            "stage1_physics": {
                "mean_pred_err": round(mean(pred_errs), 6) if pred_errs else None,
                "dyadic_replay16_mse": (rep16.get("errors") or {}).get("direct_mse", {}).get("mean"),
                "dyadic_replay16_max": (rep16.get("errors") or {}).get("direct_max_abs", {}).get("max"),
                "dyadic_recalled16_counts": rec16.get("counts", {}),
            },
            "stage2_h1_scope": {
                "v0_condition": v0["condition"] if v0 else None,
                "v0_counts": v0["counts"] if v0 else None,
            },
            "stage3_4_h2_scene": {
                "latest_version": latest_scene["version"] if latest_scene else None,
                "carried": latest_scene["discovery"].get("carried", 0) if latest_scene else 0,
                "top3": [
                    (p["condition"], p["status"])
                    for p in (latest_scene.get("proposals", [])[:3] if latest_scene else [])
                ],
                "supported_in_latest": supported_scene_props,
                "supported_any_ver_count": len(all_supported_any_ver),
            },
            "stage5_inquiry": {
                "scene_queries": sc.get("queries", {}),
                "active_inquiry_stats": dict(s._active_inquiry_stats),
                "inquiry_counts": inq.get("counts", {}),
            },
            "stage6_stages": {
                "admitted": sorted(stage_diag.get("admitted", {}).keys()) if isinstance(stage_diag.get("admitted"), dict) else stage_diag.get("admitted"),
                "n_edges": len(stage_diag.get("edges", [])),
                "matched_returns": stage_diag.get("matched_returns", []),
            },
        })

    # Frozen evaluation + safe-zone false-alarm comparison (forest risk vs localized EventRiskGuard)
    s.config.max_episode_steps = 2000
    ev_review = None
    if event_control:
        ev_review = s.review_event_rule_control(seed_base=16_000_000 + seed, pairs_per_window=4)
    ev = s.evaluate(worlds, seed_base=9_300_000 + seed, details=True)

    # Measure false-positive rate on safe non-terminal arrivals in the frozen evaluation!
    # Re-evaluate forest risk vs localized EventRiskGuard on the last round's real transitions
    # (strictly read-only diagnostic on already-collected real transitions).
    safe_forest_fp = 0
    safe_event_fp = 0
    safe_total = 0
    danger_forest_tp = 0
    danger_event_tp = 0
    danger_total = 0
    guard = getattr(s, "event_guard", None)
    last_round = rows[-384:]
    if last_round:
        obs_arr = np.asarray([r.obs for r in last_round], dtype=float)
        nxt_arr = np.asarray([r.next_obs for r in last_round], dtype=float)
        act_arr = np.asarray([r.action for r in last_round], dtype=float)
        prev_arr = np.asarray([r.history[0] if len(r.history) else 0.0 for r in last_round], dtype=float)
        # Forest predicted pain on arrival states (compose via encoder/value)
        forest_pains = []
        for r in last_round:
            st = s._compose(s._observed(np.asarray(r.next_obs, dtype=float), r.history))
            p_f, _ = s.value.decision_batch(st.as_array()[None])
            forest_pains.append(float(p_f[0]))
        ev_pains = (guard.score_batch(obs_arr, nxt_arr, act_arr, prev_arr)
                    if guard is not None else np.zeros(len(last_round)))
        for idx, r in enumerate(last_round):
            if r.signal.done:
                danger_total += 1
                danger_forest_tp += int(forest_pains[idx] >= 0.5)
                danger_event_tp += int(ev_pains[idx] >= 0.5)
            else:
                safe_total += 1
                safe_forest_fp += int(forest_pains[idx] >= 0.1)
                safe_event_fp += int(ev_pains[idx] >= 0.1)

    eval_sh = ev.get("transition_shadow") or {}
    return {
        "seed": seed,
        "rounds": rounds,
        "worlds": worlds,
        "flags": dict(active_inq=active_inq, event_control=event_control, opp_windows=opp_windows),
        "frozen_mean_steps": round(float(ev["mean_steps"]), 2),
        "frozen_max_steps": int(max(ev["world_steps"])) if ev.get("world_steps") else 0,
        "event_review": (
            {k: v for k, v in ev_review.items() if k != "ledger"} if ev_review else None
        ),
        "risk_overgeneralization_check": {
            "safe_frames": safe_total,
            "forest_fp_ge_0.1": safe_forest_fp,
            "event_guard_fp_ge_0.1": safe_event_fp,
            "terminal_frames": danger_total,
            "forest_tp_ge_0.5": danger_forest_tp,
            "event_guard_tp_ge_0.5": danger_event_tp,
        },
        "eval_inquiry_counts": (eval_sh.get("inquiry") or {}).get("counts", {}),
        "eval_scene_queries": (eval_sh.get("scenes") or {}).get("queries", {}),
        "round_logs": round_logs,
        "sec": round(perf_counter() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[18701, 22101, 118701])
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--worlds", type=int, default=24)
    parser.add_argument("--active-inquiry", action="store_true")
    parser.add_argument("--event-control", action="store_true")
    parser.add_argument("--opportunity-windows", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    jobs = [(seed, args.rounds, args.worlds, args.active_inquiry,
             args.event_control, args.opportunity_windows)
            for seed in args.seeds]
    results = []
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(jobs))) as pool:
        futs = [pool.submit(monitor_seed, j) for j in jobs]
        for f in as_completed(futs):
            res = f.result()
            results.append(res)
            last = res["round_logs"][-1]
            print(f"\n[Flappy seed={res['seed']}] frozen_mean={res['frozen_mean_steps']} "
                  f"max={res['frozen_max_steps']} ({res['sec']}s)")
            print(f"  1.Physics/Dyadic16: err={last['stage1_physics']['mean_pred_err']} "
                  f"rep16_max={last['stage1_physics']['dyadic_replay16_max']} "
                  f"rec16={last['stage1_physics']['dyadic_recalled16_counts']}")
            print(f"  2.H1 Scope v0: {last['stage2_h1_scope']['v0_condition']} "
                  f"counts={last['stage2_h1_scope']['v0_counts']}")
            print(f"  2b.Overgen check (last round): {res['risk_overgeneralization_check']}")
            print(f"  3-4.H2 Scene v{last['stage3_4_h2_scene']['latest_version']} "
                  f"(carried={last['stage3_4_h2_scene']['carried']}): "
                  f"top3={last['stage3_4_h2_scene']['top3']}")
            print(f"  5.Inquiry: train_q={last['stage5_inquiry']['scene_queries']} "
                  f"active={last['stage5_inquiry']['active_inquiry_stats']} "
                  f"eval_inq={res['eval_inquiry_counts']}")
            if res["event_review"]:
                r = res["event_review"]
                print(f"  5b.EventControlReview: approved={r['approved']} reason={r.get('reason')} "
                      f"windows={[(w.get('controlled_steps'), round(w.get('mean_gain',0),2), w.get('lower_bound')) for w in r.get('windows',[])]}")

    results.sort(key=lambda x: x["seed"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
