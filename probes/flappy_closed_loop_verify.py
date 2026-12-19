"""End-to-end closed-loop verification of all Stage 1-3 + Breakpoint 1-3 fixes.

Runs Flappy (3 seeds, 9 rounds) and DelayedCartPole (2 seeds, 6 rounds) with:
- Multi-hop 4-step dyadic macro beam search + clean stage-internal 1-step map
- Bounded proactive controlled-variable inquiry (`active_inquiry_budget=2`)
- Closed-loop per-round disjoint two-window control review (`event_rule_online_review=True`)
- Parallel read-only `DyadicStageView` (`stage_dyadic_view=True`)
- World rule quick-screen + opportunity windows

Usage:
    python -B -m probes.flappy_closed_loop_verify --jobs 5
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from probes.stage_guidance_transfer import build_transfer_system

OUT = Path("results/feedback_integrity/rule_context/flappy_closed_loop_verify.json")


def run_case(job) -> dict:
    task, seed, rounds, eval_worlds, review_pairs = job
    t0 = perf_counter()
    s = build_transfer_system(
        task, seed, "review",
        stage_value_mode="validated",
        stage_event_horizons=(6, 16, 32, 64),
        world_rule_quick_screen=True,
        world_rule_opportunity_windows=True,
        event_rule_shadow=True,
        dyadic_shadow=True,
        event_inquiry_shadow=True,
        event_scene_shadow=True,
        active_inquiry_explore=True,
        active_inquiry_budget=2,
        event_rule_control_review=True,
        event_rule_dyadic_preview=True,
        event_rule_online_review=True,
        event_rule_online_review_pairs=review_pairs,
        stage_dyadic_view=True,
    )
    max_steps = 500 if task == "DelayedCartPole" else 1200
    rows = []
    round_reviews = []
    online_breaks_total = 0
    for i in range(rounds):
        s.begin_training_round()
        cfg = s.config
        s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay ** i)
        batch = s.collect_round()
        online_breaks_total += s.stage_bridge.dyadic_view.report()["online"]["breaks"]
        ep_lens = {}
        for r in batch:
            ep_lens[r.episode] = ep_lens.get(r.episode, 0) + 1
        rows.extend(batch)
        s.fit(rows)
        # Closed-loop per-round formal two-window review (only when verified rules exist).
        rev = None
        if i >= 2 and s.event_guard.has_verified_rules():
            rev = s.maybe_review_event_control(
                pairs_per_window=review_pairs, confidence=2.0,
                max_episode_steps=max_steps, allow_horizon_complete=True,
            )
        round_reviews.append({
            "round": i + 1,
            "train_ep_mean": round(float(np.mean(list(ep_lens.values()))), 1) if ep_lens else 0.0,
            "guard_active_during_collect": bool(i > 0 and round_reviews[-1]["approved"]),
            "reviewed": rev is not None,
            "approved": bool(rev and rev["approved"]),
            "windows": [
                {
                    "gain": round(float(w["mean_gain"]), 2) if w["mean_gain"] is not None else None,
                    "lb": round(float(w["lower_bound"]), 2) if w["lower_bound"] is not None else None,
                    "ctrl": w["controlled_steps"],
                    "ok": w["approved"],
                }
                for w in (rev.get("windows", ()) if rev else ())
            ],
        })

    # Held-out evaluation: compare actual post-review system vs guard-off baseline on same 24 worlds.
    max_steps = 500 if task == "DelayedCartPole" else 1200
    s.config.max_episode_steps = max_steps
    eval_seed = 9_700_000 + seed
    post_ev = s.evaluate(eval_worlds, seed_base=eval_seed, details=True)

    # Guard-off reference on frozen copy (same 24 held-out worlds).
    off_view = s._stage_review_view()
    off_view.event_guard.approved_version = None
    off_view.event_guard.trial_version = None
    off_ev = off_view._evaluate(eval_worlds, eval_seed, True)

    # Guard-forced-on diagnostic if final round review was not approved.
    forced_steps = None
    forced_timeouts = None
    if not s.event_guard.control_allowed():
        on_view = s._stage_review_view()
        on_view.event_guard.approved_version = on_view.event_guard.version
        on_ev = on_view._evaluate(eval_worlds, eval_seed, True)
        forced_steps = round(float(on_ev["mean_steps"]), 2)
        forced_timeouts = int(sum(x >= max_steps for x in on_ev["world_steps"]))

    # Extract mechanism health summaries
    scenes = s.transition_shadow.scenes
    scope_v = scenes.scope.report().get("versions", [])
    h1 = (
        {
            "cond": scope_v[0]["condition"],
            "confirmed": scope_v[0]["counts"].get("confirmed", 0),
            "counterexamples": scope_v[0]["counts"].get("counterexamples", 0),
            "outside_terminal": scope_v[0]["counts"].get("outside_terminal", 0),
        }
        if scope_v else None
    )
    active_h2 = None
    for sc in reversed(scenes.scenes.get(False, ())):
        sel = sc.competition.selected
        if 0 <= sel < len(sc.proposals) and sc.proposals[sel].status() == "supported":
            p = sc.proposals[sel]
            active_h2 = {
                "version": sc.version,
                "cond": p.report(sc.relations.names)["condition"],
                "votes": dict(p.votes),
            }
            break
    dv = s.stage_bridge.diagnostics()["dyadic_view"]
    rb = getattr(s.world, "rule_bank", None)
    active_world_rules = (
        {idx: l.active() for idx, l in enumerate(rb.learners) if l.active()}
        if rb is not None else {}
    )
    post_ws = post_ev["world_steps"]
    off_ws = off_ev["world_steps"]
    return {
        "task": task,
        "seed": seed,
        "rounds": rounds,
        "final_approved": bool(s.event_guard.control_allowed()),
        "approved_rounds": [rr["round"] for rr in round_reviews if rr["approved"]],
        "round_reviews": round_reviews,
        "eval_guard_off_mean": round(float(off_ev["mean_steps"]), 2),
        "eval_guard_off_med": round(float(np.median(off_ws)), 1),
        "eval_post_review_mean": round(float(post_ev["mean_steps"]), 2),
        "eval_post_review_med": round(float(np.median(post_ws)), 1),
        "eval_post_review_max": int(max(post_ws)),
        "eval_post_review_timeouts": int(sum(x >= max_steps for x in post_ws)),
        "forced_on_mean_if_denied": forced_steps,
        "forced_on_timeouts_if_denied": forced_timeouts,
        "h1": h1,
        "active_h2": active_h2,
        "active_inquiry_stats": dict(s._active_inquiry_stats),
        "scene_queries_train": dict(scenes.queries),
        "dyadic_stage_view": {
            "admitted": dv["admitted"],
            "train_sep": dv["train_separation"],
            "holdout_sep": dv["holdout_separation"],
            "n_breaks": dv["n_breaks"],
            "break_episodes": dv["break_episodes"],
            "online_breaks_total": online_breaks_total,
            "mean_span": dv["mean_reliable_span"],
            "transitions": dv["transition_counts"],
        },
        "active_world_rules": active_world_rules,
        "clean_map_active": s.event_guard._clean_model is not None,
        "sec": round(perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--worlds", type=int, default=24)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    jobs = [
        ("Flappy", 18701, 9, args.worlds, args.pairs),
        ("Flappy", 22101, 9, args.worlds, args.pairs),
        ("Flappy", 118701, 9, args.worlds, args.pairs),
        ("DelayedCartPole", 21101, 6, args.worlds, args.pairs),
        ("DelayedCartPole", 22101, 6, args.worlds, args.pairs),
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_case, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            extra = (f" (forced_on={r['forced_on_mean_if_denied']}, to={r['forced_on_timeouts_if_denied']})"
                     if r["forced_on_mean_if_denied"] is not None else "")
            print(f"\n[{r['task']} seed={r['seed']}] ({r['sec']}s) approved_rounds={r['approved_rounds']} final={r['final_approved']}")
            print(f"  Eval 24w: guard_off={r['eval_guard_off_mean']} (med {r['eval_guard_off_med']}) -> "
                  f"post_review={r['eval_post_review_mean']} (med {r['eval_post_review_med']}, "
                  f"max {r['eval_post_review_max']}, timeouts={r['eval_post_review_timeouts']}/24){extra}")
            print(f"  H1={r['h1']}")
            print(f"  H2={r['active_h2']}")
            print(f"  Inquiry={r['active_inquiry_stats']} | sq={r['scene_queries_train']}")
            print(f"  DyadicStageView={r['dyadic_stage_view']} | clean_map={r['clean_map_active']} | world_rules={r['active_world_rules']}")

    results.sort(key=lambda x: (x["task"], x["seed"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
