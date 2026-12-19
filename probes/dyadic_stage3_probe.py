"""Read-only Stage 3 verification: dyadic stage boundaries & 4-step macro long-horizon preview.

Strictly shadow-only: never alters actions, policy, or credit.
Usage:
    python -B -m probes.dyadic_stage3_probe --jobs 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from core.arch.dyadic_preview import DyadicMacroPreview
from core.arch.dyadic_stages import DyadicStageObserver
from core.arch.event_control import EventRiskGuard
from core.arch.experience_tree import Frame
from probes.stage_guidance_transfer import build_transfer_system

OUT = Path("results/feedback_integrity/rule_context/dyadic_stage3_probe.json")


def run_case(job) -> dict:
    task, seed, rounds, worlds = job
    t0 = perf_counter()
    s = build_transfer_system(
        task, seed, "review",
        stage_value_mode="validated",
        stage_event_horizons=(6, 16, 32, 64),
        world_rule_quick_screen=True,
        event_rule_shadow=True,
        dyadic_shadow=True,
        event_inquiry_shadow=True,
        event_scene_shadow=True,
        event_rule_control_review=True,
    )
    rows = []
    for i in range(rounds):
        s.begin_training_round()
        cfg = s.config
        s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay ** i)
        batch = s.collect_round()
        rows.extend(batch)
        s.fit(rows)

    # Fit 4-step action primitives on training frames ONLY (strictly read-only).
    dyadic = s.transition_shadow.jumps.model.frozen()
    guard = s.event_guard
    preview = DyadicMacroPreview(macro_len=4, hops=4, max_primitives=6)
    preview.fit_primitives(dyadic, s.experience_tree.frames)

    # Collect frozen evaluation frames + run DyadicMacroPreview in parallel without altering any action!
    s.config.max_episode_steps = 500 if task == "DelayedCartPole" else 2000
    eval_frames = []
    pipe_switches = set()
    world_cursor = {"ep": -1, "step": 0}
    orig_act = s.policy.act
    orig_step = s.stage_bridge.observe_step
    last_plan_ref = {"plan": None, "before": None, "history": None, "action": None}

    def watch_act(state, history=None):
        a = int(orig_act(state, history=history))
        plan = getattr(s.policy, "last_plan", None)
        last_plan_ref["plan"] = plan
        last_plan_ref["before"] = s._predicted_observed(state).copy()
        last_plan_ref["history"] = np.asarray(history, dtype=float).copy() if history is not None else np.zeros(0)
        last_plan_ref["action"] = a
        if plan is not None:
            preview.preview(
                dyadic, guard, world_cursor["ep"], world_cursor["step"],
                last_plan_ref["before"], last_plan_ref["history"], a,
                getattr(plan, "shadow_branches", ()),
            )
        return a

    def watch_step(obs, after, signal, done, **kwargs):
        ep = world_cursor["ep"]
        st = world_cursor["step"]
        act = last_plan_ref["action"]
        if act is not None:
            obs_a = np.asarray(obs, dtype=float)
            aft_a = np.asarray(after, dtype=float)
            eval_frames.append(Frame(
                ep, st, int(act), obs_a.tolist(), aft_a.tolist(),
                float(signal.dopamine), float(signal.pain),
                None, None, None, None, None, None, bool(done),
            ))
            if task == "Flappy" and not done and abs(float(aft_a[4]) - float(obs_a[4])) > 0.4:
                pipe_switches.add((ep, st))
            preview.observe(bool(done))
            world_cursor["step"] += 1
        return orig_step(obs, after, signal, done, **kwargs)

    orig_begin = s.stage_bridge.begin_episode
    def watch_begin(obs=None):
        preview.close()
        world_cursor["ep"] += 1
        world_cursor["step"] = 0
        return orig_begin(obs)

    with (patch.object(s.policy, "act", watch_act),
          patch.object(s.stage_bridge, "observe_step", watch_step),
          patch.object(s.stage_bridge, "begin_episode", watch_begin)):
        ev = s.evaluate(worlds, seed_base=9_300_000 + seed, details=True)
    preview.close()

    # Stage 3-A: DyadicStageObserver on the frozen evaluation frames
    observer = DyadicStageObserver()
    stage_rep = observer.analyze(dyadic, eval_frames)
    break_addrs = {(b["episode"], b["step"]) for b in stage_rep.get("breaks", [])}
    # Post-hoc alignment check with Flappy pipe switches ONLY for reporting
    switch_match = len(break_addrs & pipe_switches)
    eval_inq = (ev.get("transition_shadow") or {}).get("inquiry") or {}

    return {
        "task": task,
        "seed": seed,
        "rounds": rounds,
        "frozen_mean_steps": round(float(ev["mean_steps"]), 2),
        "stage3a_dyadic_stages": {
            "frames": stage_rep["frames"],
            "median_err_1": stage_rep.get("median_err_1"),
            "mean_reliable_span": round(stage_rep.get("mean_reliable_span", 0.0), 2),
            "median_reliable_span": stage_rep.get("median_reliable_span"),
            "frac_span_ge_8": round(stage_rep.get("frac_span_ge_8", 0.0), 4),
            "frac_span_ge_16": round(stage_rep.get("frac_span_ge_16", 0.0), 4),
            "n_breaks": stage_rep.get("n_breaks", 0),
            "pipe_switches_actual": len(pipe_switches),
            "breaks_matching_pipe_switch": switch_match,
        },
        "stage3b_macro_preview": preview.report(),
        "baseline_6step_reachable_contrast": (eval_inq.get("counts") or {}).get("reachable_contrast", 0),
        "sec": round(perf_counter() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    jobs = [
        ("Flappy", 18701, 9, 24),
        ("Flappy", 22101, 9, 24),
        ("Flappy", 118701, 9, 24),
        ("DelayedCartPole", 21101, 6, 24),
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_case, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            s3a = r["stage3a_dyadic_stages"]
            s3b = r["stage3b_macro_preview"]
            c = s3b["counts"]
            print(f"\n[{r['task']} seed={r['seed']}] mean={r['frozen_mean_steps']} ({r['sec']}s)")
            print(f"  3-A DyadicStages: span_mean={s3a['mean_reliable_span']} span>=8:{s3a['frac_span_ge_8']:.1%} "
                  f"span>=16:{s3a['frac_span_ge_16']:.1%} | breaks={s3a['n_breaks']} "
                  f"(pipe_switches={s3a['pipe_switches_actual']}, exact_match={s3a['breaks_matching_pipe_switch']})")
            print(f"  3-B MacroPreview (primitives={s3b['primitives']}):")
            print(f"      6-step reachable_contrast={r['baseline_6step_reachable_contrast']} -> "
                  f"22-step long_contrast={c.get('long_contrast', 0)} "
                  f"(beyond_fine={c.get('long_contrast_beyond_fine', 0)})")
            print(f"      term_rate: doomed={s3b['term_rate_when_doomed']} vs "
                  f"survivable={s3b['term_rate_when_survivable']} | "
                  f"contrast_term_rate={s3b['contrast_term_rate']} | counts={c}")

    results.sort(key=lambda x: (x["task"], x["seed"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
