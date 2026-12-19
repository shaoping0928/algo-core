"""Verify Stage 3-B dyadic macro preview under two-window frozen control review.

Trains canonical Flappy and DelayedCartPole systems with
`event_rule_control_review=True` and `event_rule_dyadic_preview=True`, runs
paired baseline evaluation, runs disjoint two-window `review_event_rule_control`,
and evaluates post-review performance (plus a read-only counterfactual check if
rejected) to verify both Flappy survival gain and DelayedCartPole safety.

Usage:
    python -B -m probes.dyadic_control_review_probe --jobs 5
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

from core.arch.event_control import review_event_rule_control
from probes.stage_guidance_transfer import build_transfer_system

OUT = Path("results/feedback_integrity/rule_context/dyadic_control_review_probe.json")


def run_case(job) -> dict:
    task, seed, rounds, eval_worlds, pairs = job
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
        event_rule_dyadic_preview=True,
    )
    rows = []
    for i in range(rounds):
        s.begin_training_round()
        cfg = s.config
        s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay ** i)
        batch = s.collect_round()
        rows.extend(batch)
        s.fit(rows)

    s.config.max_episode_steps = 500 if task == "DelayedCartPole" else 2000
    eval_seed = 9_400_000 + seed
    review_seed = 9_500_000 + seed * 100

    # 1) Baseline evaluation (guard unauthorized).
    base_ev = s.evaluate(eval_worlds, seed_base=eval_seed)

    # 2) Formal two-window frozen control review on dedicated disjoint worlds.
    rev = review_event_rule_control(
        s, seed_base=review_seed, pairs_per_window=pairs, confidence=2.0,
    )

    # 3) Post-review evaluation on the exact same held-out evaluation worlds.
    post_ev = s.evaluate(eval_worlds, seed_base=eval_seed)

    # 4) Diagnostic counterfactual (only on a frozen copy) if denied, to confirm
    #    whether rejection protected against a non-gain/regression.
    forced_steps = None
    if not rev["approved"]:
        frozen = s._stage_review_view()
        frozen.event_guard.approved_version = frozen.event_guard.version
        forced_ev = frozen._evaluate(eval_worlds, eval_seed, False)
        forced_steps = round(float(forced_ev["mean_steps"]), 2)

    return {
        "task": task,
        "seed": seed,
        "rounds": rounds,
        "primitives": [list(p) for p in s.event_guard.primitives],
        "has_verified_rules": bool(s.event_guard.has_verified_rules()),
        "baseline_mean_steps": round(float(base_ev["mean_steps"]), 2),
        "baseline_mean_net_return": round(float(base_ev["mean_net_return"]), 2),
        "post_review_mean_steps": round(float(post_ev["mean_steps"]), 2),
        "post_review_mean_net_return": round(float(post_ev["mean_net_return"]), 2),
        "delta_steps": round(float(post_ev["mean_steps"] - base_ev["mean_steps"]), 2),
        "forced_on_mean_steps_if_denied": forced_steps,
        "approved": bool(rev["approved"]),
        "windows": [
            {
                "window": w["window"],
                "mean_gain": round(float(w["mean_gain"]), 3) if w["mean_gain"] is not None else None,
                "se": round(float(w["se"]), 3) if w["se"] is not None else None,
                "lower_bound": round(float(w["lower_bound"]), 3) if w["lower_bound"] is not None else None,
                "controlled_steps": w["controlled_steps"],
                "intervention_steps": w["intervention_steps"],
                "complete": w["complete"],
                "approved": w["approved"],
            }
            for w in rev.get("windows", ())
        ],
        "sec": round(perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--worlds", type=int, default=24)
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
            ws = " | ".join(
                f"w{w['window']}: gain={w['mean_gain']} lb={w['lower_bound']} "
                f"ctrl={w['controlled_steps']} intv={w['intervention_steps']} ok={w['approved']}"
                for w in r["windows"]
            )
            extra = (f" (forced_on={r['forced_on_mean_steps_if_denied']})"
                     if r["forced_on_mean_steps_if_denied"] is not None else "")
            print(f"[{r['task']} seed={r['seed']}] approved={r['approved']} "
                  f"steps: {r['baseline_mean_steps']} -> {r['post_review_mean_steps']} "
                  f"({r['delta_steps']:+.2f}){extra} ({r['sec']}s)\n  {ws}")

    results.sort(key=lambda x: (x["task"], x["seed"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
