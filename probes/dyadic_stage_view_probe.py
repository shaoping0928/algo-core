"""End-to-end verification of StageBridge's read-only DyadicStageView.

Trains canonical Flappy (3 seeds) and DelayedCartPole (1 seed) systems with
`stage_dyadic_view=True` and reports per-round and final `dyadic_view` stage
discovery, holdout admission, passage graph, factor lift, and online break
counts alongside active `StageBridge.admitted`.

Usage:
    python -B -m probes.dyadic_stage_view_probe --jobs 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

from probes.stage_guidance_transfer import build_transfer_system

OUT = Path("results/feedback_integrity/rule_context/dyadic_stage_view_probe.json")


def run_case(job) -> dict:
    task, seed, rounds = job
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
        stage_dyadic_view=True,
    )
    rows = []
    timeline = []
    for i in range(rounds):
        s.begin_training_round()
        cfg = s.config
        s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay ** i)
        batch = s.collect_round()
        online_before_fit = dict(s.stage_bridge.dyadic_view.report()["online"])
        rows.extend(batch)
        s.fit(rows)
        diag = s.stage_bridge.diagnostics()
        dv = diag["dyadic_view"]
        timeline.append({
            "round": i + 1,
            "active_admitted": diag["admitted"],
            "dyadic_admitted": dv["admitted"],
            "n_breaks": dv["n_breaks"],
            "break_episodes": dv["break_episodes"],
            "train_sep": dv["train_separation"],
            "holdout_sep": dv["holdout_separation"],
            "mean_span": dv["mean_reliable_span"],
            "online_breaks_prev_round": online_before_fit["breaks"],
            "online_transitions_prev_round": online_before_fit["transitions"],
        })

    final_diag = s.stage_bridge.diagnostics()
    return {
        "task": task,
        "seed": seed,
        "rounds": rounds,
        "active_admitted": final_diag["admitted"],
        "dyadic_view": final_diag["dyadic_view"],
        "timeline": timeline,
        "sec": round(perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    jobs = [
        ("Flappy", 18701, 9),
        ("Flappy", 22101, 9),
        ("Flappy", 118701, 9),
        ("DelayedCartPole", 21101, 6),
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_case, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            dv = r["dyadic_view"]
            total_online_breaks = sum(t["online_breaks_prev_round"] for t in r["timeline"])
            print(f"[{r['task']} seed={r['seed']}] ({r['sec']}s)")
            print(f"  active_admitted={r['active_admitted']}")
            print(f"  dyadic_view: admitted={dv['admitted']} (train={dv['train_separation']}, "
                  f"holdout={dv['holdout_separation']}) | breaks={dv['n_breaks']} "
                  f"(eps={dv['break_episodes']}) | online_breaks_total={total_online_breaks}")
            print(f"  transitions={dv['transition_counts']} | "
                  f"mean_start_steps={dv['mean_start_steps']} vs post_break={dv['mean_post_break_steps']} | "
                  f"top_lift={dv['top_lift_factor']}")

    results.sort(key=lambda x: (x["task"], x["seed"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
