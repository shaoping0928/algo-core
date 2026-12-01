"""Compare complete regimes on paired, independent Flappy instances.

For each trained base model, conservative (meta LCB .65) and adaptive
(meta LCB .15) each get a fresh copy of all online state. They then run the
same held-out world-seed sequence independently, updating their own demand,
regime, audit, and world-refit state. No mid-stream arm switching occurs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np

from meta_regime_commit import _new_state, _run_episode


def _run_arm(seed: int, meta_lcb: float, first_world: int, episodes: int,
             cap: int, refit_mode: str):
    state = _new_state(seed, refit_mode)
    state["controller"].meta_lcb = float(meta_lcb)
    rows = [
        _run_episode(seed, first_world + i, state, cap)
        for i in range(episodes)
    ]
    frames = np.asarray([row["frames"] for row in rows], dtype=float)
    accepted = [i + 1 for i, row in enumerate(rows) if row["refit_accepted"]]
    return {
        "meta_lcb": float(meta_lcb),
        "episodes": rows,
        "mean_frames": float(frames.mean()),
        "median_frames": float(np.median(frames)),
        "p90_frames": float(np.percentile(frames, 90)),
        "capped": int(np.sum(frames >= cap)),
        "adaptive_episodes": int(sum(row["adaptive"] for row in rows)),
        "refit_accepted": bool(state["gate"].snapshot()["refitted"]),
        "refit_episode": accepted[0] if accepted else None,
        "refit_gain": float(state["gate"].snapshot()["last_rel_gain"]),
        "refit_clean_rows": int(state["gate"].snapshot()["last_clean_rows"]),
        "regime_updates": int(getattr(state["regime"], "updates", 0)),
        "demand_updates": int(state["demand_updates"]),
    }


def _one(seed: int, first_world: int, episodes: int, cap: int,
         refit_mode: str):
    conservative = _run_arm(seed, 0.65, first_world, episodes, cap, refit_mode)
    adaptive = _run_arm(seed, 0.15, first_world, episodes, cap, refit_mode)
    c = conservative["episodes"]
    a = adaptive["episodes"]
    delta = np.asarray([x["frames"] - y["frames"] for x, y in zip(a, c)], dtype=float)
    return {
        "seed": int(seed),
        "conservative": conservative,
        "adaptive": adaptive,
        "paired_delta_adaptive_minus_conservative": float(delta.mean()),
        "paired_wins_ties_losses": [
            int(np.sum(delta > 0)), int(np.sum(delta == 0)), int(np.sum(delta < 0)),
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104, 105])
    parser.add_argument("--first-world", type=int, default=300)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--cap", type=int, default=5000)
    parser.add_argument("--refit-mode", choices=("statistical", "legacy"), default="statistical")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": "paired independent instances; fresh online state per regime",
        "seeds": args.seeds,
        "world_seeds": [args.first_world, args.first_world + args.episodes - 1],
        "episodes_per_regime_per_seed": args.episodes,
        "cap": args.cap,
        "refit_mode": args.refit_mode,
        "runs": [],
    }
    with ThreadPoolExecutor(max_workers=min(4, len(args.seeds))) as pool:
        futures = {
            pool.submit(_one, seed, args.first_world, args.episodes,
                        args.cap, args.refit_mode): seed
            for seed in args.seeds
        }
        for future in as_completed(futures):
            row = future.result()
            report["runs"].append(row)
            print(json.dumps({
                "seed": row["seed"],
                "conservative": row["conservative"]["mean_frames"],
                "adaptive": row["adaptive"]["mean_frames"],
                "delta": row["paired_delta_adaptive_minus_conservative"],
                "wins_ties_losses": row["paired_wins_ties_losses"],
                "refit": [row["conservative"]["refit_episode"],
                          row["adaptive"]["refit_episode"]],
            }), flush=True)
    report["runs"].sort(key=lambda row: row["seed"])
    per_seed = [row["paired_delta_adaptive_minus_conservative"] for row in report["runs"]]
    report["aggregate"] = {
        "conservative_mean": float(np.mean([
            row["conservative"]["mean_frames"] for row in report["runs"]
        ])),
        "adaptive_mean": float(np.mean([
            row["adaptive"]["mean_frames"] for row in report["runs"]
        ])),
        "paired_seed_delta_mean": float(np.mean(per_seed)),
        "adaptive_winning_seeds": int(sum(value > 0.0 for value in per_seed)),
        "seed_count": len(per_seed),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["aggregate"]), flush=True)
    print(f"WROTE {args.output}", flush=True)


if __name__ == "__main__":
    main()
