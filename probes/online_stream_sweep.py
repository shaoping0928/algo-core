"""Parallel sweep for continuous-stream training.

Training jobs and checkpoint evaluations use separate process pools so the
24-core host is not limited by serial per-run evaluation.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from probes.online_stream import evaluate_checkpoint, train_stream


def _run_train(job):
    task, seed, mode, root, options = job
    args = SimpleNamespace(**options)
    args.task = task
    args.seed = int(seed)
    args.online_head = mode
    args.checkpoint_dir = str(Path(root) / ("%s_%s_s%d" % (task, mode, seed)))
    args.skip_eval = True
    report = train_stream(args)
    report["mode"] = mode
    return report


def _run_eval(job):
    index, path = job
    return index, evaluate_checkpoint(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="cartpole,pendulum,cartpole_lag2")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--modes", default="off,on")
    parser.add_argument("--readout-bank", default="on", choices=("on", "off"))
    parser.add_argument("--feature-map", default="none", choices=("none", "node"))
    parser.add_argument("--node-rbf-centers", type=int, default=64)
    parser.add_argument("--node-include-edges", default="off", choices=("on", "off"))
    parser.add_argument("--node-include-rbf", default="off", choices=("on", "off"))
    parser.add_argument("--node-normalize", default="on", choices=("on", "off"))
    parser.add_argument("--total-steps", type=int, default=5000)
    parser.add_argument("--fit-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-from", type=int, default=2)
    parser.add_argument("--train-workers", type=int, default=6)
    parser.add_argument("--eval-workers", type=int, default=16)
    parser.add_argument("--root", default="results/stream_sweep")
    parser.add_argument("--out", default="results/stream_sweep.json")
    parser.add_argument("--online-lr", type=float, default=1e-3)
    parser.add_argument("--online-scale", type=float, default=0.5)
    parser.add_argument("--online-l2", type=float, default=1e-5)
    parser.add_argument("--online-clip", type=float, default=10.0)
    parser.add_argument("--online-cap-abs", type=float, default=1.0)
    parser.add_argument("--online-cap-frac", type=float, default=0.05)
    parser.add_argument("--online-reset-episode", default="off", choices=("on", "off"))
    parser.add_argument("--online-gate", default="off", choices=("on", "off"))
    parser.add_argument("--online-gate-alpha", type=float, default=0.02)
    parser.add_argument("--online-gate-deadzone", type=float, default=0.01)
    parser.add_argument("--online-gate-warmup", type=int, default=64)
    parser.add_argument("--online-gate-cap-scale", type=float, default=10.0)
    parser.add_argument("--failure-replay-fraction", type=float, default=0.25)
    args = parser.parse_args()

    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    options = {
        "total_steps": args.total_steps,
        "fit_every": args.fit_every,
        "eval_every": args.eval_every,
        "eval_from": args.eval_from,
        "online_lr": args.online_lr,
        "online_l2": args.online_l2,
        "online_scale": args.online_scale,
        "online_clip": args.online_clip,
        "online_cap_abs": args.online_cap_abs,
        "online_cap_frac": args.online_cap_frac,
        "online_reset_episode": args.online_reset_episode,
        "online_gate": args.online_gate,
        "online_gate_alpha": args.online_gate_alpha,
        "online_gate_deadzone": args.online_gate_deadzone,
        "online_gate_warmup": args.online_gate_warmup,
        "online_gate_cap_scale": args.online_gate_cap_scale,
        "readout_bank": args.readout_bank,
        "feature_map": args.feature_map,
        "node_rbf_centers": args.node_rbf_centers,
        "node_include_edges": args.node_include_edges,
        "node_include_rbf": args.node_include_rbf,
        "node_normalize": args.node_normalize,
        "failure_replay_fraction": args.failure_replay_fraction,
        "value_model": "forest",
        "quality_gate": "on",
        "rules_scale": 1.0,
        "rules_confidence": "off",
        "min_streak": 0,
        "td_refit_leaves": "off",
    }
    jobs = [
        (task, seed, mode, args.root, options)
        for task in tasks for seed in seeds for mode in modes
    ]
    started = time.time()
    reports = []
    print("train jobs=%d workers=%d" % (len(jobs), args.train_workers), flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.train_workers)) as pool:
        for report in pool.map(_run_train, jobs):
            reports.append(report)
            print(
                "trained %-14s %-3s s%d steps=%d"
                % (
                    report["task"], report["mode"], report["seed"],
                    report["total_steps"],
                ),
                flush=True,
            )
    eval_jobs = []
    for index, report in enumerate(reports):
        for path in report.get("checkpoints", []):
            eval_jobs.append((index, path))
    print(
        "eval checkpoints=%d workers=%d"
        % (len(eval_jobs), args.eval_workers),
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=max(1, args.eval_workers)) as pool:
        for index, metrics in pool.map(_run_eval, eval_jobs):
            reports[index].setdefault("evaluations", []).append(metrics)
    for report in reports:
        report["evaluations"].sort(key=lambda item: item["round"])
    payload = {
        "tasks": tasks,
        "seeds": seeds,
        "modes": modes,
        "total_steps": args.total_steps,
        "fit_every": args.fit_every,
        "eval_every": args.eval_every,
        "runs": reports,
        "total_seconds": time.time() - started,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        "report=%s total=%.0fs" % (args.out, payload["total_seconds"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
