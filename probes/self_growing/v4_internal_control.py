"""Paired internal-control evaluation, holding self-meta and all task inputs fixed."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from probes.self_growing import v4_real_tasks_validation as tasks


_TASKS = {
    "retrieval": (tasks.run_r1_dureader_rerank, "mrr_10"),
    "mixed": (tasks.run_r2_math_op_induction, "test_mae"),
    "calibration": (tasks.run_r3_wiki_zhihu_calibration, "brier"),
}


def _run(job):
    name, seed, enabled, snapshot = job
    run, metric = _TASKS[name]
    core = tasks.LearningCore.from_dict(json.loads(snapshot))
    # Historical single-plan control. v4_study_comparison isolates the new forks.
    make = partial(tasks.UnifiedSelfGrowingAgent, enable_paired_study=False)
    with patch.object(tasks, "UnifiedSelfGrowingAgent", make):
        result = run(core, seeds=(seed,), enable_regulation=enabled)
    if name == "mixed":
        result = result["mixed_4op"]
    return name, seed, "on" if enabled else "off", {
        arm: {k: rows[0][k] for k in (metric, "internal", "cost")}
        for arm, rows in result["per_seed"].items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 11])
    parser.add_argument("--output", type=Path,
                        default=tasks.ROOT / "results/self_growing/v4_internal_control_paired.json")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    snapshot = tasks._core_snapshot(tasks._load_base_core())
    paths = [Path(__file__).resolve(), Path(tasks.__file__).resolve(),
             *sorted((tasks.ROOT / "core/self_growing").rglob("*.py"))]
    hashes = {p.relative_to(tasks.ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in paths}
    jobs = [(name, seed, enabled, snapshot) for name in _TASKS
            for seed in args.seeds for enabled in (False, True)]
    runs = {name: {seed: {} for seed in args.seeds} for name in _TASKS}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, seed, mode, rows in pool.map(_run, jobs):
            runs[name][seed][mode] = rows
            print(name, seed, mode, flush=True)
    summary = {}
    for name, (_, metric) in _TASKS.items():
        summary[name] = {
            arm: {mode: mean(r[mode][arm][metric] for r in runs[name].values())
                  for mode in ("off", "on")}
            for arm in runs[name][args.seeds[0]]["off"]
        }
        print(name, metric, summary[name])
    report = dict(seeds=args.seeds, source_sha256=hashes, runs=runs, summary=summary, enable_paired_study=False,
                  core_sha256=hashlib.sha256(snapshot).hexdigest())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
