"""Compare paired research on R1/R2/R3 with self-meta and regulation always on.

Run with python -m probes.self_growing.v4_study_comparison. Each worker restores
the same immutable LearningCore snapshot. Only the outer agent gets the switch.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from probes.self_growing import v4_real_tasks_validation as tasks


_TASKS = {
    "retrieval": (tasks.run_r1_dureader_rerank, "r1", "mrr_10"),
    "mixed": (tasks.run_r2_math_op_induction, "r2_mix", "test_mae"),
    "calibration": (tasks.run_r3_wiki_zhihu_calibration, "r3", "brier"),
}


def _run(name, seed, paired, snapshot):
    run, prefix, _ = _TASKS[name]
    core = tasks.LearningCore.from_dict(json.loads(snapshot))
    factory = partial(tasks.UnifiedSelfGrowingAgent, enable_paired_study=paired)
    policies = {}

    def make_agent(*args, **kwargs):
        if kwargs.get("enable_self_meta") is not True or kwargs.get("enable_regulation") is not True:
            raise RuntimeError("Both comparison arms require self-meta and internal regulation")
        agent = factory(*args, **kwargs)
        stream = kwargs["stream"]
        # R2 also fits single-operator tasks. Collect only the mixed stream.
        if stream.startswith(prefix + "_"):
            policy = agent.kernel.regulation
            if policy is None or (policy.study is not None) != paired:
                raise RuntimeError(f"Incorrect research switch on {stream}")
            policies[stream] = policy
        return agent

    with patch.object(tasks, "UnifiedSelfGrowingAgent", make_agent):
        result = run(core, seeds=(seed,), enable_regulation=True)
    if name == "mixed":
        result = result["mixed_4op"]
    rows = {}
    for arm, entries in result["per_seed"].items():
        entry, = entries
        policy = policies[f"{prefix}_{arm}_{seed}"]
        if entry["internal"] != policy.counts:
            raise RuntimeError("Task counters do not match the recorded stream")
        rows[arm] = {k: v for k, v in entry.items() if k not in ("rules", "chosen", "memory_hits")}
        rows[arm]["study"] = policy.study.summary() if paired else None
    return rows


def _compare(by_seed, arm, field):
    off = [r["off"][arm][field] for r in by_seed.values()]
    on = [r["on"][arm][field] for r in by_seed.values()]
    deltas = [b - a for a, b in zip(off, on)]
    return dict(off=mean(off), on=mean(on), on_minus_off=mean(deltas),
                paired_deltas=dict(zip(by_seed, deltas)))


def _summary(runs):
    return {
        name: {
            arm: {field: _compare(by_seed, arm, field) for field in (_TASKS[name][2], "cost")}
            for arm in next(iter(by_seed.values()))["off"]
        } for name, by_seed in runs.items()
    }


def _hashes():
    paths = [Path(__file__).resolve(), Path(tasks.__file__).resolve(),
             *sorted((tasks.ROOT / "core/self_growing").rglob("*.py"))]
    return {p.relative_to(tasks.ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 11])
    parser.add_argument("--tasks", nargs="+", choices=_TASKS, default=list(_TASKS))
    parser.add_argument("--output", type=Path,
                        default=tasks.ROOT / "results/self_growing/v4_study_comparison.json")
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.seeds)) != len(args.seeds) or len(set(args.tasks)) != len(args.tasks):
        parser.error("Use at least one worker and distinct seeds and tasks")
    snapshot = tasks._core_snapshot(tasks._load_base_core())
    hashes = _hashes()
    runs = {name: {seed: {} for seed in args.seeds} for name in args.tasks}
    # Spawn even on Unix to isolate the patched task constructor and hash seed.
    os.environ["PYTHONHASHSEED"] = "0"
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_run, name, seed, paired, snapshot): (name, seed, "on" if paired else "off")
                for name in runs for seed in args.seeds for paired in (False, True)}
        for job in as_completed(jobs):
            name, seed, mode = jobs[job]
            runs[name][seed][mode] = job.result()
            print(name, seed, mode, flush=True)
    if hashes != _hashes():
        raise RuntimeError("Source changed during comparison. Rerun with a fixed revision.")
    summary = _summary(runs)
    report = dict(seeds=args.seeds, enable_self_meta=True, enable_regulation=True,
                  switch="enable_paired_study", source_sha256=hashes,
                  core_sha256=hashlib.sha256(snapshot).hexdigest(), runs=runs, summary=summary)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    for name, arms in summary.items():
        print(name, arms)


if __name__ == "__main__":
    main()
