"""R2 mixed: compare each evidence change and their combination against the archived all-on run.

Run with python -m probes.self_growing.v4_evidence_comparison --workers 16.
The new seeds change training order and initialization, not the held-out examples.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean

import numpy as np

from probes.self_growing import v4_foundations_comparison as bench
from probes.self_growing import v4_split_contests as contests


_MODES = {name: dict(formal=f, authority=a) for name, f, a in (
    ("baseline", False, False), ("formal", True, False), ("authority", False, True), ("both", True, True))}
_GROUPS = {"archived": range(10, 22), "new": range(22, 26), "combined": range(10, 26)}
_BOOTSTRAP = dict(seed=735, draws=50_000)


def _sources():
    files = (Path(__file__).resolve(), Path(contests.__file__).resolve())
    return {**bench._hashes(), **{p.relative_to(bench.tasks.ROOT).as_posix():
                                  hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


def _references(core_hash, data_hash):
    refs = {}
    for suffix in ("", "_check"):
        path = bench._OUT / f"v4_foundations_comparison{suffix}.json"
        data = json.loads(path.read_text("utf8"))
        if data.get("historical_readout") is False:
            raise RuntimeError(f"Regenerate {path} with --historical-readout")
        if (data["core_sha256"], data["data_sha256"]) != (core_hash, data_hash):
            raise RuntimeError(f"Changed initialization or data in {path}")
        for seed, arms in data["runs"].items():
            if int(seed) in refs:
                raise RuntimeError(f"Duplicate reference for seed {seed}")
            refs[int(seed)] = {a: arms[a]["all"] for a in bench._ARMS}
    if set(refs) != set(_GROUPS["archived"]):
        raise RuntimeError("Expected archived all-on traces for seeds 10 through 21")
    return refs


def _run(seed, arm, mode, snapshot):
    with contests.controls(**_MODES[mode]):
        return bench._run(seed, arm, "all", snapshot)


def _summarize(runs, seeds, mode, arm):
    arms = bench._ARMS if arm == "overall" else (arm,)
    groups = [[runs[s][a][mode] for a in arms] for s in seeds]
    rows = [r for group in groups for r in group]
    stats = bench._summary(rows)
    # Three initializations share a training stream. Resample them together.
    delta = np.array([mean(r["delta_mae"] for r in group) for group in groups])
    rng = np.random.default_rng(_BOOTSTRAP["seed"])
    sample = rng.choice(delta, size=(_BOOTSTRAP["draws"], len(delta)))
    stats.update(seed_deltas=delta.tolist(),
                 mean_delta_ci95=np.quantile(sample.mean(axis=1), [.025, .975]).tolist(),
                 exact_hits=sum(round(r["exact_full"] * r["n_eval"]) for r in rows),
                 n_eval=sum(r["n_eval"] for r in rows))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--output", type=Path, default=bench._OUT / "v4_evidence_comparison.json")
    args = parser.parse_args()
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    snapshot = bench.tasks._core_snapshot(bench.tasks._load_base_core())
    core_hash = hashlib.sha256(snapshot).hexdigest()
    data_hash = hashlib.sha256(bench.tasks.MATH_OP_PATH.read_bytes()).hexdigest()
    refs = _references(core_hash, data_hash)
    hashes = _sources()
    runs = {s: {a: {} for a in bench._ARMS} for s in _GROUPS["combined"]}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_run, s, a, m, snapshot): (s, a, m)
                for s in runs for a in bench._ARMS for m in _MODES}
        for i, job in enumerate(as_completed(jobs), 1):
            s, a, m = jobs[job]
            row = runs[s][a][m] = job.result()
            if m == "baseline" and s in refs:
                for k in ("trace_sha256", "mae_full", "cost_full", "exact_full"):
                    if row[k] != refs[s][a][k]:
                        raise RuntimeError(f"Archived trace mismatch at {s}/{a}/{k}")
            print(f"{i}/{len(jobs)} {s} {a} {m} {row['test_mae']}", flush=True)
    if _sources() != hashes:
        raise RuntimeError("Source changed during comparison")
    verified = bench._verify(runs, refs)
    if verified["baseline_differences"] or verified["baseline_matched"] != len(refs) * len(bench._ARMS):
        raise RuntimeError(verified)
    summary = {group: {m: {a: _summarize(runs, seeds, m, a) for a in ("overall", *bench._ARMS)}
                       for m in _MODES} for group, seeds in _GROUPS.items()}
    report = dict(groups={k: list(v) for k, v in _GROUPS.items()}, modes=_MODES, arms=bench._ARMS,
                  bootstrap=_BOOTSTRAP, core_sha256=core_hash, data_sha256=data_hash, source_sha256=hashes,
                  verification=verified, summary=summary, runs=runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    print(verified)
    for group, modes in summary.items():
        for m, stats in modes.items():
            print(group, m, {k: v for k, v in stats["overall"].items() if k not in ("counts", "seed_deltas")})


if __name__ == "__main__":
    main()
