"""Re-evaluate trusted local V2 Flappy pickles with their historical runtime.

Run with python -B -m probes.flappy_v2_recheck --check-original.
The historical runtime is unpacked into a temporary directory, leaving the
current tree and checkpoints untouched. Only use locally trusted pickles.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REV = "09b3336329357d2122c957b5293761e79ef98dcd"
CAP = 2000


@contextmanager
def archived_source():
    """Provide a temporary import root for fresh worker processes."""
    with tempfile.TemporaryDirectory(prefix="flappy-v2-") as temp:
        archive = Path(temp) / "source.zip"
        subprocess.run(["git", "archive", "-o", str(archive), REV, "core", "probes"],
                       cwd=ROOT, check=True)
        with zipfile.ZipFile(archive) as source:
            source.extractall(temp)
        # "probes" was a namespace package. Keep its resolution inside this archive.
        (Path(temp) / "probes/__init__.py").touch()
        yield temp


def historical_runtime(directory: str) -> None:
    sys.path.insert(0, directory)
    # Running with -m preloads the working tree's parent package on Windows.
    sys.modules.pop("probes", None)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    import core.arch.loop
    import probes.architecture_oscillation_50r as factory
    for module in (core.arch.loop, factory):
        if not Path(module.__file__).resolve().is_relative_to(directory):
            raise RuntimeError(f"Unexpected runtime loaded from {module.__file__}")


def evaluate(seed: int, world_seed: int) -> dict:
    started = time.monotonic()
    path = ROOT / f"results/stream_off_s{seed}/flappy/r010.pkl"
    with path.open("rb") as handle:
        system = pickle.load(handle)
    env = system.env_factory(world_seed)
    if (system.config.seed, env.lag, env.obs_dim, env.world.max_t,
            system.config.max_episode_steps) != (seed, 3, 6, CAP, CAP):
        raise ValueError(f"Unexpected benchmark settings for {path}")
    # evaluate() creates its own world and calls reset once after construction.
    metrics = system.evaluate(worlds=1, seed_base=world_seed)
    steps = int(metrics["mean_steps"])
    return dict(seed=seed, env_seed=world_seed, steps=steps,
                seconds=round(time.monotonic() - started, 2))


def summary(rows: list[dict]) -> dict:
    return {
        str(cap): dict(
            worlds=len(rows),
            mean_steps=statistics.mean(min(row["steps"], cap) for row in rows),
            reached_cap=sum(row["steps"] >= cap for row in rows),
        ) for cap in (500, CAP)
    }


def build_report(rows: list[dict], original: list[dict] | None = None) -> dict:
    rows = sorted(rows, key=lambda r: (r["seed"], r["env_seed"]))
    report = dict(
        revision=REV, checkpoint="results/stream_off_s{seed}/flappy/r010.pkl",
        training_steps=5000, lag=3, obs_dim=6, cap=CAP, additional_resets=1,
        definition="Frames reached, including the terminal frame. The 500-frame scores are clipped from 2000.",
        rows=rows, summary=summary(rows),
        by_seed={
            str(seed): summary([r for r in rows if r["seed"] == seed])
            for seed in sorted({r["seed"] for r in rows})
        },
    )
    if original:
        source = "results/stream_off_s0.json"
        raw = json.loads((ROOT / source).read_text(encoding="utf-8"))
        expected = next(r["mean_steps"] for r in raw["evaluations"] if r["round"] == 10)
        measured = summary(original)[str(CAP)]["mean_steps"]
        report["original_seed0"] = dict(
            source=source, expected=expected, measured=measured, matches=measured == expected,
            rows=sorted(original, key=lambda r: r["env_seed"]),
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--base", type=int, default=9100)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--check-original", action="store_true",
                        help="Recheck the original five evaluation worlds with seed 0.")
    parser.add_argument("--out", type=Path, default=ROOT / "results/self_interface/flappy_v2_recheck.json")
    args = parser.parse_args()
    if args.workers < 1 or args.worlds < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Expected positive worker and world counts and unique seeds")
    jobs = [(seed, args.base + i) for i in range(args.worlds) for seed in args.seeds]
    rows, original = [], []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with archived_source() as temp:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=historical_runtime,
                                 initargs=(temp,)) as pool:
            futures = {pool.submit(evaluate, *pair): rows for pair in jobs}
            if args.check_original:
                for i in range(5):
                    futures[pool.submit(evaluate, 0, 2_000_000 + i)] = original
            for future in as_completed(futures):
                row = future.result()
                print(row, flush=True)
                futures[future].append(row)
    report = build_report(rows, original)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["summary"])


if __name__ == "__main__":
    main()
