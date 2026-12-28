"""Measure adaptation on identical new problems at several ages of each V4 lineage.

Each exam starts with a fresh local graph. Only the separate history stream can
advance an ancestor. No score, state or example from an exam enters that stream.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from . import v4_lineage_transfer as transfer


AGES = (0, 4, 8, 16)
CHECKS = (16, 32, 48, 64, 80, 96)
ROOT = transfer.OUT.parent / "v4_learning_age"
ARMS = ("full", "no_motifs")


def exam(seed, index):
    """Reserve four independent draws per lineage, including two unseen forms."""
    if index not in range(4):
        raise ValueError("Expected one of the four fixed test families")
    x, y, spec = transfer.instance(seed, 10000 + index)
    if index >= 2:
        i, j, k = spec["cols"]
        a, b = spec["weights"]
        u = abs(x[:, i] + x[:, j]) if index == 2 else (x[:, i] - x[:, j]) ** 2
        y = a * u + b * x[:, k]
        spec.update(family=("abs_sum" if index == 2 else "square_distance"),
                    labels=sha256(y.tobytes()).hexdigest())
    spec.update(group="familiar" if index < 2 else "novel", agent_seed=1000000 + 100 * seed + index)
    return x, y, spec


def _write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def _fingerprint(core):
    return sha256(json.dumps(core.to_dict(), allow_nan=False).encode()).hexdigest()


def _trial(parent, sample, arm):
    x, y, spec = sample
    core = parent.clone()
    if arm == "no_motifs":
        core.motifs = transfer.LiftedMotifBank(max_motifs=core.motifs.max_motifs)
    row = transfer.train(core, spec["agent_seed"], x, y, mechanisms=transfer.MECHANISMS,
                         learning_curve=True)
    if tuple(row["checkpoints"]) != CHECKS or core.tasks_trained != parent.tasks_trained + 1:
        raise RuntimeError("Incomplete exam")
    return {k: v for k, v in row.items() if k not in ("start", "end", "activity")}


def _line(job):
    seed, root, sources = job
    if transfer._sources() != sources:
        raise RuntimeError("Code changed before starting lineage")
    samples = [exam(seed, i) for i in range(4)]
    history = [transfer.instance(seed, i) for i in range(max(AGES))]
    xs = np.concatenate([x for x, _, _ in history + samples])
    if len(set(map(tuple, xs))) != len(xs):
        raise RuntimeError("Duplicate training or exam inputs")
    result = dict(seed=seed, exams=[sp for _, _, sp in samples], history=[], ages={})
    parent = transfer.LearningCore().clone(seed_offset=seed)
    for age in AGES:
        while len(result["history"]) < age:
            i = len(result["history"])
            x, y, spec = history[i]
            parent = parent.clone()
            row = transfer.train(parent, 100 * seed + i, x, y, mechanisms=transfer.MECHANISMS)
            result["history"].append(dict(task=spec, final=row["final"], online=row["online"],
                                          cost=row["cost"]))
        if parent.tasks_trained != age:
            raise RuntimeError("Exam altered lineage age")
        before = _fingerprint(parent)
        trials = {arm: [_trial(parent, sample, arm) for sample in samples]
                  for arm in (ARMS if age else ("full",))}
        if before != _fingerprint(parent):
            raise RuntimeError("Exam changed ancestor")
        result["ages"][age] = dict(digest=before, state=transfer.snapshot(parent), arms=trials)
        _write(root / f"line_{seed}.json", result)
        print(seed, age, "done", flush=True)
    return seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(81, 97)))
    p.add_argument("--output", type=Path, default=ROOT)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.workers < 1:
        p.error("Use unique seeds and positive workers")
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    sources = transfer._sources()
    manifest = dict(seeds=args.seeds, ages=AGES, checks=CHECKS, sources=sources,
                    probe=sha256(Path(__file__).read_bytes()).hexdigest(), mechanisms=transfer.MECHANISMS)
    _write(root / "manifest.json", manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        done = list(pool.map(_line, [(seed, root, sources) for seed in args.seeds]))
    if done != args.seeds or sources != transfer._sources() or manifest["probe"] != sha256(Path(__file__).read_bytes()).hexdigest():
        raise RuntimeError("Incomplete run or source changed")
    _write(root / "completed.json", manifest)


if __name__ == "__main__":
    main()
