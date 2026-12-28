"""Matched learning curves for V4; the unit of resampling is a complete lineage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .v4_learning_age import AGES, CHECKS, ROOT, ARMS, exam, transfer, _write


def metrics(trial):
    """MAE at equal feedback budgets. Count a hit only if later checks also pass."""
    points = trial["checkpoints"]
    vals = [points[str(k)]["mae"] for k in CHECKS]
    if not np.isfinite(vals).all() or vals[-1] != trial["final"]:
        raise ValueError("Invalid learning curve")
    stable = [k for i, k in enumerate(CHECKS) if max(vals[i:]) <= .1]
    return {
        **{f"at{k}": v for k, v in zip(CHECKS, vals)},
        "curve": float(np.mean(vals)),
        "online": trial["online"], "cost": trial["cost"],
        "stable48": int(48 in stable), "stable64": int(64 in stable),
        "stable80": int(80 in stable), "passed96": int(96 in stable),
        "regressed": int(any(min(vals[:i]) <= .1 < vals[i] for i in range(1, len(vals)))),
        "borrowed64": int(points["64"]["borrowed"] > 0),
        "borrowed96": int(trial["direct"] > 0),
        "unused": int("first_use" not in trial["timing"]),
        "used48": int(trial["timing"].get("first_use", 97) <= 48),
    }


def contrast(a, b, draws):
    """b minus a. Pool tasks within a seed before sampling; never resample steps."""
    diff = b - a
    means = diff.mean(axis=1)
    lo, hi = np.quantile(means[draws].mean(axis=1), [.025, .975])
    return dict(delta=float(means.mean()), ci=[float(lo), float(hi)],
                less=int(np.sum(diff < -1e-9)), greater=int(np.sum(diff > 1e-9)),
                same=int(np.sum(np.abs(diff) <= 1e-9)))


def summarize(lines, indices):
    draws = np.random.default_rng(1812).integers(len(lines), size=(20000, len(lines)))
    cells = {}
    for age in AGES:
        for arm in (ARMS if age else ("full",)):
            rows = [[metrics(line["ages"][str(age)]["arms"][arm][i]) for i in indices] for line in lines]
            cells[f"{arm}_{age}"] = {
                k: np.asarray([[item[k] for item in row] for row in rows], dtype=float)
                for k in rows[0][0]}
    paired = {}
    for arm in ARMS:
        ids = ["full_0"] + [f"{arm}_{age}" for age in AGES[1:]]
        for i, start in enumerate(ids):
            for end in ids[i + 1:]:
                paired[end + "-" + start] = {
                    key: contrast(cells[start][key], value, draws) for key, value in cells[end].items()}
    for t in AGES[1:]:
        start, end = f"no_motifs_{t}", f"full_{t}"
        paired[end + "-" + start] = {
            key: contrast(cells[start][key], value, draws) for key, value in cells[end].items()}
    return dict(n=len(lines) * len(indices),
                means={cell: {k: float(v.mean()) for k, v in row.items()} for cell, row in cells.items()},
                contrasts=paired)


def load_lines(root):
    meta = json.loads((root / "completed.json").read_bytes())
    if (json.loads((root / "manifest.json").read_bytes()) != meta or
            tuple(meta["ages"]) != AGES or tuple(meta["checks"]) != CHECKS):
        raise ValueError("Incomplete run or incompatible age schedule")
    lines = []
    for seed in meta["seeds"]:
        line = json.loads((root / f"line_{seed}.json").read_bytes())
        if (line["seed"] != seed or line["exams"] != [exam(seed, i)[2] for i in range(4)]
                or len(line["history"]) != AGES[-1]):
            raise ValueError("Unexpected exam or history")
        for age in AGES:
            trials = line["ages"][str(age)]["arms"]
            if any(len(trials[a]) != 4 for a in (ARMS if age else ("full",))):
                raise ValueError("Missing exam")
            if any(t["transfer_attempts"] for t in trials.get("no_motifs", [])):
                raise ValueError("Hidden motifs reached exam")
        lines.append(line)
    return lines


def report(root):
    lines = load_lines(root)
    groups = {"familiar": (0, 1), "novel": (2, 3)}
    groups.update({r["family"]: (i,) for i, r in enumerate(lines[0]["exams"])})
    summaries = {name: summarize(lines, idx) for name, idx in groups.items()}
    _write(root / "summary.json", summaries)
    for name, group in summaries.items():
        print(name, "mean curve", *(round(group["means"][f"full_{age}"]["curve"], 5)
                                    for age in AGES), "paired", group["contrasts"]["full_16-full_0"]["curve"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT)
    report(p.parse_args().folder)
