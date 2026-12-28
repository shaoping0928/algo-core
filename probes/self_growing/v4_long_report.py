"""Measure long-run accuracy, stability, and observed rule survival.

No learning or checkpoint selection. Run after v4_long_evolution.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import json
from statistics import mean, median
import numpy as np

from probes.self_growing.v4_long_evolution import UNIT, OUT, _write
from probes.self_growing.v4_residual_convergence import _paired


def _cohort(events, start, end, observed):
    """First recorded departure. Exclude right censoring separately per horizon."""
    born, departed = {}, {}
    for row in events:
        step, actions = row["t"], row["events"]
        if step > observed:
            break
        if start < step <= end:
            for name in actions.get("promoted", ()):
                if name.startswith("n"):
                    born[name] = step
        for name in actions.get("demoted", ()):
            if name in born:
                departed.setdefault(name, step)
    stats = Counter(promotions=len(born), same_step=sum(t == departed.get(n) for n, t in born.items()))
    for h in (1, 16, 64):
        eligible = {n for n, t in born.items() if t + h <= observed}
        stats[f"eligible_{h}"] = len(eligible)
        stats[f"retained_{h}"] = sum(departed.get(n, observed+1) > born[n]+h for n in eligible)
    return stats


def _stream(row, end):
    pts = {int(t): p for t, p in row["points"].items()}
    first, last = pts[UNIT], pts[end]
    blocks = {}
    previous = 0
    for stop in range(UNIT, end+1, UNIT):
        now = pts[stop]
        earlier = pts[previous]
        windows = [p for t, p in pts.items() if previous < t <= stop]
        if sum(p["interval"] for p in windows) != UNIT:
            raise RuntimeError("Missing online observations")
        actions = Counter(now["decisions"]) - Counter(earlier["decisions"])
        if sum(actions.values()) != UNIT:
            raise RuntimeError("Missing learning decisions")
        active = now["active"]
        used = {n: count for n, count in now["used"].items() if n in active}
        new_used = sum(count for n, count in used.items() if active[n]["created"] >= UNIT)
        on = sum(p["rolling_mae"] * p["interval"] for p in windows) / UNIT
        events = _cohort(row["events"], previous, stop, stop)
        blocks[stop] = dict(mae=now["mae"], exact=now["exact"], online=on,
                            seen=now["seen"], meta_idle=actions["meta_idle"], actions=dict(actions),
                            pause=actions["wait_dormant"], cost=now["cost"]-earlier["cost"],
                            issued=now["issued"]-earlier["issued"], elapsed=now["elapsed"]-earlier["elapsed"],
                            n_active=len(active), new_chosen=new_used, **events)
        previous = stop
    # A rule on the graph and a rule chosen at evaluation are separate observations.
    changes = {t: p["mae"] for t, p in pts.items() if t >= UNIT}
    half = end // 2
    return dict(blocks=blocks, trend=changes, final_minus_560=last["mae"]-first["mae"],
                late_minus_560=mean(m for t, m in changes.items() if t > half)-first["mae"],
                final_same_predictions=last["predictions"] == first["predictions"],
                same_owner=last["chosen"] == first["chosen"],
                retained_ids=sorted(set(first["active"]) & set(last["active"])),
                final_active=last["active"], final_used=last["used"], first_used=first["used"],
                always_same=all(p["predictions"] == first["predictions"] for t,p in pts.items() if t > UNIT),
                early=_cohort(row["events"], 0, UNIT, end),
                later=_cohort(row["events"], UNIT, end, end))


def _sum_counts(rows):
    keys = set().union(*rows)
    return {key: sum(r.get(key, 0) for r in rows) for key in sorted(keys)}


def _group(rows, ids):
    all_rows = [r for seed in rows for r in seed]
    summary = {}
    for stop in all_rows[0]["blocks"]:
        blocks = [r["blocks"][stop] for r in all_rows]
        summary[stop] = {k: mean(b[k] for b in blocks) for k in blocks[0] if k != "actions"}
        summary[stop].update(median_mae=median(b["mae"] for b in blocks),
                             actions=_sum_counts([b["actions"] for b in blocks]))
    stats = {k:_paired([[r[k] for r in seed] for seed in rows], ids)
             for k in ("final_minus_560", "late_minus_560")}
    counts = {k: sum(r[k] for r in all_rows) for k in ("same_owner","final_same_predictions","always_same")}
    return dict(n=len(all_rows), blocks=summary, early=_sum_counts([r["early"] for r in all_rows]),
                later=_sum_counts([r["later"] for r in all_rows]), **stats, **counts)


def report(folder):
    manifest = json.loads((folder / "completed.json").read_bytes())
    if manifest != json.loads((folder / "manifest.json").read_bytes()):
        raise RuntimeError("Incomplete comparison")
    seeds, arms, modes = (manifest[k] for k in ("seeds", "arms", "modes"))
    end = manifest["steps"][-1]
    data = {s: {a: {} for a in arms} for s in seeds}
    fingerprint = None
    for s in seeds:
        inputs = set()
        for arm in arms:
            for m in modes:
                row = json.loads((folder / f"{s}_{arm}_{m}.json").read_bytes())
                if (s,arm,m,end) != (row["seed"],row["arm"],row["mode"],row["n_train"]):
                    raise RuntimeError("Unexpected snapshot")
                if manifest["reference_sha256"] and not row["checked_prefix"]:
                    raise RuntimeError("No matched reference")
                inputs.add(row["input_sha256"][0])
                fingerprint = fingerprint or row["input_sha256"][1]
                if row["input_sha256"][1] != fingerprint or row["audit"].get("unreached", 0):
                    raise RuntimeError("Inconsistent evaluation or credit")
                data[s][arm][m] = _stream(row, end)
        if len(inputs) != 1:
            raise RuntimeError("Unpaired inputs")
    summary = {}
    ids = np.random.default_rng(302).integers(len(seeds), size=(20000, len(seeds)))
    for group in [*arms, "both"]:
        use = arms if group == "both" else [group]
        summary[group] = {m:_group([[data[s][a][m] for a in use] for s in seeds], ids) for m in modes}
        if {"full", "base"}.issubset(modes):
            for t in (UNIT, end):
                summary[group][f"full_minus_base_{t}"] = _paired([[
                    data[s][a]["full"]["trend"][t] - data[s][a]["base"]["trend"][t]
                    for a in use] for s in seeds], ids)
    return dict(seeds=seeds, arms=arms, modes=modes, end=end, paired_prefix=bool(manifest["reference_sha256"]),
                holdout_sha256=fingerprint, summary=summary, streams=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    args = parser.parse_args()
    results = report(args.folder)
    _write(args.folder / "summary.json", results)
    for name in results["modes"]:
        entry = results["summary"]["both"][name]
        print(name, [round(v["mae"], 3) for v in entry["blocks"].values()], entry["final_minus_560"])
