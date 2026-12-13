"""Summarize matched outcomes, count integrity and the sampled planning decisions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np

from core.arch.novelty import InputNovelty
from probes.trace_input_novelty import reference


def recount(folder, run, *, historical=False):
    samples = np.load(folder / "observations.npy")
    density = InputNovelty(auto_scale=True)
    checks = {}
    for i, block in enumerate(run["rounds"], 1):
        density.set_masked_cols(block["masked"])
        for sample in samples[block["start"]:block["observations"]]:
            density.observe(sample)
        if not historical:
            assert len(density.counts) == block["bins"]
        # Rebuild from the recorded observations without calling the model's
        # quantizer. Check all multiplicities, including merged and split bins.
        end = block["observations"]
        n = min(end, density.max_patterns)
        x = samples[end-n:end].copy()
        if density._scale is not None:
            x = (x - density._mean) / density._scale
        x[:, block["masked"]] = 0.
        keys = Counter(map(tuple, np.round(x, density.precision)))
        assert keys == density.counts and density._count == end
        if i in (1, 6, 12):
            checks[i] = dict(total=n, distinct=len(keys),
                             missing=sum(v for k, v in keys.items() if k not in density.counts),
                             singleton=sum(v == 1 for v in keys.values()))
        density.refresh_scale()
    return checks


def replay_archive(archive):
    # Reuse the original visits and mask schedule. No action selection or fitting.
    checks = {}
    for mode in ("raw", "masked"):
        for f in sorted((archive / mode).glob("*/report.json")):
            run = json.loads(f.read_bytes())
            checks[f"{mode}_{run['seed']}"] = recount(f.parent, run, historical=True)
    if not checks:
        raise FileNotFoundError(archive)
    return checks


def profile(root, folder, archive=None):
    data = json.loads((folder / "report.json").read_bytes())
    seed = data["seed"]
    base = reference(root, seed)
    assert data["world"] == base["world"] and data["task"] == base["task"]
    assert len(data["rounds"]) == len(base["rounds"]) == 12
    plans = [p for b in data["rounds"] for p in b["plans"]]
    assert all(len(b["actions"]) == 500 for b in data["rounds"])
    actions = lambda run: [a for b in run["rounds"] for a in b["actions"]]
    first = next((i for i, (x, y) in enumerate(zip(actions(base), actions(data))) if x != y), None)
    result = dict(seed=seed, task=data["task"], weight=data["weight"], first=first,
                  masks=[b["masked"] for b in data["rounds"]], plans=len(plans),
                  depth={}, counts=recount(folder, data))
    if first is not None:
        assert any(p["index"] == first for p in plans)
    for j, h in enumerate((1, 4, 8, 12)):
        rows = [p["at"][j] for p in plans]
        result["depth"][h] = dict(distinct=sum(row[2] > 1e-10 for row in rows),
                                   unseen=sum(row[1] for row in rows),
                                   candidates=sum(row[0] for row in rows))
    runs = {"base": base, "trial": data}
    if archive is not None:
        old = json.loads((archive / folder.parent.name / folder.name / "report.json").read_bytes())
        assert all(old[k] == data[k] for k in ("task", "world", "mask", "weight", "seed"))
        runs["previous"] = old
    for tag, run in runs.items():
        evaluation = run["evaluation"]
        assert len(evaluation["world_returns"]) == 5
        result[tag] = dict(steps=evaluation["mean_steps"], returns=evaluation["world_returns"],
                           failures=sum(b["failures"] for b in run["rounds"]))
    return result


def aggregate(group):
    total = sum(r["plans"] for r in group)
    delta = [x-y for r in group for x, y in zip(r["trial"]["returns"], r["base"]["returns"])]
    out = dict(models=len(group), plans=total, world_wtl=[sum(x > 0 for x in delta), delta.count(0),
                                                         sum(x < 0 for x in delta)],
               mean_steps={k:mean(r[k]["steps"] for r in group) for k in ("base","trial")},
               failures={k:sum(r[k]["failures"] for r in group) for k in ("base","trial")})
    if "previous" in group[0]:
        differences = [[x-y for x, y in zip(r["trial"]["returns"], r["previous"]["returns"])]
                       for r in group]
        def wtl(values):
            return [sum(x > 0 for x in values), values.count(0), sum(x < 0 for x in values)]
        out["previous_steps"] = mean(r["previous"]["steps"] for r in group)
        out["vs_previous"] = dict(seed_wtl=wtl(list(map(mean, differences))),
                                  world_wtl=wtl([d for row in differences for d in row]))
    out["spread"] = {h:sum(r["depth"][h]["distinct"] for r in group)/total for h in (1,4,8,12)}
    out["unknown"] = {h:sum(r["depth"][h]["unseen"] for r in group) /
                      sum(r["depth"][h]["candidates"] for r in group) for h in (1,4,8,12)}
    for metric in ("missing", "singleton"):
        out[metric] = {i:sum(r["counts"][i][metric] for r in group) /
                         sum(r["counts"][i]["total"] for r in group) for i in (1,6,12)}
    return out


def pairs(path):
    data = json.loads(path.read_bytes())
    fixed = [e for b in data["rounds"] for e in b["events"] if not e["extra"]]
    out = dict(seed=data["seed"], size=len(fixed),
               raw_vs_aligned=sum(e["raw"]["action"] != e["aligned"]["action"] for e in fixed),
               reverted=sum(e["raw"]["action"] != e["aligned"]["action"] and
                            e["aligned"]["action"] == e["raw"]["base"]["action"] for e in fixed))
    for mode in ("raw", "masked", "aligned"):
        changed = [e[mode] for e in fixed if e[mode]["action"] != e[mode]["base"]["action"]]
        out[mode] = dict(changed=len(changed),
                         equal_end=sum(c["end"] == c["base"]["end"] for c in changed),
                         higher_end=sum(c["end"] > c["base"]["end"] for c in changed),
                         equal_horizon=sum(c["horizon"] == c["base"]["horizon"] for c in changed))
    return out


def report(root, archive=None):
    cases = defaultdict(list)
    for mode in ("raw", "masked"):
        for f in sorted((root/mode).glob("*/report.json")):
            row = profile(root, f.parent, archive)
            cases[mode+"_"+row["task"]].append(row)
    totals = {name:aggregate(rows) for name, rows in cases.items()}
    paired = [pairs(p) for p in sorted((root/"paired").glob("*/report.json"))]
    result = dict(totals=totals, paired=paired, cases=cases)
    if archive is not None:
        result["archive_replay"] = replay_archive(archive)
    (root/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    for name, stats in totals.items():
        print(name, stats)
    print(paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    report(args.root, args.archive)
