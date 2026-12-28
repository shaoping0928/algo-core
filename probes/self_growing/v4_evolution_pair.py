"""Paired before/after comparison of long V4 runs. Never read labels for selection."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .v4_long_evolution import OUT, UNIT, _write
from .v4_long_report import _stream, report
from .v4_residual_convergence import _paired


def load(path):
    return json.loads(path.read_bytes())


def _inspect(row, end):
    last = row["points"][str(end)]
    events = row["events"]
    promoted = {nid: e["t"] for e in events for nid in e["events"].get("promoted", ())}
    packed = {nid: e["step"] for e in row.get("interventions", ()) for nid in e.get("packed", ())}
    settled = {nid: (e["step"], gain) for e in row.get("interventions", ())
               for nid, _, _, gain in e.get("long_credit_records", ()) if nid in promoted}
    if any(t < promoted[nid] or (t == promoted[nid] and gain != 0.)
           for nid, (t, gain) in settled.items()):
        raise RuntimeError("Deployment gain without a later label")
    return dict(capacity=last.get("capacity", {}), credit=last.get("long_credit", {}),
                packed={nid: dict(start=t, promoted=promoted.get(nid), settled=settled.get(nid),
                                  final_choices=last["used"].get(nid, 0)) for nid, t in packed.items()},
                signs=dict(Counter("positive" if reward > 0 else "negative" if reward < 0 else "zero"
                                   for t, reward in settled.values())),
                repeated_demotions=[e["t"] for e in events if
                    len(e["events"].get("demoted", ())) != len(set(e["events"].get("demoted", ())))])


def compare(old, new):
    a, b = load(old / "completed.json"), load(new / "completed.json")
    for field in ("steps", "core_sha256", "data_sha256"):
        if a[field] != b[field]:
            raise ValueError(f"Mismatched {field}")
    for field in ("seeds", "arms", "modes"):
        if not set(b[field]) <= set(a[field]):
            raise ValueError(f"Unmatched {field}")
    seeds, arms, modes = (b[k] for k in ("seeds", "arms", "modes"))
    end = b["steps"][-1]
    digest = load(old / "manifest.json")
    if a != digest:
        raise ValueError("Incomplete baseline")
    current = report(new)
    _write(new / "summary.json", current)
    rows = {}
    for s in seeds:
        for arm in arms:
            for m in modes:
                name = f"{s}_{arm}_{m}.json"
                x, y = load(old / name), load(new / name)
                if (x["input_sha256"] != y["input_sha256"] or x["prefix_sha256"] != y["prefix_sha256"]
                        or x["points"]["0"]["predictions"] != y["points"]["0"]["predictions"]
                        or y.get("enabled", []) != b.get("enabled", [])):
                    raise ValueError(f"Changed inputs, initialization or treatment at {name}")
                if not b.get("enabled"):
                    if (x["events"] != y["events"] or any(
                        x["points"][t][k] != p[k] for t,p in y["points"].items()
                        for k in ("predictions", "chosen", "cost", "rolling_mae", "seen"))):
                        raise RuntimeError(f"Disabled switches changed the baseline at {name}")
                rows[s, arm, m] = (_stream(x, end), current["streams"][s][arm][m], _inspect(y, end))

    ids = np.random.default_rng(302).integers(len(seeds), size=(20000, len(seeds)))
    def paired(mode, starts, func):
        v = [[[func(stream) for stream in rows[s, arm, mode][:2]] for arm in starts] for s in seeds]
        x, y = np.moveaxis(np.asarray(v), 2, 0)
        return dict(before=float(x.mean()), after=float(y.mean()), **_paired(y - x, ids))

    def group(mode, starts):
        def metric(f):
            return paired(mode, starts, f)
        def duration(start):
            # Hold the implementation fixed when asking if more time helped.
            def contrast(index):
                return _paired([[rows[s, arm, mode][index]["trend"][end]
                                 - rows[s, arm, mode][index]["trend"][start]
                                 for arm in starts] for s in seeds], ids)
            return dict(before=contrast(0), after=contrast(1))
        def blocks(r, key, since=0):
            return [v[key] for t, v in r["blocks"].items() if t > since]
        counts = {}
        for field in ("credit", "capacity", "signs"):
            total = Counter()
            for s in seeds:
                for arm in starts:
                    total.update({k:v for k,v in rows[s, arm, mode][2][field].items()
                                  if isinstance(v, (int, float))})
            counts[field] = dict(total)
        return dict(**counts,
                    curve={t:metric(lambda r: r["trend"][t]) for t in b["steps"] if t >= UNIT},
                    final_minus={t:duration(t) for t in sorted({UNIT, end // 2}) if t in b["steps"]},
                    late=metric(lambda r: mean(v for t,v in r["trend"].items() if t > end // 2)),
                    online=metric(lambda r: mean(blocks(r, "online"))),
                    late_online=metric(lambda r: mean(blocks(r, "online", end // 2))),
                    cost=metric(lambda r: sum(blocks(r, "cost"))),
                    proposals=metric(lambda r: sum(blocks(r, "issued"))),
                    idle=metric(lambda r: sum(blocks(r, "meta_idle"))),
                    retention={k:metric(lambda r:r["later"][k])
                               for k in ("promotions", "same_step", "eligible_64", "retained_64")})

    return dict(enabled=b.get("enabled", []), seeds=seeds, end=end,
                groups={m: {arm:group(m, arms if arm=="both" else [arm]) for arm in [*arms, "both"]}
                        for m in modes},
                streams={f"{s}_{arm}_{m}": dict(before=x["trend"], after=y["trend"], **details)
                         for (s,arm,m),(x,y,details) in rows.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--control", type=Path, default=OUT)
    args = parser.parse_args()
    result = compare(args.control, args.folder)
    _write(args.folder / "paired.json", result)
    for mode, groups in result["groups"].items():
        print(mode, groups["both"]["curve"][result["end"]])
