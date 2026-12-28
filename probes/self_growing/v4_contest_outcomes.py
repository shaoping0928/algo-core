"""Paired, equal-horizon checks on frozen split-contest observations.

No training occurs here. A contest is eligible only if *all* compared programs
could forecast the same two complete windows. Also report a chronological
non-overlap subset, selected without regard to errors.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from core.self_growing.v4.kernel import UnifiedKernelConfig

_OUT = Path(__file__).resolve().parents[2] / "results/self_growing"
_CONTROLS = ("parent", "ordinary", "formal")
_VARIANTS = ("residual", "refit", "free_leaves")
_NAMES = (*_CONTROLS, *_VARIANTS, "global_bias")


def paired_cases(runs, *, horizon, disjoint=False):
    for stream in runs:
        stop = -1
        for case in sorted(stream["contests"], key=lambda c: c["step"]):
            start = case["step"]
            future = case["future"][:2*horizon]
            if (disjoint and start < stop) or len(future) != 2*horizon:
                continue
            if any(row["step"] != start + i for i, row in enumerate(future)):
                raise ValueError("A missing observation cannot be skipped to complete a window")
            if any(row["forecasts"].get(k) is None for row in future for k in _NAMES):
                continue
            stop = start + 2*horizon
            yield (stream["seed"], stream["arm"], start), case["models"], future


def summarize(runs, *, disjoint=False, cost_weight=0.):
    horizon = UnifiedKernelConfig().min_shadow_trials
    ids, outcomes, passes = [], [], []
    for identity, models, rows in paired_cases(runs, horizon=horizon, disjoint=disjoint):
        ids.append(identity)
        passes.append({k: models[k]["passes_error"] for k in _VARIANTS})
        outcomes.append({k: [mean(abs(r["actual"] - r["forecasts"][k]) + cost_weight * r["costs"][k]
                                  for r in window) for window in (rows[:horizon], rows[horizon:])]
                         for k in _NAMES})
    if not ids:
        return {"complete": 0}
    averages = {k: mean(mean(row[k]) for row in outcomes) for k in _NAMES}
    variants = {}
    for name in _VARIANTS:
        comparisons = {}
        for other in (*_CONTROLS, "all_three"):
            controls = _CONTROLS if other == "all_three" else (other,)
            wins = [[row[name][t] < min(row[c][t] for c in controls) for t in range(2)] for row in outcomes]
            comparisons[other] = dict(first=sum(w[0] for w in wins), both=sum(map(all, wins)),
                both_and_passed=[key for key, w, eligible in zip(ids, wins, passes)
                                 if all(w) and eligible[name]])
            if other == "all_three":
                comparisons[other]["both_cases"] = [key for key, w in zip(ids, wins) if all(w)]
        variants[name] = comparisons
    return dict(complete=len(ids), observations=len(ids)*2*horizon,
                unique_stream_steps=len({(s, a, i + t) for s, a, i in ids for t in range(2*horizon)}),
                cost_weight=cost_weight, losses=averages, wins=variants)


def main():
    runs = json.loads((_OUT / "v4_split_contests.json").read_text(encoding="utf8"))["runs"]
    report = dict(common=summarize(runs), disjoint=summarize(runs, disjoint=True),
                  with_cost=summarize(runs, cost_weight=UnifiedKernelConfig().cost_weight))
    (_OUT / "v4_contest_outcomes.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    for name, result in report.items():
        print(name, result["complete"], result.get("losses"), result.get("wins", {}).get("residual"))


if __name__ == "__main__":
    main()
