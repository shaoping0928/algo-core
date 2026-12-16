"""Paired diagnostics of retrieval features on unmodified R5 trajectories."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from core.arch import RuleFeatureConfig
from probes.stage_forecasts import run


def compare(job):
    result = run(job, feature_search=RuleFeatureConfig())
    for key, row in result["feature_scores"].items():
        original = result["scores"][key + ("/exit" if key == "stage/0" else "/met")]
        assert row["n"] == original["n"]
        assert abs(row["full"] - original.get("gain", 0)) < 1e-7
    return result


def summary(results):
    scores = defaultdict(Counter)
    for r in results:
        for k, s in r["feature_scores"].items():
            scores[k].update(s)
    for k, s in sorted(scores.items()):
        print(k, s["n"], s["read"], s["composite"], s["confirmed_reads"],
              {name: round(s[name]/s["n"], 6)
               for name in ("recent", "full", "margin", "single", "chosen", "confirmed")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(301, 307)))
    parser.add_argument("--jobs", type=int, default=9)
    parser.add_argument("--reference", type=Path, default=Path("results/stage_recall/forecast_6seeds.json"))
    parser.add_argument("--out", type=Path, default=Path("results/stage_recall/features.json"))
    args = parser.parse_args()
    reference = {}
    if args.reference.exists():
        reference = {(r["task"], r["seed"]): r for r in json.loads(args.reference.read_text("utf-8"))
                     if r["active"] and r["rounds"] == 5}
    jobs = [(task, seed, 5, True) for task in ("flappy", "pendulum", "cartpole_lag2")
            for seed in args.seeds]
    with ProcessPoolExecutor(args.jobs) as pool:
        extras = {job[:2]: pool.submit(run, job) for job in jobs if job[:2] not in reference}
        results = list(pool.map(compare, jobs))
        for job, result in zip(jobs, results):
            baseline = reference.get(job[:2]) or extras[job[:2]].result()
            assert result["trajectory"] == baseline["trajectory"], job
            assert result["scores"] == baseline["scores"], job
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    summary(results)
