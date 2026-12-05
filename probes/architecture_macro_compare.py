"""Compare macro rule admission and belief fallback on paired worlds."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from probes.architecture_macro_trace import Trace, summarize  # noqa: E402
from probes.architecture_learned_macro import EVAL_SEED_BASE  # noqa: E402
from probes.architecture_rule_q_diagnosis import build_artifacts  # noqa: E402


def evaluate(artifacts, worlds, *, soft_belief=False):
    trace = Trace(artifacts, soft_belief=soft_belief, audit_peers=False)
    episodes = [trace.episode(world) for world in worlds]
    summary = summarize(episodes)
    summary["failed_openings"] = dict(Counter(
        episode["steps"][0]["status"] for episode in episodes if not episode["success"]
    ))
    summary["soft_plan_outcomes"] = dict(Counter(
        row["plan"]["real_plan_outcome"] for episode in episodes for row in episode["steps"]
        if row["status"] == "soft_rule_action"
    ))
    return {"summary": summary, "episodes": episodes}


def admission_report(artifacts):
    macro = artifacts["macro"]
    return [
        {"source": key[0], "destination": key[1], "terminal": key[2], "goal": key[3],
         "accepted": key in macro["accepted"], **entry}
        for key, entry in macro["validation"].items()
    ]


def paired(base, candidate):
    comparisons = Counter(
        int(after["success"]) - int(before["success"])
        for before, after in zip(base["episodes"], candidate["episodes"], strict=True)
    )
    return {"wins": comparisons[1], "ties": comparisons[0], "losses": comparisons[-1]}


def run(seeds, training_episodes, eval_episodes, seed_base):
    report = {"training_episodes": training_episodes, "eval_episodes": eval_episodes,
              "eval_seed_base": seed_base, "rows": []}
    for seed in seeds:
        worlds = range(seed_base + seed * eval_episodes, seed_base + (seed + 1) * eval_episodes)
        cases = {}
        for mode, clusters in (("hmm", 0), ("belief", 4)):
            original = build_artifacts(seed, training_episodes, clusters, compare_admission=True)
            cases[mode] = {}
            for name, artifacts in (("shortest", original), ("replay", original["replay_admission"])):
                case = {"admission": admission_report(artifacts), "exact": evaluate(artifacts, worlds)}
                if clusters:
                    case["soft"] = evaluate(artifacts, worlds, soft_belief=True)
                    case["paired_soft"] = paired(case["exact"], case["soft"])
                cases[mode][name] = case
            cases[mode]["paired_admission"] = paired(cases[mode]["shortest"]["exact"],
                                                     cases[mode]["replay"]["exact"])
        report["rows"].append({"seed": seed, **cases})
        scores = {
            f"{mode}/{name}/{condition}": variant["summary"]["successes"]
            for mode, arms in cases.items() for name in ("shortest", "replay")
            for condition, variant in arms[name].items() if condition in ("exact", "soft")
        }
        print(f"seed={seed} {scores}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2,3,4,5")
    parser.add_argument("--training-episodes", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-seed-base", type=int, default=EVAL_SEED_BASE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = [int(seed) for seed in args.seeds.split(",")]
    report = run(seeds, args.training_episodes, args.eval_episodes, args.eval_seed_base)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
