"""Paired R5 audit for multi-horizon forecasts and relative nearest pointers."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from core.arch import StageForecastConfig, StageRecallConfig
from probes.architecture_learning_trace import trace_system


def run(job, *, feature_search=None):
    task, seed, rounds, active = job
    options = StageForecastConfig(feature_search=feature_search) if active else None
    recall = StageRecallConfig(near_radius=options.radius if options else None, shadow_only=True)
    system = trace_system(task, seed, stage_recall=recall, stage_forecasts=options)
    cfg = system.config
    digest = sha256()
    counts = Counter()
    replay = []
    for r in range(rounds):
        system.begin_training_round()
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**r)
        batch = system.collect_round()
        for f, row in zip(system.experience_tree.frames[-len(batch):], batch):
            digest.update(json.dumps(asdict(f), sort_keys=True).encode())
            audit = row.info.get("stage_recall_audit")
            if audit:
                counts["tested_steps"] += 1
                for k in ("nearest", "near_used", "proposed", "tested", "applied"):
                    counts[k] += audit.get(k, 0)
                counts["fixed"] += int(audit["correct"] and not audit["baseline_hit"])
                counts["broken"] += int(not audit["correct"] and audit["baseline_hit"])
        replay = (replay + batch)[-cfg.replay_size:]
        system.fit(replay)
    result = dict(task=task, seed=seed, active=active, rounds=rounds,
                  trajectory=digest.hexdigest(), pointer=counts)
    if active:
        tracker = system.planner.stage_forecasts
        assert not tracker.pending and not tracker.exit
        result.update(config=asdict(options), counts=tracker.counts, examples=list(tracker.examples),
                      exits=list(tracker.exit_examples),
                      scores={f"{mode}/{h}/{target}": s for (mode, h, target), s in tracker.scores.items()})
        if tracker.selector:
            selector = tracker.selector
            for name in ("scores", "selections", "promotions", "examples"):
                result["feature_" + name] = {
                    "/".join(map(str, k)): list(v) if name == "examples" else v
                    for k, v in getattr(selector, name).items()}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[301, 302, 303])
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--out", type=Path, default=Path("results/stage_recall/forecast_pairs.json"))
    args = p.parse_args()
    jobs = [(t, s, args.rounds, active) for t in ("flappy", "pendulum", "cartpole_lag2")
            for s in args.seeds for active in (False, True)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(run, jobs))
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["trajectory"] == b["trajectory"], (a["task"], a["seed"])
        print(b["task"], b["seed"], b["counts"], b["pointer"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
