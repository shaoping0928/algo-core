"""Paired stage search with and without on-demand pointer reads."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle

from core.arch import StageRecallConfig
from probes.architecture_learning_trace import trace_system


def run(job):
    task, seed, rounds, worlds, target = job
    system = trace_system(task, seed, stage_recall=StageRecallConfig(target=target) if target else None)
    cfg = system.config
    replay, report = [], []
    for r in range(rounds):
        system.begin_training_round()
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**r)
        batch = system.collect_round()
        replay = (replay + batch)[-cfg.replay_size:]
        system.fit(replay)
        audits = [t.info["stage_recall_audit"] for t in batch if t.info.get("stage_recall_audit")]
        row = dict(steps=len(batch), demand=sum(f.demand is not None
                                                for f in system.experience_tree.frames[-len(batch):]),
                   queries=sum("stage_recall" in t.info for t in batch),
                   same_action=len(audits), visible=sum(a["visible"] for a in audits),
                   opportunities=sum(a["visible"] and not a["baseline_hit"] for a in audits),
                   examples=[a["opportunity"] for a in audits if "opportunity" in a][:3],
                   proposed=sum(a["proposed"] for a in audits),
                   tested=sum(a["tested"] for a in audits),
                   applied=sum(a["applied"] for a in audits),
                   fixed=sum(a["correct"] and not a["baseline_hit"] for a in audits),
                   broken=sum(not a["correct"] and a["baseline_hit"] for a in audits),
                   resolved=sum(bool(t.info.get("stage_recall")) for t in batch))
        report.append(row)
    rules = system.planner.stage_recall.rules if target else None
    saved = pickle.dumps(rules)
    before = len(system.experience_tree.frames)
    outcomes = system.evaluate(worlds, seed_base=seed+100000, details=True)
    assert before == len(system.experience_tree.frames) and saved == pickle.dumps(rules)
    return dict(task=task, seed=seed, target=target, rounds=report,
                verified=sum(rules.verified(path) for path in rules.evidence) if rules else 0,
                candidates=len(rules.evidence) if rules else 0,
                eval_resolved=sum(bool(e.get("stage_recall")) for e in outcomes["stage_events"]),
                mean_steps=outcomes["mean_steps"], returns=outcomes["world_returns"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=301)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--worlds", type=int, default=3)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("results/stage_recall/paired.json"))
    args = p.parse_args()
    jobs = [(task, args.seed, args.rounds, args.worlds, target)
            for task in ("flappy", "pendulum", "cartpole_lag2")
            for target in (None, "observation", "condition")]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    for result in results:
        print(result["task"], result["target"], result["mean_steps"], result["eval_resolved"])
