"""Matched from-scratch assessment of stage entry forecasts in real planning."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from probes.architecture_learning_trace import trace_system


JOBS = [(task, seed) for task, seeds in (
    ("flappy", (1507, 71, 2701)), ("cartpole_lag2", (301, 11, 2001)),
    ("pendulum", (903, 41, 2401))) for seed in seeds]
REPLICATION = [("cartpole_lag2", seed) for seed in (17021, 18021, 19021, 20021)]


def run(root, task, seed, mode):
    folder = root / mode / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    system = trace_system(task, seed, joint=True)
    advisor = None
    random_control = mode in ("random", "random2")
    if random_control:
        from probes.entry_exploration import MatchedRandom
        reference = json.loads((root / "all" / str(seed) / "report.json").read_bytes())
        assert reference["task"] == task and reference["seed"] == seed
        advisor = MatchedRandom(system, reference, int(mode == "random2"))
        system.planner.training_selector = advisor
    elif mode != "base":
        from probes.entry_advisor import install
        advisor = install(system, "all" if mode == "train_only" else mode)
    cfg = system.config
    result = dict(task=task, seed=seed, mode=mode, rounds=[], world=2_000_000+seed*1000)

    def save():
        (folder / "report.json").write_text(json.dumps(result, default=lambda v: v.item(),
                                                       allow_nan=False), encoding="utf8")
    rows = []
    for i in range(cfg.rounds):
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        if random_control:
            advisor.schedule(i)
        batch = system.collect_round(cfg.steps_per_round)
        block = dict(actions=[int(r.action) for r in batch],
                     failures=sum(int(r.signal.pain > .5) for r in batch),
                     reward=sum(float(r.signal.dopamine) for r in batch))
        if advisor:
            block.update(advisor.finish())
        rows = (rows + batch)[-cfg.replay_size:]
        system.fit(rows)
        result["rounds"].append(block)
        save()
    before = len(system.experience_tree.frames)
    if mode == "train_only":
        reference = json.loads((root / "all" / str(seed) / "report.json").read_bytes())
        assert [b["actions"] for b in reference["rounds"]] == [b["actions"] for b in result["rounds"]]
        advisor.active = False
    metrics = system.evaluate(worlds=5, seed_base=result["world"], details=True)
    assert len(system.experience_tree.frames) == before == cfg.steps_per_round*cfg.rounds
    metrics.pop("stage_events", None)
    result["evaluation"] = metrics
    if advisor:
        result["evaluation"].update(advisor.finish())
    save()
    return (task, seed, metrics["mean_steps"], metrics["mean_return"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode")
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--replication", action="store_true")
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run, args.root, task, seed, args.mode)
                for task, seed in (REPLICATION if args.replication else JOBS)
                if not args.seeds or seed in args.seeds]
        for job in as_completed(jobs):
            print(job.result(), flush=True)
