"""Matched real streams for partition continuity, concept use and tree-backed replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from core.arch import StageBridge
from probes.architecture_learning_trace import trace_system
from probes.stage_demand_lifetime import fit


def audit_partitions(archive):
    results = []
    for file in sorted(archive.glob("*/*/trace.json")):
        trace = json.loads(file.read_bytes())
        memory = json.loads(file.with_name("memory.json").read_bytes())
        b = StageBridge(reward_mode="first", action_contrast=True,
                        rule_memory=True, partition_memory=True)
        held = False
        for i, block in enumerate(trace["rounds"], 1):
            fit(memory, i*500, 2000, b)
            pm = b.partition_memory
            if held:
                assert pm.report["tested"] == trial
            results.append(dict(seed=trace["seed"], task=trace["task"], round=i,
                                original=block["partition_memory"]["status"], carried=held,
                                held_rules=sum(bool(e.get("held")) for e in b.rule_memory.report["events"]),
                                **pm.report))
            held = pm.report["status"] == "insufficient" and pm.forecasts is not None
            trial = pm.candidate.schema if held else None
    return results


def train(out, task, seed, mode, rounds):
    system = trace_system(task, seed, joint=True,
                          frame_window=0 if mode == "list" else 256,
                          shared_concept_slots=12 if mode == "shared" else 0)
    cfg, tree, bridge = system.config, system.experience_tree, system.stage_bridge
    replay = [] if mode == "list" else tree.replay_window(cfg.replay_size)
    result = dict(task=task, mode=mode, seed=seed, rounds=[])
    path = out / f"{seed}_{mode}.json"
    for i in range(rounds):
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon*cfg.epsilon_decay**i)
        batch = system.collect_round(cfg.steps_per_round)
        replay.extend(batch)
        if mode == "list":
            while len(replay) > cfg.replay_size and replay[0].episode != replay[-1].episode:
                replay = [r for r in replay if r.episode != replay[0].episode]
        system.fit(list(replay))
        bank = system.node_bank
        shared = bridge._shared
        selected = {shared.roots[c-bridge._condition_width]
                    for rule in bridge.exit_conditions.values() for c in rule.members
                    if c >= bridge._condition_width}
        result["rounds"].append(dict(
            actions=[int(b.action) for b in batch], rows=len(replay),
            hot=len(tree.frames.hot) if mode != "list" else len(tree.frames),
            partition=bridge.partition_memory.report,
            nodes={k:v.origin for k, v in bank.derived_nodes.items()},
            world=list(system.world.concepts.roots) if system.world.concepts else [],
            stage_candidates=list(shared.roots) if shared else [], stage_selected=sorted(selected)))
        path.write_text(json.dumps(result), encoding="utf8")
    metrics = system.evaluate(worlds=1, seed_base=2_000_000+seed*1000, details=True)
    result["steps"] = metrics["mean_steps"]
    assert len(tree.frames) == rounds*cfg.steps_per_round
    path.write_text(json.dumps(result), encoding="utf8")
    return seed, mode, result["steps"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.archive:
        data = audit_partitions(args.archive)
        (args.out / "partition_replay.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    jobs = (("cartpole_lag2", 18021), ("flappy", 2701), ("pendulum", 41))
    with ProcessPoolExecutor(max_workers=9) as pool:
        runs = [pool.submit(train, args.out, task, seed, mode, args.rounds)
                for task, seed in jobs for mode in ("list", "tree", "shared")]
        for run in as_completed(runs):
            print(run.result(), flush=True)
    for _, seed in jobs:
        a, b = [json.loads((args.out / f"{seed}_{mode}.json").read_bytes())
                for mode in ("list", "tree")]
        for left, right in zip(a["rounds"], b["rounds"]):
            assert right["hot"] <= 256
            assert left["actions"] == right["actions"] and left["rows"] == right["rows"]
        assert a["steps"] == b["steps"]
