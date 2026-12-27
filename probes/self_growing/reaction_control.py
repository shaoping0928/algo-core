"""Repeat the V4 delayed-control smoke task, then vary only the frozen test starts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean

from core.arch import connect_world
from core.legacy.env.cartpole_env import DelayedCartPole
from core.self_growing.v4 import PassiveConfig, UnifiedControlAgent, UnifiedControlConfig


def run(job):
    arm, seed, starts = job
    agent = UnifiedControlAgent(
        obs_dim=5, action_space=(0, 1),
        config=UnifiedControlConfig(horizon=7, lag=2, max_rollout_seqs=32, cold_start_steps=80, seed=seed),
        passive_config=None if arm == "default" else PassiveConfig(),
    )
    if arm == "passive_only":
        agent.agent.editor.conditional_gates = False
        agent.agent.editor.reuse_branches = False
    env = connect_world(DelayedCartPole(seed=seed, lag=2, cap=500))
    train = [agent.run_episode(env, max_steps=500, train=True)["steps"] for _ in range(30)]
    learner = agent.agent
    def evidence():
        return (agent.total_steps, dict(learner.graph.port_count),
                [(n.node_id, n.status, n.shadow_trials, n.live_uses) for n in learner.graph.nodes.values()],
                learner.passive.summary() if learner.passive else None)

    before = evidence()
    same = agent.run_episode(env, max_steps=500, train=False)["steps"]
    scores = [agent.run_episode(connect_world(DelayedCartPole(seed=i, lag=2, cap=500)),
                                max_steps=500, train=False)["steps"] for i in starts]
    # Frozen advance() consumes compute and clock ticks, but no learning evidence.
    assert evidence() == before
    proposals = {r.target: r.details for r in learner.kernel.ledger.records.values()
                 if r.kind == "propose_branch" and r.details.get("response_branch")}
    promoted = [dict(step=r.ref.fact.index, node=r.target, expr=proposals[r.target]["expr"],
                     port=proposals[r.target]["port"]) for r in learner.kernel.ledger.records.values()
                if r.kind == "promote" and r.target in proposals]
    print(arm, same, scores, mean(scores), len(promoted), flush=True)
    return arm, dict(train=train, same=same, scores=scores, mean=mean(scores),
                     response_proposals=len(proposals), promoted=promoted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--starts", type=int, nargs="+", default=list(range(20, 30)))
    parser.add_argument("--output", type=Path, default=Path("results/self_growing/reaction_control.json"))
    args = parser.parse_args()
    if args.train_seed in args.starts or len(set(args.starts)) != len(args.starts):
        parser.error("Test starts must be distinct from each other and from training")
    jobs = [(arm, args.train_seed, args.starts) for arm in ("default", "passive_only", "passive")]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        rows = dict(pool.map(run, jobs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(seed=args.train_seed, starts=args.starts, rows=rows),
                                      indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
