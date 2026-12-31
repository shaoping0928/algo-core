"""Measure whether the V4 planner sees distinct hazards on the same eight worlds.

Train with the v4_flappy_5000 self_meta protocol. Compare the frozen default
and planning-only policies on the same eight evaluation seeds at a cap of 2000.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from statistics import mean

import numpy as np

from core.arch import connect_world
from core.legacy.env.flappy import Flappy
from core.self_growing.v4 import UnifiedControlAgent, UnifiedControlConfig
from probes.self_growing.v4_flappy_failure_trace import result
from probes.self_growing.v4_flappy_5000 import ROOT


def measure(seed):
    agent = UnifiedControlAgent(obs_dim=6, action_space=(0, 1), config=UnifiedControlConfig(
        horizon=5, lag=0, max_rollout_seqs=32, cold_start_steps=80, enable_self_meta=True, seed=seed),
        stream=f"v4_flappy_self_meta_{seed}")
    train_env = connect_world(Flappy(seed=seed, max_t=500))
    training = []
    while agent.total_steps < 5000:
        episode = agent.run_episode(train_env, max_steps=min(500, 5000 - agent.total_steps), train=True)
        training.append(dict(frames=agent.total_steps, pain=episode["pain"],
                             active=len(agent.agent.graph.active_nodes("pain")),
                             readable=len(agent.agent.kernel.readable_policies("pain"))))
    assert agent.total_steps == 5000
    reflexes = {nid: dict(rule=nd.display(), uses=agent._s1_uses.get(nid, 0),
                          utility=agent._s1_utility(nid),
                          pain=agent._s1_pain_ema.get(nid), cost=agent._s1_cost_ema.get(nid))
                for nid, nd in agent.agent.graph.active_nodes("a_reflex").items()}
    rows = evaluate(agent)
    # Without a reflex decision the original is already all-planning.
    forced = evaluate(agent, force_plan=True) if any(r["system1"] for r in rows) else rows
    assert all(not r["system1"] for r in forced)
    return dict(seed=seed, training=training, rows=rows, mean_steps=mean(r["steps"] for r in rows),
                selected=agent._select_rollout_nodes()[2], pain_mean=agent.agent.graph.port_mean["pain"],
                learn_reward=agent._learn_reward, reflexes=reflexes, planner_utility=agent._s2_utility(),
                planner_pain=agent._s2_pain_ema, planner_cost=agent._s2_cost_ema,
                planner_only=forced, planner_only_mean=mean(r["steps"] for r in forced))


def evaluate(agent, force_plan=False):
    clone = deepcopy(agent)
    if force_plan:
        clone._s1_utility = lambda nid: -np.inf
    readout = clone._rollout_port
    spreads = []

    def measure_port(port, *args, **kwargs):
        values = readout(port, *args, **kwargs)
        if port == "pain":
            spreads.append(float(np.ptp(np.clip(values, 0., 2.))))
        return values

    clone._rollout_port = measure_port
    rows = []
    for world in range(9100, 9108):
        env = Flappy(seed=world, max_t=2000)
        spreads.clear()
        out = clone.run_episode(connect_world(env), max_steps=2000, train=False)
        assert len(spreads) == 5 * out["system2_steps"]
        differentiated = np.any(np.reshape(spreads, (-1, 5)) > 1e-12, axis=1)
        rows.append(dict(world=world, **result(env), system2=out["system2_steps"],
                         system1=out["system1_steps"], distinct_pain_steps=int(differentiated.sum()),
                         flaps=sum(int(e["action"]) for e in clone.last_episode_trace)))
    return rows


def main():
    with ProcessPoolExecutor(max_workers=5) as pool:
        runs = list(pool.map(measure, range(5)))
    rows = [row for run in runs for row in run["rows"]]
    summary = dict(by_seed=[run["mean_steps"] for run in runs],
                   planner_only_by_seed=[run["planner_only_mean"] for run in runs],
                   planner_only=mean(run["planner_only_mean"] for run in runs),
                   mean_steps=mean(r["steps"] for r in rows), reached_cap=sum(r["steps"] == 2000 for r in rows),
                   first_pipe=sum(72 <= r["steps"] <= 83 for r in rows),
                   system1=sum(r["system1"] for r in rows), system2=sum(r["system2"] for r in rows),
                   distinct_pain_steps=sum(r["distinct_pain_steps"] for r in rows))
    print(summary)
    path = ROOT / "results/self_growing/v4_flappy_risk_coverage.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(dict(summary=summary, runs=runs), indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
