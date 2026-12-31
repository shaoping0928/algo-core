"""Frozen Flappy replay and training-time register audit for V4 self_meta.

Use python -B -m probes.self_growing.v4_register_control after v4_flappy_risk_coverage.
The baseline scores are from the coverage run. Replay baseline training for the
cost and action history that were not part of those scores.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from itertools import accumulate
from math import fsum
import json
from statistics import mean

from core.arch import connect_world
from core.legacy.env.flappy import Flappy
from core.self_growing.v4 import UnifiedControlAgent, UnifiedControlConfig
from probes.self_growing.v4_flappy_risk_coverage import ROOT, evaluate


DEST = ROOT / "results/self_growing"
PREFIX = "wire_prev|register|"


def train(key):
    seed, trials = key
    agent = UnifiedControlAgent(obs_dim=6, action_space=(0, 1), config=UnifiedControlConfig(
        horizon=5, lag=0, max_rollout_seqs=32, cold_start_steps=80, enable_self_meta=True, seed=seed),
        stream=f"v4_flappy_self_meta_{seed}")
    env = connect_world(Flappy(seed=seed, max_t=500))
    learner = agent.agent
    graph, kernel = learner.graph, learner.kernel
    assert kernel.config.register_trials == 0 and agent.total_steps == 0
    kernel.config = replace(kernel.config, register_trials=trials)
    nodes = {}
    fit_winners = Counter()
    duplicates = Counter()
    settle = learner.settle
    canonical = graph.has_canonical

    def check_key(target_port, canonical_key):
        found = canonical(target_port, canonical_key)
        # _edit_wire_prev queries the key of the best training fit before validation.
        if canonical_key.startswith(PREFIX):
            fit_winners[target_port] += 1
            duplicates[target_port] += int(found)
        return found

    def observe(frozen, targets, *args, **kwargs):
        previous = {nid: graph.nodes[nid].live_uses for nid in nodes if nid in graph.nodes}
        report = settle(frozen, targets, *args, **kwargs)
        for nid, node in graph.nodes.items():
            if not node.canonical_key.startswith(PREFIX):
                continue
            record = nodes.setdefault(nid, dict(port=node.target_port, key=node.canonical_key,
                label=node.label, changes=[], live=0, chosen=0, shadow=0, planned=0, reflex=0))
            if not record["changes"] or record["changes"][-1][2] != node.status:
                record["changes"].append([agent.total_steps, frozen.step, node.status])
            record["live"] += max(0, node.live_uses - previous.get(nid, 0))
            if node.target_port in targets:
                record["shadow"] += int(nid in frozen.shadow_preds.get(node.target_port, {}))
                record["chosen"] += int(nid == frozen.chosen_nodes.get(node.target_port))
        return report

    learner.settle = observe
    graph.has_canonical = check_key
    episodes = []
    decisions = []
    while agent.total_steps < 5000:
        out = agent.run_episode(env, max_steps=min(500, 5000 - agent.total_steps), train=True)
        episodes.append(out["steps"])
        for event in agent.last_episode_trace:
            decisions.append((event["mode"], int(event["action"])))
            if event["plan"] is not None:
                for nid in event["plan"].used:
                    if nid in nodes:
                        nodes[nid]["planned"] += 1
    del learner.settle, graph.has_canonical
    assert agent.total_steps == 5000
    for nid, record in nodes.items():
        node = graph.nodes.get(nid)
        record["final"] = node.status if node is not None else "removed"
        record["active"] = bool(node and node.is_active)
        record["reflex"] = agent._s1_uses.get(nid, 0)
    counts = Counter()
    for op in kernel.ledger.records.values():
        if op.kind == "register_trials":
            counts[op.target] += dict(op.details)["trials"]
    stats = dict(seed=seed, register_trials=trials, training=episodes, trials_by_port=dict(counts),
                 decisions=decisions, fit_winners=dict(fit_winners), duplicates=dict(duplicates),
                 proposals=sum(op.kind == "propose_wire_prev" and op.details["label"].find("register(") >= 0
                               for op in kernel.ledger.records.values()),
                 trials=sum(counts.values()), search_cost=fsum(
                     op.cost for op in kernel.ledger.records.values() if op.kind == "register_trials"),
                 total_cost=kernel.total_cost_spent, nodes=nodes, registered=len(nodes),
                 used=sum(r["live"] for r in nodes.values()), active=sum(r["active"] for r in nodes.values()))
    print(seed, trials, "training finished", stats["trials"], stats["registered"], stats["used"], flush=True)
    if trials:
        rows = evaluate(agent)
        stats.update(rows=rows, mean_steps=mean(r["steps"] for r in rows))
    return stats


def compare():
    path = DEST / "v4_flappy_risk_coverage.json"
    baseline = {r["seed"]: r for r in json.loads(path.read_text(encoding="utf8"))["runs"]}
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(train, [(s, t) for t in (256, 0) for s in (0, 2)]))
    pairs = []
    for current, check in zip(runs[:2], runs[2:], strict=True):
        seed = current["seed"]
        original = baseline[seed]
        assert check["seed"] == seed
        assert [r["frames"] for r in original["training"]] == list(accumulate(check["training"]))
        assert [r["world"] for r in current["rows"]] == [r["world"] for r in original["rows"]]
        steps = list(zip(check["decisions"], current.pop("decisions"), strict=True))
        diff = [dict(frame=i+1, baseline=a, register=b) for i,(a,b) in enumerate(steps) if a != b]
        pairs.append(dict(seed=seed, baseline_rows=original["rows"], baseline_mean=original["mean_steps"],
                          baseline_cost=check["total_cost"], training_matches=current["training"] == check["training"],
                          cost_delta=current["total_cost"]-check["total_cost"],
                          mode_or_action_changes=len(diff), first_change=diff[0] if diff else None,
                          action_changes=sum(a[1] != b[1] for a,b in steps),
                          register=current, delta=current["mean_steps"] - original["mean_steps"]))
    source = ROOT / "core/self_growing/v4/register_wiring.py"
    return dict(baseline=path.name, wiring_sha256=sha256(source.read_bytes()).hexdigest(),
                seeds=[0,2], worlds=list(range(9100, 9108)), training_steps=5000, eval_cap=2000, pairs=pairs)


if __name__ == "__main__":
    (DEST / "v4_register_control.json").write_text(json.dumps(compare(), indent=2, allow_nan=False,
                                                              default=lambda x: x.item()), encoding="utf8")
