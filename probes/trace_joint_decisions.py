"""Reproduce a joint training trace, inspect virtual-bridge costs at first divergence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from probes.architecture_learning_trace import trace_system
from probes.audit_joint_mechanisms import paired


def trace(path):
    report = json.loads(path.read_bytes())
    pairs = {r["world"]: r for r in paired(report) if "first" in r}
    memory = json.loads(path.with_name("memory.json").read_bytes())
    system = trace_system(report["task"], report["seed"], joint=True)
    cfg = system.config
    rows = []
    for i in range(cfg.rounds):
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        batch = system.collect_round(cfg.steps_per_round)
        start = i * cfg.steps_per_round
        for f, x in zip(memory["frames"][start:start+len(batch)], batch, strict=True):
            assert x.action == f["action"] and np.array_equal(x.obs, f["before"])
        rows = (rows+batch)[-cfg.replay_size:]
        system.fit(rows)

    planner = system.planner
    prune = planner._prune_indices
    score = planner.score_policy.score
    act = system.policy.act
    details = {}
    snapshots = []
    step = 0

    def scored(*args, **kwargs):
        costs, local, risk, value = score(*args, **kwargs)
        if step == pair["first"]:
            details.update(base=costs, local=local, risk=risk, value=value)
        return costs, local, risk, value

    def pruned(cost, first, actions):
        if step == pair["first"]:
            decisions = []
            for a in np.unique(first):
                ids = np.flatnonzero(first == a)
                j = ids[np.argmin(cost[ids])]
                k = ids[np.argmin(details["base"][ids])]
                decisions.append(dict(action=int(a), risk=float(details["risk"][j]),
                                      value=float(details["value"][j]),
                                      stage=float(details["local"][j]-details["base"][j]),
                                      before=float(details["base"][j]),
                                      best_before=float(details["base"][k]),
                                      virtual=float(details["base"][j]-cost[j]),
                                      cost=float(cost[j])))
            snapshots.append(decisions)
        return prune(cost, first, actions)

    def action(state, history=None):
        nonlocal step
        selected = act(state, history=history)
        if step == pair["first"]:
            assert np.array_equal(state.as_array(), pair["state"])
            assert selected == pair["choice" if enabled else "without_choice"]
            pair["on" if enabled else "off"] = dict(pruning=list(snapshots),
                                                     plan=system.policy.last_plan.components)
        step += 1
        return selected

    planner.score_policy.score = scored
    planner._prune_indices = pruned
    system.policy.act = action
    for world, pair in pairs.items():
        for enabled in (True, False):
            step = 0
            snapshots.clear()
            planner.virtual_bridge_weight = report["joint"]["virtual_bridge_weight"] if enabled else 0.
            metrics = system.evaluate(worlds=1, seed_base=world, details=True)
            assert metrics["mean_steps"] == pair["steps" if enabled else "without_steps"]
    output = dict(seed=report["seed"], fast_updates=[system.value.fast_steps, system.value.fast_risk_steps],
                  worlds=list(pairs.values()))
    path.with_name("decisions.json").write_text(json.dumps(output, indent=2), encoding="utf8")
    return report["seed"], len(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(trace, parser.parse_args().traces):
            print(result)
