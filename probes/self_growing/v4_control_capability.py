"""Paired read-only action tests on E6, with route-specific interventions."""
from __future__ import annotations

import argparse
import copy
from functools import partial
import json
import os
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.self_growing.v4 import ActivityConfig, UnifiedControlAgent, UnifiedControlConfig
from probes.self_growing.v4_0_unified_emergence import _PolarityFlipWorld

SEEDS = range(6)
WORLDS = range(79100, 79112)
ARMS = ("intact", "no_dynamics", "no_hazard", "no_center", "no_activity_nodes", "blank")


def held(world, sign):
    env = _PolarityFlipWorld(seed=world)
    env.polarity = sign
    env._ep = world % 2  # Cover both initial-state families in the original probe.
    return env, env.reset()


def evaluate(model, arm, sign, accepted):
    # Never call run_episode or settle during this test. Only the environment
    # state advances. Control accounting counters belong to the disposable view.
    agent = copy.copy(model)
    agent.agent = copy.copy(model.agent)
    agent.agent.kernel = copy.copy(model.agent.kernel)
    agent.agent.kernel.charge_cost = lambda *a, **k: None
    graph = agent.agent.graph = copy.copy(model.agent.graph)
    graph.invalidate_topo()
    if arm == "no_activity_nodes":
        blocked = set(accepted)
        for nid in graph.active_topological_order():
            if blocked.intersection(graph.nodes[nid].deps):
                blocked.add(nid)
        graph.nodes = {n: nd for n, nd in graph.nodes.items() if n not in blocked}
        graph.invalidate_topo()
    if arm in ("no_dynamics", "blank"):
        # Use the ordinary, action-independent fallback, leaving hazard readout intact.
        _, hazard, selected = agent._select_rollout_nodes()
        chosen = {p: nid for p, nid in selected.items() if not p.startswith("dx")}
        agent._select_rollout_nodes = lambda: ([], hazard, chosen)
    if arm in ("no_center", "blank"):
        agent._ctrl_mask = np.zeros_like(agent._ctrl_mask)
    if arm == "blank":
        agent._eval_system1_reflex = lambda *args: (None, None, 0.)

    counts = Counter()
    original_memory = agent._eval_memory_pain_batch
    original_chain = agent._eval_chain_batch

    def memory(mat, base):
        if arm in ("no_hazard", "blank"):
            return np.zeros_like(base), False
        result, available = original_memory(mat, base)
        counts["memory_adjusted_rows"] += int(np.count_nonzero(base != result))
        return result, available

    def chain(mat, ids, size):
        cost = original_chain(mat, ids, size)
        counts.update(n for n in ids if n in mat)
        return cost

    agent._eval_chain_batch = chain
    agent._eval_memory_pain_batch = memory
    dx, risk, selected = agent._select_rollout_nodes()
    episodes = []
    for world in WORLDS:
        env, state = held(world, sign)
        actions = []
        for _ in range(120):
            action, mode, _, _ = agent.choose_action(state, train=False)
            counts[mode] += 1
            actions.append(action)
            state, _, done = env.step(action)
            if done:
                break
        episodes.append(dict(world=world, steps=len(actions), actions=actions))
    return dict(mean_steps=mean(e["steps"] for e in episodes), counts=counts,
                selected=selected, dx_chain=dx, hazard_chain=risk, episodes=episodes)


def effect_check(model, sign):
    # Offline only. Neither counterfactual state is fed back to the learner.
    dx, _, chosen = model._select_rollout_nodes()
    effects = []
    for world in WORLDS:
        _, s = held(world, sign)
        pred, _ = model._step_dynamics_batch(np.stack([s, s]), None,
                                             np.array([0., 1.]), dx, chosen)
        truth = [held(world, sign)[0].step(a)[0][0] for a in (0, 1)]
        effects.append(dict(world=world, state=s.tolist(), true=float(truth[1]-truth[0]),
                            predicted=float(pred[1, 0]-pred[0, 0])))
    return effects


def assess(model, sign, *, all_arms=True):
    graph = model.agent.graph
    graph.active_topological_order()  # Materialize the memoized order before hashing.
    before = pickle.dumps(model)
    accepted = [r.target for r in model.agent.kernel.ledger.records.values()
                if r.kind == "activity_feedback" and r.status == "accepted"]
    reports = {arm: evaluate(model, arm, sign, accepted)
               for arm in (ARMS if all_arms else ("intact",))}
    for r in reports.values():
        for x, y in zip(r["episodes"], reports["intact"]["episodes"]):
            assert x["world"] == y["world"]
            x["first_divergence"] = next((i for i, (a, b) in enumerate(zip(x["actions"], y["actions"]))
                                          if a != b), None)
            assert x["steps"] == y["steps"] or x["first_divergence"] is not None
    effects = effect_check(model, sign)
    assert before == pickle.dumps(model), "probe mutated the trained agent"
    return dict(arms=reports, polarity=sign, activity_accepted=accepted, effects=effects,
                nodes={n: nd.display() for n, nd in graph.active_nodes().items()},
                pain_policies=[p.format() for p in graph.memory.active_policies("pain").values()])


def run(seed, *, growth=False, adaptive=False):
    env = _PolarityFlipWorld(seed=600+seed)
    config = ActivityConfig(independent_growth=growth, adaptive_history=adaptive)
    agent = UnifiedControlAgent(2, (0, 1), activity_config=config,
                                config=UnifiedControlConfig(horizon=2, cold_start_steps=40, seed=seed),
                                stream=f"v4_e6_{seed}")
    for _ in range(35):
        agent.run_episode(env, max_steps=120, train=True)
    row = dict(seed=seed, pre=assess(agent, 1.), switch=assess(agent, -1., all_arms=False))
    # Retain the eight original E6 evaluation episodes, which update the live
    # graph. The extra probes above and below are independent of this stream.
    for _ in range(8):
        agent.run_episode(env, max_steps=120, train=False)
    env.polarity = -1.
    row["before_adaptation"] = assess(agent, -1., all_arms=False)
    for _ in range(20):
        agent.run_episode(env, max_steps=120, train=True)
    row["post"] = assess(agent, -1.)
    row["old_physics"] = assess(agent, 1., all_arms=False)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--growth", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--output")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(partial(run, growth=args.growth, adaptive=args.adaptive), args.seeds))
    summary = {}
    for phase in ("pre", "switch", "before_adaptation", "post", "old_physics"):
        effects = [e for r in rows for e in r[phase]["effects"]]
        summary[phase] = dict(
            sign_correct=sum(e["true"]*e["predicted"] > 0 for e in effects),
            effect_mae=mean(abs(e["true"]-e["predicted"]) for e in effects),
            mean_steps={a: mean(r[phase]["arms"][a]["mean_steps"] for r in rows)
                        for a in rows[0][phase]["arms"]})
    suffix = ("_growth" if args.growth else "") + ("_adaptive" if args.adaptive else "")
    out = ROOT / f"results/self_growing/capability/control_e6{suffix}.json"
    if args.output:
        out = Path(args.output)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(dict(summary=summary, rows=rows, config=vars(args)), allow_nan=False),
                   encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
