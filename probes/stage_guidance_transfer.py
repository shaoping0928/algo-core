"""Cross-task check of stage review on fresh frozen worlds, no task features."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from statistics import mean
from unittest.mock import patch

from core.arch import SystemConfig, WindowMemory, build_search_system
from probes.rule_retention_audit import FACTORIES
from probes.stage_guidance_check import ARMS, ROOT

OPTIONS = dict(ARMS, shadow=ARMS["review"], delayed=ARMS["review"])


def build_transfer_system(task, seed, arm, **options):
    """Share the training protocol with factual stage trace probes."""
    factory = FACTORIES[task]
    cfg = SystemConfig(steps_per_round=384, rounds=4, max_episode_steps=240, max_history=5,
                       epsilon=.4, horizon=6, seed=seed, experience_tree=True)
    return build_search_system(
        factory, cfg, memory=WindowMemory(factory(seed).obs_dim, 2), node_circuit_gpu=False,
        n_trees=4, min_leaf=2, step_stride=1, beam_width=6, ensemble_rounds=1,
        residual_rules=True, world_rule_review=True, world_rule_affine=True,
        world_rule_sharing=True, world_rule_properties=True,
        stage_search=True, concept_growth=True, shared_concept_slots=12,
        stage_return_horizon=cfg.horizon if arm == "delayed" else 0, **OPTIONS[arm], **options)


def collect(job):
    task, seed, arm = job
    system = build_transfer_system(task, seed, arm)
    cfg = system.config
    planner = system.policy.planner
    weight = planner.stage_bonus_weight
    if arm == "shadow":
        planner.stage_bonus_weight = 0.
    bridge = system.stage_bridge
    act = system.policy.act
    training = []
    rounds = []
    switches = {}
    digest = sha256()

    def choose_training(state, history):
        action = act(state, history=history)
        scores = system.policy.last_plan.components
        if action != scores["local_action"]:
            i = len(system.experience_tree.frames)
            route = bridge.return_key()
            switches[i] = dict(index=i, local=int(scores["local_action"]), chosen=int(action),
                               route=route._asdict() if route else None, bonus=scores["stage_bonus"],
                               gap=scores["local_cost_gap"])
        return action

    for _ in range(cfg.rounds):
        system.begin_training_round()
        before = planner.stage_changes
        with patch.object(system.policy, "act", choose_training):
            rows = system.collect_round()
        rounds.append(planner.stage_changes - before)
        for i, r in enumerate(rows, start=len(training)):
            if i in switches:
                assert switches[i]["chosen"] == r.action
                switches[i].update(episode=r.episode, step=r.step, before=r.obs.tolist(),
                                   prefix=digest.hexdigest())
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
        training.extend(rows)
        system.fit(training)
        assert not system.world.rule_bank.control.allowed()
    counts = Counter()

    def choose(state, history):
        action = act(state, history=history)
        scores = system.policy.last_plan.components
        counts["steps"] += 1
        counts["requests"] += int(bridge.demand is not None)
        counts["credit"] += int(bridge.demand is not None and bridge._credit_weight(bridge.demand) > 0.)
        counts["selected_bonus"] += int(scores["stage_bonus"] != 0.)
        counts["changes"] += int(action != scores["local_action"])
        return action

    def frozen():
        return [system.evaluate(1, seed_base=4_000_000 + seed + i) for i in range(12)]

    planner.stage_bonus_weight = weight
    with patch.object(system.policy, "act", choose):
        results = frozen()
    planner.stage_bonus_weight = 0.
    local = frozen()
    lengths = [int(r["mean_steps"]) for r in results]
    assert counts["steps"] == sum(lengths)
    return dict(task=task, seed=seed, arm=arm, digest=digest.hexdigest(), counts=counts,
                training_changes=rounds, switches=list(switches.values()),
                steps=lengths, returns=[r["mean_net_return"] for r in results],
                local=[r["mean_net_return"] for r in local])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=list(FACTORIES),
                        default=["DelayedCartPole", "PointMassGoal", "RegimePointMass"])
    parser.add_argument("--out", type=str, default="stage_guidance_transfer.json")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7301, 12101, 12301])
    parser.add_argument("--arms", nargs="+", choices=list(OPTIONS),
                        default=["original", "both", "review"])
    args = parser.parse_args()
    tasks, seeds, arms = args.tasks, args.seeds, args.arms
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(collect, product(tasks, seeds, arms)))
    for task, arm in product(tasks, arms):
        selected = [r for r in rows if (r["task"], r["arm"]) == (task, arm)]
        print(task, arm, mean(v for r in selected for v in r["returns"]),
              sum((Counter(r["counts"]) for r in selected), Counter()))
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/args.out).write_text(
        json.dumps(rows, indent=2, allow_nan=False), encoding="utf8")
