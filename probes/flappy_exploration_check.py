"""Pair frozen episodes with different random action rates or training schedules."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.arch.world import ConnectedWorld
from core.legacy.env.flappy import BIRD_X
from probes import property_concept_audit as audit


def run(job):
    seed, epsilon, schedule, history, horizon = job
    config, build = audit.SystemConfig, audit.build_search_system
    rounds = 3 if schedule is None else 4
    systems, training = [], []
    trace, step = audit.trace_round, ConnectedWorld.step

    def configure(**kw):
        return config(**dict(kw, max_episode_steps=240, max_history=history, horizon=horizon))

    def remember(*args, **kw):
        system = build(*args, **kw)
        systems.append(system)
        return system

    def collect(system):
        cfg = system.config
        if schedule == "decay":
            system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**len(training))
        episodes = []

        def watch(env, action):
            if env.world.t == 0:
                episodes.append(dict(contact=False, cleared=0, frames=0))
            return measure(episodes[-1], env, action)

        with patch.object(ConnectedWorld, "step", watch):
            rows, log = trace(system)
        assert sum(e["frames"] for e in episodes) == len(rows)
        training.append(dict(epsilon=system.behavior.epsilon, episodes=episodes))
        return rows, log

    def measure(record, env, action):
        w = env.world
        x = w.pipes[0][0] - BIRD_X
        transition = step(env, action)
        dx = x - w.speed
        record["frames"] += 1
        record["contact"] |= abs(dx) < .06
        record["cleared"] += int(x > -.06 >= dx and not transition[2])
        if transition[2]:
            record["terminal"] = "upper" if w.y > 1 else "lower" if w.y < 0 else "other"
        return transition

    with (patch.object(audit, "SystemConfig", configure),
          patch.object(audit, "build_search_system", remember),
          patch.object(audit, "trace_round", collect)):
        audit.run(("Flappy", seed, rounds, None))
    system, = systems
    bank = system.world.rule_bank
    assert not bank.control.allowed()
    clocks = [m.clock for m in bank.learners]
    digest = sha256()
    for f in system.experience_tree.frames:
        digest.update(repr((f.episode, f.step, tuple(f.before), f.action, tuple(f.after))).encode())
    assert len(system.experience_tree.frames) == rounds*384
    policy = system.policy
    act = policy.act
    rows = []
    start = (2000000 if schedule is None else 3000000) + seed
    bridge = system.stage_bridge
    bonus = bridge.stage_bonus
    gates, targets, calls, details = Counter(), Counter(), [], {}

    def inspect_bonus(states):
        values = bonus(states)
        calls.append(bool(np.any(values)))
        return values

    def choose(state, history):
        t = current["frames"]
        if draws[t] < epsilon:
            policy.last_plan = None
            current["random"] += 1
            return int(actions[t])
        calls.clear()
        demand = bridge.demand
        action = act(state, history=history)
        scores = policy.last_plan.components
        if demand is None:
            gate = "no_demand"
        else:
            targets[f"{demand.stage_signal} / {demand.factor_id}"] += 1
            if not calls:
                gate = "not_scored"
            elif demand.confidence < bridge.min_stage_confidence:
                gate = "confidence"
            elif bridge._low_return(demand.stage_signal):
                gate = "low_return"
            elif bridge._credit_weight(demand) <= 0:
                gate = "credit"
            elif bridge._demand_value() <= 0:
                gate = "value"
            elif not any(calls):
                gate = "no_hit"
            else:
                gate = "some_bonus"
            assert any(calls) == (gate == "some_bonus")
            if gate in ("not_scored", "credit"):
                key = bridge.return_key(demand)
                held = bool(bridge.factor_satisfied(state.as_array()[None])[0])
                label = repr((gate, held, key))
                if label not in details:
                    # A nearby historical route is diagnostic only. Substituting
                    # it for the exact key could invalidate the learned evidence.
                    others = [old for old in bridge._route_beliefs
                              if (old.source, old.target, old.factor) == (key.source, key.target, key.factor)]
                    item = bridge.factor_evidence(demand)
                    details[label] = dict(count=0, held=held, gate=gate, key=key._asdict(),
                                          exact=key in bridge._route_beliefs, prior_entries=len(others),
                                          other_schema=sum(old.schema != key.schema for old in others),
                                          support=int(item.support) if item else None,
                                          credit=float(item.credit) if item else None,
                                          historical_routes=len(bridge._route_beliefs))
                details[label]["count"] += 1
        gates[gate] += 1
        current["demand"] += int(demand is not None)
        current["factor"] += int(demand is not None and demand.factor_id is not None)
        current["bonus"] += int(scores["stage_bonus"] != 0.)
        current["stage_changed"] += int(scores["local_action"] != action)
        return action

    def observe(env, action):
        return measure(current, env, action)

    with (patch.object(policy, "act", choose), patch.object(ConnectedWorld, "step", observe),
          patch.object(bridge, "stage_bonus", inspect_bonus)):
        for world in range(start, start+12):
            rng = np.random.default_rng(world)
            draws = rng.random(240)
            actions = rng.choice(policy.action_space, 240)
            current = dict(world=world, random=0, frames=0, contact=False, cleared=0,
                           terminal="cap", demand=0, factor=0, bonus=0, stage_changed=0)
            result = system.evaluate(1, seed_base=world)
            assert result["mean_steps"] == current["frames"]
            rows.append(current)
    assert clocks == [m.clock for m in bank.learners] and not bank.control.allowed()
    return dict(seed=seed, epsilon=epsilon, digest=digest.hexdigest(), episodes=rows,
                gates=gates, targets=targets, route_details=list(details.values()),
                history=history, horizon=horizon, schedule=schedule, training=training)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--training", action="store_true", help="compare fixed vs decayed training rates")
    parser.add_argument("--stage", action="store_true", help="trace the zero-noise three-fit comparison alone")
    args = parser.parse_args()
    seeds, rates = (7301, 12101, 12301), (.4, .05, 0.)
    if args.stage:
        if args.training:
            parser.error("use either --stage or --training")
        jobs = [(s, 0., None, 5, 6) for s in seeds]
    elif args.training:
        jobs = [(s, 0., mode, h, d) for s in seeds for mode in ("fixed", "decay")
                for h, d in product((2, 5), (3, 6))]
    else:
        jobs = [(s, rate, None, 5, 6) for s in seeds for rate in rates]
    with ProcessPoolExecutor(max_workers=min(len(jobs), 12)) as pool:
        results = list(pool.map(run, jobs))
    if not args.training:
        for seed in seeds:
            assert len({r["digest"] for r in results if r["seed"] == seed}) == 1
    for r in results:
        episodes = r["episodes"]
        print(r["seed"], r["epsilon"], r["schedule"], r["history"],
              np.mean([e["frames"] for e in episodes]), sum(e["contact"] for e in episodes),
              sum(e["cleared"] for e in episodes))
    out = Path("results/feedback_integrity/rule_context") / (
        "flappy_stage_gates.json" if args.stage else
        "flappy_training_schedule.json" if args.training else "flappy_exploration_check.json")
    if args.stage:
        original = json.loads(out.with_name("flappy_exploration_check.json").read_text(encoding="utf8"))
        for r in results:
            prev, = [v for v in original if v["seed"] == r["seed"] and not v["epsilon"]]
            assert prev["digest"] == r["digest"] and prev["episodes"] == r["episodes"]
            print(r["seed"], r["gates"], r["targets"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
