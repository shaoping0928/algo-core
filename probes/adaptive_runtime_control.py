"""Measure real host calls and outcomes with optional planning.

Run python -m probes.adaptive_runtime_control for the full comparison, or
add --tasks CueWorld for just the six decision streams. Each frozen result
is checked against calls to the host policy and a snapshot of the runtime.
"""
import argparse
from collections import Counter
from copy import deepcopy
from itertools import permutations
import json
from math import fsum
from pathlib import Path
import pickle
from random import Random
from unittest.mock import patch

from core.arch import AdaptiveRuntime, SystemConfig, TransitionState, build_search_system
from probes.decision_runtime_control import _model
from probes.rule_trajectory_audit import FACTORIES
from tests.test_action_decision import CueWorld


def _collect(system, steps=None):
    with patch.object(system.behavior, "act", wraps=system.behavior.act) as actor:
        rows = system.collect_round(steps)
    calls = sum(row.info["action_decision"]["plan_called"] for row in rows)
    if calls != actor.call_count:
        raise AssertionError("recorded planning disagrees with actual behavior calls")
    return rows


def _training(rows, runtime):
    decisions = [row.info["action_decision"] for row in rows]
    calls = sum(d["plan_called"] for d in decisions)
    return dict(steps=len(rows), plan_calls=calls, direct=len(rows) - calls,
                changed=sum(d["changed"] for d in decisions),
                operations=Counter(op for d in decisions for op in d["operations"]),
                net_return=fsum(d["utility"] for d in decisions),
                cost=fsum(d["cost"] for d in decisions),
                conditions=len(runtime.conditions))


def _frozen(system, worlds, seed_base):
    runtime = system.action_decisions
    log = system.experience_tree.provenance
    before, records = pickle.dumps(runtime), log.dump()
    with patch.object(system.policy, "act", wraps=system.policy.act) as actor:
        result = system.evaluate(worlds, seed_base=seed_base, details=True)
    if pickle.dumps(runtime) != before or log.dump() != records:
        raise AssertionError("evaluation changed the runtime or published new facts")
    steps = result["world_steps"]
    report = dict(steps=steps, returns=result["world_net_returns"],
                  mean_net_return=result["mean_net_return"], plan_calls=actor.call_count)
    if runtime is None:
        if actor.call_count != sum(steps):
            raise AssertionError("unexpected policy bypass in control arm")
    else:
        stats = result["action_decision"]
        if (actor.call_count != stats["plan_calls"] or actor.call_count != stats["operations"].get("plan", 0)
                or actor.call_count + stats["direct"] != sum(steps)):
            raise AssertionError("recorded planning disagrees with actual policy calls")
        report.update(stats)
    return report


def run_cue(seed):
    config = SystemConfig(seed=38, epsilon=0., max_episode_steps=4, horizon=2,
                          experience_tree=True, provenance="adaptive")
    system = build_search_system(CueWorld, config, node_circuit_gpu=False,
                                 n_trees=3, ensemble_rounds=1, beam_width=3)
    # Keep the original policy fixed, including during training. Only the
    # runtime learns which operations to request on these recurring states.
    system.behavior.mark_fitted()
    runtime = AdaptiveRuntime(seed=seed)
    system.enable_action_decisions(runtime)
    rows = []
    checkpoints = []
    for step in range(0, 257, 64):
        if step:
            rows.extend(_collect(system, 64))
        checkpoints.append(dict(trained=step, **_frozen(system, 2, 10_000)))
    return dict(seed=seed, training=_training(rows, runtime), checkpoints=checkpoints)


def run_comparison(seed, order):
    """Reveal only the utility of a selected reply. No output labels or study hints."""
    model = AdaptiveRuntime(seed=seed, budget=3, cost=.03)
    settings = dict(artifacts={"actions": (0, 1)})
    rng = Random(seed + 1_000_000)
    checkpoints = []
    calls = Counter()
    for i in range(1, 513):
        x = rng.sample(range(2, 70), 3)
        state = TransitionState(dict(zip("abc", x)), **settings)
        run = model.issue(state, plan=lambda: 0)
        label = int(x[order[0]] < x[order[1]])
        model.settle(run, float(run.output == label))
        for step in run.trace.steps:
            if step.action.kind == "learn":
                calls[step.action.objects[1][0]] += 1
        if i not in (256, 512):
            continue
        control = deepcopy(model)
        control.conditions.clear()
        scores = Counter()
        held = Random(seed + 2_000_000)
        for trial in range(128):
            x = held.sample(range(102, 170), 3)
            state = TransitionState(dict(zip("abc", x)), **settings)
            test = model.issue(state, learn=False, plan=lambda: 0)
            other = control.issue(state, learn=False, plan=lambda: 0)
            actual = int(x[order[0]] < x[order[1]])
            scores.update(full=int(test.output == actual), without_conditions=int(other.output == actual),
                          initial=int(actual == 0), changed=int(test.output != other.output))
            if not trial:
                example = dict(x=x, answer=test.output, actual=actual, ablated=other.output,
                               offers=[dict(kind=o.kind, objects=o.objects, rule=o.rule, value=o.value)
                                       for o in test.trace.steps[0].options])
        checkpoints.append(dict(trained=i, trials=128, scores=scores,
                                example=example, studies=calls.copy()))
    return dict(seed=seed, order=order, checkpoints=checkpoints)


def run_control(name, seed=22101, worlds=3):
    """Separate changes to training experience from the final action choice."""
    base = 10_000_000 + seed + worlds
    report = dict(seed=seed, runtime_seed=0, evaluation_seed=base)
    for arm in ("original", "adaptive"):
        system = _model(FACTORIES[name], seed, arm)
        if arm == "adaptive":
            system.enable_action_decisions(AdaptiveRuntime(seed=0))
        rows = []
        for _ in range(system.config.rounds):
            system.begin_training_round()
            rows.extend(_collect(system) if arm == "adaptive" else system.collect_round())
            system.fit(rows)
        report[arm] = _frozen(system, worlds, base)
        if arm == "adaptive":
            report["training"] = _training(rows, system.action_decisions)
            system.enable_action_decisions(None)
            report["detached"] = _frozen(system, worlds, base)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = ("CueWorld", "Comparison", "Flappy", "MountainCar")
    parser.add_argument("--tasks", nargs="+", choices=tasks, default=tasks)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = {}
    for task in args.tasks:
        if task == "CueWorld":
            results[task] = [run_cue(seed) for seed in range(6)]
        elif task == "Comparison":
            results[task] = [run_comparison(101 + i*10007, order)
                             for i, order in enumerate(permutations(range(3)))]
        else:
            results[task] = run_control(task)
    payload = json.dumps(results, indent=2, allow_nan=False)
    print(payload)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf8")
