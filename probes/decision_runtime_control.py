"""Check host compatibility and separate training effects from frozen revisions.

Use the old control environments and their trajectory recorder. A deliberately
coarse revision arm can cycle to the next legal action. It is not given a
task-specific policy. Terminal and delayed effects may escape immediate credit.
"""
import json
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.arch import (DecisionRuntime, FunctionTransition, SystemConfig, TransitionResult,
                       TransitionSpec, WindowMemory, build_search_system)
from probes.rule_trajectory_audit import FACTORIES, _evaluate


def _inspect(state):
    return TransitionResult(True, state.with_values({"abs_x0": abs(state.values["x0"])}))


def _cycle(state):
    actions = state.artifacts["actions"]
    index = actions.index(state.values["initial"])
    return TransitionResult(True, state.with_values({"output": actions[(index + 1) % len(actions)]}))


def _model(factory, seed, arm):
    cfg = SystemConfig(steps_per_round=128, rounds=2, max_episode_steps=200,
                       horizon=3, epsilon=.4, max_history=3, seed=seed,
                       experience_tree=True, provenance=f"regression-{arm}")
    dim = factory(seed).obs_dim
    system = build_search_system(factory, cfg, memory=WindowMemory(dim, 2), node_circuit_gpu=False,
                                 n_trees=4, min_leaf=2, step_stride=1, beam_width=6,
                                 ensemble_rounds=1, drop_terminal=True)
    if arm == "inspect":
        op = FunctionTransition(TransitionSpec("inspect", inputs=("x0",), outputs=("abs_x0",)), _inspect)
        system.enable_action_decisions(DecisionRuntime(
            ("initial", *(f"x{i}" for i in range(dim))), [op], budget=1))
    if arm == "cycle":
        op = FunctionTransition(TransitionSpec("cycle", inputs=("initial", "actions"),
                                               outputs=("output",)), _cycle)
        system.enable_action_decisions(DecisionRuntime(("initial",), [op], budget=1))
    return system


def _same(a, b):
    return (len(a) == len(b) and all(
        x.action == y.action and x.signal == y.signal and np.array_equal(x.obs, y.obs)
        and np.array_equal(x.next_obs, y.next_obs) for x, y in zip(a, b)))


def _divergences(rows, other, traces):
    """Match the common prefix, then date later differences in the trajectories."""
    by_step = {(row.episode, row.step): row for row in other}
    events = {}
    for row, trace in zip(rows, traces, strict=True):
        base = by_step.get((row.episode, row.step))
        if row.episode in events:
            if base is not None:
                event = events[row.episode]
                if not np.array_equal(row.next_obs, base.next_obs):
                    event.setdefault("first_different_next_obs", row.step)
                if row.signal != base.signal:
                    event.setdefault("first_different_signal", row.step)
            continue
        if base is None:
            raise AssertionError("missing common prefix")
        if not np.array_equal(row.obs, base.obs):
            raise AssertionError("different inputs before an intervention")
        if row.action == base.action:
            continue
        step = trace.steps[0]
        events[row.episode] = dict(
            step=row.step, initial=base.action, selected=row.action,
            reason=step.reason, readings=step.action.readings, obs=row.obs.tolist(),
            offers={o.kind: dict(value=o.value, support=o.support) for o in step.options},
            initial_signal=base.signal.dopamine - base.signal.pain,
            selected_signal=row.signal.dopamine - row.signal.pain,
            same_next_observation=bool(np.array_equal(row.next_obs, base.next_obs)))
        if not events[row.episode]["same_next_observation"]:
            events[row.episode]["first_different_next_obs"] = row.step
        if row.signal != base.signal:
            events[row.episode]["first_different_signal"] = row.step
    return events


def run(name, seed=22101, worlds=3):
    report = {}
    base = 10_000_000 + seed + worlds
    for arm in ("original", "inspect", "cycle"):
        system = _model(FACTORIES[name], seed, arm)
        train = []
        for _ in range(system.config.rounds):
            system.begin_training_round()
            train.extend(system.collect_round())
            system.fit(train)
        attached = system.action_decisions
        log = system.experience_tree.provenance
        before, history = pickle.dumps(attached), log.dump()
        if arm == "cycle":
            traces = []
            issue = attached.issue

            def traced(*args, **kwargs):
                prediction = issue(*args, **kwargs)
                traces.append(prediction.trace)
                return prediction

            with patch.object(attached, "issue", traced):
                rows, returns = _evaluate(system, worlds, base)
        else:
            rows, returns = _evaluate(system, worlds, base)
        result = dict(train=len(train), steps=len(rows), returns=returns)
        if arm == "original":
            ref_train, ref_test, weights = train, rows, system.world.weights.copy()
        else:
            decisions = [row.info["action_decision"] for row in train]
            result.update(training_changes=sum(d["changed"] for d in decisions),
                          training_work=sum(len(d["operations"]) - 1 for d in decisions))
            details = system.evaluate(worlds, seed_base=base, details=True)
            if details["world_net_returns"] != returns:
                raise AssertionError("inconsistent frozen replay")
            result["evaluation"] = details["action_decision"]
            if pickle.dumps(attached) != before or history != log.dump():
                raise AssertionError("evaluation changed runtime or published facts")
            if arm == "inspect":
                if (not _same(train, ref_train) or not _same(rows, ref_test)
                        or not np.array_equal(system.world.weights, weights)):
                    raise AssertionError("an observation-only operator changed behavior")
            else:
                # Identical fitted host and seeds, remove only the last action decision.
                system.enable_action_decisions(None)
                detached, result["detached_returns"] = _evaluate(system, worlds, base)
                result["first_differences"] = _divergences(rows, detached, traces)
        report[arm] = result
    return report


if __name__ == "__main__":
    results = {name: run(name) for name in FACTORIES}
    print(json.dumps(results, indent=2))
    output = Path("results/internal_decision/decision_runtime_control.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
