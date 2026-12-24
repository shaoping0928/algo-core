"""Compare training decisions on paired, chronological System.run streams.

Random environment actions are identical across arms. The Reversal task
silently flips LineWalk's actuators every fifth of the run. Before the first
model prediction the score uses the identity forecast. Coverage and error on
available predictions stay separate. The first batch has no previous training
decision to score. The no_cost arm removes the decision fee only. Its actual
fit calls, sample counts and operation counts are recorded as in other arms.

Run python -m probes.adaptive_training_control. With --closed-loop, compare
the two optional decision streams with the default reward and live behavior.
"""
import argparse
from collections import Counter
import json
from math import fsum, isclose
from pathlib import Path
import pickle
from statistics import fmean
from unittest.mock import patch

import numpy as np

from core.arch import AdaptiveRuntime, LineWalk, Node, NodeBank, SystemConfig, build_reference_system
from probes.rule_trajectory_audit import mountain_car


TASKS = ("LineWalk", "Reversal", "MountainCar")
ARMS = ("replay", "fresh", "adaptive", "no_conditions", "no_cost")
SEEDS = (101, 10108, 20115)
ROUNDS, STEPS = 60, 16


class _NoConditions(AdaptiveRuntime):
    """Keep action history and pay for attempted studies. Discard fitted conditions."""
    def settle(self, *args, **kwargs):
        result = super().settle(*args, **kwargs)
        self.conditions.clear()
        return result


class _Worlds:
    reverse = False

    def __init__(self, task):
        self.task = task

    def __call__(self, seed):
        if self.task == "MountainCar":
            return mountain_car(seed)
        env = LineWalk(length=5, scalar=True, seed=seed)
        if self.reverse:
            step = env.step
            env.step = lambda action: step(1 - int(action))
        return env


def _position(row):
    return int(row.episode), int(row.step)


def _score(rows):
    """Score only newly collected, pre-fit predictions including the cold start."""
    return -fmean(row.prediction_error if row.info["prediction_available"]
                  else float(np.linalg.norm(row.next_obs - row.obs)) for row in rows)


def _arm(task, arm, seed, rounds, steps, validation_base):
    factory = _Worlds(task)
    config = SystemConfig(seed=seed, rounds=rounds, steps_per_round=steps,
                          replay_size=0 if arm == "fresh" else 4 * steps,
                          max_episode_steps=200 if task == "MountainCar" else steps,
                          epsilon=1., epsilon_decay=1., min_epsilon=1., max_history=0,
                          horizon=1, experience_tree=True, convergence_validation_worlds=1,
                          convergence_seed_base=validation_base)
    dim = factory(seed).obs_dim
    bank = NodeBank([Node(i, f"x{i}", "observed", i, i+1, True) for i in range(dim)])
    system = build_reference_system(factory, config, node_bank=bank)
    tree = system.experience_tree
    log, trajectory, origins = [], [], {}
    actual = []
    latest = ()
    collect = system.collect_round

    def capture():
        nonlocal latest
        index = len(log)
        factory.reverse = task == "Reversal" and (5 * index // rounds) % 2 == 1
        rows = collect()
        latest = tuple(map(_position, rows))
        actual.append(dict(world=[], value=[]))
        valid, losses = [], []
        for row, frame in zip(rows, tree.frames[-len(rows):], strict=True):
            key = _position(row)
            origins[key] = index
            trajectory.append((key, row.action, row.signal, tuple(row.obs), tuple(row.next_obs)))
            available = frame.prediction is not None
            if row.info["prediction_available"] != available:
                raise AssertionError("reported prediction coverage differs from the recorded forecast")
            if available:
                valid.append(row.prediction_error)
            losses.append(row.prediction_error if available
                          else float(np.linalg.norm(row.next_obs - row.obs)))
        log.append(dict(round=index, reverse=factory.reverse, samples=len(rows),
                        predicted=len(valid), error_sum=fsum(valid), loss=fmean(losses),
                        world=[], value=[]))
        return rows

    def observe_fit(head, fit):
        def measured(rows, *args, **kwargs):
            keys = tuple(map(_position, rows))
            actual[-1][head].extend(keys)
            sources = Counter(origins[key] for key in keys)
            log[-1][head].append(dict(sources))
            return fit(rows, *args, **kwargs)
        return measured

    def score(rows):
        if len(rows) != steps or tuple(map(_position, rows)) != latest:
            raise AssertionError("training feedback contains replay or evaluation rows")
        return _score(rows)

    runtime = None
    if arm in ("adaptive", "no_conditions", "no_cost"):
        cls = _NoConditions if arm == "no_conditions" else AdaptiveRuntime
        runtime = cls(seed=seed, budget=3, cost=0. if arm == "no_cost" else .03, exploration=.15)
        system.enable_training_decisions(runtime, score=score)

    with patch.object(system, "collect_round", capture), \
            patch.object(system.world, "fit", observe_fit("world", system.world.fit)), \
            patch.object(system.value, "fit", observe_fit("value", system.value.fit)):
        history = system.run()

    for i, (record, metrics) in enumerate(zip(log, history, strict=True)):
        decision = metrics.get("training_decision")
        record["decision"] = decision
        record["training_rows"] = metrics["training_rows"]
        targets = decision["targets"] if decision is not None else {"full": metrics["training_rows"]}
        for head in ("world", "value"):
            measured = actual[i][head]
            if len(measured) != targets.get("full", 0) + targets.get(head, 0):
                raise AssertionError(f"logged {head} training differs from real fits")
            if decision is not None:
                spans = decision["spans"].get("full", decision["spans"].get(head, ()))
                if measured != [(episode, j) for episode, start, end in spans for j in range(start, end)]:
                    raise AssertionError(f"logged {head} sources differ from real fit addresses")
        if runtime is not None:
            if decision is None:
                raise AssertionError("missing runtime decision")
            if i + 1 < len(log):
                if decision["feedback_round"] != i + 1 or not isclose(
                        decision["utility"], -log[i+1]["loss"], abs_tol=1e-12):
                    raise AssertionError("training feedback must come from the next fresh batch")
            elif decision["utility"] is not None or decision["feedback_round"] is not None:
                raise AssertionError("the last decision has no fresh successor")

    saved = pickle.dumps(runtime)
    count = len(tree.frames)
    evaluation = system.evaluate(3, seed_base=10_000_000 + seed, details=True)
    if count != len(tree.frames) or pickle.dumps(runtime) != saved:
        raise AssertionError("evaluation changed training history")
    report = dict(rounds=log, returns=evaluation["world_net_returns"],
                  held_out_error=evaluation["mean_prediction_error"]
                  if system.world.weights is not None else None)
    return report, trajectory


def run(task, seed=101, *, rounds=ROUNDS, steps=STEPS, validation_base=None):
    if task not in TASKS or any(type(n) is not int or n < 1 for n in (rounds, steps)):
        raise ValueError("expected a known task and positive round and step counts")
    if validation_base is None:
        validation_base = 9_000_000 + seed
    test_base = 10_000_000 + seed
    if (seed <= validation_base < seed + rounds*steps or rounds*steps > test_base - seed
            or test_base <= validation_base < test_base + 3):
        raise ValueError("training, validation and final evaluation seeds must be disjoint")
    arms = {}
    for arm in ARMS:
        arms[arm], trajectory = _arm(task, arm, seed, rounds, steps, validation_base)
        if arm == ARMS[0]:
            reference = trajectory
        elif trajectory != reference:
            raise AssertionError("training experiences differ across arms")
    return dict(task=task, seed=seed, validation_base=validation_base, test_base=test_base,
                paired_steps=len(reference), arms=arms)


def summarize(runs):
    scores = {}
    for arm in ARMS:
        reports = [r["arms"][arm] for r in runs]
        records = [item for r in reports for item in r["rounds"]]
        scored = [item for item in records if item["round"]]
        predicted = sum(item["predicted"] for item in scored)
        decisions = [item["decision"] for item in records if item["decision"] is not None]
        counts = Counter(world_calls=0, world_rows=0, world_replay=0,
                         value_calls=0, value_rows=0, value_replay=0)
        for item in records:
            for head in ("world", "value"):
                for batch in item[head]:
                    counts[head + "_calls"] += 1
                    counts[head + "_rows"] += sum(batch.values())
                    counts[head + "_replay"] += sum(n for i, n in batch.items() if int(i) < item["round"])
        scores[arm] = dict(
            **counts, rounds=len(records), skipped=sum(not t["world"] and not t["value"] for t in records),
            training_rows=sum(t["training_rows"] for t in records),
            cost=fsum(d["cost"] for d in decisions),
            operations=Counter(s["kind"] for d in decisions for s in d["steps"]),
            targets=Counter("+".join(sorted(d["targets"])) or "skip" for d in decisions),
            reasons=Counter(s["reason"] for d in decisions for s in d["steps"]),
            bindings=Counter(".".join(s["objects"][2:]) for d in decisions for s in d["steps"]
                             if s["kind"] == "call" and s["objects"][0] == "training.include"),
            coverage=predicted / sum(t["samples"] for t in scored) if scored else None,
            conditional_error=fsum(t["error_sum"] for t in scored) / predicted if predicted else None,
            loss=fmean(t["loss"] for t in scored) if scored else None,
            mean_return=fmean(v for r in reports for v in r["returns"]))
    return scores


def closed_loop(task, seed=22101, *, rounds=8, steps=32, worlds=3):
    """A small factorial check on a search host. Only the seeds are paired."""
    from probes.decision_runtime_control import _model
    from probes.rule_trajectory_audit import FACTORIES

    results = {}
    for arm in ("original", "training", "action", "both"):
        system = _model(FACTORIES[task], seed, arm)
        cfg = system.config
        cfg.rounds, cfg.steps_per_round, cfg.replay_size = rounds, steps, 4 * steps
        cfg.convergence_validation_worlds = 1
        actions = arm in ("action", "both")
        training = arm in ("training", "both")
        if actions:
            system.enable_action_decisions(AdaptiveRuntime())
        if training:
            system.enable_training_decisions(AdaptiveRuntime())
        history = system.run()
        decisions = [row["training_decision"] for row in history if "training_decision" in row]
        frames = system.experience_tree.frames
        if len(frames) != steps * rounds:
            raise AssertionError("a training frame was lost")
        if actions and system.action_decisions.policy.count != len(frames):
            raise AssertionError("missing action feedback")
        if training:
            if system.training_decisions.policy.count != rounds - 1:
                raise AssertionError("training and environment clocks disagree")
            for i, d in enumerate(decisions[:-1]):
                next_batch = frames[(i + 1) * steps:(i + 2) * steps]
                net = fmean(f.reward - f.pain for f in next_batch)
                if not isclose(d["utility"], net, abs_tol=1e-12):
                    raise AssertionError("training feedback differs from next real net signal")
                if actions and d["feedback"]["decisions"] != steps:
                    raise AssertionError("missing action observations")
        controllers = system.action_decisions, system.training_decisions, system.training_provenance
        saved = pickle.dumps(controllers)
        test_seed = 10_000_000 + seed
        test = system.evaluate(worlds, seed_base=test_seed, details=True)
        if pickle.dumps(controllers) != saved or len(frames) != steps * rounds:
            raise AssertionError("evaluation wrote to training state")
        result = dict(returns=test["world_net_returns"], decisions=decisions,
                      training_rows=[row["training_rows"] for row in history])
        if actions:
            result["actions"] = test["action_decision"]
            system.enable_action_decisions(None)
            detached = system.evaluate(worlds, seed_base=test_seed, details=True)
            result["detached_returns"] = detached["world_net_returns"]
        results[arm] = result
    return dict(task=task, seed=seed, steps=steps, rounds=rounds, arms=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed-loop", action="store_true")
    if parser.parse_args().closed_loop:
        data = {task: closed_loop(task) for task in ("Flappy", "MountainCar")}
        for task, report in data.items():
            for arm, item in report["arms"].items():
                print(task, arm, item["returns"], item.get("detached_returns"), item["training_rows"])
        save(data, "adaptive_training_closed_loop")
        return
    data = dict(seeds=SEEDS, rounds=ROUNDS, steps=STEPS)
    for name in TASKS:
        runs = [run(name, seed) for seed in SEEDS]
        scores = summarize(runs)
        data[name] = dict(runs=runs, scores=scores)
        print(name)
        for arm, score in scores.items():
            print(arm, score)
    save(data, "adaptive_training_control")


def save(data, name):
    path = Path("results/internal_decision") / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    print(path)


if __name__ == "__main__":
    main()
