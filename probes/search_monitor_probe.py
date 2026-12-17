"""Check frozen signal selection separately from its effect on collection.

One independent bootstrap unit is a training seed. Mode counts refer to
executed decisions, including decisions where the primary rank was decisive.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.arch import SearchMonitorConfig
from probes.path_value_probe import evaluate
from probes.world_rule_probe import TASKS, train


MODES = {0: "off", 1: "state", 2: "action"}
HEADS = ("reward", "done")


def frozen_arms(system, worlds, base):
    """Evaluate the same model on the same worlds without settling any trials."""
    monitor = system.planner.search_monitor
    before = deepcopy(monitor.report())
    policy = system.policy
    original_act = policy.act
    original_control = monitor.control
    weights = system.world.signal_weights
    if weights is None:
        raise RuntimeError("search monitor needs fitted signal heads")
    arms = {}
    references = {}
    for name in ("baseline", "unconditional", "zero", "monitored_path", "monitored"):
        modes = {head: Counter() for head in HEADS}
        examples = {}
        controlled = tied = 0
        monitoring = name.startswith("monitored")
        actions = []
        world, step = base - 1, 0

        def act(state, history=None):
            nonlocal world, step, controlled, tied
            if history is None or not len(history):
                world += 1
                step = 0
            action = int(original_act(state, history=history))
            if monitoring:
                scores = policy.last_plan.components
                controlled += scores["monitor_controlled"]
                tied += int(scores["monitor_tied_actions"] > 1)
                selected = {h: MODES[scores[f"monitor_{h}_mode"]] for h in HEADS}
                for h in HEADS:
                    modes[h][selected[h]] += 1
                # Only the first difference has a guaranteed common prefix.
                for arm, prior in references.items():
                    if arm not in examples and action != prior[len(actions)]:
                        examples[arm] = dict(world=world, step=step, state=state.as_array().tolist(),
                                             original=prior[len(actions)], selected=action,
                                             modes=selected, path_value=scores.get("path_value"),
                                             tied_actions=scores["monitor_tied_actions"],
                                             observation=[head.inputs() for head in policy.last_plan.search_observation.heads])
            actions.append(action)
            step += 1
            return action

        try:
            monitor.control = monitoring
            if name == "zero":
                system.world.signal_weights = np.zeros_like(weights)
            with patch.object(policy, "act", act):
                arm = evaluate(system, worlds, base, tie=name in ("unconditional", "zero", "monitored_path"))
        finally:
            system.world.signal_weights = weights
            monitor.control = original_control
        if before != monitor.report():
            raise RuntimeError(f"{name} evaluation changed monitor evidence")
        if len(actions) != arm["decisions"]:
            raise RuntimeError("expected one recorded path per real action")
        if monitoring:
            arm.update(controlled=controlled, tied=tied)
            arm["modes"] = {h: dict(counts) for h, counts in modes.items()}
            arm["first_difference"] = examples
        else:
            references[name] = actions
        arms[name] = arm
    return arms, before


def run(job):
    task, seed, worlds, value_trees = job
    base = 1_000_000 + seed * 10_000
    arms, reports = {}, {}
    for control in (False, True):
        system, _, _ = train(task, seed, True, value_trees=value_trees,
                             search_monitor=SearchMonitorConfig(control=control))
        data, report = frozen_arms(system, worlds, base)
        # Keep a factual witness for each mode pair, including the first
        # unsupported decision. Avoid cherry-picking positive outcomes.
        examples = {}
        for frame in system.experience_tree.frames:
            record = frame.search_feedback
            if not record or not record["planned"]:
                continue
            pair = "/".join(MODES[record[h]["mode"]] for h in HEADS)
            if pair not in examples:
                examples[pair] = dict(episode=frame.episode, step=frame.step,
                                      observation=frame.before, feedback=record)
        report["examples"] = examples
        reports["retrained" if control else "shadow"] = report
        for name, arm in data.items():
            key = name if not control else {
                "baseline": "retrained_off", "unconditional": "retrained_unconditional",
                "zero": "retrained_zero", "monitored": "retrained", "monitored_path": "retrained_monitored_path",
            }[name]
            arms[key] = arm
    return dict(task=task.__name__, seed=seed, seed_base=base, arms=arms, reports=reports)


def summarize(rows):
    arms, paired = {}, {}
    for name in rows[0]["arms"]:
        data = [r["arms"][name] for r in rows]
        decisions = sum(d["decisions"] for d in data)
        arms[name] = dict(mean=float(np.mean([d["net"] for d in data])), decisions=decisions,
                          success=sum(d["success"] for d in data), pain=sum(d["pain"] for d in data))
        if "modes" in data[0]:
            for key in ("controlled", "tied"):
                arms[name][key] = sum(d[key] for d in data)
            arms[name]["fractions"] = {
                h: {m: sum(d["modes"][h].get(m, 0) for d in data) / decisions for m in MODES.values()}
                for h in HEADS
            }
    for selected, refs in (
        ("monitored", ("baseline",)),
        ("monitored_path", ("unconditional", "zero", "monitored")),
        ("retrained", ("retrained_off", "baseline", "monitored")),
        ("retrained_monitored_path", ("retrained_unconditional", "retrained_zero", "retrained")),
    ):
        for reference in refs:
            delta = np.array([r["arms"][selected]["net"] - r["arms"][reference]["net"] for r in rows])
            sample = np.random.default_rng(17).choice(delta, (10000, len(rows))).mean(axis=1)
            paired[f"{selected}_vs_{reference}"] = dict(
                gain=float(delta.mean()), interval=np.quantile(sample, [.025, .975]).tolist(),
                seed_wins=int((delta > 1e-9).sum()), seed_losses=int((delta < -1e-9).sum()))
    training = {}
    for setting in ("shadow", "retrained"):
        reports = [r["reports"][setting] for r in rows]
        training[setting] = {k: sum(r[k] for r in reports)
                             for k in ("settled", "planned", "controlled", "tied")}
        training[setting]["mse"] = {
            head: {key: float(np.average([r["mse"][head][key] for r in reports],
                                         weights=[r["settled"] for r in reports]))
                   for key in ("reference", "state", "action", "selected")}
            for head in HEADS}
    return dict(arms=arms, paired=paired, training=training)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1001, 1101, 10)))
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--value-trees", type=int, default=0, help="0 inherits the four-tree probe default")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.worlds, args.jobs) < 1 or args.value_trees < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("positive world/job counts, nonnegative tree count and unique seeds required")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, product(TASKS, args.seeds, [args.worlds], [args.value_trees])))
    summary = {task.__name__: summarize([r for r in rows if r["task"] == task.__name__])
               for task in TASKS}
    print(json.dumps(summary, indent=2, allow_nan=False))
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(dict(worlds=args.worlds, value_trees=args.value_trees or 4,
                                            summary=summary, rows=rows),
                                       indent=2, allow_nan=False), encoding="utf8")
