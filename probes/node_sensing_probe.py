"""Paired test of fixed internal inputs and the decision to read a second slot.

All three frames are forecast before every append. The two conditional
worlds use identical observations and reverse only which outcomes need a
correction. The third world needs the correction for either sign.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import pickle
from random import Random

from core.arch import ExperienceTree, NodeReasoning, NodeReasoningConfig
from core.arch.node_recall import Prefix
from core.arch.types import Signal, Transition


GROUPS = {"initial": (7, 17, 27), "held": tuple(range(101, 109))}
WORLDS = ("positive", "negative", "always")
ARMS = {"counts": ("off", False), "sensed": ("adaptive", False),
        "paths": ("off", True), "both": ("adaptive", True)}
IDS = (0, 1, 2)
ZERO = (0., 0., 0.)


def samples(seed, train):
    rng = Random(seed if train else seed + 10000)
    xs = (-2., -.5, .5, 2.) if train else (-1.5, -.25, .25, 1.5)
    for _ in range(96 if train else 16):
        block = list(product(xs, (-1., 1.)))
        rng.shuffle(block)
        yield from block


def episode(brain, tree, world, x, y, train):
    ep = tree.next_episode
    required = world == "always" or (x > 0) == (world == "positive")
    prefix = ((x, 0., 0.), (0., y, 0.), ZERO)
    actual = (0., 0., x*y if required else 0.)
    rows = []
    forced = 0.
    for step, (before, after) in enumerate(zip(prefix, (*prefix[1:], actual))):
        forecast = brain.issue(tree, ep, before, 0, before, learn=train)
        # Separate frozen diagnostic: spend every read, retaining the very
        # same promoted expression. Never feed it into the caller or learner.
        if not train and step == 2 and 2 in brain.studies and brain.studies[2].policy:
            formula = brain.studies[2].proposal.expression
            view = Prefix(tree, len(tree.frames), ep, before, 0, brain.config.lookback)
            inputs = {op: view.read(op)[0] for op in formula.reads}
            forced = formula.evaluate(view, inputs, before[2])
            if forced is None:
                forced = before[2]
        row = Transition(before, 0, after, Signal(done=step == 2), ep, step)
        if not tree.append(row, prediction=before):
            raise AssertionError("missing fact")
        if train:
            brain.settle(tree)
        rows.append((forecast, sum((a-b)**2 for a, b in zip(forecast.prediction, after))))
    return rows, required, (forced - actual[2])**2


def describe(brain, trace):
    names = {v: k for k, v in brain.studies[2].policy.bank.input_ids.items()}
    return [dict(action=s.action.kind, reason=s.reason, readings=s.action.readings,
                 inputs={names[k]: v for k, v in s.inputs},
                 options={o.kind: [o.value, o.support] for o in s.options})
            for s in trace.steps]


def run(seed, world, arm):
    mode, explore = ARMS[arm]
    cfg = NodeReasoningConfig(window=64, seed=seed, internal_sensing=mode,
                              sequence_exploration=explore)
    brain = NodeReasoning(IDS, cfg)
    stats, examples = Counter(), {}
    for train in (True, False):
        tree = ExperienceTree()
        tree.enable_node_history(IDS)
        if not train:
            frozen = pickle.dumps(brain)
        for x, y in samples(seed, train):
            rows, required, forced_loss = episode(brain, tree, world, x, y, train)
            if train:
                stats["train_operations"] += sum(
                    len(t.steps)-1 for f, _ in rows for _, t in f.decisions)
                continue
            stats["queries"] += 1
            stats["forced_loss"] += forced_loss
            stats["all_loss"] += sum(loss for _, loss in rows)
            stats["ordinary_changes"] += sum(f.prediction != obs for (f, _), obs in
                                              zip(rows[:2], ((x, 0., 0.), (0., y, 0.))))
            stats["ordinary_operations"] += sum(
                len(t.steps)-1 for f, _ in rows[:2] for _, t in f.decisions)
            out, loss = rows[-1]
            stats["loss"] += loss
            trace = dict(out.decisions).get(2)
            ops = [s.action.kind for s in trace.steps] if trace else []
            reads = sum(op not in ("stop", "compute") for op in ops)
            stats["first_read"] += reads > 0
            stats["second_read"] += reads > 1
            stats["matched"] += (reads > 1) == required
            stats["computed"] += "compute" in ops
            stats["selective_stop"] += reads == 1 and not required
            if seed == 7 and trace and abs(x) == 1.5 and y == 1.:
                examples.setdefault(str(x), dict(prediction=out.prediction[2],
                                                  steps=describe(brain, trace)))
        if not train and pickle.dumps(brain) != frozen:
            raise AssertionError("frozen inference mutated the learner")
    active = [e for e in brain.events if e["coord"] == 2 and e["action"] == "active"]
    return dict(seed=seed, stats=dict(stats), active=active, examples=examples)


def summary(rows):
    totals = Counter()
    for row in rows:
        totals.update(row["stats"])
    n = totals["queries"]
    totals["mse"] = totals.pop("loss") / n
    totals["forced_mse"] = totals.pop("forced_loss") / n
    totals["all_frame_squared_distance"] = totals.pop("all_loss") / (3*n)
    totals["perfect_routing_seeds"] = sum(
        row["stats"]["matched"] == row["stats"]["queries"] for row in rows)
    return dict(totals)


def _run(job):
    return run(*job)


def main():
    report = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for group, seeds in GROUPS.items():
            report[group] = {}
            for world in WORLDS:
                block = report[group][world] = {}
                jobs = list(product(seeds, [world], ARMS))
                for (_, _, arm), row in zip(jobs, pool.map(_run, jobs), strict=True):
                    block.setdefault(arm, {"runs": []})["runs"].append(row)
                for arm, data in block.items():
                    stats = data["summary"] = summary(data["runs"])
                    print(group, world, arm, stats["mse"], stats["matched"], flush=True)
    output = Path("results/learning_trace/node_sensing.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
