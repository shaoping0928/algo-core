"""Measure shadow next-observation forecasts over anonymous observations.

Run python -m probes.node_reasoning_probe for caller-selected final queries.
Add --all-steps to issue forecasts on every step without a final-query flag.
The recorded forecast is always persistence. There are no provided passage
boundaries. Neither mode tests action selection or deployed control. Read
counts cover policy-issued memory operations, excluding proposal and
validation work. Errors are squared vector distances averaged over frames.
"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import pickle
from random import Random

import numpy as np

from core.arch.experience_tree import ExperienceTree
from core.arch.node_reasoning import NodeReasoning, NodeReasoningConfig
from core.arch.types import Signal, Transition


SEEDS = (7, 17, 27)
STREAMS = ("original", "permuted", "random_target", "mismatch")
IDS = (0, 1, 2)
PERMUTATION = (2, 0, 1)
GAPS = (7, 13, 29)
READS = ("lag", "change", "stage", "residual")


def _samples(seed, stream, count, *, training):
    """Hold the random inputs fixed across arms and balance signs within gaps."""
    if stream not in STREAMS:
        raise ValueError("unknown stream")
    rng = Random(f"inputs:{seed}:{training}")
    noise = Random(f"outcomes:{seed}:{training}")
    columns = PERMUTATION if stream == "permuted" else IDS
    for start in range(0, count, 8):
        gap = 4 if training else GAPS[(start // 8 + seed) % len(GAPS)]
        signs = list(product((-1., 1.), repeat=3))
        rng.shuffle(signs)
        for a, b, c in signs[:count - start]:
            # c has the same distribution as a. Only the held-out history changes.
            prior = c if stream == "mismatch" and not training else a
            target = noise.choice((-1., 1.)) if stream == "random_target" else a * b
            prefix = ([(-prior, 0., 0.)] * 4 + [(prior, 0., 0.)] * 4
                      + [(0., 0., 0.)] * gap + [(0., b, 0.)])
            yield (gap, [tuple(x[i] for i in columns) for x in prefix],
                   tuple((0., b, target)[i] for i in columns))


def _episode(brain, tree, episode, prefix, actual, *, train, full_stream=False):
    issued = []
    for step, before in enumerate(prefix):
        forecast = full_stream or step == len(prefix) - 1
        if forecast:
            result = brain.issue(tree, episode, before, 0, before, learn=train)
        done = step == len(prefix) - 1
        after = actual if done else prefix[step + 1]
        row = Transition(np.asarray(before), 0, np.asarray(after), Signal(done=done), episode, step)
        if not tree.append(row, cut=None, prediction=before if forecast else None):
            raise AssertionError("duplicate factual frame")
        if forecast:
            if train:
                brain.settle(tree)
            issued.append(dict(episode=episode, step=step, baseline=before, actual=after,
                               prediction=result.prediction, operations=result.operations,
                               expression=result.expression, target=result.target))
    return issued


def _scores(rows):
    """Score the complete next vector, including damage to unchanged coordinates."""
    actual = np.asarray([r["actual"] for r in rows])
    predicted = np.asarray([r["prediction"] for r in rows])
    baseline = np.asarray([r["baseline"] for r in rows])
    if predicted.shape != actual.shape or not np.isfinite(predicted).all():
        raise AssertionError("invalid next-observation forecast")
    error = np.square(predicted - actual).sum(axis=1)
    reference = np.square(baseline - actual).sum(axis=1)
    operations = Counter(op for r in rows for op in r["operations"])
    return dict(count=len(rows), exact=int(np.all(predicted == actual, axis=1).sum()),
                changed=int(np.any(predicted != baseline, axis=1).sum()),
                spoiled=int(((reference == 0) & (error > 0)).sum()),
                worsened=int((error > reference).sum()), improved=int((error < reference).sum()),
                mean_squared_distance=float(error.mean()),
                baseline_mean_squared_distance=float(reference.mean()),
                operations=operations, budget_reads=sum(operations[k] for k in READS),
                targets=Counter(str(r["target"]) for r in rows),
                expressions=Counter(r["expression"] for r in rows if r["expression"]))


def run(seed, stream, *, train=128, held=128, full_stream=False):
    if train < 1 or held < 1:
        raise ValueError("expected nonempty train and holdout")
    brain = NodeReasoning(IDS, NodeReasoningConfig())
    report = dict(seed=seed, stream=stream, full_stream=full_stream)
    for training, count in ((True, train), (False, held)):
        tree = ExperienceTree()
        tree.enable_node_history(IDS)
        if not training:
            frozen = pickle.dumps(brain)
        rows, ordinary = [], []
        samples = _samples(seed, stream, count, training=training)
        for episode, (gap, prefix, actual) in enumerate(samples):
            issued = _episode(brain, tree, episode, prefix, actual, train=training,
                              full_stream=full_stream)
            ordinary.extend(issued[:-1])
            rows.append(dict(gap=gap, **issued[-1]))
            if not training and episode == 0:
                report["first"] = dict(prefix=prefix, **rows[0])
        scores = _scores(rows)
        if full_stream:
            scores["ordinary"] = _scores(ordinary)
            scores["all_steps"] = _scores(ordinary + rows)
        if training:
            report["training"] = scores
            report["events"] = list(brain.events)
            report["first_change"] = next((r for r in rows if r["prediction"] != r["baseline"]), None)
        else:
            if pickle.dumps(brain) != frozen:
                raise AssertionError("frozen queries changed the learner")
            report["frozen"] = scores
            report["by_gap"] = {str(g): _scores([r for r in rows if r["gap"] == g])
                                for g in sorted({r["gap"] for r in rows})}
    return report


def _summary(scores):
    """Pool by issued forecasts because gap lengths differ across seeds."""
    totals = {k: sum(s[k] for s in scores) for k in (
        "count", "exact", "changed", "spoiled", "worsened", "improved", "budget_reads")}
    for key in ("mean_squared_distance", "baseline_mean_squared_distance"):
        totals[key] = sum(s[key] * s["count"] for s in scores) / totals["count"]
    totals["reads"] = {k: sum(s["operations"].get(k, 0) for s in scores) for k in READS}
    return totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-steps", action="store_true", help="issue at every step")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    filename = "node_reasoning_all_steps.json" if args.all_steps else "node_reasoning.json"
    output = args.output or Path("results/learning_trace") / filename
    scope = ("All frames issued. Final frames are separated only for scoring." if args.all_steps else
             "Only the caller-selected final query issues a forecast in each episode.")
    print(scope, __doc__, sep="\n", flush=True)
    report = {"scope": scope + "\n" + __doc__, "streams": {}}
    for stream in STREAMS:
        runs = [run(seed, stream, full_stream=args.all_steps) for seed in SEEDS]
        scores = [r["frozen"] for r in runs]
        summary = _summary(scores)
        if args.all_steps:
            for key in ("ordinary", "all_steps"):
                summary[key] = _summary([s[key] for s in scores])
        report["streams"][stream] = dict(runs=runs, summary=summary)
        print(stream, summary, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
