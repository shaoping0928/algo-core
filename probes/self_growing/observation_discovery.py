"""Can a decision learn what to read from memory without a supplied score?

Same interventions and futures as study_value. The hand-built observer is a
separate comparator. Neither program discovery nor inference reads it.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from statistics import mean
from time import perf_counter, perf_counter_ns

import numpy as np

from core.self_growing.memory_observation import History, discover
from core.self_growing.study_value import residual_evidence
from .study_value import HORIZON, TEST, TRAIN, experiments


ARMS = ("learned", "legacy", "unsigned", "shuffled", "chronological", "handmade")


def window(at, arm, seed):
    """Build the allowed view from the same pre-action, committed facts."""
    if arm not in ARMS and arm != "frozen_baseline":
        raise ValueError("unknown observation arm")
    frames = at.frames
    if (not frames or frames[-1].fact_index != at.index
            or any(b.fact_index != a.fact_index + 1 for a, b in zip(frames, frames[1:]))):
        raise ValueError("expected consecutive settled facts ending at the decision")
    keys = np.array([[f.node_map[k] for k in at.names] for f in frames])
    if arm == "shuffled":
        keys = np.random.default_rng([seed, 1]).permutation(keys)
    columns = dict(error=np.array([f.formal_err for f in frames]))
    if arm != "unsigned":
        if arm == "legacy":
            columns["baseline"] = np.array([f.baseline_pred for f in frames])
        elif arm == "frozen_baseline":
            # Perturb only the issued operand of an already frozen formula.
            columns["issued"] = np.array([f.baseline_pred for f in frames])
        else:
            columns["issued"] = np.array([f.formal_pred for f in frames], dtype=float)
        columns["actual"] = np.array([f.actual_y for f in frames])
    if arm == "handmade":
        gain = residual_evidence(keys, columns["actual"] - columns["issued"]).recall_gain
        # A single, constant column gives this control the identical cut fitter.
        columns = dict(recall_gain=np.full(len(frames), gain))
    return History(keys, columns)


def benefit(exp, price):
    s, t = exp.skip.future, exp.study.future
    return sum(s.errors) - sum(t.errors) - price * (t.cost - s.cost)


def train(seeds, *, limit, price):
    groups = [[(seed, e.at, benefit(e, price)) for _, e in experiments(seed, TRAIN) if e is not None]
              for seed in seeds]
    a = len(groups) // 2
    b = len(groups) * 3 // 4
    blocks = [sum(map(len, part)) for part in (groups[:a], groups[a:b], groups[b:])]
    rows = [entry for group in groups for entry in group]
    gains = [gain for _, _, gain in rows]
    models = {}
    for arm in ARMS:
        views = [window(at, arm, seed) for seed, at, _ in rows]
        options = {}
        if arm == "chronological":
            options = dict(modes=("current", "previous"))
        elif arm == "handmade":
            options = dict(modes=("current",), raw_only=True)
        models[arm] = discover(views, gains, boundaries=(blocks[0], sum(blocks[:2])),
                               limit=limit, **options)
    return models, blocks


def describe(model):
    policy = model.choice
    expr = policy.observation
    return dict(program=expr.format() if expr else None,
                cut=asdict(policy.cut) if policy.cut else None, fallback=policy.fallback,
                improvements=policy.improvements, tried=model.tried, scored=model.scored,
                passed=model.passed, tied_best=model.tied_best, truncated=model.truncated)


def decide(at, models, seed):
    """All votes are functions of one prefix. No branch outcome is available here."""
    votes = dict(default=at.initial, skip=False, always=True)
    readings = {}
    timings = {}
    # Separate perturbing a frozen expression from retraining on limited views.
    frozen = dict(frozen_shuffled=models["learned"], frozen_baseline=models["learned"])
    for name, model in {**models, **frozen}.items():
        start = perf_counter_ns()
        choice = model.choice
        arm = "shuffled" if name == "frozen_shuffled" else name
        if choice.observation is None:
            votes[name], readings[name] = choice.fallback, None
        else:
            votes[name], readings[name] = choice.decide(window(at, arm, seed))
        timings[name] = (perf_counter_ns() - start) / 1000.
    return votes, readings, timings


def evaluate(exp, seed, models, price):
    votes, readings, timings = decide(exp.at, models, seed)
    scores = {}
    for name, vote in votes.items():
        branch = exp.study if vote else exp.skip
        scores[name] = dict(study=vote, mae=mean(branch.future.errors), cost=branch.future.cost,
                            loss=sum(branch.future.errors) + price * branch.future.cost,
                            trials=branch.trials, observe_us=timings.get(name, 0.))
    frames = exp.at.frames
    return dict(seed=seed, index=exp.at.index, start=frames[0].fact_index, facts=len(frames),
                changed=sum(f.formal_pred != f.baseline_pred for f in frames),
                source=frames[-1].chosen_source, readings=readings, scores=scores)


def summarize(rows):
    if not rows:
        return None
    policies = {}
    for name in rows[0]["scores"]:
        values = [r["scores"][name] for r in rows]
        delta = [v["mae"] - r["scores"]["default"]["mae"] for v, r in zip(values, rows)]
        policies[name] = dict(studies=sum(v["study"] for v in values),
                              better=sum(d < -1e-9 for d in delta), worse=sum(d > 1e-9 for d in delta),
                              **{k: mean(v[k] for v in values)
                                 for k in ("mae", "loss", "trials", "cost", "observe_us")})
    return dict(pairs=len(rows), windows_with_nonbaseline=sum(r["changed"] > 0 for r in rows),
                nonbaseline_facts=sum(r["changed"] for r in rows),
                total_facts=sum(r["facts"] for r in rows), policy=policies)


def run(train_start=9101, train_count=32, test_start=10101, test_count=24,
        limit=4096, price=1., raw=False):
    training = range(train_start, train_start + train_count)
    testing = range(test_start, test_start + test_count)
    if (min(train_start, test_start) < 0 or train_count < 8 or test_count < 1
            or set(training).intersection(testing) or not np.isfinite(price) or price < 0 or limit < 1):
        raise ValueError("expected disjoint seed ranges, positive budget and nonnegative price")
    start = perf_counter()
    models, blocks = train(training, limit=limit, price=price)
    frozen = perf_counter()
    rows = {task: [] for task in TEST}
    for seed in testing:
        for task, exp in experiments(seed, TEST):
            if exp is not None:
                rows[task].append(evaluate(exp, seed, models, price))
    return dict(train_start=train_start, train_count=train_count, training_blocks=blocks,
                test_start=test_start, test_count=test_count, price=price, limit=limit, horizon=HORIZON,
                programs={name: describe(model) for name, model in models.items()},
                overall=summarize([r for group in rows.values() for r in group]),
                cases={k: summarize(v) for k, v in rows.items()}, **(dict(rows=rows) if raw else {}),
                training_seconds=frozen-start, evaluation_seconds=perf_counter()-frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-start", type=int, default=9101)
    parser.add_argument("--train-count", type=int, default=32)
    parser.add_argument("--test-start", type=int, default=10101)
    parser.add_argument("--test-count", type=int, default=24)
    parser.add_argument("--price", type=float, default=1.)
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--raw", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
