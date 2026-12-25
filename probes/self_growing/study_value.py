"""One legal STUDY versus one NOOP, then resume normal dispatch in both copies.

Only for input streams independent of the action. The experiment never tells
the learner which generator produced an observation or when it changed.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
from statistics import mean
from time import perf_counter, perf_counter_ns
from unittest.mock import patch

import numpy as np

from core.self_growing import INSTR_NOOP, INSTR_STUDY, SelfGrowingRuntime, ShortTermFrame
from core.self_growing.study_value import Future, StudyValue, residual_evidence


CONTEXT = ("surprise", "archive", "stagnant", "mature", "attempts", "study_value")
LEVEL = (*CONTEXT, "recent_mae")
LAYOUTS = dict(context=CONTEXT, level=LEVEL, recall=(*LEVEL, "recall_gain"),
               shuffled=(*LEVEL, "recall_gain"))
TRAIN = ("noise", "product", "known")
TEST = (*TRAIN, "square", "heterogeneous_noise", "sign", "transient")
HORIZON = 64
WAIT = 32


@dataclass(frozen=True)
class Branch:
    future: Future
    trials: int
    studies: int
    first_trials: int
    diagnosis: str
    settle_us: float


@dataclass(frozen=True)
class Opportunity:
    """Only the fields available at dispatch, separate from both future outcomes."""
    index: int
    initial: bool
    context: tuple[float, ...]
    names: tuple[str, ...]
    frames: tuple[ShortTermFrame, ...]


@dataclass(frozen=True)
class Experiment:
    at: Opportunity
    skip: Branch
    study: Branch


@dataclass(frozen=True)
class Pair:
    index: int
    initial: bool
    readings: tuple
    shuffled: float
    distances: int
    recall_us: float
    skip: Branch
    study: Branch

    def features(self, layout):
        if layout == "shuffled":
            return (*self.readings[:-1], self.shuffled)
        return self.readings[:len(LAYOUTS[layout])]


def _branch(checkpoint, xs, ys, force):
    """Fork only between settlements. Intervene through the legal action list."""
    rt = deepcopy(checkpoint)
    processor = rt.processor
    normal = processor.choose
    issued = None

    def dispatch(ctx, legal):
        nonlocal issued
        answer = normal(ctx, legal)
        if (answer not in (INSTR_NOOP, INSTR_STUDY)
                or INSTR_STUDY not in legal or INSTR_NOOP not in legal):
            return answer
        readings = (*map(float, ctx), float(processor.ctx_counts.get(ctx, {}).get(INSTR_STUDY, 0)),
                    processor.ctx_value[ctx].get(INSTR_STUDY, 0.))
        stop = rt.kernel.fact_clock
        history = rt.store.settled_history(rt.gcfg.history_window, stop=stop)
        at = Opportunity(stop - 1, answer == INSTR_STUDY, readings, tuple(rt.store.obs_names), history)
        issued = (at, rt.total_search_trials, rt.total_studies, rt.kernel.total_cost_spent)
        if force != answer:
            processor.dispatch_counts[answer] -= 1
            processor.dispatch_counts[force] += 1
        return force

    with patch.object(processor, "choose", new=dispatch):
        for i in range(WAIT):
            receipt = rt.predict(xs[i])
            start = perf_counter_ns()
            out = rt.settle(receipt, float(ys[i]))
            settle_us = (perf_counter_ns() - start) / 1000.
            if issued is not None:
                break
        else:
            return None
    at, trials, studies, cost = issued
    first = out["processor"]
    errors = []
    for j in range(i + 1, i + HORIZON + 1):
        later = rt.predict(xs[j])
        errors.append(rt.settle(later, float(ys[j]))["formal_err"])
    result = Branch(Future(tuple(errors), rt.kernel.total_cost_spent - cost),
                    rt.total_search_trials - trials, rt.total_studies - studies,
                    first.get("trials", 0), first.get("diagnosis", force), settle_us)
    return at, result


def experiment(checkpoint, xs, ys):
    """The same checkpoint, decision context, and future stream for both choices."""
    if len(xs) != len(ys) or len(xs) < WAIT + HORIZON:
        raise ValueError("insufficient common observations")
    skip = _branch(checkpoint, xs, ys, INSTR_NOOP)
    if skip is None:
        return None
    study = _branch(checkpoint, xs, ys, INSTR_STUDY)
    if study is None or skip[0] != study[0]:
        raise RuntimeError("the two branches did not reach the same decision")
    return Experiment(skip[0], skip[1], study[1])


def handmade(exp, *, shuffle_seed):
    """Original hand-specified observer, computed only for its own control."""
    if exp is None:
        return None
    at = exp.at
    start = perf_counter_ns()
    inputs = [[f.node_map[k] for k in at.names] for f in at.frames]
    errors = [f.actual_y - f.formal_pred for f in at.frames]
    evidence = residual_evidence(inputs, errors)
    recall_us = (perf_counter_ns() - start) / 1000.
    # Destroy the input-to-error association but retain the exact same errors.
    shuffled = residual_evidence(np.random.default_rng(shuffle_seed).permutation(inputs), errors)
    return Pair(at.index, at.initial, (*at.context, evidence.mae, evidence.recall_gain),
                shuffled.recall_gain, evidence.distance_pairs, recall_us, exp.skip, exp.study)


def compare(checkpoint, xs, ys, *, shuffle_seed):
    return handmade(experiment(checkpoint, xs, ys), shuffle_seed=shuffle_seed)


def _prefix(rt, inputs, targets):
    for x, y in zip(inputs, targets, strict=True):
        receipt = rt.predict(x)
        rt.settle(receipt, float(y))


def experiments(seed, tasks):
    rng = np.random.default_rng(seed)
    n = 320 + WAIT + HORIZON
    x, w = rng.uniform(-2., 2., (2, n, 2))
    product, noise = x.prod(axis=1), w.prod(axis=1)
    base = SelfGrowingRuntime(("x0", "x1"))
    _prefix(base, x[:256], noise[:256])
    signals = dict(noise=noise, product=product, known=product + rng.normal(0., .3, n),
                   square=x[:, 0] ** 2, heterogeneous_noise=x[:, 0] * w[:, 1],
                   sign=np.sign(product), transient=np.where(np.arange(n) < 328, product, noise))
    for task in tasks:
        y = signals[task]
        if task == "known":
            rt = SelfGrowingRuntime(("x0", "x1"))
            _prefix(rt, x[:320], y[:320])
        else:
            rt = deepcopy(base)
            _prefix(rt, x[256:320], y[256:320])
        yield task, experiment(rt, x[320:], y[320:])


def cases(seed, tasks):
    for task, exp in experiments(seed, tasks):
        yield task, handmade(exp, shuffle_seed=seed)


def learn(rows, price):
    models = {name: StudyValue(layout, price=price) for name, layout in LAYOUTS.items()}
    for pair in rows:
        for name, model in models.items():
            model.observe_pair(pair.features(name), pair.initial, skip=pair.skip.future,
                               study=pair.study.future)
    return models


def score(pair, models):
    decisions = dict(default=pair.initial, never=False, always=True)
    estimates = {}
    for name, model in models.items():
        start = perf_counter_ns()
        estimates[name], decisions[name] = model.forecast(pair.features(name), pair.initial)
        if name == "recall":
            forecast_us = (perf_counter_ns() - start) / 1000.

    skip, study = pair.skip.future.errors, pair.study.future.errors
    gain = mean(skip) - mean(study)
    policies = {}
    for name, use in decisions.items():
        arm = pair.study if use else pair.skip
        policies[name] = dict(study=use, mae=mean(arm.future.errors), trials=arm.trials,
                              studies=arm.studies, cost=arm.future.cost)
    return dict(index=pair.index, readings=dict(zip(LAYOUTS["recall"], pair.readings)),
                distances=pair.distances, first_trials=pair.study.first_trials,
                diagnosis=pair.study.diagnosis, predicted=estimates, gain=gain,
                timing_us=dict(recall=pair.recall_us, forecast=forecast_us,
                               settle_skip=pair.skip.settle_us, settle_study=pair.study.settle_us),
                gain_by_age={age: mean(skip[:age]) - mean(study[:age]) for age in (5, 16, HORIZON)},
                policy=policies)


def summarize(rows):
    if not rows:
        return None
    result = {}
    for policy in rows[0]["policy"]:
        values = [r["policy"][policy] for r in rows]
        report = dict(selected=sum(v["study"] for v in values),
                      **{k: mean(v[k] for v in values) for k in ("mae", "trials", "cost")})
        if policy in rows[0]["predicted"]:
            report["predicted_gain"] = mean(r["predicted"][policy] for r in rows)
            report["forecast_mae"] = mean(abs(r["predicted"][policy] - r["gain"]) for r in rows)
        result[policy] = report
    return dict(pairs=len(rows), mean_gain=mean(r["gain"] for r in rows),
                positive=sum(r["gain"] > 1e-9 for r in rows),
                negative=sum(r["gain"] < -1e-9 for r in rows),
                timing_us={k: mean(r["timing_us"][k] for r in rows) for k in rows[0]["timing_us"]},
                policy=result)


def run(train_start=4101, train_count=32, test_start=6101, test_count=24, price=1.,
        raw=False, omit_known=False):
    train = range(train_start, train_start + train_count)
    test = range(test_start, test_start + test_count)
    if min(train_start, test_start) < 0 or min(train_count, test_count) < 1 or set(train).intersection(test):
        raise ValueError("expected positive counts and disjoint nonnegative seed ranges")
    started = perf_counter()
    tasks = TRAIN[:-1] if omit_known else TRAIN
    pairs = [p for seed in train for _, p in cases(seed, tasks) if p is not None]
    models = learn(pairs, price)
    learned = perf_counter()
    rows = {name: [] for name in TEST}
    for seed in test:
        for name, p in cases(seed, TEST):
            if p is not None:
                rows[name].append(dict(seed=seed, **score(p, models)))
    return dict(train_pairs=len(pairs), train_attempts=len(tasks)*train_count, test_attempts_per_case=test_count,
                train_start=train_start, test_start=test_start, train_tasks=tasks,
                price=price, horizon=HORIZON,
                training_seconds=learned-started, evaluation_seconds=perf_counter()-learned,
                gates={k: m.gate.active.expression if m.gate.active else None for k, m in models.items()},
                overall=summarize([r for group in rows.values() for r in group]),
                cases={k: summarize(v) for k, v in rows.items()},
                **(dict(rows=rows, events=models["recall"].gate.events) if raw else {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-start", type=int, default=4101)
    parser.add_argument("--test-start", type=int, default=6101)
    parser.add_argument("--train-count", type=int, default=32)
    parser.add_argument("--test-count", type=int, default=24)
    parser.add_argument("--price", type=float, default=1.)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--omit-known", action="store_true",
                        help="exclude previously learned noisy tasks from training only")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
