"""Frozen trials for successive internal operations and voluntary stopping."""
from collections import Counter
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import pickle
from random import Random

from core.arch.demand_prediction import DemandPredictor
from core.arch.residual_search import _apply
from core.arch.sequential_decision import SequentialDecisionPolicy
from probes.demand_prediction_probe import MOTION, SYMBOLS, _issue, _observe, _successor
from probes.sequential_memory_trial import run_trial


COSTS = (.06, .36, .45)


def _frozen(models, before):
    if pickle.dumps(models) != before:
        raise AssertionError("frozen evaluation altered a checkpoint")


def _arithmetic(policy, operands, *, learn=False):
    """One output register. The evaluator alone knows the desired operation."""
    inputs, used = {}, set()
    output = None

    def observe():
        readings = (inputs.get(0, -1), inputs.get(1, -1), -1 if output is None else output)
        available = {f"read.{i}": (i,) for i in (0, 1) if i not in inputs}
        if len(inputs) == 2:
            available.update({op: (0, 1) for op in ("add", "mul") if op not in used})
        return readings, available

    def execute(action):
        nonlocal output
        if action.kind.startswith("read."):
            slot, = action.objects
            output = inputs[slot] = _apply("read", (slot,), operands)
        else:
            used.add(action.kind)
            output = _apply(action.kind, tuple(inputs[i] for i in action.objects), {})
        return (output,)

    trace = policy.run(observe, execute, budget=4, learn=learn)
    return trace, output


def arithmetic_trial(seed, cost, epochs=300, *, revalue=True):
    policy = SequentialDecisionPolicy(("left", "right", "output"),
                                      ("read.0", "read.1", "add", "mul"),
                                      cost=cost, seed=seed, revalue=revalue)
    rng = Random(seed)
    pairs = list(product((0, 1, 3, 4), repeat=2))
    progress = []
    for i in range(epochs):
        if i in (0, 1, 5, 20, 100):
            trace, answer = _arithmetic(policy, {0: 3, 1: 3})
            progress.append(dict(input=(3, 3), answer=answer, trace=asdict(trace)))
        rng.shuffle(pairs)
        for x, y in pairs:
            trace, answer = _arithmetic(policy, {0: x, 1: y}, learn=True)
            policy.settle(trace, float(answer == x * y))
    before = pickle.dumps(policy)
    counts = Counter(correct=0, wrong=0, abstained=0, operations=0)
    examples = []
    for x, y in sorted(pairs):
        trace, answer = _arithmetic(policy, {0: x, 1: y})
        counts["abstained" if answer is None else "correct" if answer == x*y else "wrong"] += 1
        counts["operations"] += len(trace.steps) - 1
        counts["stop." + trace.steps[-1].reason] += 1
        examples.append(dict(input=(x, y), answer=answer, actual=x*y, trace=asdict(trace)))
    _frozen(policy, before)
    return dict(seed=seed, cost=cost, revalue=revalue, training_samples=policy.count, test=counts,
                utility=counts["correct"] - cost*counts["operations"], examples=examples,
                progress=progress)


def demand_trial(seed, case, *, train=2048, test=512, cost=.05):
    """Same coarse inputs, refinements and budget, no direct answer shortcut."""
    queries = SYMBOLS if case == "symbols" else MOTION
    rng, noise = Random(seed), Random(seed + 1_000_000)
    models = dict(original=DemandPredictor(queries),
                  sequential=DemandPredictor(queries, sequential_cost=cost, seed=seed))
    counts = {arm: Counter(correct=0, wrong=0, abstained=0, coarse=0, fine=0) for arm in models}
    examples = {}
    paired = Counter()
    training = "motion" if case == "strong_force" else case
    for i in range(train + test):
        learn = i < train
        if i == train:
            before = pickle.dumps(models)
        obs = _observe(rng, training if learn else case)
        forecasts = {arm: _issue(queries, obs, "demand", model, learn=learn)
                     for arm, model in models.items()}
        actual = _successor(obs, noise)
        if learn:
            for model in models.values():
                model.settle(actual)
            continue
        expected = {q.name: q.answer(*(actual[f] for f in q.fields)) for q in queries}
        for arm, (report, calls) in forecasts.items():
            c = counts[arm]
            for name, value in report.answers.items():
                c["abstained" if value is None else "correct" if value == expected[name] else "wrong"] += 1
            for level in ("coarse", "fine"):
                c[level] += len(calls[level])
            if report.trace is not None:
                c["stop." + report.trace.steps[-1].reason] += 1
                if len(calls["fine"]) * cost != report.trace.cost:
                    raise AssertionError("charged operations differ from provider calls")
        base, current = forecasts["original"][0], forecasts["sequential"][0]
        paired["different_order_or_fields"] += int(base.refined != current.refined)
        paired["different_answers"] += int(base.answers != current.answers)
        if (base.answers, base.refined) != (current.answers, current.refined):
            delta = sum((a == expected[k]) - (base.answers[k] == expected[k])
                        for k, a in current.answers.items())
            key = "gain" if delta > 0 else "loss" if delta < 0 else "same"
            if key not in examples:
                examples[key] = dict(index=i-train, observation=obs, actual=actual, expected=expected,
                                     original=dict(refined=base.refined, answers=base.answers),
                                     sequential=dict(refined=current.refined, answers=current.answers,
                                                     trace=asdict(current.trace)))
    _frozen(models, before)
    return dict(seed=seed, case=case, training_samples=train, test_samples=test, cost=cost,
                test=counts, paired=paired, nodes=models["sequential"].policy.names, examples=examples)


def experiment(seeds=range(41, 46)):
    return [dict(seed=seed, memory=run_trial(seed),
                 arithmetic=[arithmetic_trial(seed, cost) for cost in COSTS],
                 no_revaluation=[arithmetic_trial(seed, cost, revalue=False) for cost in COSTS],
                 demand=[demand_trial(seed, case) for case in ("motion", "strong_force", "symbols")])
            for seed in seeds]


if __name__ == "__main__":
    report = experiment()
    output = Path("results/internal_decision/sequential.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(output)
