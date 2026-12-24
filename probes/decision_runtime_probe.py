"""Decide how much work to do for two existing prediction tasks.

The policy sees two optional diagnostics plus runtime state. The cache reads
a versioned address and the motion providers integrate individual fields.
Both start with all operations legal. Prices reproduce the previous probes'
.05 per mirror or pair of motion checks and .20 per full review. Units are
synthetic utility costs. All arms share the initial output for free.

Run python -m probes.decision_runtime_probe for paired, frozen evaluations.
"""
from collections import Counter
from functools import partial
import json
from math import isclose
from pathlib import Path
from random import Random

from core.arch.decision_runtime import DecisionRuntime
from core.arch.transition_kernel import (
    FunctionTransition, TransitionResult, TransitionSpec, TransitionState,
)
from probes import demand_prediction_probe as motion
from probes import self_monitoring_probe as cache


QUERY = motion.MOTION[1]  # Moving away from the origin?
BITS = ("bit.0", "bit.1")
CHECKS = ("check.0", "check.1")
PRICE, BUDGET = .025, 12
WORK = {
    "cache": {"check.0": 2, "check.1": 2, "refresh": 8},
    "motion": {"check.0": 1, "check.1": 1, "position": 4, "velocity": 4},
}


def _write(state, updates):
    return TransitionResult(True, state.with_values(updates), outputs=updates)


def _mirror(i, state):
    header = state.artifacts["header"]
    return _write(state, {BITS[i]: int(header.mirrors[i] != header.head)})


def _refresh(state):
    store = state.artifacts
    return _write(state, {"output": store["read"](store["key"], store["head"])})


def _ambiguity(i, state):
    candidates = motion._estimates(state.artifacts["header"], QUERY.fields[i], "coarse")
    return _write(state, {BITS[i]: int(candidates["low"] <= 0 < candidates["high"])})


def _integrate(field, state):
    value = motion._estimates(state.artifacts["obs"], field, "fine")["integrate"]
    output = QUERY.answer(*(value if f == field else state.values[f] for f in QUERY.fields))
    return _write(state, {field: value, "output": output})


def _operations(case):
    check = _mirror if case == "cache" else _ambiguity
    ops = [FunctionTransition(TransitionSpec(name, inputs=("header",), outputs=(BITS[i],)),
                              partial(check, i)) for i, name in enumerate(CHECKS)]
    if case == "cache":
        spec = TransitionSpec("refresh", inputs=("key", "head", "read"), outputs=("output",))
        ops.append(FunctionTransition(spec, _refresh))
    else:
        for field in QUERY.fields:
            spec = TransitionSpec(field, inputs=("obs", *QUERY.fields), outputs=(field, "output"))
            ops.append(FunctionTransition(spec, partial(_integrate, field)))
    return {op.spec.transition_id: op for op in ops}


def _learners(case, seed, ops):
    """A second learner can choose any correction directly, without checking."""
    models = {}
    for arm in ("learned", "no_checks"):
        work = {k: cost for k, cost in WORK[case].items()
                if arm == "learned" or k not in CHECKS}
        models[arm] = DecisionRuntime(BITS, tuple(ops[k] for k in work), budget=BUDGET,
                                      work=work, cost=PRICE, seed=seed)
    return models


def _cache_truth(mapping, row, noise):
    return mapping[row.key][2 if noise.random() < .01 else row.head]


def _motion_truth(obs, noise):
    outcome = motion._successor(obs, noise)
    return QUERY.answer(*(outcome[f] for f in QUERY.fields))


def _requests(case, seed, samples, learn):
    """Preselect displaced headers before drawing any outcome noise."""
    stream = seed + (0 if learn else 2_000_000)
    rng, noise = Random(stream), Random(stream + 1_000_000)
    if case == "cache":
        mapping = cache._mapping(stream + 1000, 0 if learn else 10000)
        # Only the two pre-existing versions are addressable during issue.
        store = {k: versions[:2] for k, versions in mapping.items()}

        def read(key, version):
            return store[key][version]

        rows, shifted, _ = cache._batch(mapping, "primary", seed % 2, rng, samples)
        for row, other in zip(rows, shifted):
            state = TransitionState({"output": read(row.key, row.cached)},
                                    artifacts=dict(header=row, key=row.key, head=row.head, read=read))
            yield state, other, partial(_cache_truth, mapping, row, noise)
    else:
        rows = [motion._observe(rng, "motion") for _ in range(samples)]
        for i, obs in enumerate(rows):
            fields = {f: motion._estimates(obs, f, "first")["low"] for f in QUERY.fields}
            fields["output"] = QUERY.answer(*(fields[f] for f in QUERY.fields))
            state = TransitionState(fields, artifacts=dict(header=obs, obs=obs))
            yield state, rows[i-1], partial(_motion_truth, obs, noise)


def _baseline(arm, case, source, ops, state):
    """Replay fixed programs with the same priced operations as the runtime.

    Fixed uses mirror 0 or reviews both fields on any ambiguity. Targeted is
    a stronger reference with access to the informative mirror's identity,
    or hand-wired refinement of exactly the ambiguous motion fields.
    """
    path = []

    def apply(name):
        nonlocal state
        path.append(name)
        state = ops[name].apply(state).state

    if arm == "full":
        for name in ops:
            if name not in CHECKS:
                apply(name)
    elif arm in ("fixed", "targeted"):
        if case == "cache":
            i = 0 if arm == "fixed" else source
            apply(CHECKS[i])
            if state.values[BITS[i]]:
                apply("refresh")
        else:
            for name in CHECKS:
                apply(name)
            for bit, field in zip(BITS, QUERY.fields):
                if state.values[bit] or (arm == "fixed" and any(state.values[b] for b in BITS)):
                    apply(field)
    return state.values["output"], path


def _issue(runtime, state, work, learn):
    run = runtime.issue(state, learn=learn)
    path = [step.action.kind for step in run.trace.steps if step.action.kind != "stop"]
    if not isclose(run.trace.cost, PRICE * sum(work[k] for k in path)):
        raise AssertionError("provider charges disagree with the trace")
    return run, path


def _example(i, state, run, actual, policy):
    """Read the actual pre-action signals recorded on each internal step."""
    steps = []
    output_id = policy.bank.input_ids["runtime.output"]
    cast = type(run.output)
    for step in run.trace.steps:
        readings = dict(zip(policy.names, step.action.readings))
        bits = {k: int(readings[k]) for k in BITS if readings["present." + k]}
        options = {o.kind: dict(value=o.value, support=o.support) for o in step.options}
        steps.append(dict(before=bits, output_before=cast(dict(step.inputs)[output_id]),
                          remaining=step.remaining, choice=step.action.kind,
                          reason=step.reason, options=options))
    return dict(index=i, initial=state.values["output"], steps=steps, output=run.output,
                actual=actual, cost=run.trace.cost)


def _scores(counts, paths):
    samples = counts["samples"]
    cost = counts["units"] * PRICE
    return dict(counts, cost=cost, accuracy=1 - counts["errors"] / samples,
                mean_units=counts["units"] / samples,
                net=(samples - counts["errors"] - cost) / samples,
                paths=dict(paths.most_common()))


def _block(case, seed, samples, models, ops, learn):
    work = WORK[case]
    fixed = ("initial", "full", "fixed", "targeted")
    arms = (*fixed, *models) if learn else (*fixed, *models, "shifted")
    totals, paths = ({arm: Counter() for arm in arms} for _ in range(2))
    examples = {}
    for i, (state, displaced, reveal) in enumerate(_requests(case, seed, samples, learn)):
        forecasts = {arm: _baseline(arm, case, seed % 2, ops, state) for arm in fixed}
        runs = {}
        for arm, model in models.items():
            runs[arm], path = _issue(model, state, work, learn)
            forecasts[arm] = runs[arm].output, path
        if not learn:
            # Same frozen decision table, address, initial output and review.
            other = state.with_artifacts({"header": displaced})
            shifted, path = _issue(models["learned"], other, work, False)
            forecasts["shifted"] = shifted.output, path
        actual = reveal()
        for arm, (output, path) in forecasts.items():
            units = sum(work[name] for name in path)
            if units > BUDGET or len(set(path)) != len(path):
                raise AssertionError("invalid operator path")
            updates = 0
            if learn and arm in models:
                updates = len(models[arm].settle(runs[arm], int(output == actual)))
            totals[arm].update(samples=1, errors=int(output != actual), units=units, updates=updates)
            route = " > ".join((*path, "stop"))
            paths[arm][route] += 1
            if not learn and arm == "learned" and route not in examples:
                examples[route] = _example(i, state, runs[arm], actual, models[arm].policy)
    return dict(scores={arm: _scores(totals[arm], paths[arm]) for arm in arms},
                examples=examples)


def run(case, seed=101, *, train=1024, test=256):
    if case not in WORK or any(type(n) is not int or n < 2 for n in (train, test)):
        raise ValueError("expected cache or motion with at least two samples per split")
    ops = _operations(case)
    models = _learners(case, seed, ops)
    online = _block(case, seed, train, models, ops, True)
    frozen = _block(case, seed, test, models, ops, False)
    return dict(case=case, seed=seed, online=online, frozen=frozen)


def _pool(runs, split):
    scores = [r[split]["scores"] for r in runs]
    pooled = {}
    for arm in scores[0]:
        counts, paths = Counter(), Counter()
        for table in scores:
            counts.update({k: table[arm][k] for k in ("samples", "errors", "units", "updates")})
            paths.update(table[arm]["paths"])
        pooled[arm] = _scores(counts, paths)
    return pooled


def main():
    seeds = [101 + i * 10007 for i in range(8)]
    report = dict(price=PRICE, budget=BUDGET, work=WORK, seeds=seeds)
    for case in WORK:
        runs = [run(case, seed) for seed in seeds]
        report[case] = dict(runs=runs, online=_pool(runs, "online"), frozen=_pool(runs, "frozen"))
        print(case, "frozen")
        for arm, score in report[case]["frozen"].items():
            print(f"  {arm:9s} accuracy={score['accuracy']:.3%} "
                  f"units={score['mean_units']:.3f} net={score['net']:.4f}")
        for route, example in runs[0]["frozen"]["examples"].items():
            print(f"  seed={seeds[0]} sample={example['index']} {route} "
                  f"bits={example['steps'][-1]['before']} initial={example['initial']} "
                  f"output={example['output']} actual={example['actual']}")
    output = Path("results/internal_decision/decision_runtime.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(output)


if __name__ == "__main__":
    main()
