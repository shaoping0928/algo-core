"""Can two unordered, paid operations earn reuse, then lose it after a change?

Run python -m probes.decision_runtime_routine. The host reveals only a final
score. Both orders are legal. The held-out arms pay the same primitive prices.
A tie among non-stop actions goes to the first option, currently the routine.
"""
from collections import Counter
import json

from core.arch.decision_runtime import DecisionRuntime
from core.arch.runtime_routines import RoutineLibrary
from core.arch.transition_kernel import (
    FunctionTransition, TransitionResult, TransitionSpec, TransitionState,
)
from core.arch.transition_operators import TransitionOperatorConfig


def _write(state, value):
    updates = {"output": value}
    return TransitionResult(True, state.with_values(updates), outputs=updates)


def _shift(state):
    return _write(state, state.values["output"] + state.values["bias"])


def _scale(state):
    return _write(state, state.values["output"] * state.values["factor"])


def _runtime(seed, reuse):
    operations = tuple(
        FunctionTransition(TransitionSpec(name, inputs=("output", arg), outputs=("output",)), fn)
        for name, arg, fn in (("scale", "factor", _scale), ("shift", "bias", _shift)))
    library = RoutineLibrary(TransitionOperatorConfig(window=16, min_uses=3),
                             portable=("shift", "scale")) if reuse else None
    return DecisionRuntime((), operations, cost=.125, budget=2, exploration=.15,
                           window=12, seed=seed, routines=library)


def _block(runtime, start, size, *, learn, changed):
    paths, events = Counter(), []
    hits = calls = 0
    cost = 0.
    library = runtime.routines
    for x in range(start, start + size):
        bias, factor = 1 + x % 7, 2 + x % 3
        state = TransitionState(values={"output": x, "bias": bias, "factor": factor})
        request = runtime.issue(state, learn=learn)
        actual = x + bias if changed else (x + bias) * factor
        hit = int(request.output == actual)
        path = tuple(s.action.kind for s in request.trace.steps)
        paths[" > ".join(path)] += 1
        hits += hit
        calls += len(path) - 1
        cost += request.trace.cost
        if x == start:
            first = dict(inputs=state.values, path=path, output=request.output, actual=actual,
                         offers={o.kind: (o.value, o.support) for o in request.trace.steps[0].options})
        if learn:
            before = library.stats.copy() if library else {}
            runtime.settle(request, hit, reference_utility=int(x == actual))
            if library:
                for event in ("proposed", "promoted", "rejected", "withdrawn"):
                    if library.stats[event] > before[event]:
                        events.append(dict(event=event, step=runtime.policy.count, path=path,
                                           output=request.output, actual=actual))
    return dict(accuracy=hits / size, mean_nonstop_decisions=calls / size, mean_cost=cost / size,
                paths=dict(paths), events=events, first=first)


def run(seed=101):
    arms = {}
    for arm in ("individual", "reuse"):
        model = _runtime(seed, arm == "reuse")
        trained = _block(model, 10, 96, learn=True, changed=False)
        frozen = _block(model, 1000, 32, learn=False, changed=False)
        reversal = _block(model, 2000, 96, learn=True, changed=True)
        adapted = _block(model, 3000, 32, learn=False, changed=True)
        continued = _block(model, 2096, 96, learn=True, changed=True)
        extended = _block(model, 4000, 32, learn=False, changed=True)
        arms[arm] = dict(trained=trained, frozen=frozen, reversal=reversal, adapted=adapted,
                         continued=continued, extended=extended)
    return arms


def summary():
    """Pool only frozen evaluations. Each seed sees the same fresh operand ranges."""
    seeds = [101 + i * 10007 for i in range(8)]
    runs = [run(seed) for seed in seeds]
    paths = {}
    for arm in ("individual", "reuse"):
        paths[arm] = {}
        for split in ("frozen", "adapted", "extended"):
            choices = Counter()
            for result in runs:
                choices.update(result[arm][split]["paths"])
            paths[arm][split] = dict(choices)
    return dict(seeds=seeds, paths=paths, first_seed=runs[0])


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2, allow_nan=False))
