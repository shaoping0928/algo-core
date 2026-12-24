"""Can the same policy choose fitting, reuse, or no work on a live stream?

Each source emits several measurements. A source may need an offset, a
multiplier, or neither. Channel assignments vary between seeds. No operator
sees the current truth. Fitting only writes a MemoryNode, reading applies it.
"""
from collections import Counter
from functools import partial
import json
from pathlib import Path
from random import Random

from core.arch import DecisionRuntime, FunctionTransition, TransitionResult, TransitionSpec, TransitionState
from core.arch.memory_nodes import MemoryNode


PRICE = .04
WORK = {"fit_offset": 4, "fit_scale": 4, "read": 1}


def _fit(kind, state):
    past = state.artifacts["runtime.feedback"]
    source = past.inputs["source"]
    coefficient = (past.observation - past.inputs["x"] if kind == "offset"
                   else past.observation / past.inputs["x"])
    node = MemoryNode.from_key(source, kind, [source], {"coefficient": coefficient})
    return TransitionResult(True, state.with_artifacts({"model": node}))


def _read(state):
    node = state.artifacts["model"]
    if node.id != state.values["source"]:
        return TransitionResult(False, state, reason="miss")
    x, k = state.values["x"], node.value["coefficient"]
    update = {"output": x + k if node.kind == "offset" else x * k}
    return TransitionResult(True, state.with_values(update), outputs=update)


def _runtime(seed, retain, monitor=False):
    fits = [FunctionTransition(TransitionSpec("fit_" + kind, inputs=("runtime.feedback",),
                                              outputs=("model",)), partial(_fit, kind))
            for kind in ("offset", "scale")]
    read = TransitionSpec("read", inputs=("model", "source", "x"), outputs=("output",))
    readings = ("channel", "age", "runtime.feedback.utility") if monitor else ("channel", "age")
    return DecisionRuntime(readings,
                           (*fits, FunctionTransition(read, _read)),
                           budget=5, work=WORK, cost=PRICE, seed=seed, exploration=.08,
                           retain=("model",) if retain else (), feedback=True)


def _stream(seed, groups, channels):
    rng = Random(seed)
    for source in range(groups):
        channel = rng.randrange(3)
        kind = channels[channel]
        offset = rng.choice((-10, -3, 4, 9)) if kind == "offset" else 0
        scale = rng.choice((-3, -2, 2, 3)) if kind == "scale" else 1
        for age in range(5):
            x = rng.randrange(11, 1001) * rng.choice((-1, 1))
            yield TransitionState(dict(source=source, channel=channel, age=min(2, age),
                                       x=x, output=x)), x * scale + offset


def run(seed=101, warmup=320, groups=80):
    channels = ["offset", "scale", "identity"]
    Random(seed + 1).shuffle(channels)
    models = {"monitor": _runtime(seed, True, True), "retain": _runtime(seed, True),
              "scratch": _runtime(seed, False)}
    totals = {k: Counter() for k in (*models, "initial", "oracle_refit")}
    paths, examples = {}, []
    previous = None
    for state, actual in _stream(seed, warmup + groups, channels):
        runs = {k: runtime.issue(state) for k, runtime in models.items()}
        # The privileged baseline knows the applicable model family. It pays
        # for fitting and reading on each request, including source changes.
        raw = state.values
        kind = channels[raw["channel"]]
        baseline = raw["output"]
        if previous and previous[0] == raw["source"]:
            baseline = (raw["x"] * (previous[2] / previous[1]) if kind == "scale"
                        else raw["x"] + previous[2] - previous[1])
        if raw["source"] >= warmup:
            for name, result in runs.items():
                path = tuple(s.action.kind for s in result.trace.steps)
                totals[name].update(correct=int(result.output == actual), cost=result.trace.cost,
                                    writes=sum(k.startswith("fit_") for k in path), reads=path.count("read"))
                if name == "monitor":
                    context = f"{kind}/{raw['age']}"
                    paths.setdefault(context, Counter())[" > ".join(path)] += 1
                    if raw["source"] < warmup + 5:
                        node = result.state.artifacts.get("model")
                        examples.append(dict(inputs=raw, path=path, output=result.output, actual=actual,
                                             last_utility=result.state.artifacts["runtime.feedback"].utility,
                                             model=node.id if node else None,
                                             rule=node.kind if node else None,
                                             coefficient=node.value["coefficient"] if node else None))
            totals["initial"].update(correct=int(raw["output"] == actual))
            totals["oracle_refit"].update(correct=int(baseline == actual), cost=5 * PRICE,
                                          writes=1, reads=1)
        for name, model in models.items():
            model.settle(runs[name], int(runs[name].output == actual), observation=actual)
        previous = raw["source"], raw["x"], actual
    return dict(seed=seed, channels=channels, warmup=warmup, samples=groups * 5, totals=totals,
                paths=paths, examples=examples)


def main():
    rows = [run(101 + i * 10007) for i in range(8)]
    n = sum(row["samples"] for row in rows)
    scores = {}
    for arm in rows[0]["totals"]:
        c = sum((row["totals"][arm] for row in rows), Counter())
        scores[arm] = dict(accuracy=c["correct"] / n, net=(c["correct"] - c["cost"]) / n,
                           writes=c["writes"], reads=c["reads"])
        print(arm, scores[arm])
    print(rows[0]["paths"])
    output = Path("results/internal_decision/decision_runtime_learning.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(scores=scores, samples=n, runs=rows),
                                 allow_nan=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
