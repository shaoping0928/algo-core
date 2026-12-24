"""Can a runtime discover both a computation and when to study it?

Only anonymous coordinates and a zero initial output cross the issue boundary.
The evaluator owns the coordinate permutation and the current relation. It
reveals one scalar after each prediction. Switching never resets the model.
In particular, the same frozen response is scored against every seen relation
so retained definitions and successful routing can be inspected separately.

The online comparison removes existing conditions only for the current
request, keeping history, candidate expressions, and the random draw fixed.
The shadow can still choose to study. Its answer is scored and discarded,
so the paired gain measures only the immediate effect of using conditions.
The frozen no_conditions arm retains historical action means, and cannot
issue new learning operations. forget_policy also removes these means.

Run python -m probes.adaptive_runtime_probe.
"""
from collections import Counter
from copy import copy, deepcopy
from itertools import permutations
import json
from pathlib import Path
from random import Random

from core.arch import AdaptiveRuntime, TransitionState
from core.arch.runtime_induction import evaluate


TRAIN, TEST = 256, 64
CONFIG = dict(budget=3, cost=.03, exploration=.15, capacity=256)
STREAMS = (("copy",), ("subtract",), ("multiply",), ("nested",),
           ("add", "subtract", "add"))
ARMS = ("intact", "no_conditions", "forget_policy", "forget_expressions")


def _target(relation, x, order):
    a, b, c = (x[i] for i in order)
    if relation == "copy":
        return a
    if relation == "add":
        return a + b
    if relation == "subtract":
        return a - b
    if relation == "multiply":
        return a * b
    if relation == "nested":
        return a * (b + c)
    raise ValueError("unknown relation")


def _inputs(seed, n, *, held_out):
    rng = Random(seed + (2_000_000 if held_out else 1_000_000))
    values = range(102, 170) if held_out else range(2, 70)
    return [tuple(rng.sample(values, 3)) for _ in range(n)]


def _state(x):
    return TransitionState(dict(output=0, **{f"x{i}": v for i, v in enumerate(x)}))


def _path(run):
    names = []
    for step in run.trace.steps:
        action = step.action
        names.append(f"learn({action.objects[0]})" if action.kind == "learn" else action.kind)
    return " > ".join(names)


def _applied(run):
    return [repr(s.action.objects[0]) for s in run.trace.steps if s.action.kind == "apply"]


def _example(index, x, run, actual):
    steps = []
    for step in run.trace.steps:
        name, objects = step.action.kind, step.action.objects
        chosen = next(o for o in step.options if o.kind == name and o.objects == objects)
        steps.append(dict(action=name, objects=repr(objects), reason=step.reason,
                          estimate=chosen.value, support=chosen.support, rule=chosen.rule,
                          result=step.result[:2]))
    return dict(index=index, inputs=x, output=run.output, actual=actual, cost=run.trace.cost,
                steps=steps)


def _without_conditions(model, x):
    """Replay one choice sequence from the same history and RNG position.

    Issue stages writes on the two owners. Historical tuples remain read-only
    on both, and the replay never settles. Studying a new condition within
    this request is still legal.
    """
    shadow = copy(model)
    shadow.policy = copy(model.policy)
    shadow.policy.conditions = {}
    run = shadow.issue(_state(x), learn=True)
    shadow.cancel(run)
    return run


def _study(run):
    return [(i, s.action.objects) for i, s in enumerate(run.trace.steps)
            if s.action.kind == "learn"]


def _train(model, rows, relation, order):
    paths, applications = Counter(), Counter()
    events = {"output": [], "policy": []}
    reasons = {k: Counter() for k in events}
    updated = Counter(output=0, policy=0)
    policy_targets, targets_by_kind = Counter(), Counter()
    paired = Counter()
    examples = {}
    correct = 0
    cost = 0.
    for i, x in enumerate(rows):
        replay = _without_conditions(model, x) if model.conditions else None
        run = model.issue(_state(x), learn=True)
        actual = _target(relation, x, order)
        hit = run.output == actual
        if replay:
            changed = _study(run) != _study(replay)
            paired.update(compared=1, changed_study=int(changed),
                          answers_changed=int(run.output != replay.output),
                          gain=int(hit) - int(replay.output == actual),
                          extra_cost=run.trace.cost - replay.trace.cost)
            if changed and "changed_study" not in examples:
                examples["changed_study"] = dict(
                    intact=_example(i, x, run, actual),
                    no_conditions=_example(i, x, replay, actual))
        model.settle(run, float(hit), observation=actual)
        paths[_path(run)] += 1
        applications.update(_applied(run))
        cost += run.trace.cost
        correct += hit
        labels = ["first_hit" if hit else "first_miss"]
        if i == len(rows) - 1:
            labels.append("last")
        for step in run.trace.steps:
            if step.action.kind == "learn":
                name = step.action.objects[0]
                events[name].append(i)
                reasons[name][step.reason] += 1
                if name == "policy":
                    target = step.action.objects[1]
                    policy_targets[repr(target)] += 1
                    targets_by_kind[target[0]] += 1
                if step.result[0]:
                    updated[name] += 1
                    labels.append("first_update_" + name)
                labels.append("first_learn_" + name)
        for key in labels:
            if key not in examples:
                examples[key] = _example(i, x, run, actual)
    return dict(samples=len(rows), correct=correct, accuracy=correct / len(rows),
                net=(correct - cost) / len(rows), paths=paths, applications=applications,
                learn_at=events, reasons=reasons, updated=updated, policy_targets=policy_targets,
                targets_by_kind=targets_by_kind, paired=paired, examples=examples)


def _frozen(model, rows, seen, order):
    """Forget either component on separate clones. No feedback on any arm."""
    models = {"intact": model}
    for arm in ARMS[1:]:
        clone = deepcopy(model)
        if arm == "no_conditions":
            clone.conditions.clear()
        else:
            getattr(clone, arm)()
        models[arm] = clone
    scores = {arm: dict(samples=len(rows), correct=dict.fromkeys(seen, 0), cost=0.,
                        paths=Counter(), applications=Counter()) for arm in models}
    for i, x in enumerate(rows):
        runs = {arm: m.issue(_state(x), learn=False) for arm, m in models.items()}
        labels = {name: _target(name, x, order) for name in dict.fromkeys(seen)}
        for arm, run in runs.items():
            if any(s.action.kind == "learn" for s in run.trace.steps):
                raise AssertionError("learning operation in frozen evaluation")
            score = scores[arm]
            for name, actual in labels.items():
                score["correct"][name] += int(run.output == actual)
            score["cost"] += run.trace.cost
            score["paths"][_path(run)] += 1
            score["applications"].update(_applied(run))
            if i == 0:
                score["first"] = _example(i, x, run, labels[seen[-1]])
                score["first_options"] = [
                    dict(kind=o.kind, objects=repr(o.objects), estimate=o.value, support=o.support,
                         rule=o.rule)
                    for o in run.trace.steps[0].options]
    for score in scores.values():
        score["accuracy"] = {k: n / len(rows) for k, n in score["correct"].items()}
    return scores


def _diagnose(model, rows, frozen, relation, order):
    """Localize a frozen accuracy difference without editing the live policy."""
    original = frozen["intact"]["correct"][relation]
    if original == frozen["no_conditions"]["correct"][relation]:
        return {}
    results = {}
    for key in model.conditions:
        clone = deepcopy(model)
        del clone.conditions[key]
        predictions = [clone.issue(_state(x), learn=False).output for x in rows]
        results[repr(key)] = sum(y == _target(relation, x, order) for y, x in zip(predictions, rows))
    return results


def _matches(expressions, rows, seen, order):
    """Post-hoc availability check. No result is sent to any model."""
    targets = {name: [_target(name, x, order) for x in rows] for name in dict.fromkeys(seen)}
    matches = {k: [] for k in targets}
    for term in expressions:
        predictions = [evaluate(term, _state(x).values) for x in rows]
        for name, expected in targets.items():
            if predictions == expected:
                matches[name].append(repr(term))
    return matches


def run(seed=101, order=(0, 1, 2), *, train=TRAIN, test=TEST):
    """Replay identical inputs across tasks and identical test inputs across checkpoints."""
    if (sorted(order) != [0, 1, 2] or any(type(n) is not int or n <= 0 for n in (train, test))):
        raise ValueError("expected a coordinate permutation and positive sample counts")
    rows = _inputs(seed, max(map(len, STREAMS)) * train, held_out=False)
    held_out = _inputs(seed, test, held_out=True)
    phases = {}
    for relations in STREAMS:
        model = AdaptiveRuntime(seed=seed, **CONFIG)
        first_used = set()
        for i, relation in enumerate(relations):
            seen = relations[:i+1]
            online = _train(model, rows[i*train:(i+1)*train], relation, order)
            expressions = [repr(term) for term in model.expressions]
            conditions = {repr(key): dict(binding=key[0], rule=key[1], support=len(gains),
                                          gain=sum(gains)) for key, gains in model.conditions.items()}
            frozen = _frozen(model, held_out, seen, order)
            used = frozen["intact"]["applications"]
            phases["/".join(seen)] = dict(
                relation=relation, online=online, frozen=frozen, expressions=expressions,
                matches=_matches(model.expressions, held_out, seen, order),
                correct_without_one=_diagnose(model, held_out, frozen, relation, order),
                conditions=conditions, first_retained=sorted(first_used.intersection(expressions)),
                first_applied=sorted(first_used.intersection(used)))
            if i == 0:
                first_used = set(used)
    return dict(seed=seed, order=order, phases=phases)


def summarize(runs):
    totals = {}
    for name in runs[0]["phases"]:
        phases = [r["phases"][name] for r in runs]
        relation = phases[0]["relation"]
        online = [p["online"] for p in phases]
        frozen = {}
        for arm in ARMS:
            scores = [p["frozen"][arm] for p in phases]
            samples = sum(s["samples"] for s in scores)
            correct = {k: sum(s["correct"][k] for s in scores) for k in scores[0]["correct"]}
            frozen[arm] = dict(samples=samples, correct=correct,
                               accuracy={k: n / samples for k, n in correct.items()},
                               net=(correct[relation] - sum(s["cost"] for s in scores)) / samples)
        study = {}
        for kind in ("output", "policy"):
            steps = [t["learn_at"][kind] for t in online]
            study[kind] = dict(calls=sum(map(len, steps)),
                               updates=sum(t["updated"][kind] for t in online),
                               reasons=sum((t["reasons"][kind] for t in online), Counter()),
                               first=[times[0] if times else None for times in steps],
                               first16=sum(i < 16 for times in steps for i in times),
                               last16=sum(i >= t["samples"] - 16
                                          for t, times in zip(online, steps) for i in times))
        study["policy"]["targets"] = sum((t["targets_by_kind"] for t in online), Counter())
        count = sum(t["samples"] for t in online)
        paired = Counter()
        for t in online:
            paired.update(t["paired"])  # Counter addition would drop negative differences.
        paired["net_delta"] = (paired["gain"] - paired["extra_cost"]) / count
        totals[name] = dict(online_accuracy=sum(t["correct"] for t in online) / count,
                            paired=paired,
                            study=study, frozen=frozen,
                            matches={k: sum(bool(p["matches"][k]) for p in phases)
                                     for k in phases[0]["matches"]},
                            with_conditions=sum(bool(p["conditions"]) for p in phases),
                            first_retained=sum(bool(p["first_retained"]) for p in phases),
                            first_applied=sum(bool(p["first_applied"]) for p in phases))
    return totals


def main():
    runs = [run(101 + i*10007, order) for i, order in enumerate(permutations(range(3)))]
    summary = summarize(runs)
    for name, data in summary.items():
        phase = runs[0]["phases"][name]
        print(name, "online", round(data["online_accuracy"], 4), "study", data["study"])
        print("  condition replay", dict(data["paired"]), "matches", data["matches"])
        print("  frozen", {k: v["accuracy"] for k, v in data["frozen"].items()})
        print("  seed", runs[0]["seed"], "matching expressions", phase["matches"])
        print("  example condition", next(iter(phase["conditions"].values()), None))
    report = dict(config=CONFIG, train=TRAIN, test=TEST, summary=summary, runs=runs)
    output = Path("results/internal_decision/adaptive_runtime.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(output)


if __name__ == "__main__":
    main()
