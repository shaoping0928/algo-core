"""Compare eager, coarse, demand-driven and learned answers on paired inputs.

Run python -m probes.demand_prediction_probe. Providers are fixed observation
models. The only training here learns to answer queries directly from context.
"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

from core.arch.demand_prediction import DemandPredictor, OutcomeQuery


TRAIN, TEST = 192, 128
ARMS = ("always_fine", "first_coarse", "demand", "learned")
CASES = ("motion", "strong_force", "symbols")
HEADINGS = ("north", "east", "south", "west")


def _side(x):
    return "left" if x < 0. else "right"


def _outward(x, v):
    return x * v > 0.


def _bright(level):
    return level >= 1.


def _sector(heading):
    return "NE" if heading in ("north", "east") else "SW"


MOTION = (OutcomeQuery("side", ("position",), _side),
          OutcomeQuery("outward", ("position", "velocity"), _outward),
          OutcomeQuery("bright", ("light",), _bright))
SYMBOLS = (OutcomeQuery("sector", ("heading",), _sector),)


def _observe(rng, case):
    if case == "symbols":
        return rng.choice(HEADINGS), rng.choice(("hold", "turn", "hold", "turn", "?"))
    # Paired motion and stress inputs differ only in the applied acceleration.
    x, v, a = rng.uniform(-1., 1.), rng.uniform(-.4, .4), rng.uniform(-.16, .16)
    return x, v, a * (3 if case == "strong_force" else 1), rng.choice(("A", "B"))


def _successor(obs, noise):
    """Reveal the realized state only after all arms have issued a forecast."""
    if len(obs) == 2:
        heading, command = obs
        turn = noise.choice((0, 1)) if command == "?" else int(command == "turn")
        if noise.random() < .05:
            turn = 1 - turn
        return dict(heading=HEADINGS[(HEADINGS.index(heading) + turn) % 4])
    x, v, a, switch = obs
    return dict(position=x + v + a / 2 + noise.uniform(-.015, .015),
                velocity=v + a + noise.uniform(-.025, .025),
                light=(.5 if switch == "A" else 1.5) + noise.uniform(-.1, .1))


def _estimates(obs, field, level):
    """No label, hidden disturbance, seed or future state enters a provider."""
    if field == "heading":
        heading, command = obs
        if level == "first":
            return {"hold": heading}
        possibilities = dict(hold=heading, turn=HEADINGS[(HEADINGS.index(heading) + 1) % 4])
        if level == "fine" and command != "?":
            return {command: possibilities[command]}
        return possibilities
    x, v, a, switch = obs
    if field == "position":
        if level == "fine":
            return dict(integrate=x + v + a / 2)
        center, radius = x + v, .08
    elif field == "velocity":
        if level == "fine":
            return dict(integrate=v + a)
        center, radius = v, .16
    else:
        center, radius = (.5 if switch == "A" else 1.5), .1
        if level == "fine":
            return dict(nominal=center)
    if level == "first":
        return dict(low=center - radius)
    return dict(low=center - radius, high=center + radius)


def _issue(queries, obs, arm, model=None, *, learn=False, budget=None):
    """Count actual provider invocations, including shared fields only once."""
    fields = tuple(dict.fromkeys(f for q in queries for f in q.fields))
    calls = {"coarse": {}, "fine": {}}

    def read(field, level):
        log = calls["fine" if level == "fine" else "coarse"]
        if field in log:
            raise AssertionError("a field was recomputed within a prediction")
        log[field] = _estimates(obs, field, level)
        return log[field]

    if arm in ("always_fine", "first_coarse"):
        level = "fine" if arm == "always_fine" else "first"
        values = {field: read(field, level) for field in fields}
        possible = {}
        for q in queries:
            args = product(*(values[f].values() for f in q.fields))
            possible[q.name] = tuple(dict.fromkeys(q.evaluate(*x) for x in args))
        answers = {key: v[0] if len(v) == 1 else None for key, v in possible.items()}
        report = SimpleNamespace(answers=answers, possible=possible, direct=())
    else:
        coarse = {f: lambda key=f: read(key, "coarse") for f in fields}
        fine = {f: lambda key=f: read(key, "fine") for f in fields}
        report = model.predict(coarse, refine=fine, context=obs if arm == "learned" else None,
                               budget=budget, learn=learn)
        if set(report.refined) != set(calls["fine"]) or set(report.opened) != set(calls["coarse"]):
            raise AssertionError("declared work differs from provider calls")
    return report, calls


def _score(counts, queries, actual, report, calls, reference=None):
    counts["samples"] += 1
    for level, log in calls.items():
        counts[level + "_calls"] += len(log)
        counts[level + "_outputs"] += sum(map(len, log.values()))
        for field in log:
            counts[level + "_" + field] += 1
    for q in queries:
        expected = q.evaluate(*(actual[f] for f in q.fields))
        answer = report.answers[q.name]
        status = "abstained" if answer is None else "correct" if answer == expected else "wrong"
        counts[status] += 1
        counts[q.name + "_" + status] += 1
        if q.name in report.direct:
            counts["direct"] += 1
            counts[q.name + "_direct"] += 1
            counts["direct_" + status] += 1
            counts[q.name + "_direct_" + status] += 1
            if reference is not None:
                # A query shortcut may save no field calls if another query
                # already requested every input needed for this decision.
                shared = all(f in calls["coarse"] for f in q.fields)
                other = reference.answers[q.name]
                for prefix in (("direct_", "direct_shared_") if shared else ("direct_",)):
                    counts[prefix + "compared"] += 1
                    counts[prefix + "lost_correct"] += int(answer != expected and other == expected)
                    counts[prefix + "gained_correct"] += int(answer == expected and other != expected)
                    counts[prefix + "over_abstention"] += int(other is None)


def run_case(seed, case, *, validation_blocks=2):
    if case not in CASES:
        raise ValueError("unknown experiment")
    queries = SYMBOLS if case == "symbols" else MOTION
    train_case = "symbols" if case == "symbols" else "motion"
    rng, noise = Random(seed), Random(seed + 1_000_000)
    learned = DemandPredictor(queries, validation_blocks=validation_blocks)
    demand = DemandPredictor(queries)
    training = Counter()
    for _ in range(TRAIN):
        obs = _observe(rng, train_case)
        report, calls = _issue(queries, obs, "learned", learned, learn=True)
        actual = _successor(obs, noise)
        learned.settle(actual)
        _score(training, queries, actual, report, calls)
    tests = {arm: Counter() for arm in ARMS}
    for _ in range(TEST):
        obs = _observe(rng, case)
        forecasts = {arm: _issue(queries, obs, arm, learned if arm == "learned" else demand)
                     for arm in ARMS}
        actual = _successor(obs, noise)
        for arm, (report, calls) in forecasts.items():
            _score(tests[arm], queries, actual, report, calls, forecasts["demand"][0])
    return dict(seed=seed, training=training, test=tests)


def summarize(runs):
    result = {}
    for arm in ARMS:
        counts = Counter(correct=0, wrong=0, abstained=0, direct=0, direct_wrong=0,
                         direct_shared_compared=0, direct_shared_lost_correct=0,
                         direct_shared_gained_correct=0)
        for row in runs:
            counts.update(row["test"][arm])
        answered = counts["correct"] + counts["wrong"]
        questions = answered + counts["abstained"]
        result[arm] = dict(counts=counts, questions=questions,
                           accuracy=counts["correct"]/answered if answered else None,
                           coverage=answered/questions, correct_rate=counts["correct"]/questions,
                           field_calls=counts["coarse_calls"] + counts["fine_calls"])
    return result


def examples():
    rows = []
    for queries, obs, budget in (
            (MOTION, (.2, -.18, -.08, "B"), None),
            (MOTION, (.2, -.18, -.08, "B"), 0),
            (SYMBOLS, ("north", "?"), None),
            (SYMBOLS, ("east", "?"), None)):
        report, calls = _issue(queries, obs, "demand", DemandPredictor(queries), budget=budget)
        rows.append(dict(observation=obs, budget=budget, calls=calls, initial=report.initial,
                         influences=report.influences, blocked=report.blocked,
                         possible=report.possible, answers=report.answers))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2201)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--validation-blocks", type=int, choices=(1, 2), default=2)
    parser.add_argument("--output", type=Path, default=Path("results/transition_operators/demand_prediction.json"))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("at least one seed required")
    runs = {case: [run_case(seed, case, validation_blocks=args.validation_blocks)
                   for seed in range(args.seed, args.seed + args.seeds)]
            for case in CASES}
    summary = {case: summarize(data) for case, data in runs.items()}
    for case, arms in summary.items():
        for arm, item in arms.items():
            c = item["counts"]
            print(case, arm, "correct/wrong/abstain", c["correct"], c["wrong"], c["abstained"],
                  "coarse/fine", c["coarse_calls"], c["fine_calls"], "direct", c["direct"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(train=TRAIN, test=TEST, validation_blocks=args.validation_blocks,
                                           examples=examples(),
                                           summary=summary, runs=runs),
                                      indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
