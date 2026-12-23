"""Paired feedback experiment with a fixed library of active sensor rules.

Run python -m probes.weighted_prediction_probe. No rule is discovered or
given artificial credit. A real warmup precedes all reported online losses.
"""
import argparse
from collections import deque
import json
from math import isclose
from pathlib import Path
from random import Random
from statistics import mean

from core.arch import ResidualRuleSearch


WINDOW = 32
STEPS = 6 * WINDOW
SWAP = 3 * WINDOW
PHASES = {"all": (WINDOW, STEPS), "before": (WINDOW, SWAP),
          "transition": (SWAP, SWAP + WINDOW), "after": (SWAP + WINDOW, STEPS)}
CASES = ("complementary", "duplicate", "bias_swap", "categorical")


def observations(seed, case):
    """The target generates noisy sensor readings. Only those readings are inputs."""
    rng = Random(seed)
    for i in range(STEPS):
        if case == "categorical":
            actual = rng.choice(("red", "blue"))
            flipped = "blue" if actual == "red" else "red"
            inputs = tuple(flipped if rng.random() < .25 else actual for _ in range(3))
            yield inputs, "unknown", actual
            continue
        actual = rng.uniform(1.35, 1.65)
        if case in ("complementary", "duplicate"):
            common = rng.uniform(-.04, .04)
            offset = rng.uniform(-.45, .45)
            errors = common + offset, common - offset
        elif case == "bias_swap":
            # Both sensors still beat a zero baseline. One is much less
            # reliable. Exchange their roles after 64 measured predictions.
            errors = rng.uniform(-.04, .04), .65 + rng.uniform(-.08, .08)
            if i >= SWAP:
                errors = errors[::-1]
        else:
            raise ValueError("unknown case")
        yield tuple(actual + e for e in errors), 0., actual


def _model(terms, weighted):
    learner = ResidualRuleSearch(
        window=WINDOW, interval=STEPS + 1, capacity=len(terms),
        weighted_predictions=weighted)
    for expr in terms:
        rule = learner._compile(expr)
        learner.expressions[rule.rule_id] = expr
        rule.status = "active"
    return learner


def _averages(rows):
    return dict(single=mean(r["single"] for r in rows),
                weighted=mean(r["weighted"] for r in rows),
                individual=[mean(col) for col in zip(*(r["individual"] for r in rows))],
                weights=[mean(col) for col in zip(*(r["weights"] for r in rows))],
                multi_votes=sum(r["nvotes"] > 1 for r in rows),
                max_votes=max(r["nvotes"] for r in rows))


def run_pair(seed, case):
    terms = [("copy", "x0"), ("copy", "x1")]
    if case == "duplicate":
        terms.append(("add", "x0", 0.))
    elif case == "categorical":
        terms.append(("copy", "x2"))
    single, weighted = (_model(terms, enabled) for enabled in (False, True))
    ids = tuple(single.expressions)
    expected = {rid: deque(maxlen=WINDOW) for rid in ids}
    rows, outputs, examples = [], [], []
    for step, (inputs, baseline, actual) in enumerate(observations(seed, case), 1):
        trace = {}
        # Issue both responses before either learner sees the answer.
        top = single.predict(inputs, baseline, learn=True)
        mixed = weighted.predict(inputs, baseline, learn=True, trace=trace)
        votes = trace["votes"]
        if votes and not isclose(sum(v["weight"] for v in votes), 1., abs_tol=1e-12):
            raise AssertionError("unnormalized vote")
        individual = (*inputs, inputs[0]) if case == "duplicate" else inputs
        losses = [single.loss(value, actual) for value in individual]
        one, many = single.settle(actual), weighted.settle(actual)
        if (one, many) != (single.loss(top, actual), weighted.loss(mixed, actual)):
            raise AssertionError("settlement changed the issued prediction")
        for rid, loss in zip(ids, losses, strict=True):
            gain = single.loss(baseline, actual) - loss
            expected[rid].append(gain)
            left, right = single.library.evidence_for(rid), weighted.library.evidence_for(rid)
            if (left != right or left.tries != step or single.recent[rid] != expected[rid]
                    or weighted.recent[rid] != expected[rid]):
                raise AssertionError("feedback must score each individual prediction once")
        outputs.append(mixed)
        if step <= WINDOW:
            continue
        weights = {v["rule_id"]: v["weight"] for v in votes}
        rows.append(dict(single=one, weighted=many, individual=losses, nvotes=len(votes),
                         weights=[weights.get(rid, 0.) for rid in ids]))
        if step in (WINDOW + 1, SWAP + 1, SWAP + WINDOW + 1):
            examples.append(dict(step=step, inputs=inputs, single=top, weighted=mixed,
                                 votes=votes, actual=actual))
    phases = {k: _averages(rows[a-WINDOW:b-WINDOW]) for k, (a, b) in PHASES.items()}
    return dict(seed=seed, terms=terms, phases=phases, examples=examples,
                identical_evidence_steps=STEPS), outputs


def run_seed(seed):
    records = {}
    for case in CASES:
        records[case], outputs = run_pair(seed, case)
        if case == "complementary":
            original = outputs
        if case == "duplicate":
            delta = [abs(a-b) for a, b in zip(original, outputs, strict=True)]
            records[case]["alias_warmup_changes"] = sum(d > 1e-12 for d in delta[:WINDOW])
            records[case]["max_alias_delta"] = max(delta[WINDOW:])
    return records


def summarize(case, runs):
    out = dict(loss="error_rate" if case == "categorical" else "mse",
               runs=len(runs), verified_feedback_steps=sum(r["identical_evidence_steps"] for r in runs))
    for key, (start, stop) in PHASES.items():
        rows = [r["phases"][key] for r in runs]
        out[key] = dict(samples=(stop-start)*len(rows),
                        single=mean(r["single"] for r in rows),
                        weighted=mean(r["weighted"] for r in rows),
                        individual=[mean(c) for c in zip(*(r["individual"] for r in rows))],
                        weights=[mean(c) for c in zip(*(r["weights"] for r in rows))],
                        improved_runs=sum(r["weighted"] < r["single"] for r in rows),
                        multi_votes=sum(r["multi_votes"] for r in rows),
                        max_votes=max(r["max_votes"] for r in rows))
    if case == "duplicate":
        out["max_alias_delta"] = max(r["max_alias_delta"] for r in runs)
        out["alias_warmup_changes"] = sum(r["alias_warmup_changes"] for r in runs)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2201)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("results/transition_operators/weighted.json"))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    runs = {case: [] for case in CASES}
    for seed in range(args.seed, args.seed + args.seeds):
        for case, record in run_seed(seed).items():
            runs[case].append(record)
    stats = {case: summarize(case, data) for case, data in runs.items()}
    for case, result in stats.items():
        print(case, result["all"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        preset_active=True, discovery=False, warmup=WINDOW, window=WINDOW, steps=STEPS,
        bias_swap_after=SWAP, summary=stats, runs=runs), indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
