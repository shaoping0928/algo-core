"""Paired online test of local repairs within one scalar prediction target.

Run python -m probes.regional_proposal_probe. Region membership is used only
to generate observations and score each slice. The learner receives three
ordinary real inputs, a zero forecast, and the eventual scalar outcome.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
from statistics import mean

from core.arch import AdaptiveProposalConfig, ResidualRuleSearch


SEARCH = dict(window=32, width=4, trials=3, interval=32, confirmations=6,
              capacity=16, context_selection=True)
COUNTERS = ("searched", "regional", "deferred", "regional_proposed", "regional_validated",
            "regional_covered", "regional_fallback")
CASES = {"balanced": 8, "minority": 4, "hidden": 4}
WARMUP = 128
MIXED = 224
EARLY = WARMUP + 3 * SEARCH["window"]


def stream(seed, case):
    # Balanced warmup and test sets are identical across the two visible
    # cases. The minority control hides the sign cue without changing labels.
    rng = Random(seed)
    decoy = Random(seed + 100_000)

    def generate(length, n_weak, corrected):
        for _ in range(length // 16):
            flags = [True] * n_weak + [False] * (16 - n_weak)
            rng.shuffle(flags)
            for weak in flags:
                x0, x1 = rng.uniform(.85, 1.15), rng.uniform(-.6, .6)
                sign = decoy.choice((-1, 1)) if case == "hidden" else (-1 if weak else 1)
                inputs = x0, x1, sign * rng.uniform(.5, 1.5)
                target = x0 + (.67 + .17 * x1 if corrected and weak else 0.)
                yield inputs, target + rng.uniform(-.005, .005), weak

    return (list(generate(WARMUP, 8, False)), list(generate(MIXED, CASES[case], True)),
            list(generate(256, 8, True)))


def _metrics(rows, predictions, reference):
    result = {}
    for label, flag in (("A", False), ("B", True), ("all", None)):
        part = [(y, value, old) for (_, y, weak), value, old in
                zip(rows, predictions, reference, strict=True) if flag is None or weak == flag]
        mse = mean((p - y)**2 for y, p, _ in part)
        base = mean(y*y for y, _, _ in part)
        result[label] = dict(samples=len(part), mse=mse, loss_ratio=mse/base,
                             preserved=mean(p == old for _, p, old in part))
    return result


def run_arm(data, regional):
    initial, mixed, held = data
    model = ResidualRuleSearch(**SEARCH, proposal_config=AdaptiveProposalConfig(regional=regional))

    def learn(row):
        x, y, _ = row
        prediction = model.predict(x, 0., learn=True)
        model.settle(y)
        return prediction

    def forecast(rows):
        return [model.predict(x, 0.) for x, _, _ in rows]

    for row in initial:
        learn(row)
    previous = forecast(held)
    before = _metrics(held, previous, previous)
    start = model.proposal_stats.copy()
    reference = forecast(mixed)
    predictions, timeline = [], []
    first = None
    for row in mixed:
        counters = model.proposal_stats.copy()
        predictions.append(learn(row))
        if model.clock % model.interval == 0:
            step = model.proposal_stats - counters
            proposals = [e for e in model.events if e["action"] == "propose" and e["step"] == model.clock]
            timeline.append(dict(step=model.clock, counts=dict(step),
                                 births=[e["expression"] for e in proposals],
                                 regions=[e["regional"] for e in proposals if "regional" in e],
                                 active=model.active()))
            if model.clock == EARLY:
                first = _metrics(held, forecast(held), previous)
    stats = model.proposal_stats - start
    return dict(before=before, original_mixed=_metrics(mixed, reference, reference),
                early=first, final=_metrics(held, forecast(held), previous),
                online=_metrics(mixed, predictions, reference), timeline=timeline,
                counts={k: stats[k] for k in COUNTERS},
                births=sum(len(t["births"]) for t in timeline))


def summarize(runs):
    out = dict(counts={k: sum(row["counts"][k] for row in runs) for k in COUNTERS},
               births=sum(row["births"] for row in runs))
    for phase in ("before", "original_mixed", "early", "final", "online"):
        out[phase] = {
            key: {metric: mean(row[phase][key][metric] for row in runs)
                  for metric in ("mse", "loss_ratio", "preserved")}
            for key in ("A", "B", "all")
        }
        out[phase]["A_unchanged_runs"] = sum(row[phase]["A"]["preserved"] == 1 for row in runs)
        out[phase]["B_accurate_runs"] = sum(row[phase]["B"]["loss_ratio"] <= .1 for row in runs)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2201)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--output", type=Path, default=Path("results/transition_operators/regional.json"))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    reports = {}
    for case in args.cases:
        runs = {"global": [], "regional": []}
        for seed in range(args.seed, args.seed + args.seeds):
            data = stream(seed, case)
            for arm in runs:
                runs[arm].append(dict(seed=seed, **run_arm(data, arm == "regional")))
        summary = {key: summarize(arm) for key, arm in runs.items()}
        for key, results in summary.items():
            print(case, key, results["counts"], "births", results["births"],
                  "A preserved", results["final"]["A_unchanged_runs"],
                  "B early/final MSE", results["early"]["B"]["mse"], results["final"]["B"]["mse"],
                  flush=True)
        reports[case] = dict(summary=summary, runs=runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        search=SEARCH, config=asdict(AdaptiveProposalConfig(regional=True)),
        warmup=WARMUP, mixed=MIXED, early=EARLY, reports=reports), indent=2, allow_nan=False),
        encoding="utf8")


if __name__ == "__main__":
    main()
