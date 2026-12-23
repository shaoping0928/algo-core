"""Paired synthetic stress test for adaptive proposal frequency.

Run python -m probes.adaptive_proposal_probe. Each arm sees the same facts
and trial budgets. Only the evaluator knows the phase boundaries. Negative
controls start from separate copies of the 36-step acquisition checkpoint.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
from statistics import mean

from core.arch import AdaptiveProposalConfig, ResidualRuleSearch


SEARCH = dict(window=12, width=5, interval=12, trials=3, confirmations=4, capacity=16)
LENGTHS = dict(acquire=36, stable=120, shift=60, recovered=96, low_credit=72, inaccurate=72)


def stream(seed):
    rng = Random(seed)
    phases = {}
    for name, length in LENGTHS.items():
        section = []
        for i in range(length):
            x = tuple(rng.uniform(.5, 1.5) for _ in range(3)) + (rng.uniform(-1.5, -.5),)
            clean = x[3] - x[2] if name in ("shift", "recovered") else x[0] + x[1]
            # The accurate rule ties the baseline on 1/3 of these steps.
            # The baseline depends only on visible inputs, never the noise.
            baseline = clean if name == "low_credit" and i % 3 == 0 else 0.
            # A +/-48% error always beats zero but consumes over 10% of
            # its squared loss even when every shock happens to be positive.
            noise = clean * rng.choice((-.48, .48)) if name == "inaccurate" else rng.uniform(-.02, .02)
            section.append((x, baseline, clean + noise))
        phases[name] = section
    return phases


def _phase(model, rows):
    before = model.proposal_stats.copy()
    errors, background, searches, deferred = [], [], [], []
    births = 0
    for offset, (inputs, baseline, actual) in enumerate(rows, 1):
        prior = model.proposal_stats.copy()
        model.predict(inputs, baseline, learn=True)
        errors.append(model.settle(actual))
        background.append((baseline - actual)**2)
        if model.proposal_stats["searched"] > prior["searched"]:
            searches.append(offset)
        if model.proposal_stats["deferred"] > prior["deferred"]:
            deferred.append(offset)
        for event in reversed(model.events):
            if event["step"] != model.clock:
                break
            births += int(event["action"] == "propose")
    delta = model.proposal_stats - before
    metrics = dict(samples=len(rows), mse=mean(errors), baseline_mse=mean(background),
                   improvements=sum(e < b for e, b in zip(errors, background)),
                   searched=delta["searched"], deferred=delta["deferred"], births=births,
                   searches_at=searches, deferred_at=deferred, active=model.active())
    return metrics, errors, background


def run_arm(phases, enabled):
    model = ResidualRuleSearch(**SEARCH, proposal_config=AdaptiveProposalConfig() if enabled else None)
    results = {}
    results["acquire"], _, _ = _phase(model, phases["acquire"])
    checkpoint = deepcopy(model)
    results["stable"], _, _ = _phase(model, phases["stable"])
    results["shift"], errors, baseline = _phase(model, phases["shift"])
    results["recovered"], tail, background = _phase(model, phases["recovered"])
    errors += tail
    baseline += background
    # First end of a full post-change window with <=1% of background loss.
    # This is an evaluation metric, not a signal to the learner.
    w = model.window
    recovery = next((i for i in range(w, len(errors)+1)
                     if sum(errors[i-w:i]) <= .01 * sum(baseline[i-w:i])), None)
    for control in ("low_credit", "inaccurate"):
        results[control], _, _ = _phase(deepcopy(checkpoint), phases[control])
    return dict(phases=results, recovery=recovery)


def summarize(runs):
    out = {}
    for phase in LENGTHS:
        rows = [run["phases"][phase] for run in runs]
        out[phase] = {key: sum(r[key] for r in rows)
                      for key in ("samples", "improvements", "searched", "deferred", "births")}
        for key in ("mse", "baseline_mse"):
            out[phase][key] = mean(r[key] for r in rows)
    recovery = [r["recovery"] for r in runs if r["recovery"] is not None]
    return dict(phases=out, recovered=len(recovery),
                mean_recovery=mean(recovery) if recovery else None,
                first_shift_search=sum(r["phases"]["shift"]["searches_at"][:1] == [SEARCH["interval"]]
                                       for r in runs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2201)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("results/transition_operators/adaptive.json"))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    runs = dict(fixed=[], adaptive=[])
    for seed in range(args.seed, args.seed + args.seeds):
        phases = stream(seed)
        for arm in runs:
            runs[arm].append(dict(seed=seed, **run_arm(phases, arm == "adaptive")))
    summary = {arm: summarize(data) for arm, data in runs.items()}
    print(json.dumps(summary, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(search=SEARCH, config=asdict(AdaptiveProposalConfig()),
                                           lengths=LENGTHS, summary=summary, runs=runs),
                                      indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
