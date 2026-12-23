"""Compare pointer learning after two failed predictions.

Run with python -m probes.pointer_reflection --noise-seeds 32. Each stream
and each policy starts from a fresh controller. Scores measure predictions
on steps 7 onward, before the result is supplied. The cap counts executed
operations across forecast and review, excluding stops. Work is logged per
operation type (tokens, paths or derivation checks), not as elapsed time.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
from statistics import fmean

from core.arch import DiscoveryConfig, InternalControlConfig, PointerSearchConfig, ReferenceRuleController
from probes.pointer_intermediate_trace import _issue


STREAMS = ("returning", "constant_target", "switched", "noise")
POLICIES = {"original": False, "reflection": True}
PREFIX = 6


def _samples(stream, steps, seed):
    if stream not in STREAMS or steps <= PREFIX:
        raise ValueError("expected a supported stream and at least seven steps")
    rng = Random(seed)
    for step in range(1, steps + 1):
        key, value = ("item", step), 500 + step
        record = (key, value)
        target = value
        if step in (5, 6):
            target = -1
        elif step > PREFIX:
            if stream == "constant_target":
                target = -1
            elif stream == "switched":
                # Keep the previous read executable while making a second
                # read consistently correct. Both values are visible.
                record = (*record, 5000 + step)
                target = record[2]
            elif stream == "noise":
                target = rng.choice((-1, value))
        yield (record,), (key,), target


def _summary(rows):
    def first(predicate):
        return next((r["step"] for r in rows if predicate(r)), None)

    correct = sum(r["correct"] for r in rows)
    report = dict(steps=len(rows), correct=correct, accuracy=correct / len(rows),
                  baseline_correct=sum(r["baseline"] == r["target"] for r in rows),
                  skipped=sum(r["skipped"] for r in rows),
                  first_recall=first(lambda r: not r["skipped"]),
                  first_validate_action=first(lambda r: any(
                      e["action"] == "validate" for e in r["forecast"])),
                  first_validation_trial=first(lambda r: r["validation_values"]),
                  first_validation_hit=first(lambda r: r["target"] in r["validation_values"]),
                  first_proposal=first(lambda r: r["proposals"]),
                  first_correct=first(lambda r: r["correct"]),
                  first_correction=first(lambda r: r["correct"] and r["baseline"] != r["target"]),
                  proposals=sum(r["proposals"] for r in rows),
                  operations=sum(r["operations"] for r in rows),
                  peak_operations=max(r["operations"] for r in rows))
    for phase in ("forecast", "review"):
        actions, stops, work = Counter(), Counter(), Counter()
        for row in rows:
            for event in row[phase]:
                if event["action"] == "stop":
                    stops[event["reason"]] += 1
                else:
                    actions[event["action"]] += 1
                    work[event["action"]] += event["work"]
        report[phase] = dict(actions=dict(actions), stops=dict(stops), work=dict(work))
    return report


def run(stream, reflection, *, steps=64, seed=7, budget=8):
    control = InternalControlConfig(budget=budget, reflection=reflection)
    discovery = DiscoveryConfig(operators=("add", "mul"), depth=3, combinations=2048,
                                recursive_subgoals=True, branch_composition=True, control=control)
    model = ReferenceRuleController(path_search=PointerSearchConfig(
        max_hops=1, evaluation="incremental", discovery=discovery, query_binding="record_order"))
    rows = []
    for step, (records, ctx, target) in enumerate(_samples(stream, steps, seed), 1):
        result = _issue(model, records, ctx, learn=True, trace={})
        view, baseline, _, trials = model.rules.pending
        issued = len(view.plan.events)
        validation_values = [trials[p] for p in view.validating if p in trials]
        model.observe_result(ctx, target, prediction=result.value, rule=result.path)
        policy = model.rules.internal_control
        events = [asdict(op) for op in policy.last]
        operations = sum(e["action"] != "stop" for e in events)
        if operations > budget:
            raise AssertionError("review and forecast exceeded their shared budget")
        fact = getattr(policy, "last_fact", None)
        if reflection and fact is None:
            raise AssertionError("missing observation for a settled forecast")
        if fact is not None and (fact.step != step or fact.forecast_events != issued
                                 or fact.loss != int(result.value != target) or fact.skipped != view.skipped
                                 or fact.baseline_loss != int(baseline != target) or fact.trials != len(trials)):
            raise AssertionError("settled fact disagrees with the issued forecast")
        rows.append(dict(step=step, record=records[0], target=target, baseline=baseline,
                         predicted=result.value, correct=result.value == target,
                         skipped=view.skipped, validation_values=validation_values, trials=len(trials),
                         operations=operations, proposals=len(view.proposals),
                         forecast=events[:issued], review=events[issued:],
                         fact=asdict(fact) if fact is not None else None))
    return dict(reflection=reflection, seed=seed, stream=stream, budget=budget,
                summary=_summary(rows[PREFIX:]), events=rows)


def _noise_report(first_pair, count):
    # Include the reported noise trace exactly once. The other deterministic
    # streams do not depend on the seed and are not rerun.
    first = first_pair["original"]
    measures = ("accuracy", "correct", "baseline_correct", "operations")
    pairs = []
    for i in range(count):
        seed = first["seed"] + i
        pair = dict(seed=seed)
        for name, enabled in POLICIES.items():
            sample = first_pair[name] if not i else run(
                "noise", enabled, steps=len(first["events"]), seed=seed, budget=first["budget"])
            pair[name] = {k: sample["summary"][k] for k in measures}
        pair["delta"] = {k: pair["reflection"][k] - pair["original"][k] for k in measures}
        pairs.append(pair)
    means = {arm: {k: fmean(pair[arm][k] for pair in pairs) for k in measures}
             for arm in (*POLICIES, "delta")}
    return dict(mean_per_stream=means, pairs=pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7, help="independent target draws for the noise stream")
    parser.add_argument("--noise-seeds", type=int, default=1,
                        help="number of paired noise streams, starting with --seed")
    parser.add_argument("--budget", type=int, default=8, help="total operations per fact")
    parser.add_argument("--output", type=Path, default=Path("results/learning_trace/pointer_reflection.json"))
    args = parser.parse_args(argv)
    if args.noise_seeds < 1 or args.seed < 0:
        parser.error("expected a positive stream count and nonnegative seed")
    report = {}
    for stream in STREAMS:
        report[stream] = {}
        for name, enabled in POLICIES.items():
            row = run(stream, enabled, steps=args.steps, seed=args.seed, budget=args.budget)
            report[stream][name] = row
            print(stream, name, row["summary"], flush=True)
    report["noise_summary"] = _noise_report(report["noise"], args.noise_seeds)
    print("noise", args.noise_seeds, report["noise_summary"]["mean_per_stream"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
