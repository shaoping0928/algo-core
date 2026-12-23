"""Check conditional discovery and a read-only audit on new anonymous keys.

Run with python -m probes.pointer_condition_probe. A learning request has
one outcome, even when several paths were tried. The official prediction
is frozen before any audit call. Each arm trains on its own trial history.
For off and official, abstain counts no pointer vote (fallback output -1).
For audit, abstain means that the read-only diagnostic returned no value.
Use --reversal for an extra 64 training queries with the alias reversed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
from random import Random

from core.arch import DiscoveryConfig, InternalControlConfig, PointerSearchConfig, ReferenceRuleController
from probes.pointer_intermediate_trace import _issue


SEEDS = (7, 17, 27)
STREAMS = ("alias", "permuted", "masked", "random_target")
OUTCOMES = ("correct", "wrong", "abstain")
REVERSAL_AFTER = 64


def _samples(seed, stream, count):
    """Preserve all visible inputs under target randomization."""
    if stream not in (*STREAMS, "reversal"):
        raise ValueError("unknown condition stream")
    rng = Random(seed)
    noise = Random(f"independent-target:{seed}")
    for i in range(count):
        if i % 2 == 0:
            side = rng.randrange(2)
            flip = bool(rng.randrange(2))
        else:
            side = 1 - side
        keys = [(seed, i, "k", j) for j in range(2)]
        values = [(seed, i, "v", j) for j in range(2)]
        records = [(keys[j], ("U", "P")[j], values[j]) for j in range(2)]
        rng.shuffle(records)
        cue = "?" if stream == "masked" else ("F", "B")[side]
        ctx = (*(keys[::-1] if flip else keys), cue)
        if stream == "permuted":
            ctx = (cue, *ctx[:2])
            records = [(tag, value, key) for key, tag, value in records]
        actual = values[noise.randrange(2) if stream == "random_target" else side]
        if stream == "reversal" and i >= REVERSAL_AFTER:
            actual = values[1 - side]
        yield records, ctx, actual


def _controller(enabled):
    discovery = DiscoveryConfig(history=24, operators=("add", "mul"), depth=3, combinations=2048,
                                recursive_subgoals=True, branch_composition=True,
                                control=InternalControlConfig(reflection=True),
                                condition_window=8 if enabled else 0)
    return ReferenceRuleController(path_search=PointerSearchConfig(
        max_hops=3, evaluation="incremental", discovery=discovery, query_binding="record_order"))


def _outcome(answer, actual):
    return "abstain" if answer is None else "correct" if answer == actual else "wrong"


def run(seed, stream, *, train=64, held=128):
    if train < 1 or held < 1:
        raise ValueError("expected nonempty train and holdout")
    if stream == "reversal" and train <= REVERSAL_AFTER:
        raise ValueError("the reversed mapping must occur during training")
    model, control = _controller(True), _controller(False)
    models = (model, control)
    samples = _samples(seed, stream, train + held)
    training = Counter(changed=0, both_issued=0, covered=0, study_actions=0, study_work=0)
    milestones = []
    for step in range(1, train + 1):
        records, ctx, actual = next(samples)
        result, reference = (_issue(m, records, ctx, learn=True) for m in models)
        training["changed"] += int(result != reference)
        trials = model.rules.pending[3]
        training["both_issued"] += int(len(trials) == 2)
        training["covered"] += int(actual in trials.values())
        for learner, prediction in zip(models, (result, reference)):
            learner.observe_result(ctx, actual, prediction=prediction.value, rule=prediction.path)
        for action in model.rules.internal_control.last:
            if action.action == "study":
                training.update(study_actions=1, study_work=action.work)
        study = model.rules.discovery_state.study
        if study is not None and (not milestones or milestones[-1]["status"] != study.status
                                  or milestones[-1]["born"] != study.born or step == train):
            milestones.append(dict(step=step, status=study.status, born=study.born,
                                   checked=study.checked, expression=study.expression, blocks=study.blocks,
                                   compared=study.compared, wins=study.wins, parent_hits=study.parent_hits,
                                   monitoring_count=study.monitoring.count, monitoring_gains=study.monitoring.gains))

    frozen = [pickle.dumps(m.rules) for m in models]
    scores = {name: Counter(correct=0, wrong=0, abstain=0) for name in ("off", "official", "audit")}
    changed = 0
    first = None
    for records, ctx, actual in samples:
        result, reference = (_issue(m, records, ctx, learn=False) for m in models)
        changed += int(result != reference)
        answers = dict(off=reference.value if reference.path is not None else None,
                       official=result.value if result.path is not None else None,
                       audit=model.rules.audit_condition(model.tree, ctx))
        for name, answer in answers.items():
            scores[name][_outcome(answer, actual)] += 1
        if first is None:
            first = dict(records=records, query=ctx, actual=actual, answers=answers,
                         off_output=reference.value, official_output=result.value)
    if frozen != [pickle.dumps(m.rules) for m in models]:
        raise AssertionError("frozen predictions or audit changed pointer knowledge")
    return dict(seed=seed, stream=stream, train=train, held=held, training=dict(training),
                milestones=milestones, frozen=scores, frozen_changed=changed, first=first)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reversal", action="store_true", help="reverse the target after 64 training facts")
    parser.add_argument("--output", type=Path, default=Path("results/learning_trace/pointer_condition.json"))
    args = parser.parse_args(argv)
    report = {}
    print("Official/off abstentions use the fallback -1. Audit is read-only with no voting rights.")
    streams = (*STREAMS, "reversal") if args.reversal else STREAMS
    for stream in streams:
        runs = [run(seed, stream, train=128 if stream == "reversal" else 64) for seed in SEEDS]
        summary = {name: {k: sum(r["frozen"][name][k] for r in runs) for k in OUTCOMES}
                   for name in ("off", "official", "audit")}
        summary["training_changed"] = sum(r["training"]["changed"] for r in runs)
        summary["frozen_changed"] = sum(r["frozen_changed"] for r in runs)
        report[stream] = dict(runs=runs, summary=summary)
        print(stream, summary, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
