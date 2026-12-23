"""Ask about the next movement before a real MountainCar step.

Run with python -m probes.demand_trajectory_probe. The frozen policy chooses
all actions. No forecast, answer or held-out label reaches the rule bank.
"""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import pickle
from unittest.mock import patch

from core.arch.demand_prediction import DemandPredictor, OutcomeQuery
from probes.operator_shadow_holdout import _Holdout
from probes.rule_trajectory_audit import run


def _queries(current, previous):
    last = current - previous
    return (
        OutcomeQuery("moves_right", ("position",), lambda x: x > current),
        OutcomeQuery("reverses", ("position",), lambda x: (x - current) * last < 0),
        OutcomeQuery("larger_step", ("position",), lambda x: abs(x - current) > abs(last)),
    )


def _ask(learner, inputs, baseline, previous):
    """Issue all three questions once, with no knowledge of the successor."""
    current = inputs[0]
    positions = {}

    def coarse():
        positions.update(learner.alternatives(inputs, baseline))
        return positions

    queries = _queries(current, previous)
    result = DemandPredictor(queries).predict({"position": coarse})
    if result.opened != ("position",):
        raise AssertionError("expected one shared read of position")
    # Verify against the individual coarse outputs. There is no finer source
    # in this experiment, even when a weighted point forecast is available.
    for q in queries:
        outcomes = {q.evaluate(v) for v in positions.values()}
        answer = next(iter(outcomes)) if len(outcomes) == 1 else None
        if set(result.possible[q.name]) != outcomes or result.answers[q.name] != answer:
            raise AssertionError("unexpected resolution of a coarse forecast")
    return dict(previous=previous, current=current, baseline=baseline,
                positions={f"{rid}@{v}": p for (rid, v), p in positions.items()},
                answers=dict(result.answers), possible=dict(result.possible))


class _Recorder(_Holdout):
    """Reuse the evaluation hook that captures the pre-rule background."""

    def issue(self, tree, episode, step, before, history, action, forecast, plan):
        self.issued = None
        if self.pending is None:  # No complete memory window yet.
            return
        inputs, background = self.pending
        learners = self.world.rule_bank.learners
        width = len(learners)
        # WindowMemory(2) exposes the current frame, previous frame and action.
        if len(inputs) != 2*width+1 or inputs[0] != before[0] or inputs[-1] != action:
            raise AssertionError("unexpected position or action layout")
        decision = _ask(learners[0], inputs, background[0], inputs[width])
        self.issued = dict(episode=episode, step=step, action=int(action), **decision)

    def observe_frozen(self, observed, signal):
        if self.issued is not None and not signal.done:
            row = dict(**self.issued, observed=float(observed[0]))
            self.episodes[row["episode"]].append(row)
        self.pending = self.issued = None


def summarize(rows):
    """Only a decision with at least two rules can count as agreement."""
    multiple = [r for r in rows if len(r["positions"]) >= 2]
    result = dict(samples=len(rows), no_rule=sum(not r["positions"] for r in rows),
                  single=sum(len(r["positions"]) == 1 for r in rows), multiple=len(multiple),
                  distinct_positions=sum(len(set(r["positions"].values())) > 1 for r in multiple),
                  mixed_answers=sum(len({a is None for a in r["answers"].values()}) > 1
                                    for r in multiple), queries={})
    for i, query in enumerate(_queries(0., 0.)):
        name = query.name
        answered = correct = positives = true_positives = 0
        by_rule = {}
        for r in multiple:
            evaluate = _queries(r["current"], r["previous"])[i].evaluate
            truth = evaluate(r["observed"])
            positives += int(truth)
            answer = r["answers"][name]
            if answer is not None:
                answered += 1
                correct += int(answer == truth)
                true_positives += int(answer and truth)
            votes = {key: evaluate(value) for key, value in r["positions"].items()}
            counts = Counter(votes.values())
            for key, vote in votes.items():
                stats = by_rule.setdefault(key, dict(uses=0, correct=0, disputed=0,
                                                      correct_on_disputes=0, pivotal=0))
                stats["uses"] += 1
                stats["correct"] += int(vote == truth)
                if answer is None:
                    stats["disputed"] += 1
                    stats["correct_on_disputes"] += int(vote == truth)
                    # Removing this vote alone would leave one possible answer.
                    stats["pivotal"] += int(len(counts) == 2 and counts[vote] == 1)
        result["queries"][name] = dict(
            answered=answered, disagreements=len(multiple)-answered, correct=correct,
            coverage=answered/len(multiple) if multiple else None,
            accuracy=correct/answered if answered else None, positives=positives,
            true_positives=true_positives, by_rule=by_rule)
    return result


def evaluate_holdout(system, *, worlds, base):
    bank = system.world.rule_bank
    if system.world.weights is None or bank is None or bank.baseline is not None:
        raise ValueError("expected a fitted world with a settled rule bank")
    if type(worlds) is not int or worlds < 1 or type(base) is not int or base < 0:
        raise ValueError("expected fresh seeds and at least one world")
    ledger = getattr(system, "_review_worlds", None)
    if ledger is not None and ledger.next_free(base, worlds) != base:
        raise ValueError("holdout overlaps training or review worlds")
    original = pickle.dumps(system.world)
    frozen = deepcopy(system)
    snapshot = pickle.dumps(frozen.world.rule_bank)
    recorder = _Recorder(frozen, worlds)
    with (patch.object(frozen, "_feedback_prediction", recorder.feedback),
          patch.object(frozen, "transition_shadow", recorder)):
        metrics = frozen.evaluate(worlds, seed_base=base, details=True)
    if snapshot != pickle.dumps(frozen.world.rule_bank) or original != pickle.dumps(system.world):
        raise AssertionError("the diagnostic changed a rule bank or the original world")
    rows = [r for episode in recorder.episodes for r in episode]
    examples = [r for r in rows if any(len(v) > 1 for v in r["possible"].values())]
    return dict(base=base, worlds=worlds, unchanged=True, steps=sum(metrics["world_steps"]),
                totals=summarize(rows), examples=examples[:5],
                episodes=[dict(seed=base+i, **summarize(ep)) for i, ep in enumerate(recorder.episodes)])


def audit(seed=22101, worlds=16, reference=None):
    """Read checkpoint three without modifying the control's training recipe."""
    class Capture:
        def collect_round(self, system, round_number):
            if round_number == 4:
                self.report = evaluate_holdout(system, worlds=worlds, base=70_000_000 + 1000*seed)
            return system.collect_round()

    capture = Capture()
    control = run("MountainCar", seed, transition_operators=True, adaptive_proposals=True,
                  regional_proposals=True, weighted_predictions=True, shadow_audit=capture)
    if reference is not None and control not in json.loads(reference.read_text(encoding="utf8")):
        raise AssertionError("mismatched control report")
    checkpoint = control["checkpoints"][1]
    rules = [r for r in checkpoint["rules"] if r["coordinate"] == 0]
    return dict(task=control["task"], seed=seed, round=checkpoint["round"],
                control_allowed=checkpoint["control_allowed"], matched_control=reference is not None,
                active_positions=[dict(rule_id=r["rule_id"], version=r["version"], term=r["term"])
                                  for r in rules], **capture.report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=22101)
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--reference", type=Path, help="weighted_control<seed>.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(f"results/transition_operators/demand_trajectory{args.seed}.json")
    report = audit(args.seed, args.worlds, args.reference)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(report["totals"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
