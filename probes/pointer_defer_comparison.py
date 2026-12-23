"""One-fact reviews and fixed-pair diagnostics (single threaded).

python -m probes.pointer_defer_comparison

Force only the opening action. Both shadow experiments keep the factual pool
unchanged, so the same H observations score all four alternatives.
"""
from collections import Counter
from dataclasses import replace
from itertools import islice
import json
from pathlib import Path
import pickle
from unittest.mock import patch

from core.arch import NodeDecisionPolicy
from core.arch.pointer_retention import PointerRetention
from core.arch.rule_demand import same_symbol
from probes.pointer_boolean_trace import _name
from probes.pointer_retention_probe import controller, run, stream
from probes.pointer_subgoal_transfer import _issue


CASES = ((5010, 4, "y∧x", "x∨q"), (5010, 4, "y∧q", "x∨q"),
         (2001, 5, "y∨q", "y"), (2005, 5, "x", "y∨x"))


def _case(source, seed, step, old, new):
    horizon = source.config.horizon
    samples = list(islice(stream("parity", seed), step + horizon))
    start = controller("parity", "shadow", source=source, defer=True, horizon=horizon)
    with patch.object(PointerRetention, "choose", return_value=None):
        for rows, ctx, actual in samples[:step - 1]:
            _issue(start, rows, ctx, learn=True)
            start.observe_result(ctx, actual)
    checkpoint = pickle.dumps(start)
    choose = NodeDecisionPolicy.choose

    def follow(kind):
        m = pickle.loads(checkpoint)

        def select(policy, actions, **kwargs):
            target = [a for a in actions if a.kind == kind
                      and tuple(map(_name, a.objects)) == (old, new)]
            if len(target) != 1:
                raise AssertionError((seed, step, kind, old, new, len(target)))
            return choose(policy, target, **kwargs)

        rows, ctx, actual = samples[step - 1]
        _issue(m, rows, ctx, learn=True)
        with patch.object(NodeDecisionPolicy, "choose", select):
            m.observe_result(ctx, actual)
        trace = []
        hits = None
        for i, (rows, ctx, actual) in enumerate(samples[step:]):
            pred = _issue(m, rows, ctx, learn=True)
            trace.append((pred.value, pred.path, pred.reason))
            if i == 0 and kind == "defer":
                reads = m.rules.pending[0].retention_probe
                hits = [None if x is None else same_symbol(x, actual) for x in reads]
            m.observe_result(ctx, actual)
            if i == 0:
                first = m.rules.retention.active
        result = m.rules.retention
        if result.active is not None or result.last.choice.action.kind != kind:
            raise AssertionError("comparison missed the common deadline")
        return result, trace, first, hits

    direct, reference, _, _ = follow("swap")
    later, observed, trial, hits = follow("defer")
    keep = direct.last.baseline
    if reference != observed or keep != later.last.baseline:
        raise AssertionError("shadow intervention changed the factual trajectory")
    # The review outcome covers H-1 steps. Its gain also applies to the H-step
    # score since both arms issued the same answer on the first step.
    review = later.last_review
    delayed = keep + (review.gain if review else 0)
    selected = delayed if trial.reason == "swap" else keep
    if (trial.review is None) != (review is None) or later.last.alternative != selected:
        raise AssertionError("review credit and delayed intervention disagree")
    if review and review.baseline + trial.shared_hit != keep:
        raise AssertionError("the probe fact must count once in the common window")
    return dict(seed=seed, step=step, old=old, new=new, horizon=horizon,
                keep=keep, immediate=direct.last.alternative, delayed=delayed,
                reviewed=later.last.alternative, reason=trial.reason,
                old_hit=hits[0], new_hit=hits[1], expected_swap=direct.last.choice.expected,
                expected_defer=later.last.choice.expected,
                expected_review=trial.review.expected if trial.review else None)


def compare(source):
    """Use a trained source, preserving its models and unfinished trials."""
    return [_case(source, *case) for case in CASES]


def train(horizon):
    source = None
    samples = []
    schedule = [("parity" if i % 2 == 0 else "or_inner", 1000 + i) for i in range(24)]
    schedule.extend(("binding", seed) for seed in range(3000, 3032))
    for task, seed in schedule:
        row, source, _ = run(task, seed, "shadow", source=source, horizon=horizon,
                             exploration=1., evaluate=False, defer=True)
        samples.append(row)
    print("H", horizon, "completed", source.policy.count,
          "eligible reviews", source.review_policy.count, flush=True)
    return source, samples


def fixed_timing(task, seed, source, kind):
    """Hold the selected pair and opening permission fixed, forcing the timing.

    In the fixed-delay arm swap whenever still legal, ignoring the new reading.
    Keep measuring both branches and using the regular online updates.
    """
    choose = PointerRetention.choose
    decide = NodeDecisionPolicy.choose

    def select(retention, *args):
        choice = choose(retention, *args)
        if choice is None or choice.action.kind == kind:
            return choice
        forced = decide(retention.policy, [replace(choice.action, kind=kind)])
        return replace(forced, evaluated=choice.evaluated, preferred=choice.preferred)

    def review(policy, actions, **kwargs):
        choice = decide(policy, actions, **kwargs)
        if policy.kinds == ("swap",) and choice is not None:
            return replace(choice, preferred=True)
        return choice

    with patch.object(PointerRetention, "choose", select), patch.object(NodeDecisionPolicy, "choose", review):
        return run(task, seed, "live", source=source, defer=True)[0]


def evaluate(task, seeds, source):
    counts = Counter()
    runs = []
    for seed in seeds:
        _, _, reference = run(task, seed)
        _, _, observed = run(task, seed, "shadow", source=source, defer=True)
        if reference != observed:
            raise AssertionError((task, seed, "shadow diverged"))
        direct = fixed_timing(task, seed, source, "swap")
        delayed = fixed_timing(task, seed, source, "defer")
        live, _, _ = run(task, seed, "live", source=source, defer=True)
        a, b = direct["held"]["correct"], live["held"]["correct"]
        counts.update(train_direct=direct["training_hits"], train_live=live["training_hits"],
                      train_delayed=delayed["training_hits"], delayed=delayed["held"]["correct"],
                      direct=a, live=b, better=int(b > a), worse=int(b < a), questions=128)
        for d in live["decisions"]:
            counts["opened"] += 1
            counts["applied"] += int(d["applied"])
            if d["kind"] == "defer":
                counts["deferred"] += 1
                counts["preferred_defer"] += int(d["preferred"])
                counts["delayed_swaps"] += int(d["applied"])
                counts[d.get("reason", "pending")] += 1
                if d["preferred"] and "review_gain" in d:
                    counts["fixed_on_same_pair"] += d["review_gain"]
                    counts["reviewed_on_same_pair"] += d["gain"]
        runs.append(dict(seed=seed, direct=direct, delayed=delayed, live=live))
    print(task, dict(counts), flush=True)
    return dict(summary=dict(counts), runs=runs)


def experiment():
    source, training = train(8)
    report = dict(training=training, cases=compare(source), tasks={})
    for task, start, size in (("parity", 5000, 12), ("binding", 4000, 64),
                              ("or_inner", 6000, 12), ("and_inner", 6100, 12)):
        report["tasks"][task] = evaluate(task, range(start, start + size), source)
    longer, _ = train(16)
    report["longer_cases"] = compare(longer)
    return report


if __name__ == "__main__":
    output = Path("results/internal_decision/defer.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(experiment(), indent=2, ensure_ascii=False, allow_nan=False),
                      encoding="utf-8")
