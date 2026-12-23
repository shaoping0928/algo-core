"""Learn on isolated comparisons, then transfer just the policy to fresh pools.

python -m probes.pointer_retention_probe
"""
import argparse
from collections import Counter
from dataclasses import replace
from itertools import islice
import json
from pathlib import Path
import pickle
from random import Random
from unittest.mock import patch

from core.arch import (DiscoveryConfig, InternalControlConfig, NodeDecisionPolicy, PointerSearchConfig,
                       ReferenceRuleController, RetentionConfig)
from core.arch.rule_demand import same_symbol
from probes.pointer_subgoal_transfer import _examples, _issue


TASKS = ("parity", "or_inner", "and_inner", "binding")


def stream(task, seed):
    if task == "binding":
        rng = Random(seed)
        slot = rng.randrange(12)
        for index in range(192):
            keys = tuple((seed, index, j) for j in range(12))
            values = tuple(rng.randrange(3) for _ in keys)
            yield tuple(zip(keys, values)), keys, values[slot]
    else:
        for rows, ctx, parity in _examples(seed, None, None):
            x, y, q = rows[0][1], rows[1][1], ctx[-1]
            target = dict(parity=parity, or_inner=x ^ (y or q), and_inner=x ^ (y and q))
            yield rows, ctx, target[task]


def controller(task, mode=None, *, source=None, horizon=8, exploration=0., defer=False,
               lookahead="off", improvement="off", evaluation=None):
    retention = None if mode is None else RetentionConfig(
        mode=mode, horizon=horizon, exploration=exploration, defer=defer, lookahead=lookahead,
        improvement=improvement, evaluation=evaluation)
    cfg = DiscoveryConfig(operators=() if task == "binding" else ("and", "or", "xor"),
                          recursive_subgoals=task != "binding", control=InternalControlConfig(),
                          retention=retention)
    model = ReferenceRuleController(max_rules=4 if task == "binding" else 8,
                                    path_search=PointerSearchConfig(
                                        max_hops=1, evaluation="incremental", discovery=cfg))
    if source is not None:
        model.rules.reuse_retention_policy(source)
    return model


def run(task, seed, mode=None, *, source=None, horizon=8, exploration=0., evaluate=True, defer=False):
    m = controller(task, mode, source=source, horizon=horizon, exploration=exploration, defer=defer)
    rules = m.rules
    results = Counter(correct=0, wrong=0, abstain=0)
    training_hits = 0
    log, trace = [], []
    for i, (rows, ctx, actual) in enumerate(stream(task, seed), 1):
        pred = _issue(m, rows, ctx, learn=i <= 64)
        trace.append((pred.value, pred.reason, pred.path))
        if i <= 64:
            training_hits += int(same_symbol(pred.value, actual))
            active = rules.retention.active if mode else None
            m.observe_result(ctx, actual)
            if mode and rules.retention.active is not None and not active:
                t = rules.retention.active
                choice = t.choice
                old, new = choice.action.objects
                log.append(dict(start=i, applied=t.applied, old=repr(old), new=repr(new),
                                inputs=dict(zip(rules.retention.policy.names, choice.action.readings)),
                                revision=choice.revision, exploring=choice.exploring,
                                candidates=choice.evaluated, expected=choice.expected))
                if defer:
                    log[-1].update(kind=choice.action.kind, preferred=choice.preferred)
            if defer and active and active.waiting:
                t = rules.retention.active
                log[-1].update(reviewed=i, reason=t.reason, applied=t.applied)
                if t.review is not None:
                    names = rules.retention.review_policy.names
                    log[-1].update(review_inputs=dict(zip(names, t.review.action.readings)),
                                   review_expected=t.review.expected)
            if active and not rules.retention.active:
                outcome = rules.retention.last
                log[-1].update(end=i, keep=outcome.baseline, gain=outcome.gain)
                if defer:
                    log[-1]["alternative"] = outcome.alternative
                    review = rules.retention.last_review
                    if review is not None:
                        log[-1]["review_gain"] = review.gain
                else:
                    log[-1]["swap"] = outcome.alternative
            if i == 64:
                if not evaluate:
                    break
                frozen = pickle.dumps(rules)
        else:
            results["abstain" if pred.path is None else
                    "correct" if pred.value == actual else "wrong"] += 1
    if evaluate and pickle.dumps(rules) != frozen:
        raise AssertionError("frozen evaluation altered the learner")
    return dict(seed=seed, task=task, decisions=log, training_hits=training_hits,
                held=dict(results)), rules.retention, trace


def control(task, seed, source, strategy):
    """Benchmark only. Use the same eligibility, capacity and comparison horizon."""
    choose = NodeDecisionPolicy.choose
    rng = Random(seed + 901)

    def select(policy, actions, *, limit, exploration):
        batch = list(islice(actions, limit))
        if not batch:
            return None
        rng.shuffle(batch)
        if strategy == "replay":
            win = policy.names.index("new.corrections")
            loss = policy.names.index("new.harms")
            batch.sort(key=lambda a: a.readings[win] - a.readings[loss], reverse=True)
        picked = choose(policy, batch[:1])
        return replace(picked, preferred=True, evaluated=len(batch))

    with patch.object(NodeDecisionPolicy, "choose", select):
        row, _, _ = run(task, seed, "live", source=source)
    return row["held"]


def compare_at_step_nine(source):
    """Revisit the old tied pair on the same baseline history, without updating the source."""
    from probes.pointer_boolean_trace import _name

    samples = list(islice(stream("parity", 626), 17))
    start = controller("parity", "shadow", source=source)
    # Suppress earlier interventions so the disputed pool is the same in every arm.
    with patch.object(NodeDecisionPolicy, "choose", return_value=None):
        for rows, ctx, actual in samples[:8]:
            _issue(start, rows, ctx, learn=True)
            start.observe_result(ctx, actual)
    choose = NodeDecisionPolicy.choose
    records = []
    for target in (None, ("x", "y∨q"), ("x", "x∧q")):
        m = pickle.loads(pickle.dumps(start))

        def select(policy, actions, **kwargs):
            options = list(actions)
            if target is not None:
                options = [a for a in options if tuple(map(_name, a.objects)) == target]
            return choose(policy, options, **kwargs)

        with patch.object(NodeDecisionPolicy, "choose", select):
            rows, ctx, actual = samples[8]
            _issue(m, rows, ctx, learn=True)
            m.observe_result(ctx, actual)
        active = m.rules.retention.active
        if active is None:
            raise AssertionError("missing comparison for seed 626")
        for rows, ctx, actual in samples[9:]:
            _issue(m, rows, ctx, learn=True)
            m.observe_result(ctx, actual)
        outcome = m.rules.retention.last
        choice = outcome.choice
        old, new = map(_name, choice.action.objects)
        records.append(dict(old=old, new=new, options=choice.evaluated, expected=choice.expected,
                            inputs=dict(zip(source.policy.names, choice.action.readings)),
                            keep=outcome.baseline, swap=outcome.alternative, gain=outcome.gain))
    return records


def order_control(source, shift):
    """Diagnostic only. Shift queue rotation and tie order, keeping the fitted model intact."""
    from core.arch import internal_decision, pointer_retention

    actions = pointer_retention._actions

    def rotate(host, before, kept, scores, discovery, options, limit, revision):
        yield from actions(host, before, kept, scores, discovery, options, limit, revision + shift)

    rows = []
    with patch.object(pointer_retention, "_actions", rotate), patch.object(
            internal_decision, "Random", lambda seed: Random(seed + shift)):
        for seed in range(5000, 5012):
            row, _, _ = run("parity", seed, "live", source=source)
            rows.append(row)
    return rows


def adaptation(source):
    """Expose the policy to a new task in shadow, then test both policy versions."""
    adapted = source
    training = []
    for seed in range(3000, 3032):
        row, adapted, _ = run("binding", seed, "shadow", source=adapted,
                              exploration=1., evaluate=False)
        training.append(row)
    result = dict(training=training, completed=adapted.policy.count - source.policy.count,
                  tasks={})
    for task, seeds in (("binding", range(4000, 4064)), ("parity", range(5000, 5012))):
        runs = []
        summaries = {}
        for name, model in (("before", source), ("after", adapted)):
            counts = Counter()
            for seed in seeds:
                row, _, _ = run(task, seed, "live", source=model)
                decisions = row["decisions"]
                finished = [d for d in decisions if "gain" in d]
                taken = [d for d in finished if d["applied"]]
                counts.update(training_hits=row["training_hits"], training_questions=64,
                              correct=row["held"]["correct"], questions=128,
                              opened=len(decisions), completed=len(finished),
                              applied=sum(d["applied"] for d in decisions),
                              applied_completed=len(taken),
                              wins=sum(d["gain"] > 0 for d in taken),
                              losses=sum(d["gain"] < 0 for d in taken),
                              gain=sum(d["gain"] for d in taken),
                              declined_gain=sum(d["gain"] for d in finished if not d["applied"]))
                runs.append(dict(version=name, **row))
            summaries[name] = dict(counts)
            print("Adaptation", task, name, dict(counts), flush=True)
        result["tasks"][task] = dict(summary=summaries, runs=runs)
    shift = result["completed"]
    result["order_control"] = dict(before_with_later_order=order_control(source, shift),
                                   after_with_earlier_order=order_control(adapted, -shift))
    return result


def experiment(train_count=24, test_count=12):
    # The source is always a shadow learner. An incomplete trial never transfers.
    source = None
    training = []
    for i in range(train_count):
        row, source, _ = run(TASKS[i % 2], 1000 + i, "shadow", source=source,
                             exploration=1., evaluate=False)
        training.append(row)
    report = dict(training=training, completed=source.policy.count, tasks={})
    print("Training comparisons", source.policy.count, flush=True)
    for j, task in enumerate(TASKS):
        counts = Counter()
        runs = []
        for seed in range(2000 + 100*j, 2000 + 100*j + test_count):
            base, _, reference = run(task, seed)
            shadow, _, observed = run(task, seed, "shadow", source=source)
            if reference != observed:
                raise AssertionError(f"shadow diverged on {task}/{seed}")
            live, _, _ = run(task, seed, "live", source=source)
            random_arm = control(task, seed, source, "random")
            replay = control(task, seed, source, "replay")
            decisions = live["decisions"]
            a, b = base["held"]["correct"], live["held"]["correct"]
            counts.update(base=a, live=b, improved=int(b > a), degraded=int(b < a),
                          random=random_arm["correct"], replay=replay["correct"],
                          ties=int(b == a), questions=128, opened=len(decisions),
                          applied=sum(d["applied"] for d in decisions),
                          completed=sum("gain" in d for d in decisions),
                          branch_gain=sum(d.get("gain", 0) for d in decisions if d["applied"]))
            runs.append(dict(seed=seed, base=base, shadow=shadow, live=live,
                             random=random_arm, replay=replay))
        report["tasks"][task] = dict(summary=dict(counts), runs=runs)
        print(task, dict(counts), flush=True)
    report["step_nine"] = compare_at_step_nine(source)
    report["adaptation"] = adaptation(source)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/internal_decision/retention.json"))
    args = parser.parse_args()
    data = experiment()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
