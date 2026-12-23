"""Can a learned exception improve a retention decision on new streams?

Run with python -m probes.retention_improvement_probe. The initial policy
executes in both arms. Only the live improver may reverse its permission.
"""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import pickle
from unittest.mock import patch

from core.arch.pointer_retention import PointerRetention
from core.arch.rule_demand import same_symbol
from probes.internal_state_transition_probe import build_host, trace_host, warm_source
from probes.pointer_boolean_trace import _name
from probes.pointer_retention_probe import controller, stream, _issue


TEST = (("parity", 9500, 16), ("binding", 9600, 16),
        ("or_inner", 9700, 8), ("and_inner", 9800, 8))


def run(task, seed, source, mode, improver=None, *, evaluate=True):
    m = controller(task, "live", source=source, defer=True, improvement=mode)
    rules = m.rules
    if improver is not None and mode != "off":
        rules.retention = replace(rules.retention, improver=improver)
    label = (lambda path: path.query_offset) if task == "binding" else _name
    trace, windows = [], []
    stats = Counter(training_hits=0, correct=0, wrong=0, abstain=0, swaps=0, decisions=0,
                    advised_changes=0, changes=0, measured=0, advised_gain=0,
                    wins=0, losses=0, ties=0, gain=0, beneficial=0, retained=0, advised_retained=0)
    for i, (rows, ctx, actual) in enumerate(stream(task, seed), 1):
        pred = _issue(m, rows, ctx, learn=i <= 64)
        trace.append((pred.value, pred.reason, pred.path))
        hit = same_symbol(pred.value, actual)
        if i > 64:
            stats["abstain" if pred.path is None else "correct" if hit else "wrong"] += 1
            continue
        stats["training_hits"] += int(hit)
        previous = rules.retention
        m.observe_result(ctx, actual)
        rt = rules.retention
        trial = rt.active
        if trial and previous.active is None:
            choice = trial.choice
            old, new = choice.action.objects
            decision = trial.decision
            initial = decision.initial if decision else choice.preferred
            suggested = decision.suggested if decision else initial
            window = dict(start=i, kind=choice.action.kind, old=label(old), new=label(new),
                          inputs=dict(zip(rt.policy.names, choice.action.readings)),
                          expected=choice.expected, candidates=choice.evaluated,
                          initial=initial, suggested=suggested, applied=trial.applied,
                          observed=decision is not None, rule=decision.rule if decision else None,
                          candidate=decision.trial if decision else None,
                          revision=decision.revision if decision else None)
            windows.append(window)
            if decision:
                if trial.applied != (suggested if mode == "live" else initial):
                    raise AssertionError("executed action disagrees with the authorized decision")
                stats["decisions"] += 1
                stats["advised_changes"] += int(suggested != initial)
                stats["changes"] += int(trial.applied != initial)
        elif previous.active and previous.active.waiting:
            windows[-1].update(review=i, reason=trial.reason, applied=trial.applied)
        if previous.active and trial is None:
            w = windows[-1]
            gain = rt.last.gain
            w.update(end=i, keep=rt.last.baseline, alternative=rt.last.alternative, gain=gain)
            if w["observed"]:
                w["events"] = [e for e in rt.improver.events if e["step"] == rt.improver.count]
                # Only immediate comparisons measure both arms of this choice.
                w["change_gain"] = (int(w["applied"]) - int(w["initial"])) * gain
                w["advised_gain"] = (int(w["suggested"]) - int(w["initial"])) * gain
                stats["advised_gain"] += w["advised_gain"]
                if w["initial"] and gain > 0:
                    stats["beneficial"] += 1
                    stats["retained"] += int(w["applied"])
                    stats["advised_retained"] += int(w["suggested"])
                if w["applied"] != w["initial"]:
                    delta = w["change_gain"]
                    stats["measured"] += 1
                    stats["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
                    stats["gain"] += delta
        if i == 64:
            if not evaluate:
                break
            frozen = pickle.dumps(rules)
    if evaluate and frozen != pickle.dumps(rules):
        raise AssertionError("frozen forecasts changed the learner")
    stats["swaps"] = rt.applied
    row = dict(task=task, seed=seed, stats=dict(stats), windows=windows)
    if evaluate:
        row["frozen_paths"] = Counter(str(label(path)) if path else "abstain"
                                       for _, _, path in trace[64:])
    model = rt.improver
    if model is not None:
        row.update(count=model.count, active=model.active is not None, candidate=model.candidate is not None)
    return row, model, trace


def _development(count):
    for i in range(count):
        yield "parity", 9100 + i
        yield "binding", 9300 + i


def train(source=None, count=96):
    """Transfer only completed improvement evidence between independent development pools."""
    source = source or warm_source()
    model, rows = None, []
    for task, seed in _development(count):
        row, model, _ = run(task, seed, source, "shadow", model, evaluate=False)
        rows.append(row)
    return model, rows


def _always_decline(task, seed, source):
    """Ablate only immediate swaps. Deferred review follows the same policy."""
    start = PointerRetention.start

    def decline(retention, choice, **kwargs):
        if choice.action.kind == "swap":
            choice = replace(choice, preferred=False)
        return start(retention, choice, **kwargs)

    with patch.object(PointerRetention, "start", decline):
        row, _, _ = run(task, seed, source, "off")
    return row


def _compare(task, seed, source, checkpoint, check):
    shadow, _, original = run(task, seed, source, "shadow", pickle.loads(checkpoint))
    live, _, improved = run(task, seed, source, "live", pickle.loads(checkpoint))
    if check:
        _, _, off = run(task, seed, source, "off")
        if off != original:
            raise AssertionError("shadow learning changed a forecast")
    first = None
    for base, revised in zip(shadow["windows"], live["windows"]):
        if any(base[k] != revised[k] for k in ("start", "kind", "old", "new", "inputs", "expected",
                                               "candidates", "initial", "suggested", "rule")):
            raise AssertionError("candidate changed before the first intervention")
        if base["applied"] != revised["applied"]:
            first = revised
            if (original[:first["start"]] != improved[:first["start"]]
                    or base.get("gain") != revised.get("gain")):
                raise AssertionError("first fork lacks a common prefix or paired result")
            break
    if first is None and (original != improved or len(shadow["windows"]) != len(live["windows"])):
        raise AssertionError("trajectory changed without an intervention")
    return dict(seed=seed, checked_off=check, first_change=first, shadow=shadow, live=live,
                decline=_always_decline(task, seed, source))


def _continual(source, model):
    """New streams, retaining all completed decision evidence across boundaries."""
    start = model.count
    runs = []
    totals = dict(direct=Counter(), live=Counter())
    for i in range(16):
        for j, (task, _, size) in enumerate(TEST):
            if i >= size:
                continue
            seed = 10000 + 100 * j + i
            direct, _, _ = run(task, seed, source, "off")
            live, model, _ = run(task, seed, source, "live", model)
            totals["direct"].update(direct["stats"])
            totals["live"].update(live["stats"])
            runs.append(dict(task=task, seed=seed, direct=direct["stats"], live=live))
    events = [e for e in model.events if e["step"] > start]
    print("Continual", totals, flush=True)
    return dict(start=start, end=model.count, summary=totals, events=events, runs=runs)


def experiment():
    source = warm_source()
    model, training = train(source)
    checkpoint = pickle.dumps(model)
    report = dict(training=training, count=model.count, events=model.events, tasks={},
                  active=model.active.expression if model.active else None)
    print("Training comparisons", model.count, flush=True)
    for task, start, count in TEST:
        runs = [_compare(task, seed, source, checkpoint, seed == start)
                for seed in range(start, start + count)]
        summary = dict(seeds=count, training_questions=count * 64, frozen_questions=count * 128)
        for mode in ("shadow", "live", "decline"):
            total = Counter()
            for row in runs:
                total.update(row[mode]["stats"])
            summary[mode] = dict(total)
        for metric in ("training_hits", "correct", "abstain"):
            signs = Counter(wins=0, losses=0, ties=0)
            for row in runs:
                delta = row["live"]["stats"][metric] - row["shadow"]["stats"][metric]
                if metric == "abstain":
                    delta = -delta
                signs["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
            summary[metric] = dict(signs)
        report["tasks"][task] = dict(summary=summary, runs=runs)
        print(task, summary, flush=True)
    report["continual"] = _continual(source, model)
    report["host"] = {}
    for mode in ("shadow", "live"):
        host = build_host(source, improvement=mode)
        rules = host.planner.stage_recall.rules
        rules.retention = replace(rules.retention, improver=model)
        report["host"][mode] = trace_host(host, 90)
    return report


if __name__ == "__main__":
    output = Path("results/internal_decision/improvement.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(experiment(), indent=2, allow_nan=False), encoding="utf-8")
