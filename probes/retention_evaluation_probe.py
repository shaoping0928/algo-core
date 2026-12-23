"""Compare fixed and learned credit timing on identical paired forecasts.

Run with python -m probes.retention_evaluation_probe. Compare a 24-fact lock
to two detached continuations after eight. --background also trains with
detached continuations. --continual carries feedback across new pools.
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import pickle

from core.arch.feedback_timing import EvaluationConfig
from core.arch.rule_demand import same_symbol
from probes.internal_state_transition_probe import warm_source
from probes.pointer_boolean_trace import _name
from probes.pointer_retention_probe import _issue, controller, stream


AGES = (2, 4, 8, 16)
HORIZON = 8
FOLLOWUP = 8
TEST = (("parity", 11500, 16), ("binding", 11600, 16),
        ("or_inner", 11700, 8), ("and_inner", 11800, 8))


def _check_evaluation(window, report, actual_credit, mode):
    deltas = window["deltas"]
    age = report["selected"]
    if (len(deltas) != AGES[-1] + FOLLOWUP
            or any(report["ages"][a]["gain"] != sum(deltas[:a]) for a in AGES)
            or age != next(a for a in AGES if report["ages"][a]["stop"])
            or report["baseline"] != window["gain"] or report["late"] != sum(deltas[AGES[-1]:])
            or report["credit"] != sum(deltas[:age]) * HORIZON / age):
        raise AssertionError("timing signal disagrees with paired predictions")
    if actual_credit != (report["credit"] if mode == "live" else report["baseline"]):
        raise AssertionError("incorrect feedback applied to the decision improver")


def run(task, seed, source, mode, evaluator=None, improver=None, *, develop=False, control=None,
        background=False, fixed_long=False, restore_at=None, trace=None):
    """One fresh pool. Only return models updated by closed comparisons."""
    background = background and mode is not None
    config = None if mode is None else EvaluationConfig(
        mode=mode, ages=AGES, followup=FOLLOWUP, background=background)
    m = controller(task, "live", source=source, defer=True, horizon=HORIZON,
                   improvement="shadow" if develop else "live", evaluation=config)
    rules = m.rules
    rt = rules.retention
    if evaluator is not None:
        rt = replace(rt, evaluator=evaluator)
    if improver is not None:
        rt = replace(rt, improver=improver)
    if develop and control is None:
        control = rt.improver
    rules.retention = rt
    label = (lambda path: path.query_offset) if task == "binding" else _name
    windows = []
    stats = Counter(training_hits=0, correct=0, wrong=0, abstain=0, locked=0, extra_locked=0,
                    paired_forecasts=0, opened=0, completed=0, immediate=0, evaluated=0, changes=0)
    # Keep the evaluation ticket on the original window even when new trials overlap it.
    tracked = fixed = ticket = None
    if background:
        stats.update(assessed=0, skipped=0, background_forecasts=0)
    for step, (rows, ctx, actual) in enumerate(stream(task, seed), 1):
        pred = _issue(m, rows, ctx, learn=step <= 64)
        hit = int(same_symbol(pred.value, actual))
        if trace is not None:
            trace.append((label(pred.path) if pred.path else None, hit))
        if step > 64:
            stats["abstain" if pred.path is None else "correct" if hit else "wrong"] += 1
            continue
        stats["training_hits"] += hit
        prior = rt.active
        following = rt.following if background else None
        previous = rt
        if following:
            if tracked is None or following.elapsed != step - tracked["start"] - 1:
                raise AssertionError("background clock lost its original window")
            factual, shadow = rules.pending[0].retention_followup
            delta = (int(same_symbol(factual.pending[2].value, actual))
                     - int(same_symbol(shadow.pending[2].value, actual)))
            tracked["deltas"].append(delta if following.applied else -delta)
            stats["background_forecasts"] += 2
        if prior:
            stats["locked"] += 1
            stats["extra_locked"] += int(prior.elapsed >= HORIZON)
            preview = getattr(rules.pending[0], "retention_preview", None)
            stats["paired_forecasts"] += int(preview is not None)
            if prior.decision:
                # Reconstruct swap-minus-keep from predictions issued before settlement.
                other = int(same_symbol(preview.pending[2].value, actual))
                windows[-1]["deltas"].append(hit - other if prior.applied else other - hit)
        if step == restore_at:
            # Diagnostic replay only. Change one execution, keep its original
            # policy votes and let all subsequent search decisions run normally.
            rules.retention = replace(rt, config=replace(rt.config, improvement="shadow"))
        m.observe_result(ctx, actual)
        if step == restore_at:
            rules.retention = replace(rules.retention, config=rt.config)
        rt = rules.retention
        trial = rt.active
        if trial and prior is None:
            old, new = trial.choice.action.objects
            d = trial.decision
            w = dict(start=step, old=label(old), new=label(new), kind=trial.choice.action.kind,
                     applied=trial.applied, eligible=d is not None)
            if d:
                w.update(initial=d.initial, suggested=d.suggested, rule=d.rule, deltas=[])
                stats["changes"] += int(d.initial != trial.applied)
                if (d.initial if develop or step == restore_at else d.suggested) != trial.applied:
                    raise AssertionError("executed decision disagrees with improvement mode")
                assessed = trial.assessment is not None
                if assessed != (config is not None and following is None):
                    raise AssertionError("unexpected allocation of an evaluation ticket")
                if background:
                    w["assessed"] = assessed
                    stats["assessed" if assessed else "skipped"] += 1
                if assessed:
                    if tracked is not None:
                        raise AssertionError("overlapping evaluations")
                    tracked = w
                    ticket = d
                if develop and (assessed or config is None):
                    fixed = control.decide(d.readings, d.initial)
            windows.append(w)
            stats["opened"] += 1
        elif prior and prior.waiting:
            windows[-1].update(review=trial.reason, applied=trial.applied)
        elif prior and trial is None:
            w = windows[-1]
            stats["completed"] += 1
            w.update(end=step, gain=rt.last.gain)
            locked = prior.assessment is not None and not background
            if step - w["start"] != (config.deadline if locked else HORIZON):
                raise AssertionError("unexpected paired duration")
            if prior.decision:
                stats["immediate"] += 1
                if sum(w["deltas"][:HORIZON]) != rt.last.gain:
                    raise AssertionError("the original eight-fact signal changed")
                if develop and config is None:
                    control = control.updated(fixed, rt.last.gain)
        if config is not None:
            due = tracked is not None and step == tracked["start"] + config.deadline
            if (rt.evaluator.count - previous.evaluator.count != int(due)
                    or rt.improver.count - previous.improver.count != int(due)):
                raise AssertionError("unexpected feedback outside the tracked deadline")
            if due:
                _check_evaluation(tracked, rt.last_evaluation, rt.improver.history[-1][2], mode)
                tracked["evaluation"] = rt.last_evaluation
                if background:
                    tracked["evaluation_end"] = step
                if fixed_long:
                    # Ablation only. Re-score the original issued decision from
                    # the pre-settlement checkpoint using the longest prefix.
                    credit = sum(tracked["deltas"][:AGES[-1]]) * HORIZON / AGES[-1]
                    rt = replace(rt, improver=previous.improver.updated(ticket, credit))
                    rules.retention = rt
                tracked["applied_credit"] = rt.improver.history[-1][2]
                if develop:
                    control = control.updated(fixed, tracked["gain"])
                stats["evaluated"] += 1
                tracked = fixed = None
            if background and (rt.following is not None) != (tracked is not None and "end" in tracked):
                raise AssertionError("background handoff did not match the eight-fact settlement")
        if step == 64:
            if develop:
                break
            frozen = pickle.dumps(rules)
    if not develop and frozen != pickle.dumps(rules):
        raise AssertionError("frozen questions advanced an open comparison")
    stats.update(swaps=rt.applied, pending=int(rt.active is not None),
                 pending_immediate=int(rt.active is not None and rt.active.decision is not None))
    if background:
        stats.update(pending_evaluation=int(tracked is not None),
                     pending_followup=int(rt.following is not None))
    return dict(task=task, seed=seed, stats=dict(stats), windows=windows), rt.evaluator, rt.improver, control


def train(source=None, count=96, *, background=False):
    """Fit two shadow improvers on the exact same decisions, varying only the feedback."""
    source = source or warm_source()
    evaluator = control = improver = None
    rows = []
    for i in range(count):
        for task, seed in (("parity", 11000 + i), ("binding", 11200 + i)):
            row, evaluator, improver, control = run(
                task, seed, source, "live", evaluator, improver, develop=True, control=control,
                background=background)
            rows.append(row)
    closed = sum(r["stats"]["evaluated"] for r in rows)
    if not evaluator.count == improver.count == control.count == closed:
        raise AssertionError("incomplete or duplicate feedback in the checkpoints")
    return evaluator, control, improver, rows


def summarize(rows):
    """Compare every candidate age and the issued selection on the same late labels."""
    total, selected = Counter(), Counter()
    scores = {k: Counter(same=0, opposite=0, early_tie=0, late_tie=0, both_tie=0,
                         nonzero_late=0, nonzero_early=0) for k in (*AGES, "selected")}
    cases = []
    for row in rows:
        total.update(row["stats"])
        for w in row["windows"]:
            if "evaluation" not in w:
                continue
            e = w["evaluation"]
            age, late = e["selected"], e["late"]
            selected[age] += 1
            if age != HORIZON:
                cases.append(dict(task=row["task"], seed=row["seed"], start=w["start"], age=age,
                                  fixed=e["baseline"], selected=e["credit"], late=late))
            for key, stats in scores.items():
                gain = e["credit"] if key == "selected" else e["ages"][key]["gain"]
                stats["nonzero_early"] += int(gain != 0)
                stats["nonzero_late"] += int(late != 0)
                if gain and late:
                    stats["same" if gain * late > 0 else "opposite"] += 1
                else:
                    stats["early_tie" if late else "late_tie" if gain else "both_tie"] += 1
    return dict(total=total, selected=selected, directions=scores, cases=cases)


def _replay_fork(row, source, evaluator, improver):
    """Post-hoc diagnostic. No replay checkpoint returns to the training stream."""
    decision = next((w for w in row["windows"] if w["eligible"] and w["initial"] != w["applied"]), None)
    if decision is None:
        return None
    step = decision["start"]
    traces = [[], []]
    original, restored = [run(row["task"], row["seed"], source, "live", evaluator, improver,
                              background=True, restore_at=at, trace=trace)[0]
                          for at, trace in zip((None, step), traces)]
    other = next(w for w in restored["windows"] if w["start"] == step)
    if (row != original or traces[0][:step] != traces[1][:step]
            or decision["applied"] == other["applied"]
            or any(decision[k] != other[k] for k in ("old", "new", "initial", "suggested", "deltas"))):
        raise AssertionError("fork did not share the issued decision and its isolated pair")
    return dict(task=row["task"], seed=row["seed"], step=step, restored=restored,
                original_trace=traces[0], restored_trace=traces[1])


def continual():
    """Same starting decision model. Carry only settled evidence between fresh pools."""
    source = warm_source()
    timing, fixed, _, _ = train(source, background=True)
    report = dict(start=timing.count, arms={}, diagnostic_forks=[])
    for key in ("ordinary", "fixed8", "fixed16", "learned"):
        evaluator, improver = (None if key == "ordinary" else timing), fixed
        rows = []
        for i in range(24):
            for j, (task, _, _) in enumerate(TEST):
                mode = None if key == "ordinary" else "live" if key == "learned" else "shadow"
                before = evaluator, improver
                row, evaluator, improver, _ = run(
                    task, 12000 + j * 100 + i, source, mode, evaluator, improver,
                    background=True, fixed_long=key == "fixed16")
                if key == "learned":
                    reference = report["arms"]["ordinary"]["rows"][len(rows)]
                    if row["stats"]["correct"] != reference["stats"]["correct"]:
                        fork = _replay_fork(row, source, *before)
                        if fork:
                            report["diagnostic_forks"].append(fork)
                rows.append(row)
        result = summarize(rows)
        if improver.count - fixed.count != result["total"]["immediate" if key == "ordinary" else "evaluated"]:
            raise AssertionError("pending or duplicate credit carried across streams")
        events = [e for e in improver.events if e["step"] > fixed.count]
        timing_events = {age: [e for e in p.events if e["step"] > timing.count]
                         for age, p in evaluator.policies.items()} if evaluator else {}
        report["arms"][key] = dict(rows=rows, summary=result, events=events, timing_events=timing_events)
        print(key, dict(result["total"]), flush=True)
    return report


def experiment(*, background=False):
    source = warm_source()
    evaluator, control, improver, training = train(source, background=background)
    checkpoint = pickle.dumps((evaluator, control, improver))
    events = {age: policy.events for age, policy in evaluator.policies.items()}
    report = dict(training=training, development=summarize(training), events=events,
                  control_events=control.events, improvement_events=improver.events, tasks={})
    print("Training comparisons", evaluator.count, flush=True)
    held = {key: [] for key in ("ordinary", "shadow", "live")}
    if not background:
        # Change only deployment scheduling, starting from the very same
        # development checkpoint. Training in the background changes admission.
        held.update(background_shadow=[], background_live=[])
    for task, start, count in TEST:
        runs = []
        for seed in range(start, start + count):
            arms = {}
            for key in held:
                timing, fixed, learned = pickle.loads(checkpoint)
                mode = None if key == "ordinary" else key.removeprefix("background_")
                row, _, _, _ = run(task, seed, source, mode, timing if mode else None,
                                   learned if mode == "live" else fixed,
                                   background=background or key.startswith("background_"))
                arms[key] = row
                held[key].append(row)
            runs.append(dict(seed=seed, **arms))
        summary = {key: summarize(rows[-count:]) for key, rows in held.items()}
        report["tasks"][task] = dict(summary=summary, runs=runs)
        print(task, {k: dict(s["total"]) for k, s in summary.items()}, flush=True)
    report["summary"] = {key: summarize(rows) for key, rows in held.items()}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument("--background", action="store_true",
                          help="release the pool at eight and follow the original pair independently")
    protocol.add_argument("--continual", action="store_true",
                          help="compare four credit schedules with continual transfer between pools")
    args = parser.parse_args()
    output = Path("results/internal_decision") / (
        "evaluation_continual.json" if args.continual else
        "evaluation_background.json" if args.background else "evaluation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = continual() if args.continual else experiment(background=args.background)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
