"""Compare a direct rule-pool policy with its successor-based decisions.

python -m probes.internal_lookahead_probe

Both arms execute real interventions. In the shadow arm only the lookahead
advice is ignored. Each test pool starts with the same calibration checkpoint.
"""
from collections import Counter
from dataclasses import dataclass, replace
import json
from pathlib import Path
import pickle

from core.arch import Node, NodeBank, State, SystemConfig
from core.arch.pointer_retention import pool_transitions
from core.arch.rule_demand import same_symbol
from probes.internal_state_transition_probe import build_host, trace_host, warm_source
from probes.pointer_boolean_trace import _name
from probes.pointer_retention_probe import controller, stream
from probes.pointer_subgoal_transfer import _issue


CALIBRATION = (("parity", 7100), ("or_inner", 7200), ("binding", 7000))
TEST = (("parity", 5000, 12), ("or_inner", 5100, 12), ("and_inner", 5200, 12),
        ("binding", 4000, 16))
HOLDOUT = (("parity", 8100, 12), ("or_inner", 8200, 12), ("and_inner", 8300, 12),
           ("binding", 8400, 16))


@dataclass
class CandidateAudit:
    step: int
    direct: bool = False
    value: object = None


def run(task, seed, source, mode, model, values=None, *, evaluate=True, audit=None):
    m = controller(task, "live", source=source, defer=True, lookahead=mode)
    rules = m.rules
    if values is not None and mode != "off":
        rules.retention = replace(rules.retention, successor=values[0], review_successor=values[1])
    # Pool boundaries carry the fitted edges and support, never the previous
    # pool's readings, eligibility trace, open comparison or direct Q updates.
    model.latest = {}
    model.learner.reset()
    before = Counter(model.action_counts)
    state = model.bank.annotate(State([0.]))
    windows, trace = [], []
    candidate, timeline, serving = None, [], Counter()
    follow = audit.step if audit else None
    direct_step = follow if audit and audit.direct else None
    label = (lambda path: path.query_offset) if task == "binding" else _name
    stats = Counter(training_hits=0, correct=0, wrong=0, abstain=0, applied=0,
                    completed=0, applied_gain=0, plans=0, disagreements=0)
    for i, (rows, ctx, actual) in enumerate(stream(task, seed), 1):
        pred = _issue(m, rows, ctx, learn=i <= 64)
        trace.append((pred.value, pred.reason, pred.path))
        hit = same_symbol(pred.value, actual)
        if i > 64:
            stats["abstain" if pred.path is None else "correct" if hit else "wrong"] += 1
            if follow:
                serving[str(label(pred.path)) if pred.path else "abstain"] += 1
            continue
        stats["training_hits"] += int(hit)
        active = rules.retention.active
        frame = model.frame(state)
        if i == follow:
            audit.value = rules.retention.successor
        if i == direct_step:
            # Intervene only in the choice at this step. Continue measuring
            # predictions and paired outcomes in the same way afterwards.
            cfg = rules.retention.config
            rules.retention = replace(rules.retention, config=replace(cfg, lookahead="shadow"))
        rules.settle(ctx, actual, internal_frame=frame)
        if i == direct_step:
            rules.retention = replace(rules.retention, config=cfg)
        event = model.advance(frame)
        state = model.annotate(model.bank.annotate(State([0.])))
        rt = rules.retention
        trial = rt.active
        if event:
            if plan := event.get("lookahead"):
                intended = plan["planned" if plan["mode"] == "live" else "direct"]
                if event["action"] != intended or event["prediction"] != plan["predictions"][intended]:
                    raise AssertionError("execution differs from the pre-action plan")
                stats["plans"] += 1
                stats["disagreements"] += int(plan["direct"] != plan["planned"])
            stats["applied"] += int(event["action"] == "swap")
            if not active:
                old, new = trial.choice.action.objects
                windows.append(dict(start=i, old=label(old), new=label(new),
                                    candidates=trial.choice.evaluated))
            entry = dict(step=i, **event)
            choice = trial.review if active else trial.choice
            if choice:
                names = rt.review_policy.names if active else rt.policy.names
                entry["inputs"] = dict(zip(names, choice.action.readings))
            windows[-1]["review" if active else "root"] = entry
            windows[-1]["applied"] = trial.applied
        if i == follow:
            candidate = trial.choice.action.objects[1]
        if candidate is not None:
            evidence = rules.evidence.get(candidate)
            timeline.append(dict(step=i, resident=evidence is not None,
                                 waiting=candidate in rules.discovery_state.waiting,
                                 verified=bool(evidence and rules.verified(candidate)),
                                 hits=evidence.hits if evidence else 0, misses=evidence.misses if evidence else 0,
                                 served=pred.path == candidate))
        if active and trial is None:
            stats["completed"] += 1
            outcome = rt.last
            windows[-1].update(end=i, keep=outcome.baseline, alternative=outcome.alternative,
                               gain=outcome.gain)
            if active.applied:
                stats["applied_gain"] += outcome.gain
            if rt.last_review is not None:
                raw = rt.last_review
                windows[-1].update(review_keep=raw.baseline, review_swap=raw.alternative,
                                   review_gain=raw.gain)
        if i == 64:
            if not evaluate:
                break
            frozen = pickle.dumps((rules, model))
    if evaluate and pickle.dumps((rules, model)) != frozen:
        raise AssertionError("held-out forecasts updated the learner")
    actions = Counter(model.action_counts) - before
    observed = Counter(e["action"] for w in windows for e in (w["root"], w.get("review"))
                       if e and e["action"] != "skip")
    if actions != observed:
        raise AssertionError("internal transitions must follow only executed actions")
    row = dict(task=task, seed=seed, stats=dict(stats), actions=dict(actions), windows=windows)
    if follow:
        row.update(candidate=label(candidate), timeline=timeline, frozen_paths=dict(serving),
                   direct_step=direct_step)
    return row, (rt.successor, rt.review_successor), trace


def _errors(runs):
    """Score both estimates on identical windows measured by the direct arm."""
    summary = {}
    for key, label in (("root", "gain"), ("review", "review_gain")):
        direct = planned = 0.
        n = 0
        for run_data in runs:
            for window in run_data["shadow"]["windows"]:
                event = window.get(key)
                if label not in window or not event or "lookahead" not in event:
                    continue
                k, plan = event["proposal"], event["lookahead"]
                direct += abs(window[label] - plan["priors"][k])
                planned += abs(window[label] - plan["scores"][k])
                n += 1
        if n:
            summary[key] = dict(count=n, direct_mae=direct / n, planned_mae=planned / n)
    return summary


def calibrate(source):
    model = pool_transitions(NodeBank([Node(0, "external", "observed", 0, 1, True)]),
                             SystemConfig(), lookahead=True)
    values = None
    training = []
    for task, start in CALIBRATION:
        for seed in range(start, start + 8):
            row, values, _ = run(task, seed, source, "shadow", model, values, evaluate=False)
            training.append(row)
    checkpoint = pickle.dumps((model, values))
    calibration = dict(actions=dict(model.action_counts), successor=values[0].count,
                       review_successor=values[1].count)
    return checkpoint, dict(calibration=calibration, training=training)


def follow_candidate(source, checkpoint, task, seed, step):
    """Diagnose a split after all three runs. Measured states never inform the policy."""
    results = {}
    events = {}
    for arm in ("shadow", "live", "one_direct"):
        audit = CandidateAudit(step, direct=arm == "one_direct")
        row, _, _ = run(task, seed, source, "shadow" if arm == "shadow" else "live",
                        *pickle.loads(checkpoint), audit=audit)
        results[arm] = row
        window = next(w for w in row["windows"] if w["start"] == step)
        event = window["root"]
        if events:
            first = events["shadow"]
            if (event["inputs"] != first["inputs"] or event["before"] != first["before"]
                    or event["lookahead"]["scores"] != first["lookahead"]["scores"]
                    or row["candidate"] != results["shadow"]["candidate"]):
                raise AssertionError("decision prefix changed before the intervention")
        events[arm] = event
    if [e["action"] for e in events.values()] != ["swap", "keep", "swap"]:
        raise AssertionError("expected a swap versus keep comparison")
    value = audit.value
    plan = events["live"]["lookahead"]
    prior = plan["priors"]["swap"]

    def rescore(keep, swap):
        state = State([branch[k] for branch in (keep, swap) for k in value.fields])
        return prior + float(value.model.q_values(state)[0])

    predictions = plan["predictions"]
    results["rescore"] = dict(prior=prior, forecast=rescore(predictions["keep"], predictions["swap"]),
                              measured=rescore(events["live"]["after"], events["shadow"]["after"]))
    return results


def experiment():
    source = warm_source()
    checkpoint, report = calibrate(source)
    print("calibration", report["calibration"], flush=True)

    def compare(task, seed, *, check=False):
        arms = {}
        for mode in ("shadow", "live"):
            row, _, trace = run(task, seed, source, mode, *pickle.loads(checkpoint))
            arms[mode] = row
            if mode == "shadow" and check:
                _, _, off = run(task, seed, source, "off", *pickle.loads(checkpoint))
                if off != trace:
                    raise AssertionError(f"shadow altered forecasts on {task}/{seed}")
        return dict(seed=seed, checked_off=check, **arms)

    def compare_streams(task, start, size):
        runs = [compare(task, seed, check=seed == start) for seed in range(start, start + size)]
        summary = dict(seeds=size, training_questions=64 * size, frozen_questions=128 * size)
        for mode in ("shadow", "live"):
            total = Counter()
            for row in runs:
                total.update(row[mode]["stats"])
            summary[mode] = dict(total)
        for metric in ("training_hits", "correct"):
            signs = Counter(wins=0, losses=0, ties=0)
            for row in runs:
                diff = row["live"]["stats"][metric] - row["shadow"]["stats"][metric]
                signs["wins" if diff > 0 else "losses" if diff < 0 else "ties"] += 1
            summary[metric] = dict(signs)
        summary["paired_errors"] = _errors(runs)
        print(task, start, summary, flush=True)
        return dict(summary=summary, runs=runs)

    for split, streams in (("tasks", TEST), ("holdout", HOLDOUT)):
        report[split] = {task: compare_streams(task, start, size) for task, start, size in streams}
    report["example"] = compare("parity", 626)
    report["diagnostic"] = follow_candidate(source, checkpoint, "and_inner", 8300, 16)
    report["host"] = {mode: trace_host(build_host(source, lookahead=mode), 450)
                      for mode in ("shadow", "live")}
    return report


if __name__ == "__main__":
    output = Path("results/internal_decision/lookahead.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(experiment(), indent=2, allow_nan=False), encoding="utf-8")
