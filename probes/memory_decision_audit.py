"""Follow memory reads into decisions without changing the learner.

Run with python -m probes.memory_decision_audit. Each section uses a separate
host. No diagnostic result is submitted as training evidence.
"""
from collections import Counter
from copy import copy
from dataclasses import asdict, replace
from itertools import islice
import json
from pathlib import Path
import pickle

import numpy as np

from core.arch import ReferenceRuleController
from core.arch.rule_demand import same_symbol
from core.arch.transition_memory import RecallConfig, TransitionMemory
from probes.internal_state_transition_probe import build_host, warm_source
from probes.pointer_boolean_trace import _name
from probes.pointer_retention_probe import _issue, controller, stream


def _reconsider(rules, view, baseline):
    """Compare existing voters on the same issued reads, without new trials or feedback."""
    if view.overflow or not view.complete_ballot:
        return None
    shadow = copy(rules)
    shadow.config = replace(rules.config, evaluation="paired")
    permits = shadow.usage_review(unopposed=baseline is None)
    votes = [v for v in view.known if (v.path, None) in permits and permits[v.path, None].admitted]
    conservative = shadow._resolve_votes(votes, baseline)
    shadow.config = replace(shadow.config, reliability_arbitration=True)
    weighted = shadow._resolve_votes(votes, baseline)
    return dict(votes=len(votes), conflict=conservative.reason == "conflict",
                paired=conservative.value, arbitrated=weighted.value)


def _pointer_run(task, seed, *, log_capacity=256, history=24, paired_arbitration=False):
    template = controller(task).rules
    cfg = template.config.discovery
    cfg = replace(cfg, history=history, control=replace(cfg.control, log_capacity=log_capacity))
    search = replace(template.config, discovery=cfg)
    if paired_arbitration:
        search = replace(search, evaluation="paired", reliability_arbitration=True)
    model = ReferenceRuleController(max_rules=template.max_rules, path_search=search)
    rules = model.rules

    def label(path):
        if path is None:
            return None
        return str(path.query_offset) if task == "binding" else _name(path)

    def evidence(path):
        stats = rules.evidence.get(path)
        return None if stats is None else [stats.hits, stats.misses]

    steps = []
    for step, (records, query, actual) in enumerate(islice(stream(task, seed), 64), 1):
        trace = {}
        issued = _issue(model, records, query, learn=True, trace=trace)
        view, baseline, _, trials = rules.pending
        boundary = len(view.plan.events)
        voters = {v.path for v in trace["votes"]}
        verified = {v.path for v in view.known}
        shadow = None if paired_arbitration else _reconsider(rules, view, baseline)
        review = rules.usage_review(unopposed=baseline is None)
        paths = []
        for p, value in trials.items():
            permit = review.get((p, None))
            paths.append(dict(path=label(p), value=value, before=evidence(p),
                              verified=p in verified, voted=p in voters,
                              review=asdict(permit) if permit else None))
        result = model.observe_result(query, actual, prediction=issued.value, rule=issued.path)
        ctrl = rules.internal_control
        if result.settled != len(paths) or not voters <= verified <= trials.keys():
            raise AssertionError("factual trials, verified paths and votes disagree")
        for p, entry in zip(trials, paths, strict=True):
            entry["after"] = evidence(p)
        steps.append(dict(step=step, paths=paths, actual=actual, baseline=baseline, shadow=shadow,
                          issued=issued.value, selected=label(issued.path), reason=issued.reason,
                          before_answer=[e.action for e in ctrl.last[:boundary]],
                          after_answer=[e.action for e in ctrl.last[boundary:]],
                          new_residents=[label(p) for p in result.proposed],
                          immediate_credit=sum(e.gain for e in ctrl.last),
                          delayed=[asdict(c) for c in ctrl.credits]))
    checkpoint = pickle.dumps(rules)
    frozen = []
    for records, query, actual in islice(stream(task, seed), 64, 192):
        pred = _issue(model, records, query, learn=False)
        frozen.append((pred.value, label(pred.path), pred.reason, same_symbol(pred.value, actual)))
    if pickle.dumps(rules) != checkpoint:
        raise AssertionError("frozen queries changed the checkpoint")
    return dict(steps=steps, frozen=frozen, ledger=len(ctrl.ledger.kernel.episodes),
                history=len(rules.discovery_state.history))


def pointer_comparison(task, seed):
    reference = _pointer_run(task, seed)
    steps = reference["steps"]
    counts = Counter((len(s["paths"]), sum(p["verified"] for p in s["paths"]),
                      sum(p["voted"] for p in s["paths"])) for s in steps)
    summary = dict(training_hits=sum(same_symbol(s["issued"], s["actual"]) for s in steps),
                   frozen_hits=sum(x[-1] for x in reference["frozen"]),
                   stages=[dict(trials=a, verified=b, votes=c, steps=n)
                           for (a, b, c), n in sorted(counts.items())])
    matched = [s for s in steps if s["shadow"] is not None]
    scores = {}
    for method in ("issued", "paired", "arbitrated"):
        answers = [(s if method == "issued" else s["shadow"])[method] for s in matched]
        hits = sum(same_symbol(y, s["actual"]) for y, s in zip(answers, matched, strict=True))
        abstain = sum(same_symbol(y, s["baseline"]) for y, s in zip(answers, matched, strict=True))
        scores[method] = dict(hits=hits, wrong=len(matched)-hits-abstain, abstain=abstain)
    summary["same_reads"] = dict(steps=len(matched), scores=scores,
                                 multiple=sum(s["shadow"]["votes"] > 1 for s in matched),
                                 conflicts=sum(s["shadow"]["conflict"] for s in matched))
    controls = {}
    for name, settings in (("short_log", dict(log_capacity=1)), ("no_history", dict(history=0))):
        arm = _pointer_run(task, seed, **settings)
        pairs = list(zip(steps, arm["steps"], strict=True))
        first = next(((a, b) for a, b in pairs if a != b), None)
        controls[name] = dict(
            ledger=arm["ledger"], history=arm["history"],
            changed_steps=[a["step"] for a, b in pairs if a != b],
            first_difference=first,
            changed_predictions=sum(a["issued"] != b["issued"] for a, b in pairs),
            changed_frozen=sum(x[:3] != y[:3] for x, y in zip(
                reference["frozen"], arm["frozen"], strict=True)),
            changed_frozen_values=sum(x[0] != y[0] for x, y in zip(
                reference["frozen"], arm["frozen"], strict=True)),
            frozen_hits=sum(x[-1] for x in arm["frozen"]))
    # A different actual answer can change discovery, hence later votes.
    # Retrain from scratch; never settle a shadow answer on the original arm.
    deployed = _pointer_run(task, seed, paired_arbitration=True)
    online = dict(training_hits=sum(same_symbol(s["issued"], s["actual"]) for s in deployed["steps"]),
                  frozen_hits=sum(x[-1] for x in deployed["frozen"]),
                  frozen_abstentions=sum(x[1] is None for x in deployed["frozen"]),
                  training_multiple=sum(sum(p["voted"] for p in s["paths"]) > 1
                                        for s in deployed["steps"]))
    summary["frozen_abstentions"] = sum(x[1] is None for x in reference["frozen"])
    return dict(task=task, seed=seed, summary=summary, controls=controls,
                deployed_paired_arbitration=online, **reference)


def transition_example():
    """Constant key, competing successor labels and an ordered suffix."""
    memory = TransitionMemory(RecallConfig(neighbors=2), 2)
    rows = []
    for value in (0, 1, 0, 1):
        result = memory.advance(value, [1., 0.], [.8, .2])
        # Inspect only a detached copy. Even a read can refresh an LRU slot.
        readout = pickle.loads(pickle.dumps(memory)).reader.read(np.array([1., 0.]))
        rows.append(dict(observed=value, records=memory.count, suffix=memory.order,
                         readout_gate=float(readout.gate), retrieved=readout.nodes,
                         weights=memory.weights.tolist(), probabilities=memory.proposals[:, 1].tolist(),
                         combined=float(result[1])))
    return rows


def host_example():
    """Link the external and internal clocks using the real settlement boundary."""
    host = build_host(warm_source(), improvement="live")
    tree = host.experience_tree
    replay = tree.replay_window(45)
    rules = host.planner.stage_recall.rules
    clock = rules.internal_control.clock
    rows = host.collect_round(45)
    replay.extend(rows)
    episodes = rules.internal_control.ledger.kernel.episodes
    events = []
    for index, row in enumerate(rows):
        audit = row.info.get("stage_recall_audit", {})
        if "tested" not in audit:
            continue
        clock += 1
        record = row.info.get("internal_decision")
        if record != replay[index].info.get("internal_decision"):
            raise AssertionError("replay lost a decision")
        frame = tree.frames[replay.start + index]
        ops = [e.transition_id for e in episodes if e.metadata["step"] == clock]
        events.append(dict(frame=index+1, episode=row.episode, step=row.step, clock=clock,
                           operations=ops, tested=audit["tested"], applied=audit["applied"],
                           decision=record["action"] if record else None,
                           frame_has_decision=hasattr(frame, "internal_decision")))
    if clock != rules.internal_control.clock or sum(len(e["operations"]) for e in events) != len(episodes):
        raise AssertionError("host and internal clocks disagree")
    return dict(frames=len(rows), settled=len(events), operations=len(episodes), events=events)


def experiment():
    examples = []
    comparison = []
    for task, start in (("parity", 12000), ("and_inner", 11800), ("binding", 11200)):
        for seed in range(start, start + 12):
            item = pointer_comparison(task, seed)
            if seed in (12002, 11802, 11200):
                examples.append(item)
            controls = {key: {k: v for k, v in data.items() if k != "first_difference"}
                        for key, data in item["controls"].items()}
            comparison.append(dict(task=task, seed=seed, ledger=item["ledger"],
                                   summary=item["summary"], controls=controls,
                                   deployed_paired_arbitration=item["deployed_paired_arbitration"]))
    # Keep the previously discussed failure separate from the contiguous sweep.
    examples.append(pointer_comparison("parity", 12019))
    return dict(pointer=examples, comparison=comparison, transition=transition_example(),
                host=host_example())


if __name__ == "__main__":
    report = experiment()
    output = Path("results/internal_decision/memory_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(output)
