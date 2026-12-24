"""Can two rules share a read and still need different decisions?

Use the existing memory learner and sample stream. In a frozen copy exchange
only two compatible policies. The formulas, visible frames, and outcomes stay
fixed. Counts refer to issued operations, not physical frame loads.
"""
from collections import Counter
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import pickle
from unittest.mock import patch

from core.arch import ExperienceTree, NodeReasoning, NodeReasoningConfig, SystemConfig
from core.arch.types import Signal, Transition
from probes import internal_state_transition_probe as host_probe
from probes import pointer_condition_probe as conditions
from probes.node_sensing_probe import samples


IDS = (0, 1, 2, 3)
TARGETS = (2, 3)


def _episode(brain, tree, x, y, opposite, *, learn):
    ep = tree.next_episode
    zero = (0.,) * 4
    inputs = ((x, 0., 0., 0.), (0., y, 0., 0.), zero)
    for step, current in enumerate(inputs):
        issued = brain.issue(tree, ep, current, 0, current, learn=learn)
        if step == 2:
            after = (0., 0., x*y if x > 0 else 0., 2*x*y if (x > 0) != opposite else 0.)
        else:
            after = inputs[step + 1]
        row = Transition(current, 0, after, Signal(done=step == 2), ep, step)
        if not tree.append(row, prediction=current):
            raise AssertionError("uncommitted fact")
        if learn:
            brain.settle(tree)
    return issued, after


def _new_tree():
    tree = ExperienceTree()
    tree.enable_node_history(IDS)
    return tree


def _swapped(brain):
    other = deepcopy(brain)
    a, b = (other.studies[i] for i in TARGETS)

    def interface(study):
        return (study.proposal.expression.reads, study.selected, study.cue,
                study.policy.names, study.policy.kinds, study.policy.cost)

    if interface(a) != interface(b):
        raise ValueError("incompatible read operands or policy inputs")
    a.policy, b.policy = b.policy, a.policy
    return other


def _second_input(path):
    first, second = path[:2]
    return (first.action, first.result, second.action.readings, second.inputs,
            second.remaining, tuple((o.kind, o.objects) for o in second.options))


def _measure(issued, actual, counts):
    traces = dict(issued.decisions)
    steps = [traces[i].steps for i in TARGETS]
    calls = [(s.action.objects[0], s.result[1]) for path in steps for s in path
             if s.action.kind not in ("compute", "stop") and s.result[1] is not None]
    counts["queries"] += 1
    counts["resolved_reads"] += len(calls)
    counts["unique_reads"] += len(set(calls))
    counts["operations"] += sum(len(path)-1 for path in steps)
    counts["both_routed"] += all(
        any(s.action.kind == "compute" for s in path) == (actual[i] != 0.)
        for path, i in zip(steps, TARGETS))
    counts["squared_error"] += sum((issued.prediction[i]-actual[i])**2 for i in TARGETS)
    if all(len(path) > 1 for path in steps):
        left, right = steps
        if _second_input(left) == _second_input(right):
            counts["same_second_input"] += 1
            counts["opposite_choices"] += left[1].action.kind != right[1].action.kind


def _example(issued, after):
    def describe(step):
        return dict(action=step.action.kind, result=step.result, reason=step.reason,
                    options={o.kind: (o.value, o.support) for o in step.options})
    return dict(actual=after, prediction=issued.prediction,
                decisions={i: [describe(s) for s in trace.steps] for i, trace in issued.decisions})


def run(seed, opposite):
    config = NodeReasoningConfig(window=64, seed=seed, internal_sensing="adaptive",
                                 sequence_exploration=True)
    brain, tree = NodeReasoning(IDS, config), _new_tree()
    for x, y in samples(seed, True):
        _episode(brain, tree, x, y, opposite, learn=True)
    active = [e for e in brain.events if e["action"] == "active"]
    report = dict(seed=seed, opposite=opposite, active=active)
    if any(i not in brain.studies or brain.studies[i].policy is None for i in TARGETS):
        return dict(report, skipped="missing active rule")
    try:
        arms = dict(original=brain, swapped=_swapped(brain))
    except ValueError as error:
        return dict(report, skipped=str(error))
    for arm, learner in arms.items():
        counts, examples = Counter(), {}
        frozen, tree = pickle.dumps(learner), _new_tree()
        for x, y in samples(seed, False):
            issued, after = _episode(learner, tree, x, y, opposite, learn=False)
            _measure(issued, after, counts)
            if abs(x) == 1.5 and y == 1. and str(x) not in examples:
                examples[str(x)] = _example(issued, after)
        if pickle.dumps(learner) != frozen:
            raise AssertionError("frozen evaluation changed the learner")
        report[arm] = dict(counts=dict(counts), examples=examples,
                           mse=counts["squared_error"] / (len(TARGETS) * counts["queries"]))
    return report


def host_trace():
    """Join both internal clocks on a real host, holding the test fixture fixed."""
    cfg = NodeReasoningConfig(window=4, internal_sensing="adaptive", sequence_exploration=True,
                              passive_inputs=True, association_spread=True)
    source = host_probe.warm_source()
    control = host_probe.build_host(source, improvement="live")
    with patch.object(host_probe, "SystemConfig", partial(SystemConfig, node_reasoning=cfg)):
        host = host_probe.build_host(source, improvement="live")
    tree = host.experience_tree
    replay = tree.replay_window(180)
    reference, rows = control.collect_round(180), host.collect_round(180)
    replay.extend(rows)
    counts, examples = Counter(), []
    for j, (old, row) in enumerate(zip(reference, rows, strict=True)):
        i = replay.start + j
        frame = tree.frames[i]
        counts["frames"] += 1
        counts["same_frame"] += control.experience_tree.frames[i] == frame
        counts["same_action"] += int(old.action == row.action)
        decision = row.info.get("internal_decision")
        counts["same_decision"] += old.info.get("internal_decision") == decision
        for key in ("node_reasoning", "stage_recall_audit", "internal_decision"):
            counts[key] += key in row.info
            counts[key + "_replay"] += key in replay[j].info
            counts[key + "_frame"] += hasattr(frame, key)
        forecast = row.info["node_reasoning"]
        if tuple(frame.prediction) != forecast["prediction"]:
            counts["changed"] += 1
            if decision:
                evidence = tree.node_evidence(i, 0)
                examples.append(dict(index=i, episode=frame.episode, step=frame.step,
                                     action=frame.action, decision=decision["action"],
                                     applied=row.info["stage_recall_audit"]["applied"],
                                     official=evidence.predicted, actual=evidence.actual,
                                     residual=evidence.residual, shadow=forecast))
    return dict(counts=dict(counts), events=list(host.node_reasoning.events), examples=examples)


def study_trace(stream, seed=7):
    """Read only already-issued forecasts. Never call the separate audit reader."""
    model = conditions._controller(True)
    events, phases, operations = [], {}, []
    count = 128 if stream == "reversal" else 64
    for i, (records, ctx, actual) in enumerate(conditions._samples(seed, stream, count), 1):
        result = conditions._issue(model, records, ctx, learn=True)
        rules = model.rules
        # Score by the status known when issuing, including the last
        # prediction before a promotion or withdrawal.
        study = rules.discovery_state.study
        prior = (study.born, study.status) if study else None
        forecast = rules.pending[0].condition_forecast
        if prior:
            phase = "after_flip" if stream == "reversal" and i > conditions.REVERSAL_AFTER else "initial"
            group = phases.setdefault(f"{study.born}.{study.status}.{phase}", Counter())
            group["facts"] += 1
            group["official_abstentions"] += result.path is None
            if forecast:
                choice, parents = forecast
                group["answered"] += choice is not None
                group["correct"] += choice == actual
                for j, answer in enumerate(parents):
                    group[f"parent_{j}"] += answer == actual
        model.observe_result(ctx, actual, prediction=result.value, rule=result.path)
        control = rules.internal_control
        for op in control.last:
            if op.action == "study":
                operations.append(dict(step=i, reason=op.reason, work=op.work, cost=op.cost))
        study = rules.discovery_state.study
        if study and prior != (study.born, study.status):
            events.append((i, study.status))
    return dict(stream=stream, seed=seed, operations=operations, events=events, phases=phases,
                gain=sum(v.gain for (op, _), v in control.effects.items() if op == "study"),
                delayed=control.stats["delayed_study"])


if __name__ == "__main__":
    results = dict(host=host_trace(), study=[study_trace(s) for s in ("alias", "masked", "reversal")],
                   pairs=[run(seed, opposite) for seed in (7, 17, 27) for opposite in (False, True)])
    output = Path("results/internal_decision/decision_sharing.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    print(output)
