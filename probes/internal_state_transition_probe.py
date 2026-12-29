"""Follow a retention decision from the rule pool into its search host.

Run with python -m probes.internal_state_transition_probe.
The three-step Stream fixture isolates observation and credit, not control quality.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from functools import partial
import json
from math import fsum
from pathlib import Path
from unittest.mock import patch

from core.arch import (
    DiscoveryConfig, InternalControlConfig, PointerSearchConfig, RetentionConfig,
    SearchMonitorConfig, StageRecallConfig, State, SystemConfig, build_search_system,
)
from probes.pointer_retention_probe import run
from tests.test_arch_action_contrast import make_bridge
from tests.test_stage_recall import Stream


def warm_source():
    """Learn timing and review on five isolated streams, with no live interventions."""
    source = None
    for seed in range(1000, 1005):
        _, source, _ = run("parity", seed, "shadow", source=source, defer=True,
                           exploration=1., evaluate=False)
    return source


def _fixed_demand(target, current_stage, *, observation=None):
    return target


def build_host(source, mode="live", *, lookahead="off", improvement="off", evaluation=None,
               unified_self=None):
    """Build a fresh host, sharing only the previously settled decision policy."""
    config = SystemConfig(max_episode_steps=3, horizon=1, stage_search=True,
                          epsilon=0., monitor_operations=True)
    # One slot and a long verification period create pressure on a tiny stream.
    search = PointerSearchConfig(min_confirmations=30, discovery=DiscoveryConfig(
        control=InternalControlConfig(),
        retention=RetentionConfig(mode=mode, horizon=8, defer=True, lookahead=lookahead,
                                  improvement=improvement, evaluation=evaluation)))
    system = build_search_system(
        Stream, config, stage_recall=StageRecallConfig(rules=1, search=search),
        search_monitor=SearchMonitorConfig(reflection=True), node_circuit_gpu=False,
        n_trees=3, ensemble_rounds=1, unified_self=unified_self)
    system.planner.stage_recall.rules.reuse_retention_policy(source)
    system.fit(system.collect_round(24))
    # As in test_operation_system, isolate a known stage with a weak forecast.
    # The real planner still chooses the actions and calls the memory reader.
    system.world.weights.fill(0.)
    system.stage_bridge.plan_stage = partial(_fixed_demand, make_bridge().demand)
    return system


def _forecast_errors(model, frozen, events):
    """Score the same held-out factual transitions, conditional on their actual action."""
    by_action = defaultdict(Counter)
    for event in events:
        if event["action"] == "skip":
            continue
        fields = model.fields
        before = [event["before"][k] for k in fields]
        state = frozen.node_bank.annotate(State(before))
        predicted = frozen.predict(state, model.actions.index(event["action"]), real=False)
        stats = by_action[event["action"]]
        stats["count"] += 1
        for name, values in (("unchanged", event["before"]),
                             ("frozen", dict(zip(fields, predicted.vector))),
                             ("online", event["prediction"])):
            errors = {k: abs(float(values[k]) - event["after"][k]) for k in fields}
            stats[name] += fsum(errors.values()) / len(fields)
            stats[name + "_membership"] += (errors["old_present"] + errors["new_present"]) / 2
    return {action: {k: v if k == "count" else v / stats["count"] for k, v in stats.items()}
            for action, stats in by_action.items()}


def trace_host(system, steps=90):
    """Check actual membership changes independently of the host's node readout."""
    rules = system.planner.stage_recall.rules
    bank = system.node_bank
    model = system.internal_transitions
    start_count = model.count
    before = rules.retention
    start = rules.internal_control.clock
    applied = before.applied
    swaps = {}
    observe = system.encoder.observe
    act = system.behavior.act
    readouts = []
    frozen = None

    def read(state):
        return {k: v for k, v in bank.input_values(state).items() if k.startswith("internal.rule.")}

    def before_action(state, *args, **kwargs):
        readouts.append(read(state))
        return act(state, *args, **kwargs)

    def after_step(row):
        nonlocal applied, frozen
        observe(row)
        if steps > 90 and len(readouts) == 90:
            frozen = deepcopy(model.learner)
        rt = rules.retention
        if rt.applied == applied:
            return
        trial = rt.active
        old, new = trial.choice.action.objects
        if not trial.applied or old in rules.evidence or new not in rules.evidence:
            raise AssertionError("reported swap disagrees with committed pool")
        swaps[row.episode, row.step] = dict(
            episode=row.episode, step=row.step, clock=rules.internal_control.clock,
            kind=trial.choice.action.kind, expected=trial.choice.expected)
        applied = rt.applied

    # Inspect the actual pre-action state independently from the replay decoder.
    with patch.object(system.encoder, "observe", after_step), patch.object(
            system.behavior, "act", before_action):
        rows = system.collect_round(steps)
    rt = rules.retention
    trained = model.count - start_count
    encoded = system.encode_transitions(rows, observe_regions=False, observe_edges=False)
    if model.count != start_count + trained:
        raise AssertionError("replay trained the internal model again")
    events = []
    crossed = 0
    for i, (row, sample, inputs) in enumerate(zip(rows, encoded, readouts, strict=True)):
        if inputs != read(sample.state):
            raise AssertionError("replay disagrees with the live pre-action state")
        record = row.info.get("internal_decision")
        position = row.episode, row.step
        if (position in swaps) != (record is not None and record["action"] == "swap"):
            raise AssertionError("swap publication disagrees with pool intervention")
        nodes = read(sample.next_state)
        following = readouts[i + 1] if i + 1 < len(rows) else None
        if following is not None and nodes != following:
            raise AssertionError("next real action did not see the committed transition")
        if record is None:
            continue
        for kind in (*model.actions, "skip"):
            if nodes.get("internal.rule.executed." + kind) != float(record["action"] == kind):
                raise AssertionError("executed action missing or ambiguous in next_state")
        if nodes.get("internal.rule.proposal." + record["proposal"]) != 1.:
            raise AssertionError("proposal missing from next_state")
        if (record["action"] == "skip") != (record["prediction"] is None):
            raise AssertionError("prediction must be tied to an actual decision")
        if record["action"] == "swap":
            membership = [(record[k]["old_present"], record[k]["new_present"])
                          for k in ("before", "after")]
            if membership != [(1, 0), (0, 1)]:
                raise AssertionError("swap nodes disagree with actual membership")
        for part in ("before", "after"):
            for key, value in record[part].items():
                if nodes.get(f"internal.rule.{part}.{key}") != value:
                    raise AssertionError((position, part, key, "incorrect successor input"))
        if following is not None:
            crossed += int(row.episode != rows[i + 1].episode)
        events.append(dict(frame=i + 1, episode=row.episode, step=row.step,
                           next_action_inputs=following, **record))
    actions = Counter(e["action"] for e in events)
    if trained != len(events) - actions["skip"]:
        raise AssertionError("internal learning count disagrees with executed decisions")
    summary = dict(steps=len(rows), settlements=rules.internal_control.clock - start,
                   comparisons=rt.policy.count - before.policy.count, actions=dict(actions),
                   trained=trained, cross_episode_readbacks=crossed, swaps=list(swaps.values()),
                   host_coordinates=[n.name for n in bank.nodes],
                   host_internal_inputs=sum(n.name.startswith(model.prefix) for n in bank.input_nodes),
                   choice_dim=rt.policy.bank.dim, review_dim=rt.review_policy.bank.dim)
    if frozen is not None:
        summary["mae_after_90"] = _forecast_errors(model, frozen, [e for e in events if e["frame"] > 90])
    return dict(summary=summary, events=events)


def experiment():
    source = warm_source()
    report = {}
    for name, mode, steps in (("live", "live", 90), ("shadow", "shadow", 90),
                              ("long", "live", 450)):
        report[name] = trace_host(build_host(source, mode), steps)
        print(name, report[name]["summary"], flush=True)
    return report


if __name__ == "__main__":
    output = Path("results/internal_decision/host_transitions.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(experiment(), indent=2, allow_nan=False), encoding="utf-8")
