"""Trace existing host, register and condition runs with and without receipts.

Run python -m probes.operation_provenance_probe from the repository root.
"""
from collections import Counter
from dataclasses import asdict, replace
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from core.arch import (ExperienceTree, NodeReasoningConfig, ReferenceRuleController,
                       RegisterConfig, SystemConfig, build_reference_q_system)
from core.arch.toy import CueDelayWalk
from probes import internal_state_transition_probe as fixture
from probes import pointer_condition_probe as conditions


def _same(a, b, what):
    if a != b:
        raise AssertionError(f"provenance changed {what}")


def _chain(log, end):
    """A node decision has one predecessor at each step."""
    found = []
    while end is not None:
        found.append(end)
        if not end.parents:
            break
        parent, = end.parents
        end = log.get(parent)
    return list(reversed(found))


def host_trace():
    cfg = NodeReasoningConfig(window=4, internal_sensing="adaptive", sequence_exploration=True,
                              passive_inputs=True, association_spread=True)
    source = fixture.warm_source()

    def make(stream):
        with patch.object(fixture, "SystemConfig", partial(SystemConfig, node_reasoning=cfg,
                                                          provenance=stream)):
            return fixture.build_host(source, improvement="live")

    plain, host = make(None), make("host")
    tree = host.experience_tree
    replay = tree.replay_window(180)
    initial = host.internal_transitions.count
    original, rows = plain.collect_round(180), host.collect_round(180)
    _same(list(plain.experience_tree.frames), list(tree.frames), "committed external experience")
    for a, b in zip(original, rows, strict=True):
        for key in ("node_reasoning", "internal_decision", "stage_recall_audit",
                    "stage_recall", "internal_next_inputs"):
            _same(a.info.get(key), b.info.get(key), key)
    _same(host.operation_monitor.report(), plain.operation_monitor.report(), "monitor")
    updates = host.internal_transitions.count - initial
    log = tree.provenance
    before = log.dump()
    replay.extend(rows)
    encoded = host.encode_transitions(replay, observe_regions=False, observe_edges=False)
    for i, (r, p, e) in enumerate(zip(rows, replay, encoded, strict=True), replay.start):
        for info in (r.info, p.info, e.state.info):
            _same(info["fact_ref"], log.fact(i), "fact identity")
    host.fit(replay)
    host.evaluate(2)
    _same(log.dump(), before, "replay/fit/evaluation receipts")
    _same(host.internal_transitions.count, initial + updates, "transition updates")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.json"
        tree.save(path)
        restored = ExperienceTree.load(path)
    log = restored.provenance
    _same(log.dump(), before, "checkpoint receipts")
    for i in range(len(tree.frames)):
        _same(asdict(restored.frames[i]), json.loads(json.dumps(asdict(tree.frames[i]))),
              "restored frame")
    events = [r for i in range(replay.start, len(tree.frames)) for r in log.events(i)]
    # Different targets. Count per issued read or per closed decision,
    # never sum the scores or attribute a shadow hit to external control.
    nonvoters, nodes, validation = Counter(), Counter(), []
    for r in events:
        if r.ref.lane == "pointer.read" and r.details["voted"] is False:
            official = log.get(r.ref.fact.op("pointer.answer", 0))
            delta = int(r.details["hit"]) - int(official.details["hit"])
            nonvoters[{-1: "worse", 0: "tie", 1: "better"}[delta]] += 1
            stat = r.details["prior"]
            validation.append(dict(frame=r.ref.fact.index, operation=r.details["operation"],
                                   version=r.version, path=r.details["path"],
                                   required=r.details["min_confirmations"], hit=r.details["hit"],
                                   voted=r.details["voted"], official_hit=official.details["hit"],
                                   support=stat["hits"] - stat["misses"] if stat else None))
        if r.ref.lane == "node.0" and r.kind == "stop":
            gain = r.details["gain"]
            nodes["better" if gain > 0 else "worse" if gain < 0 else "tie"] += 1
    pool = [r for r in events if r.ref.lane == "pool"]
    comparisons = [r for r in events if r.ref.lane == "pool.outcome"]
    _same(len(pool), sum("internal_decision" in r.info for r in rows), "fresh decisions")
    for comparison in comparisons:
        owner = next(p for p in comparison.parents if p.lane == "pool")
        _same(log.get(owner).version, comparison.version, "comparison version")
    # Choose a real disagreement with a concurrent keep decision. Everything
    # below comes from the restored tree, including read values and costs.
    end = next(r for r in log.events(149) if r.ref.lane == "node.0" and r.kind == "stop")
    i = end.ref.fact.index
    frame = restored.frames[i]
    chain = _chain(log, end)
    return dict(warmup=replay.start, frames=len(rows), matching_frames=len(tree.frames),
                replayed=len(encoded), restored=len(restored.frames), counts=Counter(r.ref.lane for r in events),
                decisions=Counter(r.kind for r in pool), updates=updates,
                visible=sum("internal_next_inputs" in r.info for r in rows),
                nonvoters=nonvoters, validation=validation, node_decisions=nodes,
                comparison_gains=[r.details["gain"] for r in comparisons],
                example=dict(index=i, action=frame.action, prediction=frame.prediction, actual=frame.after,
                             chain=[asdict(r) for r in chain],
                             decision_cost=sum(r.cost or 0 for r in chain if r.ref.fact.index == i),
                             query=[asdict(r) for r in log.events(i) if r.ref.lane in
                                    ("pointer.read", "pointer.answer", "stage", "action")]),
                pool=[asdict(r) for r in pool], comparisons=[asdict(r) for r in comparisons])


def condition_trace():
    plain = conditions._controller(True)
    config = plain.rules.config
    control = replace(config.discovery.control, provenance="reversal")
    model = ReferenceRuleController(path_search=replace(
        config, discovery=replace(config.discovery, control=control)))
    for records, context, actual in conditions._samples(7, "reversal", 128):
        _same(conditions._issue(plain, records, context, learn=True),
              conditions._issue(model, records, context, learn=True), "issued prediction")
        _same(plain.observe_result(context, actual), model.observe_result(context, actual), "settlement")
        a, b = plain.rules.internal_control, model.rules.internal_control
        _same((a.last, a.credits), (b.last, b.credits), "operation or payment")
    _same((a.stats, a.effects), (b.stats, b.effects), "policy")
    log = b.provenance
    versions = []
    for step in range(1, b.clock + 1):
        for study in log.events(step):
            if study.kind != "study":
                continue
            users = log.users(study.ref)
            checks = [r for r in users if r.ref.lane == "pointer.condition"]
            periods = []
            for r in checks:
                d = r.details
                state = (d["status_before"], d["hit"])
                if not periods or state != periods[-1]["state"]:
                    periods.append(dict(first=r.ref.fact.index, state=state))
                periods[-1].update(last=r.ref.fact.index, status_after=d["status_after"])
            changes = [r for r in checks if r.details["status_before"] != r.details["status_after"]]
            versions.append(dict(study=asdict(study), checks=len(checks), periods=periods,
                                 payments=sum(r.ref.lane == "pointer.credit" for r in users),
                                 changes=[asdict(r) for r in changes]))
    example = log.get(log.fact(19).op("pointer.condition", 0))
    return dict(matching_queries=b.clock, versions=versions, example=asdict(example),
                reads_and_answer=[asdict(log.get(p)) for p in example.parents
                                  if p.fact == example.ref.fact])


def register_trace():
    def make(stream):
        return build_reference_q_system(
            lambda seed: CueDelayWalk(seed, delay=5),
            SystemConfig(seed=41, epsilon=.35, experience_tree=True, monitor_operations=True,
                         provenance=stream),
            registers=RegisterConfig(self_observed_control=True, exploration=.25))

    base, host = make(None), make("registers")
    original, rows = [], []
    for _ in range(2):
        for system, data in ((base, original), (host, rows)):
            data.extend(system.collect_round(96))
            system.fit(data)
    _same(list(base.experience_tree.frames), list(host.experience_tree.frames), "register actions")
    _same([r.info["register_step"] for r in original],
          [r.info["register_step"] for r in rows], "register decisions")
    np.testing.assert_array_equal(base.value.weights, host.value.weights)
    log = host.experience_tree.provenance
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "registers.json"
        host.experience_tree.save(path)
        restored = ExperienceTree.load(path)
    _same(log.dump(), restored.provenance.dump(), "register receipts")
    log = restored.provenance
    records = [log.get(row.info["fact_ref"].op("register", 0)) for row in rows]
    gains = [r.details["self_supervised_gain"] for r in records
             if r.details["self_supervised_gain"] is not None]
    path = _chain(log, records[119])
    for writer, reader in zip(path, path[1:]):
        if reader not in log.users(writer.ref):
            raise AssertionError("missing reverse link")
    return dict(matching_frames=len(rows), reads=sum(len(r.parents) for r in records),
                actions=Counter(r.details["operation_trace"][0]["kind"] for r in records),
                measured=len(gains), positive=sum(x > 0 for x in gains),
                negative=sum(x < 0 for x in gains), gain=sum(gains),
                chain=[asdict(r) for r in path],
                reuse=[asdict(r) for r in log.users(records[98].ref) if r.ref.lane == "register"])


def main():
    report = dict(host=host_trace(), conditions=condition_trace(), registers=register_trace())
    path = Path("results/internal_decision/operation_provenance.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    print(path)
    for key, data in report.items():
        print(key, {k: v for k, v in data.items() if isinstance(v, (int, float, Counter))})


if __name__ == "__main__":
    main()
