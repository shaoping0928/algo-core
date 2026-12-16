"""Observe a single real training stream per task, then one frozen world.

Run with python -m probes.architecture_learning_trace. Task names and seeds
select benchmark adapters only. No diagnostic label is passed to a learner.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import os

import numpy as np

from core.arch import SystemConfig, WindowMemory, build_search_system
from probes.architecture_cross_task_regression import CAPS, _factory


def expression(graph, key):
    node = graph.nodes[key]
    op = node["op"]
    if not node["children"]:
        return f"{op}({node['value']})"
    return op + "(" + ",".join(expression(graph, k) for k in node["children"]) + ")"


def node_evidence(system):
    field = system.value.field
    provider = system.value.feature_provider
    circuit = system.node_bank.circuit_field
    width = provider.circuit_features * len(provider.feature_nodes)
    start = provider.node_feature_dim - width
    def split_counts(pack):
        if not isinstance(pack, tuple) or field.features.augment_quadratic:
            return None
        # StaticStateFeatures concatenates the selected block and its absolute values.
        cols = field.keep_cols
        # Leaves use a dummy feature zero. Count only circuit columns on actual splits.
        return dict(Counter(int(cols[int(i) % len(cols)]) for i in pack[1][pack[3] != pack[4]]
                            if i >= 0 and cols[int(i) % len(cols)] >= start
                            and cols[int(i) % len(cols)] < start + width))
    return dict(edges=Counter(e.kind for e in system.edge_bank.edges.values()),
                resistance=circuit.R.tolist(), capacitance=circuit.C.tolist(),
                circuit_start=start, core=provider.core_feature_indices,
                selected_circuit=[i for i in field.keep_cols if start <= i < start + width],
                risk_splits=split_counts(field._pain_packed), value_splits=split_counts(field._val_packed))


JOINT = dict(stage_prefer_validated_factor=True, stage_guard_return=True,
             stage_split_credit=True, stage_risk_guard=.05, stage_cooldown_steps=2,
             world_residual=True, virtual_bridge=True, virtual_bridge_weight=.5,
             hop_steps=2, node_min_next_corr=.05, node_max_next_cols=4,
             fast_value=True, fast_value_gate=True, fast_risk=True)


def trace_system(task, seed, *, rule_memory=False, partition_memory=False, joint=False,
                 entry_mode="off", shared_concept_slots=0, frame_window=0, stage_recall=None,
                 stage_forecasts=None):
    config = SystemConfig(rounds=12, steps_per_round=500, max_episode_steps=CAPS[task],
                          horizon=12, gamma=.98, epsilon=.25, epsilon_decay=.65,
                          min_epsilon=.05, max_history=4, replay_size=2000, seed=seed,
                          stage_entry_mode=entry_mode,
                          experience_frame_window=frame_window,
                          stage_transfer_shadow=joint or os.environ.get("STAGE_TRANSFER_SHADOW") == "1")
    factory = _factory(task, CAPS[task])
    options = {}
    if joint:
        rule_memory = partition_memory = True
        options = dict(JOINT, memory=WindowMemory(factory(seed).obs_dim, history=2))
    return build_search_system(
        factory, config, stage_search=True, use_boundary_rules=True, stage_recall=stage_recall,
        stage_forecasts=stage_forecasts, **options,
        stage_action_contrast=True, stage_rule_memory=rule_memory,
        stage_partition_memory=partition_memory,
        concept_growth=True, shared_concept_slots=shared_concept_slots,
        transition_patches=True, stage_bonus_weight=.05,
        beam_width=64, step_stride=2, ridge=1e-6, drop_terminal=True, robust_mad=8.,
        pain_horizon=1, pain_gamma=.99, precursor_weight=0., value_weight=.01,
        risk_weight=100., sum_pain_weight=.5, n_trees=24, max_depth=6,
        ensemble_rounds=3, max_pos_weight=150., risk_target="horizon", td_iters=0,
        td_damping=1., risk_model="forest", value_target="mc",
        value_td_truncated="bootstrap", value_aggregation="blend", value_blend=.25,
    )


def run(job, *, worlds=1, directory=None, hold_last_stage=False, rule_memory=False,
        partition_memory=False, joint=False):
    task, seed, test_index = job
    out = Path(directory or os.environ.get("LEARNING_TRACE_DIR", "results/learning_trace_detail")) / task
    out.mkdir(exist_ok=True, parents=True)
    system = trace_system(task, seed, rule_memory=rule_memory,
                          partition_memory=partition_memory, joint=joint)
    config = system.config
    tree, bridge, policy = system.experience_tree, system.stage_bridge, system.policy
    report = dict(task=task, seed=seed, rounds=[], settlements=[], changes=[])
    original_act, original_settle = policy.act, bridge._settle_passage
    guided = []
    system.planner.stage_action_sink = guided.append
    gates = Counter()
    usage = Counter()
    examples = {}
    if joint:
        report["joint"] = dict(JOINT, window_history=2, stage_rule_memory=True,
                               stage_partition_memory=True, stage_transfer_shadow=True,
                               stage_search=True, use_boundary_rules=True, concept_growth=True,
                               transition_patches=True, stage_action_contrast=True,
                               stage_bonus_weight=.05)
        advisor = system.planner.virtual_bridge
        score = advisor.score_batch

        def measured(root, states):
            values = score(root, states)
            usage["bridge_batches"] += 1
            usage["bridge_nonzero"] += int(values.any())
            usage["bridge_separates"] += int(values.max() > values.min())
            return values

        advisor.score_batch = measured
    evaluation = []
    witness_frame = None
    commit = bridge._observe_commit

    def observe(*args):
        nonlocal witness_frame
        previous = bridge._passage_decision
        commit(*args)
        if bridge._passage_decision is not previous:
            witness_frame = len(tree.frames)

    bridge._observe_commit = observe

    def act(state, history=None):
        d = bridge.demand
        guided.clear()
        choice = original_act(state, history)
        scores = policy.last_plan.components
        if joint:
            usage["decisions"] += 1
            usage["residual_active"] += int(system.world.residual_bias.offset.any())
            usage["positive_bonus"] += int(scores["stage_bonus"] > 0)
            if d:
                credit = bridge.passage_credit.get(bridge.return_key())
                if d.source_stage != bridge._current_stage:
                    cause = "unmatched_source"
                elif not credit:
                    cause = "no_passage"
                elif credit.realized < bridge.min_factor_support:
                    cause = "few_realized"
                elif credit.conditional_arrival <= d.confidence:
                    cause = "no_lift"
                else:
                    cause = "positive_credit"
                usage[cause] += 1
                usage["guarded_return"] += int(bridge._low_return(d.stage_signal))
                usage["conditional"] += int(d.pre_exit)
                if cause not in examples:
                    examples[cause] = dict(
                        index=len(evaluation) if bridge.read_only else len(tree.frames),
                        source=bridge._current_stage, target=d.stage_signal,
                        factor=d.factor_id, threshold=d.threshold, confidence=d.confidence,
                        credit=asdict(credit) if credit else None, utility=bridge._demand_value(),
                        costs=scores, choice=choice)
        if not d:
            reason = "absent"
        elif bridge.factor_satisfied(state.as_array()[None])[0]:
            reason = "held"
        elif d.confidence < bridge.min_stage_confidence:
            reason = "low_confidence"
        elif bridge._credit_weight(d) <= 0:
            reason = "no_credit"
        elif bridge._demand_value() <= 0:
            reason = "no_utility"
        elif not guided:
            reason = "no_bonus"
        elif choice == scores["local_action"]:
            reason = "same"
        else:
            reason = "changed"
        gates[reason] += 1
        if bridge.read_only:
            evaluation.append(dict(state=state.as_array().tolist(), choice=choice, reason=reason))
        if choice != scores["local_action"]:
            report["changes"].append(dict(
                evaluation=bridge.read_only, index=len(evaluation)-1 if bridge.read_only else len(tree.frames),
                source=bridge._current_stage, target=d.stage_signal, factor=d.factor_id,
                threshold=d.threshold, above=d.above, magnitude=d.magnitude,
                confidence=d.confidence, utility=bridge._demand_value(), choice=choice,
                costs=scores, paths=guided[-1] if guided else None))
        return choice

    def settle(signal, hits):
        d = bridge.demand
        trace, action = bridge._passage_decision
        def evidence():
            f = bridge.factor_evidence(d)
            return [f.support, f.credit] if f else None
        event = dict(index=len(tree.frames), witness=witness_frame,
                     source=bridge._current_stage, target=d.stage_signal,
                     factor=d.factor_id, action=action, hits=hits, pain=signal.pain,
                     wired=any(w.action == action for w in trace.wired),
                     observed=list(bridge._pending_nodes), prior=evidence())
        count = bridge.settlements
        original_settle(signal, hits)
        event.update(posterior=evidence(), applied=bridge.settlements > count)
        report["settlements"].append(event)

    policy.act, bridge._settle_passage = act, settle
    def save():
        (out / "trace.json").write_text(json.dumps(report, default=lambda v: v.item(),
                                                   allow_nan=False, indent=2), encoding="utf8")

    rows = []
    for i in range(config.rounds):
        gates.clear()
        usage.clear()
        examples.clear()
        system.behavior.epsilon = max(config.min_epsilon, config.epsilon * config.epsilon_decay**i)
        batch = system.collect_round(config.steps_per_round)
        gates["exploration_or_cold_start"] = len(batch) - sum(gates.values())
        rows = (rows + batch)[-config.replay_size:]
        old = system.world.patches
        feedback = [dict(target=r.target, **vars(old.evidence[r])) for r in old.rules] if old else []
        if hold_last_stage and i == config.rounds - 1:
            # Keep the stage graph actually used during the last collection.
            # All other modules refit on exactly the usual replay window.
            from unittest.mock import patch
            with patch.object(bridge, "fit", return_value=None) as refit:
                system.fit(rows)
                refit.assert_called_once()
            report["held_stage_fit"] = i
        else:
            system.fit(rows)
        field, patches = system.value.field, system.world.patches
        graph = system.world.concepts
        report["rounds"].append(dict(
            round=i+1, gates=dict(gates), failures=sum(r.signal.pain > .5 for r in batch),
            nodes=node_evidence(system), columns=field.keep_cols,
            rules=[asdict(r) for r in field._boundary_rules.rules_],
            concepts=[expression(graph, k) for k in graph.roots] if graph else [],
            feedback=feedback, patches=[dict(target=r.target, support=r.support,
                guard=expression(patches.graph, r.guard), effect=expression(patches.graph, r.effect))
                for r in patches.rules],
            cuts=bridge.admitted, schema=bridge.cut_schema(),
            exit_conditions=bridge.diagnostics()["exit_conditions"],
            continuations=bridge.diagnostics()["continuations"],
            edges=[asdict(e) for edges in bridge._stage_edges.values() for e in edges],
            passage_credit_keys=len(bridge.passage_credit), segments=len(bridge.memory.segments)))
        if bridge.partition_memory is not None:
            report["rounds"][-1]["partition_memory"] = bridge.partition_memory.report
        if bridge.rule_memory is not None:
            report["rounds"][-1]["rule_memory"] = bridge.rule_memory.report
        if joint:
            report["rounds"][-1].update(usage=dict(usage), examples=dict(examples),
                                        fast_updates=[system.value.fast_steps, system.value.fast_risk_steps],
                                        bridge_goals=len(advisor._goal_syms),
                                        transfer_pool=sum(map(len, bridge.transfer.pools.values())))
        save()
    assert len(tree.frames) == config.rounds * config.steps_per_round
    tree.save(out / "memory.json")
    gates.clear()
    usage.clear()
    examples.clear()
    world = 2_000_000 + seed * 1000 + test_index
    counts = len(tree.frames), bridge.settlements, len(report["settlements"])
    metrics = system.evaluate(worlds=worlds, seed_base=world, details=True)
    assert counts == (len(tree.frames), bridge.settlements, len(report["settlements"]))
    report["evaluation"] = dict(world=world, metrics=metrics, gates=dict(gates), history=evaluation)
    if joint:
        report["evaluation"].update(usage=dict(usage), examples=dict(examples))
    save()
    # The frozen second pass is diagnostic only. No branches enter the learner.
    if any(c["evaluation"] for c in report["changes"]):
        evaluation = []
        gates.clear()
        system.planner.stage_bonus_weight = 0.
        local = system.evaluate(worlds=worlds, seed_base=world, details=True)
        assert counts == (len(tree.frames), bridge.settlements, len(report["settlements"]))
        report["without_bonus"] = dict(metrics=local, history=evaluation)
        save()
    if joint:
        evaluation = []
        system.planner.stage_bonus_weight = .05
        system.planner.virtual_bridge_weight = 0.
        local = system.evaluate(worlds=worlds, seed_base=world, details=True)
        assert counts == (len(tree.frames), bridge.settlements, len(report["settlements"]))
        report["without_virtual"] = dict(metrics=local, history=evaluation)
        save()
    return task, metrics["mean_steps"]


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        for result in pool.map(run, [("cartpole_lag2", 2, 0), ("pendulum", 2, 0), ("flappy", 1, 5)]):
            print(result, flush=True)
