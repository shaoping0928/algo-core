"""Small behavioral checks for the current architecture. No task hooks in core."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.arch import (PointMassGoal, SequenceSearchPlanner, Signal, StageBridge, State,
                       SystemConfig, Transition, WindowMemory, build_search_system)
from core.arch.edges import EdgeBank
from core.arch.loop import FailurePreservingReplay
from core.arch.node_circuit import NodeCircuitField
from core.arch.nodes import Node


def coupling():
    result = []
    for ids in ((0, 1), (1, 0)):
        c = NodeCircuitField(2, use_gpu=False)
        nodes = [Node(id=k, name=str(i), kind="observed", start=i, stop=i+1, observed=True)
                 for i, k in enumerate(ids)]
        edges = EdgeBank()
        edges.observe_association(0, 1, amount=99)
        m = c.coupling_matrix(nodes, edges)
        prev = c.advance_batch([[1, 0]], nodes, None)
        result.append(float(c.advance_batch([[0, 0]], nodes, prev, m)[0, 4]))
    return result


def partition(terminal=.1, clock=None):
    b = StageBridge(min_separation=.05 if clock is None else .5, min_support=1,
                    event_horizons=(3,), partition_memory=True)

    def observation(t):
        if clock is None:
            return np.array([terminal if t == 11 else .1*(t % 2)])
        return np.array([.001*(t % 2), clock*t])

    b.fit([Transition(observation(t), 0, observation(t+1), Signal(done=t == 10), ep, t)
           for ep in range(10) for t in range(11)])
    return dict(segments=len(b.memory.segments), admitted=sorted(b.admitted),
                projected_out=b.event_memory.report["trends"][3]["excluded_drift"])


def replay():
    s = build_search_system(PointMassGoal, memory=WindowMemory(1, 2), node_circuit_gpu=False)
    raw = [Transition(np.array([i+1.]), 0, np.array([i+2.]), Signal(pain=float(i == 5), done=i == 5),
                      0, i) for i in range(6)]
    sampled = FailurePreservingReplay(10, failure_fraction=.3, tail_steps=2).update(raw)

    def first(rows):
        enc = s.encode_transitions(rows, observe_regions=False, observe_edges=False)
        return next(x.state.as_array().tolist() for x in enc if x.step == 0)

    return dict(order=[x.step for x in sampled], chronological=first(raw), replay=first(sampled))


def risk():
    world = SimpleNamespace(history_dim=0,
                            predict_batch=lambda states, actions, histories: actions[:, None].astype(float))
    value = SimpleNamespace(predict_batch=lambda states: (states[:, 0], np.zeros(len(states))))
    bridge = SimpleNamespace(demand=SimpleNamespace(stage_signal="s", utility=8., pre_exit=False),
                             stage_bonus=lambda states: 8*states[:, 0], read_only=True)
    result = {}
    for key in ("normal", "stage_tie_break", "stage_veto"):
        policy = SequenceSearchPlanner(horizon=1, step_stride=1, beam_width=2, risk_weight=.01,
                                       sum_pain_weight=0., value_weight=.01, stage_bridge=bridge,
                                       stage_bonus_weight=1., stage_risk_guard=.05,
                                       **({key: True} if key != "normal" else {}))
        plan = policy.plan(State(np.array([0.])), world, value, None, (0, 1), np.zeros(0))
        result[key] = dict(action=plan.first_action, risk=plan.components["max_pain"])
    return result


def switches(wired, fast=False):
    cfg = SystemConfig(steps_per_round=96, horizon=3, rounds=2, stage_wiring=wired,
                       curiosity_weight=0. if fast else .5, decision_noise=0. if fast else .1)
    s = build_search_system(PointMassGoal, cfg, fast_value=fast, fast_risk=fast,
                            node_circuit_gpu=False, n_trees=2, beam_width=4)
    s.begin_training_round()
    data = s.collect_round()
    s.fit(data)
    planner = s._search_planner()
    s.begin_training_round()
    flags = []
    act = s.policy.act

    def choose(*a, **kw):
        flags.append(planner.exploring)
        return act(*a, **kw)

    novelty = planner.novelty_model
    with patch.object(s.policy, "act", choose), patch.object(
            novelty, "score_batch", wraps=novelty.score_batch) as scores:
        data.extend(s.collect_round())
    s.fit(data)
    result = dict(frames=len(data), plans=len(flags), exploring=sum(flags), novelty_calls=scores.call_count)
    if fast:
        result.update(value_updates=s.value.fast_head.updates, risk_updates=s.value.fast_risk_head.updates,
                      value_reads=s.value.fast_residuals, risk_reads=s.value.fast_risk_residuals)
    return result


def check():
    return dict(coupling=coupling(), terminal=[partition(), partition(100.)],
                clock=[partition(clock=k) for k in (0., 1.)], replay=replay(), risk=risk(),
                exploration=[switches(v) for v in (False, True)], fast=switches(False, fast=True),
                tree_enabled=build_search_system(PointMassGoal, stage_search=True, stage_event_horizons=(6,),
                                                 node_circuit_gpu=False).experience_tree is not None)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False, default=lambda x: x.item()))
