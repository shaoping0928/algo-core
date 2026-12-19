"""Compare offline passage-credit revalidation with live predicate semantics.

Run with python -m probes.joint_p0_credit_check. The inputs are synthetic.
Only fixture assumptions are asserted. All measurements are printed as JSON.
"""
from dataclasses import asdict, replace
import json

import numpy as np

from core.arch.concepts import ConceptGraph
from core.arch.conditional_transition import ConditionalTransition
from core.arch.stage_bridge import PassageCredit, StageBridge, StageMacroEdge
from core.arch.stage_memory import build_passage_memory
from core.arch.stage_values import ArrivalValue
from core.arch.types import Signal, Transition


def fixture(case):
    b = StageBridge(demand_review=True, split_credit=True, min_support=3)
    b._obs_dim = b._condition_width = 2
    b._ext_dim = 4
    b._lead_proj = np.eye(2)
    b._medians = np.zeros(4)
    b._jump_thresholds = np.full(2, .5)
    b.admitted = {"jump_0": 1., "done": 1.}
    condition = None
    if case == "shared_column":
        # As in a jump fit, online conditions append concepts to raw inputs.
        # Stored step readings append the projection at the same offset.
        graph = ConceptGraph()
        graph.roots = [graph.add("abs", graph.add("input", value=1))]
        b._shared = graph
        condition = ConditionalTransition(2, True, False, .25, 1., 0., .2, 4)
    edge = StageMacroEdge("start", "jump_0", 2 if condition else 0, .25, True,
                          3., .5, 4, source_support=8, safe_support=4,
                          arrival=ArrivalValue(4, 3., 3.), pre_exit=bool(condition),
                          condition=condition)
    b._stage_edges["start"] = [edge]
    old = b._route("start", "jump_0", 0, True, False, .20)
    new = b._route("start", "jump_0", edge.factor_id, True, False, .25,
                   edge.pre_exit, condition)
    if case == "failed_attempt":
        b.passage_credit[old] = PassageCredit(8, 2, 2)
        b.passage_credit[new] = PassageCredit(1, 0, 0)
    else:
        b.passage_credit[old] = PassageCredit(4, 4, 4)

    # Four passages reach the named cut, four end without reaching it.
    positive = {"failed_attempt": (.4, .4, 1.1), "shared_column": (0., .4, 1.1),
                "arrival_only": (0., .1, .8)}[case]
    grouped = {}
    for i in range(8):
        xs = positive if i < 4 else (0., 0.)
        states = [np.array([x, 0.]) for x in xs]
        grouped[i] = [Transition(x, 0, y, Signal(), i, t)
                      for t, (x, y) in enumerate(zip(states, states[1:]))]
        grouped[i].append(Transition(states[-1], 0, states[-1], Signal(done=True),
                                     i, len(states)-1))
    ids = tuple(range(b._ext_dim))
    trajectories = b._build_trajectories(grouped, ids)
    b.memory = build_passage_memory(trajectories, b.admitted, ids)
    return b, edge, old, new, trajectories, grouped


def probe(case):
    b, edge, old, new, trajectories, grouped = fixture(case)
    arrivals = [seg for seg in b.memory.segments
                if seg.source == "start" and seg.key_signal == edge.dst_stage]
    assert len(arrivals) == 4
    passage = arrivals[0]
    rows = grouped[passage.trajectory_index][:passage.stop]
    assert rows[-1].obs[1] == 0 and rows[-1].next_obs[0] - rows[-1].obs[0] > .5
    states = np.stack([r.obs for r in rows] + [rows[-1].next_obs])
    matches = b.test_demand(edge, states)
    terms = edge.condition.terms if edge.condition else ((0, True, False, .25),)
    replay = b._segment_hit(passage, trajectories, terms, pre_exit=edge.pre_exit)
    eligible = bool(b._entry_edges("start", rows[0].obs))
    # Independent live cursor, with a fixed two-step prediction sequence.
    # Never feed the measured outcomes into the forecasts or migrate this credit.
    live, _, _, key, _, _ = fixture(case)
    live.passage_credit.clear()
    live.begin_episode(rows[0].obs)
    for r, prediction in zip(rows, (.1, .8)):
        live.record_decision(r.obs, r.action, {r.action: np.array([prediction, 0.])})
        live.observe_step(r.obs, r.next_obs, r.signal, r.signal.done, action=r.action)
    live_credit = live.passage_credit.get(key, PassageCredit())

    def evidence(key):
        item = b.passage_credit.get(key, PassageCredit())
        return dict(**asdict(item), weight=item.weight(edge.success_prob, b.min_factor_support))

    before = evidence(new)
    initial = b.passage_credit.copy()
    b._revalidate_credit(trajectories)
    b.begin_episode(np.array([0., 0.]))
    # A separate candidate under a changed partition sees no validation
    # labels at proposal time. Repeat this pattern at fresh episode IDs.
    review, _, _, _, _, _ = fixture(case)
    review._jump_thresholds[0] = .6
    original = review.passage_credit.copy()
    fresh = tuple(replace(t, origin=(8+i, 0)) for i, t in enumerate(trajectories))
    hints = [review._revalidate_credit(batch) for batch in (trajectories, fresh, fresh)]
    return dict(eligible_at_positive_entry=eligible, online_matches=matches.tolist(),
                offline_hit=None if replay is None else bool(replay), live_credit=asdict(live_credit),
                same_schema=old.schema == new.schema, old=evidence(old), new_before=before,
                new_after=evidence(new), transfers=sum(initial.get(k) != v
                                                        for k, v in b.passage_credit.items()),
                price_at_zero=b.demand_price(), cross_partition_hints=hints,
                cross_partition_credit_changed=original != review.passage_credit)


if __name__ == "__main__":
    print(json.dumps({case: probe(case)
                      for case in ("failed_attempt", "shared_column", "arrival_only")}, indent=2))
