"""Trace the stage predicates, first-hop prices and real settlements on the main arm.

Run with python -m probes.flappy_stage_sources. The training learner, controller
and environment receive no features or labels from this observer.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np

from probes.architecture_flow_audit import ROOT, build
from probes.stage_target_trace import expression, origin


def predicate(b, item):
    condition = item.condition
    terms = condition.terms if condition else ((item.factor_id, item.above, item.magnitude,
                                                item.threshold),)
    def name(i):
        if i < b._obs_dim:
            return f"x{i}"
        if i < b._condition_width:
            return f"projection[{i-b._obs_dim}]"
        return expression(b._shared, b._shared.roots[i-b._condition_width])

    formula = " and ".join(f"{'abs('+name(i)+')' if mag else name(i)} "
                           f"{'>=' if high else '<='} {bound:.8g}"
                           for i, high, mag, bound in terms)
    return dict(formula=formula, origin=origin(b, condition), pre_exit=item.pre_exit, terms=terms)


def describe(b):
    edges = []
    for src in sorted(set(b._stage_edges) | set(b._continuations)):
        for e in b._entry_edges(src, None):
            edges.append(dict(source=src, target=e.dst_stage, n=e.support,
                              base=e.success_prob, first=b._edge_gain(e, first=True),
                              later=b._edge_gain(e, first=False), **predicate(b, e)))
    return dict(schema=b.cut_schema(), signals=sorted(b.admitted), split=b._regime_pred,
                projection=b._lead_proj, edges=edges, support=b.min_factor_support,
                shared=[expression(b._shared, k) for k in b._shared.roots] if b._shared else [])


def explain(rows, lag):
    """Compare the two best surviving plans and separate event from action credit."""
    conflicts, arrivals = [], []
    entries = Counter()
    for row in rows:
        for item in row.get("entry", ()):
            entries[row["source"], item["formula"], item["already"]] += 1
        event = row.get("settlement")
        if event and event["reason"] == "commit":
            applied = rows[row["index"]-lag]["action"] if row["step"] >= lag else None
            arrivals.append(dict(index=row["index"], step=row["step"],
                                 witness_step=event["witness_step"], observed_step=event["observed_step"],
                                 recorded_action=event["action"], executed_action=applied,
                                 compared=event["contrast"] is not None))
        if "guide" not in row:
            continue
        guide = row["guide"]
        assert guide["local"] == row["local"] and guide["chosen"] == row["action"]
        chosen = guide["branches"][row["local"]]
        alternative, = (br for act, br in guide["branches"].items() if act != row["local"])
        extra = alternative["applied"] - chosen["applied"]
        gap = alternative["local"] - chosen["local"]
        if extra > 1e-10:
            conflicts.append(dict(index=row["index"], extra=extra, gap=gap,
                                  fraction=extra/gap if gap > 0 else None))
    positive = [c for c in conflicts if c["fraction"] is not None]
    return dict(entries=[dict(source=k[0], formula=k[1], already=k[2], n=n)
                         for k, n in entries.items()], arrivals=arrivals,
                more_discount_to_local_loser=len(conflicts),
                median_gap=float(np.median([c["gap"] for c in conflicts])) if conflicts else None,
                median_fraction=float(np.median([c["fraction"] for c in positive])) if positive else None,
                closest=max(positive, key=lambda c: c["fraction"], default=None))


def run(seed):
    s = build("Flappy", seed, "current")
    b, p, cfg = s.stage_bridge, s.planner, s.config
    lag = s.env_factory(seed).lag
    policy = p.score_policy
    assert not (p.stage_action_sink or p.stage_tie_break or p.stage_veto)
    assert p.step_stride == 1 and p.decision_noise == 0.
    score = type(policy).score
    prune = type(p)._prune_indices
    observe = b.observe_step
    steps, fits, routes, training = [], [], {}, []
    digest = sha256()
    layers, guides = [], []
    scored = None
    counts = Counter()

    def scoring(owner, *args, **kwargs):
        nonlocal scored
        result = score(owner, *args, **kwargs)
        if owner is policy:
            scored = (args[5], result[1])
        return result

    def pruning(owner, cost, first_action, actions, **kwargs):
        keep = prune(owner, cost, first_action, actions, **kwargs)
        if owner is not p or b.demand is None:
            return keep
        weighted, local = scored
        if not np.any(weighted):
            layers.append(None)
            return keep
        applied = local - cost
        # Identical frontier, identical tie order. This is an index operation
        # only. The planner itself performs the complete unguided comparison.
        plain = prune(owner, local, first_action, actions, **kwargs)
        discounts = {}
        for a in actions:
            idx = first_action == a
            if idx.any():
                discounts[int(a)] = float(local[idx].min() - cost[idx].min())
        layers.append(dict(depth=len(layers)+1, candidates=len(cost),
                           raw=int(np.count_nonzero(weighted)),
                           priced=int(np.count_nonzero(applied)),
                           max_applied=float(applied.max()), discounts=discounts,
                           changed_survivors=bool(set(plain) != set(keep))))
        return keep

    def step(obs, after, signal, done, **kwargs):
        d = b.demand
        plan = s.policy.last_plan
        action = int(plan.first_action) if plan is not None else kwargs.get("action")
        if plan is not None and "action" in kwargs:
            assert action == kwargs["action"]
        counts.update(frames=1, plans=int(plan is not None), requests=int(d is not None))
        if plan is not None:
            counts["changed"] += int(action != plan.components["local_action"])
        row = dict(index=len(steps), round=len(fits)+1, step=b._step_index, action=action,
                   source=b._current_stage, before=obs, after=after)
        if b._step_index == 0 or b._last_cut_step == b._step_index-1:
            row["entry"] = [dict(dst=e.dst_stage, formula=predicate(b, e)["formula"],
                                 already=bool(b.test_demand(e, obs[None])[0]))
                            for e in b._entry_edges(b._current_stage, None)]
        if d is not None:
            route = b.return_key()
            key = sha256(repr(route).encode()).hexdigest()[:16]
            if key not in routes:
                routes[key] = {**route._asdict(), **predicate(b, d)}
            credit = b.factor_evidence(d)
            held = bool(b.test_demand(d, obs[None])[0])
            row.update(key=key, price=b.demand_price(), weight=b._credit_weight(d),
                       support=credit.support if credit else 0, credit=credit.credit if credit else 0.,
                       confidence=d.confidence, utility=d.utility, held=held,
                       realized=bool(not done and b.test_demand(d, after[None])[0]))
            if plan is not None:
                prices = [x for x in layers if x]
                row.update(local=plan.components["local_action"], bonus=plan.components["stage_bonus"],
                           progress=plan.components.get("stage_progress"), layers=prices)
                counts.update(demand_plans=1, held=int(held), verified=int(row["weight"] > 0.),
                              priced=int(row["price"] > 0.), priced_unmet=int(row["price"] > 0. and not held),
                              frontier_raw=int(bool(prices)), accumulated=int(row["bonus"] > 0.),
                              effective=int(any(x["priced"] for x in prices)),
                              survivor_change=int(any(x["changed_survivors"] for x in prices)),
                              split=int(any(np.ptp(list(x["discounts"].values())) > 1e-10 for x in prices)))
                if guides:
                    assert len(guides) == 1
                    row["guide"] = guides[0]
                    branches = guides[0]["branches"]
                    counts.update(guided=1,
                                  before_lag=int(all(z["earliest"] and z["earliest"] <= lag
                                                     for z in branches.values())),
                                  applied_to_winner=int(branches[action]["applied"] > 0.),
                                  final_split=int(np.ptp([z["applied"] for z in branches.values()]) > 1e-10))
        hits = observe(obs, after, signal, done, **kwargs)
        if b.last_settlement is not None:
            row["settlement"] = b.last_settlement
            counts["outcome_"+b.last_settlement["reason"]] += 1
        row.update(hits=hits, done=done)
        if b.review_proposal is not None:
            row["review"] = predicate(b, b.review_proposal.proposal)["formula"]
        steps.append(row)
        layers.clear()
        guides.clear()
        return hits

    def group(label):
        c = dict(counts)
        for i, r in enumerate(steps):
            if r["step"] == 0:
                counts["episodes"] += 1
            r["episode"] = counts["episodes"]-1
            if label == "train":
                f = s.experience_tree.frames[i]
                assert (r["episode"], r["step"], r["action"]) == (f.episode, f.step, f.action)
                assert np.array_equal(f.before, r["before"])
        c["episodes"] = counts["episodes"]
        return dict(counts=c, steps=list(steps), summary=explain(steps, lag))

    with ExitStack() as context:
        context.enter_context(patch.object(type(policy), "score", scoring))
        context.enter_context(patch.object(type(p), "_prune_indices", pruning))
        context.enter_context(patch.object(p, "stage_action_sink", guides.append))
        context.enter_context(patch.object(b, "observe_step", step))
        for index in range(6):
            s.begin_training_round()
            s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**index)
            rows = s.collect_round()
            for r in rows:
                digest.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
            training.extend(rows)
            s.fit(training)
            fits.append(dict(round=index+1, digest=digest.hexdigest(), **describe(b)))
        train = group("train")
        steps.clear()
        counts.clear()
        held = s.evaluate(24, seed_base=9_300_000+seed, details=True)
        frozen = group("frozen")

    # Independent, pre-existing training and frozen trajectory checks.
    replay = ROOT/"architecture_repair_ablation.json"
    if replay.exists():
        arm, = [r for r in json.loads(replay.read_text("utf8"))
                if r["task"] == "Flappy" and r["seed"] == seed and r["edges"] and r["bootstrap"]]
        assert (held["world_steps"], held["world_net_returns"]) == (arm["steps"], arm["net"])
    audit = ROOT/"architecture_flow_confirmed.json"
    original = json.loads(audit.read_text("utf8")) if audit.exists() else []
    references = [r for r in original if r["task"] == "Flappy" and r["seed"] == seed and r["mode"] == "current"]
    reference = ROOT/f"flappy_rule_reference_{seed}.json"
    if references:
        assert [f["digest"] for f in fits] == [f["digest"] for f in references[0]["rounds"]]
    elif reference.exists():
        assert [f["digest"] for f in fits] == json.loads(reference.read_text("utf8"))
    return dict(seed=seed, fits=fits, routes=routes, train=train, frozen=frozen,
                world_steps=held["world_steps"], review=b.diagnostics()["within_passage_forecasts"],
                training_digest_checked=bool(references or reference.exists()), lag=lag,
                frozen_checked=replay.exists(), scale=policy.value_weight*policy.stage_bonus_weight)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(run, (18701, 22101)))
    for r in result:
        print(r["seed"], r["fits"][-1]["digest"], r["train"]["counts"], r["frozen"]["counts"])
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/"flappy_stage_sources.json").write_text(
        json.dumps(result, allow_nan=False, default=lambda x: x.tolist()), encoding="utf8")
