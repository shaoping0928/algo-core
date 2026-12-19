"""Follow actual macro-rule trials and concept fits in the six-round control audit.

python -m probes.flappy_rule_lifecycle
All instrumentation observes calls made by the ordinary training loop. No
speculative trajectory, task-specific node, or additional vote is inserted.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np

from core.arch import concepts
from core.arch.residual_search import ResidualRuleSearch, _show
from core.arch.rule_selection import _splits
from core.arch.world import ConnectedWorld
from core.legacy.env.flappy import BIRD_X
from probes.architecture_flow_audit import ROOT, build
from probes.flappy_concept_trace import expression


def key(learner, rule):
    return f"{learner.target}/{rule.rule_id}/{rule.version}"


def guard_support(learner, term):
    """Audit past cutoffs for the same two branches. Never consult later outcomes."""
    if term[0] != "select" or term[1][0] != "le" or not isinstance(term[1][2], float):
        return None
    _, (_, operand, bound), low, high = term
    minimum = max(2, learner.library.min_confirmations // 2)
    past = list(learner.history)
    values = [learner._evaluate(operand, f) for f in past]
    if any(v is None for v in values):
        return None
    cuts = []
    for predicate, mask in _splits(operand, values, minimum):
        scores = []
        for f, use_low in zip(past, mask):
            value = learner._evaluate(low if use_low else high, f)
            if value is None:
                return None
            scores.append(learner.loss(f.baseline, f.actual) - learner.loss(value, f.actual))
        cuts.append(dict(bound=predicate[2], support=int(mask.sum()), selected=predicate[2] == bound,
                         eligible=min(mask.sum(), (~mask).sum()) >= minimum, gain=sum(scores),
                         improvement=sum(g > 0 for g in scores), worsening=sum(g < 0 for g in scores)))
    return dict(window=len(past), minimum=minimum, cuts=cuts)


def define(learner, rule):
    metadata = rule.metadata
    origin = next((k for k in ("property", "recall", "specialization") if k in metadata), "local")
    return dict(target=learner.target, id=rule.rule_id, version=rule.version,
                born=metadata["born"], revision=learner.archive.revision,
                expression=metadata["expression"], term=learner.expressions[rule.rule_id],
                references=[(step.rule_id, step.version) for step in rule.steps
                            if step.rule_id in learner.expressions],
                origin=origin, source=metadata.get(origin), status=rule.status, changes=[],
                trial_gains=[0., 0.], trial_increments=[0., 0.], trials=[0, 0],
                trial_changes=[0, 0], trial_swap_indices=[], uses=0,
                baseline_sse=0., prediction_sse=0., post_retirement=[],
                discovery_guard=guard_support(learner, learner.expressions[rule.rule_id]))


def collect(system, catalog, counters):
    """Keep the status of discarded candidates even after their slot is reused."""
    bank = system.world.rule_bank
    commit, settle, step = ResidualRuleSearch._commit_settlement, type(bank).settle, ConnectedWorld.step
    visits = []

    def environment(env, action):
        # Private geometric labels for this probe only. No changes to the observation.
        world = env.world
        old = world.pipes[0][0]-BIRD_X
        passed = world.passed
        result = step(env, action)
        dx = old - world.speed
        visits.append(dict(inside=abs(dx)<.06, leaving=old>-.06>=dx,
                           swapped=world.passed>passed))
        return result

    def observe(m, fact, scores):
        # Offline score only. Neither the discarded rule nor its validation
        # clock is revived. Stop at the next world-model revision.
        for item in catalog.values():
            if (item["target"] != m.target or item["status"] != "retired"
                    or item["revision"] != m.archive.revision or item["term"][0] != "select"):
                continue
            value = m._evaluate(item["term"], fact)
            if value is not None and value != fact.baseline:
                item["post_retirement"].append(dict(
                    clock=m.clock+1, inputs=fact.inputs, swapped=visits[-1]["swapped"],
                    baseline=fact.baseline, prediction=value, actual=fact.actual,
                    gain=m.loss(fact.baseline, fact.actual)-m.loss(value, fact.actual)))
        for score, (rule, _, prediction, _) in zip(scores, m.pending[-1], strict=True):
            assert rule is score.rule
            if score.rule.status == "candidate":
                item = catalog[key(m, score.rule)]
                half = (m.clock-item["born"]) // m.window
                item["trials"][half] += 1
                item["trial_changes"][half] += int(prediction is not None and prediction != fact.baseline)
                if visits[-1]["swapped"]:
                    item["trial_swap_indices"].append(m.clock+1)
                item["trial_gains"][half] += score.gain
                item["trial_increments"][half] += score.increment
        promotions = commit(m, fact, scores)
        if m.clock % m.interval == 0 and len(m.history) == m.window:
            counters["discovery_checks"] += 1
            counters["above_error_floor"] += int(any(f.error > 1e-15 for f in m.history))
            counters["discovery_due"] += int(m.discovery_due())
        return promotions

    def record(b, y, **kwargs):
        old = [(m, r) for m in b.learners for r in m.library.macro_rules()]
        result = settle(b, y, **kwargs)
        for m, r in old:
            item = catalog[key(m, r)]
            if item["status"] != r.status:
                item["changes"].append(dict(step=m.clock, status=r.status, revision=m.archive.revision,
                                            recent=float(sum(m.recent.get(r.rule_id, ())))))
                item["status"] = r.status
                if r.status == "active" and "verified" not in item:
                    item.update(verified=r.metadata["verified_step"],
                                verified_revision=r.metadata["verified_revision"])
                    counters["promotions"] += 1
                if r.status == "retired":
                    counters["retire_active" if "verified" in item else "reject"] += 1
        for m in b.learners:
            for r in m.library.macro_rules():
                ident = key(m, r)
                if ident not in catalog:
                    catalog[ident] = define(m, r)
                    counters["proposals"] += 1
        return result

    with (patch.object(type(bank), "settle", record),
          patch.object(ResidualRuleSearch, "_commit_settlement", observe),
          patch.object(ConnectedWorld, "step", environment)):
        rows = system.collect_round()
    assert len(visits) == len(rows)
    return rows, visits


def features(s, rows):
    """Capture the actual proposal slate, including expressions rejected as a group."""
    propose = concepts._propose
    slate = []

    def inspect(graph, *args, **kwargs):
        roots = propose(graph, *args, **kwargs)
        slate.extend(dict(revision=k, expression=expression(graph, k)) for k in roots)
        return roots

    with patch.object(concepts, "_propose", inspect):
        s.fit(rows)
    result = s.experience_tree.concept_rounds[-1]
    props = s.world.rule_bank.properties
    shadow = s.stage_entry_shadow
    return dict(slate=slate, baseline=result["baseline"], candidate=result["candidate"],
                frame=list(s.world.concepts.roots) if s.world.concepts else [],
                registered={k: n.origin for k, n in s.node_bank.derived_nodes.items()},
                qualified=sorted(shadow.qualified),
                property_operands=[dict(revision=c.revision, expression=_show(c.term)) for c in props.concepts],
                property_library=props.library.summary(), property_bindings=len(props.bindings))


def run(seed):
    s = build("Flappy", seed, "current")
    cfg, digest, tree, bank = s.config, sha256(), s.experience_tree, s.world.rule_bank
    data, catalog, rounds, winners, encounters = [], {}, [], [], []
    clock = 0
    for i in range(6):
        s.begin_training_round()
        if i:
            s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        tally = Counter()
        rows, visits = collect(s, catalog, tally)
        assert not bank.control.allowed()
        for index, (r, visit) in enumerate(zip(rows, visits, strict=True), len(data)):
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
            feedback = r.info.get("rule_feedback")
            clock += int(bool(feedback))
            if any(visit.values()):
                encounters.append(dict(index=index, episode=r.episode, step=r.step, **visit,
                                       done=r.signal.done, current=r.obs.tolist(), actual=r.next_obs.tolist(),
                                       forecast=tree.frames[index].prediction, settled=bool(feedback), clock=clock,
                                       cut=tree.frames[index].cut,
                                       winners=sorted(feedback["selected"]) if feedback else []))
            tally.update(inside=int(visit["inside"]), inside_terminal=int(visit["inside"] and r.signal.done),
                         cleared=int(visit["leaving"] and not r.signal.done), swaps=int(visit["swapped"]))
            if not feedback:
                continue
            if visit["swapped"]:
                tally.update(swap_settled=1, swap_mse=feedback["baseline_mse"])
            elif visit["inside"]:
                tally.update(inside_settled=1, inside_mse=feedback["baseline_mse"])
            else:
                tally.update(outside_settled=1, outside_mse=feedback["baseline_mse"])
            tally.update(settled=1, selected_frames=int(bool(feedback["selected"])),
                         base_mse=feedback["baseline_mse"], shadow_mse=feedback["mse"])
            for coord, use in feedback["selected"].items():
                ident = f"{coord}/{use['rule_id']}/{use['version']}"
                rule = catalog[ident]
                before, predicted, actual = use["baseline"], use["prediction"], float(r.next_obs[coord])
                a, b = (before-actual)**2, (predicted-actual)**2
                assert np.isclose(a-b, use["gain"], atol=1e-28, rtol=1e-10) and not use["applied"]
                assert tree.frames[index].prediction[coord] == before
                rule["uses"] += 1
                rule["baseline_sse"] += a
                rule["prediction_sse"] += b
                tally.update(selected_coordinates=1, applied=int(use["applied"]),
                             cross_revision=int(i != use["verified_revision"]))
                winners.append(dict(key=ident, index=index, episode=r.episode, step=r.step,
                                    clock=use["issued_step"], action=r.action, revision=i,
                                    current=r.obs.tolist(), history=r.history.tolist(),
                                    actual=actual, baseline=before, prediction=predicted, gain=a-b))
        data.extend(rows)
        assert all(m.clock == clock for m in bank.learners)
        fit = features(s, data)
        rounds.append(dict(round=i+1, digest=digest.hexdigest(), counts=dict(tally), fit=fit,
                           live=[key(m, r) for m in bank.learners for r in m.library.macro_rules()
                                 if r.status == "active"]))
    assert sum(x["counts"].get("proposals", 0) for x in rounds) == sum(m.serial for m in bank.learners)
    reference = ROOT/"flappy_feature_prefixes.json"
    if reference.exists():
        prefix, = [r for r in json.loads(reference.read_text("utf8"))
                   if r["seed"] == seed and r["arm"] == "both"]
        assert prefix["digest"] == digest.hexdigest()
    return dict(seed=seed, rounds=rounds, catalog=catalog, winners=winners, encounters=encounters)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for report in pool.map(run, (18701, 22101)):
            seed = report["seed"]
            print(seed, report["rounds"][-1]["digest"], len(report["catalog"]), len(report["winners"]))
            (ROOT/f"flappy_rule_lifecycle_{seed}.json").write_text(
                json.dumps(report, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()),
                encoding="utf8")
