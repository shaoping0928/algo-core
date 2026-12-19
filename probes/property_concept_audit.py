"""Trace live frame/stage concepts through property retrieval in real training.

Run with python -m probes.property_concept_audit. An optional donor report
enables a second arm on seeds distinct from its source. Neither arm grants
control. Stage and frame roots produced by fit are usable in the next round.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.arch import SystemConfig, WindowMemory, build_search_system
from core.arch import property_memory as pm
from core.arch.property_library import PropertyLibrary
from core.arch.rule_budget import MAX_RULE_STEPS, rule_steps
from probes.rule_retention_audit import FACTORIES
from probes.rule_upgrade_audit import ROOT


def snapshot(system):
    bank = system.world.rule_bank
    props = bank.properties
    nodes = system.node_bank.derived_nodes
    stage = system.stage_entry_shadow
    frame = system.world.concepts
    return dict(settled=bank.learners[0].clock, library=props.library.summary(),
                frame_roots=list(frame.roots) if frame else [],
                registered={key: node.origin for key, node in nodes.items()},
                stage_qualified=len(stage.qualified),
                operands=[dict(revision=c.revision, term=c.term, boolean=c.boolean)
                          for c in props.concepts], bindings=len(props.bindings))


def shadow_loss(rows):
    x, b, y = (np.asarray(c) for c in zip(*rows))

    def score(term):
        with np.errstate(all="ignore"):
            return float(np.mean((pm.numeric_values(term, x.T, b) - y)**2))
    return score


def trace_round(system):
    """Pass every production call through unchanged, counting actual visits."""
    props = system.world.rule_bank.properties
    counts, events, official = Counter(), [], []
    shortlist, extensions = props._shortlist, props.library.extensions
    variants, corrections, event = pm._variants, pm._fit_corrections, props._event
    observe = props.observe
    history = {m.target: {} for m in system.world.rule_bank.learners}
    shadow, overflow, sizes = [], [], Counter()

    def capture(learner, actual):
        inputs, baseline, _, prediction, *_ = learner.pending
        history[learner.target][learner.clock + 1] = (
            tuple(inputs.values()), baseline, actual, prediction)
        observe(learner, actual)

    def record(learner, action, **kwargs):
        event(learner, action, **kwargs)
        entry = props.events[-1]
        events.append(entry)
        counts[action] += 1
        if entry["property"]["concept"] is not None:
            counts["concept_" + action] += 1
            if action == "propose":
                rule = learner.library.get_rule(entry["rule_id"])
                official.append(dict(target=learner.target, step=learner.clock,
                                     term=entry["term"], child=rule.metadata["property_child"],
                                     normal=rule.metadata.get("property_null"), rule=entry["rule_id"]))

    def inspect_links(*args, **kwargs):
        links = extensions(*args, **kwargs)
        counts["compatible_links"] += len(links)
        return links

    def measure(link, proposals):
        for term, concept in proposals:
            if concept is not None:
                counts["concept_variants"] += 1
                size = rule_steps(term)
                sizes[size] += 1
                if size <= MAX_RULE_STEPS:
                    counts["within_size"] += 1
                else:
                    overflow.append((term, link.child, size))
            yield term, concept

    def inspect_variants(link, operands):
        counts["matched_links"] += 1
        counts[link.route + "_visits"] += 1
        counts["operand_visits"] += sum(c is not None for _, c in operands)
        yield from measure(link, variants(link, operands))

    def inspect_corrections(link, *args):
        yield from measure(link, corrections(link, *args))

    def inspect(learner, rows, width):
        keys = ("compatible_links", "matched_links", "operand_visits", "within_size")
        before = {k: counts[k] for k in keys}
        overflow.clear()
        result = shortlist(learner, rows, width)
        if overflow:
            score = shadow_loss([(tuple(f.inputs.values()), f.baseline, f.actual) for f in rows])
            # A residual-driven lookup may now start with a child that
            # doesn't beat the background or the issued local forecast.
            floor = min(score("baseline"), np.mean([f.error for f in rows]))
            normal = score(result[0][0]) if result else None
            blocked = set(learner.expressions.values())
            blocked.update(t for expiry, t in learner.seen if expiry > learner.clock)
            candidates = []
            for term, child, size in overflow:
                if term in blocked:
                    continue
                mse, ref = score(term), score(child)
                if mse < ref:
                    counts["over_better_child"] += 1
                    if mse < floor and (normal is None or mse <= normal):
                        counts["over_eligible"] += 1
                        candidates.append(dict(term=term, child=child, size=size, mse=mse,
                                               child_mse=ref, normal_mse=normal))
            if candidates:
                pick = min(candidates, key=lambda r: r["mse"])
                pick.update(target=learner.target, step=learner.clock,
                            normal=result[0][0] if result else None)
                shadow.append(pick)
        counts["searches"] += 1
        if props.concepts and props.concept_width == width:
            counts["with_roots"] += 1
            for k in keys:
                if counts[k] > before[k]:
                    counts["with_" + k] += 1
        return result

    start = snapshot(system)
    with (patch.object(props, "_shortlist", inspect),
          patch.object(props, "observe", capture),
          patch.object(props, "_event", record),
          patch.object(props.library, "extensions", inspect_links),
          patch.object(pm, "_fit_corrections", inspect_corrections),
          patch.object(pm, "_variants", inspect_variants)):
        system.begin_training_round()
        rows = system.collect_round()
    for row in rows:
        for s in row.info.get("rule_feedback", {}).get("selected", {}).values():
            counts["all_selected"] += 1
            if "property" in s:
                counts["property_selected"] += 1
                if s["property"]["concept"] is not None:
                    counts["concept_selected"] += 1
    for pick in shadow + official:
        # A refit ends each round. Only score complete subsequent windows.
        facts = history[pick["target"]]
        step = pick["step"]
        if step+64 not in facts:
            continue
        pick["next"] = []
        for first in (step+1, step+33):
            chunk = [facts[t] for t in range(first, first+32)]
            score = shadow_loss([r[:3] for r in chunk])
            item = {k: score(pick[k]) for k in ("term", "child", "normal") if pick[k]}
            item.update(baseline=score("baseline"),
                        incumbent=float(np.mean([(r[2]-r[3])**2 for r in chunk])))
            pick["next"].append(item)
    return rows, dict(start=start, counts=counts, events=events, sizes=sizes,
                      shadow=shadow, official=official)


def run(job):
    name, seed, rounds, donor = job
    factory = FACTORIES[name]
    cfg = SystemConfig(steps_per_round=384, rounds=rounds, max_episode_steps=60,
                       horizon=3, epsilon=.4, max_history=2, seed=seed, experience_tree=True)
    system = build_search_system(
        factory, cfg, memory=WindowMemory(factory(seed).obs_dim, 2), node_circuit_gpu=False,
        n_trees=4, min_leaf=2, step_stride=1, beam_width=6, ensemble_rounds=1,
        residual_rules=True, world_rule_review=True, world_rule_affine=True,
        world_rule_sharing=True, world_rule_properties=True,
        stage_search=True, concept_growth=True, shared_concept_slots=12)
    bank = system.world.rule_bank
    if donor is not None:
        bank.import_properties(PropertyLibrary.restore(donor))
    total, training, logs = Counter(), [], []
    for i in range(rounds):
        rows, log = trace_round(system)
        training.extend(rows)
        system.fit(training)
        assert not bank.control.allowed()
        frame = system.experience_tree.concept_rounds[-1]
        stage = system.stage_entry_shadow.report
        log.update(round=i+1, frames=len(rows), after_fit=snapshot(system),
                   frame_baseline=frame["baseline"], frame_candidate=frame["candidate"],
                   stage_proposals=stage.get("proposed"), stage_stop=stage.get("stop"))
        logs.append(log)
        total.update(log["counts"])
    return dict(task=name, seed=seed, imported=donor is not None, counts=total, rounds=logs)


def summarize(rows):
    """Discovery comparisons do not grant credit or simulate a promotion."""
    counts = sum((Counter(r["counts"]) for r in rows), Counter())
    picks = [p for r in rows for log in r["rounds"] for p in log["shadow"]]
    paired = [p for p in picks if p["normal"] is not None]
    complete = [p["next"] for p in picks if "next" in p]
    better = {k: sum(all(i["term"] < i[k] for i in pair) for pair in complete)
              for k in ("baseline", "incumbent", "child")}
    joint = sum(all(i["term"] < min(i["baseline"], i["incumbent"]) and
                    i["term"] <= i["child"] for i in pair) and
                any(i["term"] < i["child"] for i in pair) for pair in complete)
    return dict(models=len(rows), counts=counts, shadow_picks=len(picks), paired=len(paired),
                strict=sum(p["mse"] < p["normal_mse"] for p in paired),
                complete=len(complete), better_both=better, joint_mse=joint)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--tasks", nargs="+", choices=FACTORIES, default=list(FACTORIES))
    p.add_argument("--seeds", type=int, nargs="+", default=[7301])
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--property-library", type=Path)
    p.add_argument("--out", type=Path, default=ROOT/"property_concepts.json")
    args = p.parse_args()
    source = None
    jobs = list(product(args.tasks, args.seeds, [args.rounds], [None]))
    if args.property_library:
        source = json.loads(args.property_library.read_text(encoding="utf8"))["source"]
        recipients = [s for s in args.seeds if s != source["seed"]]
        if not recipients:
            p.error("provide a recipient seed distinct from the donor")
        jobs.extend(product(args.tasks, recipients, [args.rounds], [source["snapshot"]]))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = []
        for row in pool.map(run, jobs):
            print(row["task"], row["seed"], row["imported"], dict(row["counts"]), flush=True)
            rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(source=source, rows=rows, summary=summarize(rows)),
                                    allow_nan=False, indent=2),
                        encoding="utf8")
