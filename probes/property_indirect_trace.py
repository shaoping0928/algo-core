"""Trace one indirect loss through factual validation and later cross-axis use.

The step numbers and coordinates were chosen after observing a discrepancy
in property_concept_gain. These interventions explain that particular run,
not independent evidence for changing a promotion policy. No extra trial is
registered or credited. The learning code and control review are unmodified.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import fsum, hypot
from pathlib import Path
from unittest.mock import patch

from core.arch.property_library import PropertyLibrary
from core.arch.property_memory import PropertyMemory
from core.arch.residual_search import ResidualRuleSearch, _supported_gain
from probes.property_concept_gain import ROOT, train


SEED = 12101
ARMS = ("off", "on", "withhold_readout", "withhold_link", "withhold_term", "withhold_store")


def trial_stats(increments, gains, margin):
    avg = fsum(increments) / len(increments)
    se = hypot(*(x - avg for x in increments)) / len(increments)
    base_avg = fsum(gains) / len(gains)
    base_se = hypot(*(g - base_avg for g in gains)) / len(gains)
    return dict(increment_sums=[fsum(increments[:32]), fsum(increments[32:])],
                gain_sums=[fsum(gains[:32]), fsum(gains[32:])],
                baseline_ratio=base_avg/base_se if base_se else None,
                mean=avg, se=se, ratio=avg/se if se else None,
                supported=_supported_gain(increments), net_hits=margin)


def run(arm):
    enabled = arm in ("on", "withhold_readout")
    commit = ResidualRuleSearch._commit_settlement
    predict = ResidualRuleSearch.predict
    shortlist = PropertyMemory._shortlist
    remember = PropertyLibrary.remember
    checks, snapshots, links, interventions = [], [], [], []
    source = None

    def scoped_predict(learner, *args, **kwargs):
        # Keep the live rule and its actual factual trial. Only disallow it
        # from being the incumbent during this one competing validation block.
        if not (arm == "withhold_readout" and learner.target == 0
                and 704 <= learner.clock < 736 and kwargs.get("learn")):
            return predict(learner, *args, **kwargs)
        rank = learner._rank

        def without_concept(rule):
            if rule.metadata["born"] == 640 and rule.metadata.get("property", {}).get("concept"):
                event = dict(step=learner.clock + 1, rule_id=rule.rule_id)
                if event not in interventions:
                    interventions.append(event)
                return 0., 0, 0.
            return rank(rule)
        with patch.object(learner, "_rank", without_concept):
            return predict(learner, *args, **kwargs)

    def scoped_shortlist(props, learner, rows, width):
        if learner.target != 3 or learner.clock != 992:
            return shortlist(props, learner, rows, width)
        extensions = props.library.extensions

        def inspect(*args, **kwargs):
            keep = []
            pool = tuple(extensions(*args, **kwargs))
            original = next((link.term for link in pool if link.coord == 0
                             and link.stored_step == 736 and link.source == source), None)
            for link in pool:
                relevant = (link.coord == 0 and link.stored_step == 736 and link.source == source)
                links.append(dict(key=link.key, source=link.source, coord=link.coord,
                                  stored=link.stored_step, term=link.term, relevant=relevant))
                if ((arm == "withhold_link" and relevant)
                        or (arm == "withhold_term" and link.term == original)):
                    interventions.append(dict(step=learner.clock, link=link.key))
                else:
                    keep.append(link)
            return tuple(keep)
        with patch.object(props.library, "extensions", inspect):
            return shortlist(props, learner, rows, width)

    def scoped_remember(library, item, coord, dim, width):
        if (arm == "withhold_store" and coord == 0 and item.stored_step == 736
                and item.source == source):
            interventions.append(dict(step=item.stored_step, source=item.source))
            return False
        return remember(library, item, coord, dim, width)

    def inspect_commit(learner, fact, scores):
        nonlocal source
        t = learner.clock + 1
        target = learner.target
        if not ((target == 0 and (640 <= t <= 736 or t == 896))
                or (target == 3 and 993 <= t <= 1090)):
            return commit(learner, fact, scores)
        if target == 0 and 673 <= t <= 736:
            issued = {r.rule_id: v for r, _, v, _ in learner.pending[-1]}
            relevant = [s.rule for s in scores if is_extension(learner, s.rule)]
            if len(relevant) == 1:
                rid = relevant[0].rule_id
                snapshots.append(dict(step=t, actual=fact.actual, baseline=fact.baseline,
                                      incumbent=learner.pending[3], chosen=learner.pending[4],
                                      candidate=issued[rid]))
        finishing = []
        for s in scores:
            rule = s.rule
            if rule.status != "candidate" or t - rule.metadata["born"] != 64:
                continue
            paired = list(learner.increment[rule.rule_id]) + [(s.increment, s.gain)]
            delta, gains = zip(*paired)
            info = dict(target=target, rule_id=rule.rule_id, born=t-64, step=t,
                        term=learner.expressions[rule.rule_id], kind=rule.metadata.get("property"),
                        extension=is_extension(learner, rule), min_hits=learner.library.min_confirmations)
            finishing.append((rule, info, delta, gains))
        result = commit(learner, fact, scores)
        for rule, info, delta, gains in finishing:
            margin = sum((g > 0) - (g < 0) for g in gains)
            info.update(status=rule.status, **trial_stats(delta, gains, margin))
            checks.append(info)
            if info["extension"] and rule.status == "active":
                source = rule.rule_id, rule.version
        return result

    def is_extension(learner, rule):
        term = learner.expressions[rule.rule_id]
        return (learner.target == 0 and rule.metadata["born"] == 672 and "property" not in rule.metadata
                and term[0] == "add" and isinstance(term[-1], tuple)
                and term[-1][0] == "add" and isinstance(term[-1][-1], tuple)
                and term[-1][-1][0] == "mul" and term[-1][-1][-1] == "x5")

    with (patch.object(ResidualRuleSearch, "predict", scoped_predict),
          patch.object(ResidualRuleSearch, "_commit_settlement", inspect_commit),
          patch.object(PropertyLibrary, "remember", scoped_remember),
          patch.object(PropertyMemory, "_shortlist", scoped_shortlist)):
        trace, forecasts, _, _ = train(SEED, enabled)
    digest = sha256()
    positions = [p[:3] for p in trace if p[-1]]
    target_rows = []
    for pos, (state, values, selected) in zip(positions, forecasts, strict=True):
        digest.update(repr((pos, state)).encode())
        if pos[0] != 4:
            continue
        step, _, _, _, bg, y = state
        pick = selected.get(3, {})
        target_rows.append(dict(step=step, episode=pos[1], position=pos[2],
                                actual=y[3], baseline=bg[3], prediction=values[3],
                                rule=pick.get("rule_id"), property=pick.get("property")))
    result = dict(facts_hash=digest.hexdigest(), trajectory_hash=sha256(repr(trace).encode()).hexdigest(),
                  checks=checks, interventions=interventions, extension_source=source,
                  discovery_links=links, validation=snapshots,
                  axis3=dict(count=len(target_rows), first=next((r for r in target_rows if r["rule"]), None),
                             sse=fsum((r["prediction"] - r["actual"])**2 for r in target_rows),
                             selected=sum(r["rule"] is not None for r in target_rows)))
    return arm, result, target_rows


def compare(ref, rows):
    changed = []
    for a, b in zip(ref, rows, strict=True):
        assert a["step"] == b["step"] and a["actual"] == b["actual"] and a["baseline"] == b["baseline"]
        if a["prediction"] == b["prediction"]:
            continue
        y = a["actual"]
        loss = (b["prediction"]-y)**2 - (a["prediction"]-y)**2
        changed.append(dict(step=a["step"], actual=y, baseline=a["baseline"],
                            left=a["prediction"], right=b["prediction"],
                            left_rule=a["rule"], right_rule=b["rule"], loss=loss,
                            left_property=a["property"], right_property=b["property"]))
    return dict(changed=len(changed), extra_sse=fsum(r["loss"] for r in changed),
                wins=int(sum(r["loss"] < 0 for r in changed)), losses=int(sum(r["loss"] > 0 for r in changed)),
                first=next(iter(changed), None),
                largest_loss=max(changed, default=None, key=lambda r: r["loss"]))


def summarize(arms, data):
    for key in ("facts_hash", "trajectory_hash"):
        assert len({x[key] for x in arms.values()}) == 1
    off = arms["off"]["validation"]
    out = {}
    for name, result in arms.items():
        rows = result["validation"]
        assert len(rows) == 64
        assert all((a["actual"], a["baseline"], a["candidate"]) ==
                   (b["actual"], b["baseline"], b["candidate"]) for a, b in zip(off, rows))
        trial, = [r for r in result["checks"] if r["extension"]]
        result["incumbents"] = [dict(Counter(r["chosen"] or "baseline" for r in block))
                                for block in (rows[:32], rows[32:])]
        out[name] = dict(status=trial["status"], ratio=trial["ratio"],
                         intervention=len(result["interventions"]),
                         donor_links=sum(r["relevant"] for r in result["discovery_links"]),
                         changed_vs_off=compare(data["off"], data[name]),
                         changed_vs_on=compare(data["on"], data[name]))
    return out


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT/"property_indirect_trace.json")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(run, ARMS))
    arms = {name: result for name, result, _ in runs}
    samples = {name: rows for name, _, rows in runs}
    summary = summarize(arms, samples)
    for name, item in summary.items():
        print(name, item["status"], item["ratio"], item["intervention"], item["donor_links"],
              item["changed_vs_off"]["changed"], item["changed_vs_off"]["extra_sse"],
              item["changed_vs_on"]["changed"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(seed=SEED, summary=summary, arms=arms),
                                   allow_nan=False, indent=2), encoding="utf8")
