"""Rerun R6 with separate prediction calibration and frozen action reviews."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from statistics import mean, median
from unittest.mock import patch

from probes import joint_quality as joint
from probes.joint_switch_diagnosis import reference

PREVIOUS = joint.ROOT / "joint_p0_review"
OUT = joint.ROOT / "joint_p0_repaired"


def run(job):
    task, seed, arm = job
    options = Namespace(rounds=6, cap=2000, no_associations=False, review_base=15_000_000,
                        test_base=9_300_000, pairs=4, worlds=24, trial=False)
    create, evaluate = joint.build_search_system, joint.evaluate
    history, gates, details = [], [], Counter()

    def build(*args, **kw):
        if arm == "no_risk":
            kw["fast_risk"] = False
        system = create(*args, **kw)
        fit = system.fit
        v, b = system.value, system.stage_bridge
        if v.fast_risk_head is not None:
            update = v.fast_risk_head.update

            def record(features, error):
                gates.append(v.fast_risk_gate_value)
                return update(features, error)

            v.fast_risk_head.update = record

        def trace(rows, **kwargs):
            evidence = dict(gate=v.fast_risk_gate_value, advantage=v.fast_risk_advantage,
                            positive=v.fast_risk_positive_steps)
            result = fit(rows, **kwargs)
            credits = list(b.passage_credit.values())
            history.append(dict(steps=len(gates), open_updates=sum(g > 0 for g in gates),
                                max_gate=max(gates, default=0.), **evidence,
                                refit_gate=v.fast_risk_gate_value,
                                attempts=sum(c.attempts for c in credits), routes=len(credits),
                                revalidations=b.credit_revalidations))
            gates.clear()
            return result

        system.fit = trace
        return system

    def frozen(s, *args, **kw):
        act, b = s.policy.act, s.stage_bridge

        def trace(state, history):
            d = b.demand
            if d is not None:
                details.update(issued=1, guarded=int(b._low_return(d.stage_signal, d.source_stage)),
                               credited=int(b._credit_weight(d) > 0.), priced=int(b.demand_price() > 0.))
            return act(state, history=history)
        with patch.object(s.policy, "act", trace):
            out = evaluate(s, *args, **kw)
        assert details["issued"] == out["counts"]["requests"]
        return out

    with patch.object(joint, "build_search_system", build), patch.object(joint, "evaluate", frozen):
        result = joint.run((task, seed, "full", options))
    old = reference(task, seed, "full")
    assert result["train"][0]["digest"] == old["train"][0]["digest"]
    result.update(variant=arm, risk_and_credit=history, demand_details=details)
    result["settings"]["options"]["fast_risk"] = arm != "no_risk"
    result["settings"]["options"]["fast_risk_control_review"] = arm != "no_risk"
    path = OUT / f"{task}_{seed}_{arm}.json"
    path.write_text(json.dumps(result, default=joint.encode, allow_nan=False, indent=2), encoding="utf8")
    print(path.name, result["evaluation"]["mean_steps"], dict(details), history[-1], flush=True)


def summarize(tasks):
    report = {}
    for task in tasks:
        seeds = [seed+offset for offset in (0, 830000) for t, seed in joint.CASES if t == task]
        scores = {name: [] for name in ("recent", "before", "after", "previous_no_risk")}
        pairs = []
        for seed in seeds:
            models = dict(recent=reference(task, seed, "recent"))
            for name, arm, root in (("after", "full", OUT), ("previous_no_risk", "no_risk", PREVIOUS),
                                    ("before", "full", PREVIOUS)):
                path = root / f"{task}_{seed}_{arm}.json"
                models[name] = json.loads(path.read_text(encoding="utf8"))
                assert models[name]["variant"] == arm and models[name]["seed"] == seed
            assert len({m["train"][0]["digest"] for m in models.values()}) == 1
            for name, model in models.items():
                lengths = model["evaluation"]["world_steps"]
                assert len(lengths) == 24
                scores[name].extend(lengths)
            current = models["after"]
            trace = current["risk_and_credit"]
            assert sum(r["steps"] for r in trace) == 2304
            comparable = models["previous_no_risk"]
            risk = current["reviews"]["review_fast_risk_control"]
            pairs.append(dict(seed=seed, means={name: mean(a[-24:]) for name, a in scores.items()},
                              calibration=risk["calibration"], risk_windows=risk["windows"],
                              open_steps=sum(r["open_updates"] for r in trace),
                              credit=trace[-1], decisions=current["evaluation"]["counts"],
                              demands=current["demand_details"],
                              previous_no_risk_same_rounds=[a["digest"] == b["digest"] for a, b in
                                                   zip(current["train"], comparable["train"])],
                              approved={name: val["approved"] for name, val in current["reviews"].items()}))
        summary = {name: dict(mean=mean(x), median=median(x), longest=max(x),
                              caps=x.count(500 if task == "DelayedCartPole" else 2000))
                   for name, x in scores.items()}
        for name in ("recent", "before", "previous_no_risk"):
            diff = [x-y for x,y in zip(scores["after"], scores[name])]
            summary[name]["after_wtl"] = [sum(d>0 for d in diff), diff.count(0), sum(d<0 for d in diff)]
        totals = {}
        for name in ("decisions", "demands"):
            counts = Counter()
            for row in pairs:
                counts.update(row[name])
            totals[name] = dict(counts)
        report[task] = dict(summary=summary, pairs=pairs, totals=totals)
        print(task, summary)
    (OUT / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=("full", "no_risk"), default=["full"])
    parser.add_argument("--tasks", nargs="+", default=["Flappy", "DelayedCartPole"])
    args = parser.parse_args()
    if args.summarize:
        summarize(args.tasks)
        raise SystemExit
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(task, seed+offset, arm) for arm in args.arms for offset in (0, 830000)
            for task, seed in joint.CASES if task in args.tasks]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run, jobs))
