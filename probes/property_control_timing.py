"""When does an early improvement in transfer still change a frozen plan?

Train fresh systems to 96 and 160 settled successors in round two, then
compare to the standard four-round audit. Each prefix keeps the first fit
frozen. The local run's fact count determines the cut, never a return.
Evaluate both arms via the ordinary review protocol. Compare treatment
worlds across arms separately from independent, permission-gated returns.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle
from statistics import mean
from unittest.mock import patch

from core.arch.property_library import PropertyLibrary
from probes.rule_retention_audit import FACTORIES, make_system
from probes.rule_upgrade_audit import ROOT


TASK = "RegimePointMass"
PREFIXES = (96, 160)


def train(seed, snapshot, budget=None):
    system = make_system(TASK, seed, 4, 384, review=True, affine=True,
                         properties=snapshot is not None)
    if snapshot is not None:
        system.world.rule_bank.import_properties(PropertyLibrary.restore(snapshot))
    rows = []
    cuts = {}
    for n in range(1, 5):
        system.begin_training_round()
        batch = system.collect_round(steps=budget if n == 2 else None)
        rows.extend(batch)
        if n == 2:
            settled = 0
            for step, row in enumerate(batch, 1):
                if row.info.get("rule_feedback") is not None:
                    settled += 1
                    if settled in PREFIXES:
                        cuts[settled] = step
            if budget is not None:
                break
        system.fit(rows)
    trace = [(r.episode, r.step, int(r.action), tuple(r.obs), tuple(r.next_obs),
              r.info.get("rule_feedback", {}).get("baseline_mse")) for r in rows]
    return system, trace, cuts


def evaluate(system, base):
    bank = system.world.rule_bank
    frozen = pickle.dumps((bank.learners, bank.properties))
    actions = {}
    # The review uses a frozen policy and a separate background bank for
    # same-prefix comparisons. Keep the receiver of each call intact.
    act = type(system.policy).act
    apply = type(bank).apply
    forecasts = {}
    current = None

    def start(world):
        assert world not in actions
        actions[world] = []
        forecasts[world] = []
        return FACTORIES[TASK](world)

    def capture(receiver, inputs, candidates, result, **kwargs):
        # The first batch eligible for rules can be deeper than the root
        # while a new episode's history slots are still empty.
        if receiver is not bank or current is None or current or bank.control.trial_version is None:
            return apply(receiver, inputs, candidates, result, **kwargs)
        current.update(inputs=inputs.tolist(), actions=candidates.tolist(),
                       background=result.tolist())
        apply(receiver, inputs, candidates, result, **kwargs)
        current["forecast"] = result.tolist()

    def record(*args, **kwargs):
        nonlocal current
        world = next(reversed(actions))
        current = {}
        action = act(*args, **kwargs)
        actions[world].append(int(action))
        forecasts[world].append(current)
        current = None
        return action

    with (patch.object(system, "env_factory", start), patch.object(type(system.policy), "act", record),
          patch.object(type(bank), "apply", capture)):
        review = system.review_world_rule_control(seed_base=base, pairs_per_window=8)
        if not review["ledger"]:
            raise ValueError("timing comparison requires active rules in both arms")
        held = system.evaluate(16, base+32, details=True)["world_net_returns"]
    assert frozen == pickle.dumps((bank.learners, bank.properties))
    assert bank.control.allowed() == review["approved"]
    assert len(actions) == 48
    return review, held, actions, forecasts


def summary(pairs):
    return dict(worlds=len(pairs), diverged=sum(bool(p["first_split"]) for p in pairs),
                local=mean(p["local"] for p in pairs),
                property=mean(p["property"] for p in pairs),
                delta=mean(p["property"]-p["local"] for p in pairs))


def compare(seed, point, local, transfer):
    # Keep review and holdout worlds disjoint between checkpoints. R4 uses
    # the same worlds as rule_control_audit, so its ledger can be reproduced.
    base = (200_000_000 if point == "R4" else 894_000_000+point) + seed*1000
    (a, before, x, fx), (b, after, y, fy) = (evaluate(s, base) for s in (local, transfer))
    prefix = local.world.rule_bank.learners[0].clock
    assert prefix == transfer.world.rule_bank.learners[0].clock
    assert point == "R4" or point == prefix

    def pair(world, u, v):
        left, right = x[world], y[world]
        split = next((i for i, (l, r) in enumerate(zip(left, right), 1) if l != r), None)
        if not split:
            assert left == right and u == v
        row = dict(seed=world, local=u, property=v, first_split=split,
                   local_actions=left, property_actions=right)
        if split and fx[world][split-1]:
            l, r = fx[world][split-1], fy[world][split-1]
            for key in ("inputs", "actions", "background"):
                assert l[key] == r[key]
            row["first_eligible_batch_at_split"] = dict(
                inputs=l["inputs"], actions=l["actions"], background=l["background"],
                local=l["forecast"], property=r["forecast"])
        return row

    trials = []
    for u, v in zip(a["ledger"], b["ledger"], strict=True):
        world = u["seed"]
        assert world == v["seed"] and u["role"] == v["role"]
        if u["role"] == "control":
            assert u == v and x[world] == y[world]
        else:
            trials.append(pair(world, u["net_return"], v["net_return"]))
    held = [pair(i, u, v) for i, (u, v) in enumerate(zip(before, after, strict=True), base+32)]
    assert len(trials) == len(held) == 16
    return dict(point=point, clock=prefix, local_review=a, property_review=b,
                treatment=summary(trials), held=summary(held),
                treatment_traces=trials, held_traces=held)


def run(job):
    seed, snapshot = job
    local, trace, cuts = train(seed, None)
    transfer, other, limits = train(seed, snapshot)
    assert trace == other and cuts == limits
    rows = []
    for point in PREFIXES:
        budget = cuts[point]
        left, u, _ = train(seed, None, budget)
        right, v, _ = train(seed, snapshot, budget)
        assert u == v == trace[:384+budget]
        rows.append(compare(seed, point, left, right))
    rows.append(compare(seed, "R4", local, transfer))
    return dict(seed=seed, round_two_steps=cuts, checkpoints=rows)


def summarize(rows):
    totals = {}
    for records in zip(*(r["checkpoints"] for r in rows), strict=True):
        totals[str(records[0]["point"])] = dict(
            models=len(records),
            approved={k: sum(r[k+"_review"]["approved"] for r in records)
                      for k in ("local", "property")},
            vs_background={k: mean(w["mean_gain"] for r in records
                                   for w in r[k+"_review"]["windows"])
                           for k in ("local", "property")},
            **{k: summary([p for r in records for p in r[k+"_traces"]])
               for k in ("treatment", "held")})
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[5101, 5301, 5501, 5701, 5901])
    parser.add_argument("--property-library", type=Path, default=ROOT/"property_transfer_final.json")
    parser.add_argument("--out", type=Path, default=ROOT/"property_control_timing.json")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("each seed must occur once")
    source = json.loads(args.property_library.read_text(encoding="utf8"))
    snapshot = source["source"]["snapshot"] if "source" in source else source
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run, ((seed, snapshot) for seed in args.seeds)))
    report = dict(task=TASK, summary=summarize(results), rows=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")
    print(json.dumps(report["summary"], indent=2))
