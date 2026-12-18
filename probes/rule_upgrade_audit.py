"""Compare two online rule banks on the same factual observations.

Record once on the reference revision with --record, then replay on the
change under test without --record. The reference snapshots include the
issued background forecast and actual action. A replay uses a fresh bank per
seed and updates it exactly once per settled fact. No action is reconsidered.

With --share the comparison arm is a second, coordinate-local bank using
the same code and inputs. Both forecast before either sees the successor.
Use --check-local to verify that arm against an earlier full replay.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import gzip
import json
from math import fsum, isclose
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from core.arch.world_rules import WorldRuleBank
from probes.rule_retention_audit import FACTORIES, make_system, validation


ROOT = Path("results/feedback_integrity/rule_context")
SEEDS = (7101, 7301, 7501, 7701, 7901, 9101, 9301, 9501, 9701, 9901)


def capture(job):
    task, seed, directory = job
    path = directory / f"{task}_{seed}.json.gz"
    if path.exists():
        raise FileExistsError(f"choose a fresh --directory to record a reference: {path}")
    system = make_system(task, seed, 4, 384, review=True, affine=True)
    bank = system.world.rule_bank
    apply, settle = bank.apply, bank.settle
    training, facts, losses, background = [], [], [], []
    seconds = elapsed = 0.

    def issue(*args, **kwargs):
        nonlocal elapsed
        start = perf_counter()
        apply(*args, **kwargs)
        if kwargs.get("learn"):
            elapsed = perf_counter() - start

    def observe(y):
        nonlocal seconds
        x = tuple(bank.learners[0].pending[0].values())
        b = bank.baseline.tolist()
        start = perf_counter()
        feedback = settle(y)
        seconds += elapsed + (perf_counter() - start)
        losses.append(feedback["mse"])
        background.append(feedback["baseline_mse"])
        facts.append(dict(x=x, b=b, y=y.tolist(), version=bank.control.version,
                          old=feedback["selected"]))
        return feedback

    for _ in range(4):
        system.begin_training_round()
        with patch.object(bank, "apply", issue), patch.object(bank, "settle", observe):
            rows = system.collect_round()
        training.extend(rows)
        system.fit(training)
    positions = [row for row in training if "rule_feedback" in row.info]
    for f, row in zip(facts, positions, strict=True):
        f.update(episode=int(row.episode), step=int(row.step))
        assert f["x"][-1] == row.action
    info = dict(task=task, seed=seed, settled=len(facts), dim=len(bank.learners),
                old_mse=fsum(losses)/len(losses), background_mse=fsum(background)/len(background),
                old_seconds=seconds)
    with gzip.open(path, "xt", encoding="utf8", compresslevel=3) as out:
        json.dump(dict(**info, facts=facts), out, allow_nan=False)
    return info


def matching_source(expr, history):
    """A full-precision structural match, not proof of an explicit child call."""
    if not history or not isinstance(expr, tuple):
        return None
    if expr in history:
        return history[expr]
    for arg in expr[1:]:
        source = matching_source(arg, history)
        if source:
            return source
    return None


def trial_roles(bank, history):
    """Read the pre-settlement winner and its executed macro dependencies."""
    finishing, children, matches = [], {}, {}
    for i, learner in enumerate(bank.learners):
        winner, trials = learner.pending[4:]
        for rule, _, _, _ in trials:
            if (rule.status == "candidate" and
                    len(learner.increment.get(rule.rule_id, ())) == 2*learner.window-1):
                finishing.append((i, rule, learner.expressions[rule.rule_id],
                                  learner.increment[rule.rule_id],
                                  learner.branch_gains.get(rule.rule_id, ())))
        if winner is None:
            continue
        event = next(e for e in reversed(learner.session.kernel.episodes)
                     if e.metadata["step"] == learner.clock and e.result.metadata["rule_id"] == winner)
        children[i] = [dict(rule=call.transition_id, version=call.version,
                            recall=learner.library.get_rule(call.transition_id, call.version).metadata.get("recall"))
                       for call in event.result.trace
                       if call.success and call.transition_id.startswith("learned_")]
        matches[i] = matching_source(learner.expressions[winner], history[i])
    return finishing, children, matches


def issue(bank, f):
    while bank.control.version < f["version"]:
        bank.control.version += 1
        bank.refit()
    assert bank.control.version == f["version"] and not bank.control.allowed()
    inputs, actions = np.asarray([f["x"][:-1]]), (f["x"][-1],)
    result = np.asarray([f["b"]])
    start = perf_counter()
    bank.apply(inputs, actions, result, learn=True)
    elapsed = perf_counter() - start
    assert result[0].tolist() == f["b"]
    return elapsed


def cross_target(origin):
    return origin is not None and "source_target" in origin


def differing_offers(local, shared, tick):
    """Local proposals absent in the same round, including later path changes.

    IDs are local to each run. Compare full terms, not display strings or IDs.
    A simultaneous transfer does not establish that it caused a difference.
    """
    def born(learner):
        return {learner.expressions[r.rule_id]: r for r in learner.library.macro_rules()
                if r.metadata["born"] == tick}

    for a, b in zip(local.learners, shared.learners, strict=True):
        if tick % a.interval:
            continue
        baseline, current = born(a), born(b)
        borrowed = [r.rule_id for r in current.values() if cross_target(r.metadata.get("recall"))]
        for expr, rule in baseline.items():
            if expr not in current:
                yield (a.target, rule.rule_id, rule.version), (rule, dict(
                    coord=a.target, rule=rule.rule_id, version=rule.version, born=tick,
                    expression=rule.metadata["expression"], origin=rule.metadata.get("recall"),
                    simultaneous_cross=borrowed))


def audit_transfer(learner, rule, promotions, counts, series=None, margins=()):
    """Qualify local IDs by coordinate, and verify independent timing."""
    origin = rule.metadata["recall"]
    donor = origin["source_target"]
    source = promotions[donor, *origin["source"]]
    assert donor != learner.target
    assert source["step"] == origin["stored_step"] < rule.metadata["born"]
    counts["cross_proposed"] += 1
    counts[f"cross_{donor}_to_{learner.target}"] += 1
    if series is None:
        return dict(coord=learner.target, rule=rule.rule_id, version=rule.version,
                    expression=rule.metadata["expression"], born=rule.metadata["born"],
                    origin=origin, donor=source, result="pending")
    status = validation(learner, rule, series, margins)
    status.pop("specialization")
    assert learner.clock == status["born"] + 2*learner.window
    if origin["revision"] != learner.archive.revision:
        status["failed"].append("refit")
    counts["cross_completed"] += 1
    if rule.status == "active":
        assert not status["failed"]
        counts["cross_promoted"] += 1
    else:
        for failure in status["failed"] or ["cohort"]:
            counts["cross_failed_"+failure] += 1
    return dict(**status, origin=origin, donor=source, completed=learner.clock)


def replay(job, *, share=False):
    task, seed, directory, retrieval = job
    with gzip.open(directory / f"{task}_{seed}.json.gz", "rt", encoding="utf8") as source:
        info = json.load(source)
    facts = info.pop("facts")
    assert (task, seed, len(facts)) == (info["task"], info["seed"], info["settled"])
    options = dict(review=True, fit_baseline=True)
    local = WorldRuleBank(info["dim"], **options) if share else None
    if share:
        options["share"] = True
    bank = WorldRuleBank(info["dim"], **options)
    assert all(l.trials == 3 and l.specialization is None for l in bank.learners)
    # Disable the archive's read paths alone. Retirement, archival, cooling
    # and operator discovery still run on the original clocks and budgets.
    for learner in bank.learners:
        if retrieval == "off":
            learner.archive.compatible = lambda rows, unavailable: ()
        elif retrieval == "restore":
            learner.archive.adaptation = lambda *args, **kwargs: None
    counts, examples, uses = Counter(), {}, set()
    history = [{} for _ in bank.learners]
    losses, background, old_losses = [], [], []
    promotions, transfers, omitted = {}, {}, {}
    local_losses = []
    seconds = local_seconds = 0.
    for tick, f in enumerate(facts, 1):
        if share:
            local_seconds += issue(local, f)
        seconds += issue(bank, f)
        finishing, children, matches = trial_roles(bank, history)
        y = np.asarray(f["y"])
        if share:
            start = perf_counter()
            control = local.settle(y)
            local_seconds += perf_counter() - start
            local_losses.append(control["mse"])
        start = perf_counter()
        feedback = bank.settle(y)
        seconds += perf_counter() - start
        if share:
            assert control["baseline_mse"] == feedback["baseline_mse"]
            omitted.update(differing_offers(local, bank, tick))
        losses.append(feedback["mse"])
        background.append(feedback["baseline_mse"])
        for coordinate, rule, expr, series, margins in finishing:
            counts["completed"] += 1
            counts["promoted"] += rule.status == "active"
            if share:
                key = (coordinate, rule.rule_id, rule.version)
                if rule.status == "active":
                    promotions[key] = dict(step=tick, expression=rule.metadata["expression"])
                if cross_target(rule.metadata.get("recall")):
                    transfers[key] = audit_transfer(bank.learners[coordinate], rule,
                                                    promotions, counts, series, margins)
            if "recall" in rule.metadata:
                counts["recall_completed"] += 1
                counts["recall_promoted"] += rule.status == "active"
                counts["promoted_"+rule.metadata["recall"]["mode"]] += rule.status == "active"
                if rule.status == "active":
                    history[coordinate][expr] = dict(rule=rule.rule_id, version=rule.version,
                                                     promoted=tick, origin=rule.metadata["recall"])

        selected = feedback["selected"]
        assert selected.keys() == children.keys()
        for i, target in enumerate(f["y"]):
            old = control["selected"].get(i, {}) if share else f["old"].get(str(i), {})
            new = selected.get(i, {})
            before = old.get("prediction", f["b"][i])
            after = new.get("prediction", f["b"][i])
            old_loss = (before-target)**2
            old_losses.append(old_loss)
            gain = old_loss - (after-target)**2
            if share and old:
                missing = omitted.get((i, old["rule_id"], old["version"]))
                if missing:
                    entry = missing[1]
                    entry.setdefault("first_use", tick)
                    entry["last_use"] = tick
                    entry["uses"] = entry.get("uses", 0) + 1
                    entry["local_gain"] = entry.get("local_gain", 0.) - gain
            calls = children.get(i, ())
            counts["child_calls"] += len(calls)
            counts["selected"] += bool(new)
            assert not new.get("applied") and not old.get("applied")
            if "recall" in new:
                role = "recall"
                uses.add((i, new["rule_id"], new["version"]))
                origin = new["recall"]
                counts["selected_"+origin["mode"]] += 1
                counts["selected_rebound"] += bool(origin["binding"])
                counts["selected_prior_fit"] += origin["stored_revision"] != origin["revision"]
                counts["changed_vs_background"] += after != f["b"][i]
                counts["recall_base_wins"] += new["gain"] > 0
                counts["recall_base_losses"] += new["gain"] < 0
                counts["recall_base_sum"] += new["gain"]
            elif any(c["recall"] is not None for c in calls):
                role = "recall_child"
            elif matches.get(i):
                role = "matching_syntax"
            else:
                role = "ordinary"
            if share:
                if cross_target(new.get("recall")):
                    role = "cross"
                    entry = transfers[i, new["rule_id"], new["version"]]
                    assert entry["result"] == "active" and entry["completed"] < tick
                    entry.setdefault("first_use", tick)
                    entry["uses"] = entry.get("uses", 0) + 1
                    entry["gain"] = entry.get("gain", 0.) + gain
                    counts["cross_rebound"] += bool(new["recall"]["binding"])
                    counts["cross_changed"] += before != after
                elif any(cross_target(c["recall"]) for c in calls):
                    role = "cross_child"
                elif matches.get(i) and cross_target(matches[i]["origin"]):
                    role = "cross_syntax"
            if new:
                counts[role+"_selected"] += 1
            if gain == 0. and role == "ordinary":
                continue
            outcome = "win" if gain > 0. else "loss" if gain < 0. else "tie"
            key = role+"_"+outcome
            counts[key] += 1
            counts[role+"_sum"] += gain
            if key not in examples or abs(gain) > abs(examples[key]["gain"]):
                examples[key] = dict(tick=tick, episode=f["episode"], step=f["step"],
                                     coordinate=i, inputs=f["x"], baseline=f["b"][i],
                                     actual=target, old=old, new=new, calls=calls, gain=gain,
                                     structural_match=matches.get(i) if role in ("matching_syntax", "cross_syntax") else None)

    assert all(l.clock == len(facts) for l in bank.learners)
    if share:
        assert all(l.clock == len(facts) and l.trials == 3 for l in local.learners)
        info.update(recorded_mse=info["old_mse"], old_mse=fsum(local_losses)/len(facts),
                    old_seconds=local_seconds)
        for learner in bank.learners:
            for rule in learner.library.macro_rules():
                if rule.status == "candidate" and cross_target(rule.metadata.get("recall")):
                    transfers[learner.target, rule.rule_id, rule.version] = audit_transfer(
                        learner, rule, promotions, counts)
        counts["cross_used_versions"] = sum("uses" in t for t in transfers.values())
        info["transfers"] = list(transfers.values())
        counts["local_only_offers"] = len(omitted)
        info["local_only_promotions"] = [
            dict(**entry, promoted=r.metadata["verified_step"]) for r, entry in omitted.values()
            if "verified_step" in r.metadata]
        counts["local_only_promoted"] = len(info["local_only_promotions"])
    assert isclose(fsum(background)/len(facts), info["background_mse"], rel_tol=1e-12)
    assert isclose(fsum(old_losses)/len(old_losses), info["old_mse"], rel_tol=1e-12)
    pending = [r for l in bank.learners for r in l.library.macro_rules() if r.status == "candidate"]
    counts["proposed"] = sum(l.serial for l in bank.learners)
    assert counts["completed"] + len(pending) == counts["proposed"]
    counts["recall_proposed"] = counts["recall_completed"] + sum("recall" in r.metadata for r in pending)
    counts["recall_used_versions"] = len(uses)
    counts["scored"] = sum(l.feedback_count for l in bank.learners)
    mse = fsum(losses)/len(losses)
    gain = info["old_mse"] - mse
    total = fsum(counts[k+"_sum"] for k in ("ordinary", "recall", "recall_child", "matching_syntax",
                                             "cross", "cross_child", "cross_syntax"))
    assert isclose(gain, total/len(old_losses), rel_tol=1e-7, abs_tol=1e-15)
    return dict(**info, mse=mse, gain=gain, seconds=seconds, counts=counts, examples=examples)


def summarize(rows):
    counts = Counter()
    for row in rows:
        counts.update(row["counts"])
    size = sum(row["settled"] for row in rows)
    means = {key: fsum(row[key]*row["settled"] for row in rows)/size
             for key in ("old_mse", "mse", "background_mse", "gain")}
    result = dict(**means, settled=size, counts=counts,
                  old_seconds=fsum(r["old_seconds"] for r in rows),
                  seconds=fsum(r["seconds"] for r in rows),
                  by_seed={r["seed"]: r["gain"] for r in rows})
    if "transfers" in rows[0]:
        cells = sum(r["settled"]*r["dim"] for r in rows)
        result["gain_by_role"] = {role: counts[role+"_sum"]/cells
                                  for role in ("cross", "cross_child", "cross_syntax", "recall",
                                               "recall_child", "matching_syntax", "ordinary")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--tasks", nargs="+", choices=FACTORIES, default=list(FACTORIES))
    parser.add_argument("--directory", type=Path, default=ROOT/"upgrade_base")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--share", action="store_true",
                        help="Replay paired local and cross-coordinate banks on the same stream")
    parser.add_argument("--check-local", type=Path, metavar="LOCAL_REPORT",
                        help="Check each local model against an independent non-sharing report")
    parser.add_argument("--retrieval", choices=("off", "restore", "full"), default="full",
                        help="Isolate archive lookup, with other operators and budgets unchanged")
    parser.add_argument("--check-history", action="store_true",
                        help="Require the old bank and background to reproduce both extra*.json runs")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.share and (args.record or args.retrieval != "full"):
        parser.error("--share compares full retrieval on recorded trajectories")
    if args.check_local and not args.share:
        parser.error("--check-local requires --share")
    if args.out is None:
        args.out = ROOT/("share.json" if args.share else "upgrade.json")
    if args.record:
        args.directory.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        inputs = (args.tasks, args.seeds, [args.directory])
        if args.record:
            runs = list(pool.map(capture, product(*inputs)))
        else:
            runs = list(pool.map(partial(replay, share=args.share), product(*inputs, [args.retrieval])))
    if args.check_local:
        prior = json.loads(args.check_local.read_text(encoding="utf8"))
        assert prior["retrieval"] == "full" and not prior.get("share")
        reference = {(r["task"], r["seed"]): r for r in prior["rows"]}
        for r in runs:
            old = reference[r["task"], r["seed"]]
            assert all(r[k] == old[k] for k in ("dim", "settled", "background_mse"))
            assert (r["old_mse"], r["recorded_mse"]) == (old["mse"], old["old_mse"])
    if args.check_history:
        history = {(r["task"], r["seed"]): r for name in ("extra.json", "extra_fresh.json")
                   for r in json.loads((ROOT/name).read_text(encoding="utf8"))["rows"]}
        for r in runs:
            prior = history[r["task"], r["seed"]]
            assert (r.get("recorded_mse", r["old_mse"]), r["background_mse"], r["settled"]) == (
                prior["old"]["mse"], prior["background_mse"], prior["settled"])
    if args.record:
        print(len(runs), sum(r["settled"] for r in runs))
    else:
        summary = {t: summarize([r for r in runs if r["task"] == t]) for t in args.tasks}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = dict(retrieval=args.retrieval, summary=summary, rows=runs)
        if args.share:
            report.update(share=True, baseline="local", checked_local=bool(args.check_local))
        args.out.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")
        for name, group in summary.items():
            print(name, group["settled"], group["old_mse"], group["mse"], group["gain"],
                  group["counts"]["cross_selected" if args.share else "recall_selected"],
                  group["old_seconds"], group["seconds"])
