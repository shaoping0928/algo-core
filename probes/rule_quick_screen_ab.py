"""Matched online rule search runs with ordinary control review kept intact.

Run with --arm off, then --arm on, or --arm both. The --arm merge option
only reads existing arm reports. The last approved policy always acts.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from math import fsum
from time import perf_counter, process_time
from unittest.mock import patch
import gzip
import json

import numpy as np

from core.arch.residual_search import ResidualRuleSearch
from probes.rule_screen_facts import JOBS, ROOT
from probes.stage_guidance_transfer import build_transfer_system


def counts(bank):
    totals = Counter()
    stats = Counter()
    for learner in bank.learners:
        totals.update(proposed=learner.serial, scored=learner.feedback_count)
        screen = getattr(learner, "quick_screen", None)
        if screen is not None:
            stats.update(screen.stats)
    return totals, stats


def pair_scores(rows):
    # Each item holds the actual forecast error, shadow error and paired
    # gain averaged across coordinates of the SAME arrival.
    n = len(rows)
    return dict(n=n, baseline=fsum(a for a, _, _ in rows)/max(n, 1),
                shadow=fsum(b for _, b, _ in rows)/max(n, 1),
                gain=fsum(g for _, _, g in rows)/max(n, 1),
                wins=sum(g > 0 for _, _, g in rows), losses=sum(g < 0 for _, _, g in rows))


def trial_summary(trials):
    """Separate admitted tickets from their subsequent official evidence."""
    groups = {}
    for t in trials:
        for name in ("all", t["source"], f'{t["target"]}/{t["source"]}'):
            c = groups.setdefault(name, Counter())
            c.update(issued=1, trials=t["n"], changed=t["changed"],
                     better=t["wins"], worse=t["losses"],
                     completed=int(t["status"] != "candidate"),
                     promoted=int(t["status"] == "active"),
                     pending=int(t["status"] == "candidate"),
                     inactive_completed=int(t["status"] != "candidate" and not t["changed"]),
                     crossed_refit=int(t["crossed_refit"]))
    return groups


def review_summary(rows):
    result = []
    for j in range(2):
        windows = [r["review"]["windows"][j] for r in rows if r["review"]["windows"]]
        if not windows:
            continue
        result.append(dict(window=j, count=len(windows), complete=sum(w["complete"] for w in windows),
                           mean_gain=fsum(w["mean_gain"] for w in windows)/len(windows),
                           controlled_steps=sum(w["controlled_steps"] for w in windows),
                           interventions=sum(w["intervention_steps"] for w in windows)))
    return result


def screened_uses(rows):
    """Join on exact rule version within a run, including zero-use promotions."""
    selected = Counter()
    for run in rows:
        for key in run.get("tickets", {}):
            if key not in run["rules"]:
                continue
            rule = run["rules"][key]
            selected.update(promoted=1, used=int("n" in rule),
                            positive=int(rule.get("total_gain", 0.) > 0),
                            both_halves_positive=int(min(rule.get("halves", [0.])) > 0),
                            reused=int(rule.get("reused", 0) > 0),
                            reused_positive=int(rule.get("reused_gain", 0.) > 0),
                            frozen_selected=int(key in run["frozen"]["by_rule"]))
    return selected


def frozen(system, seed):
    """Shadow the current ranked rules on factual actions before seeing outcomes."""
    bank, world = system.world.rule_bank, system.world
    clocks = [m.clock for m in bank.learners]
    before = counts(bank)
    forecast = system._feedback_prediction
    step = system.stage_bridge.observe_step
    digest = sha256()
    pending, errors, uses = [], [], Counter()
    dim = len(bank.learners)
    by_rule = {}

    def estimate(state, action, history):
        pred = forecast(state, action, history)
        baseline = pred.as_array()[:dim].copy()
        # No review budget is spent during this readout. The shadow
        # reader has no authority to change the action or state.
        assert not bank.control.allowed()
        inputs = (*map(float, world.concept_inputs(state.as_array()[None])[0]), float(action))
        shadow = baseline.copy()
        keys = {}
        ready = not state.info.get("rule_warmup", 0)
        if ready:
            for i, learner in enumerate(bank.learners):
                trace = {}
                shadow[i] = learner.predict(inputs, float(baseline[i]), trace=trace)
                if trace["winner"] is not None:
                    rule = learner.library.get_rule(trace["winner"])
                    keys[i] = f"{i}/{rule.rule_id}/{rule.version}"
        pending.append((action, baseline, shadow, keys, ready))
        return pred

    def record(obs, after, signal, done, **kwargs):
        assert len(pending) == 1
        action, baseline, shadow, keys, ready = pending.pop()
        digest.update(repr((tuple(obs), action, tuple(after), signal, done)).encode())
        if ready and not (world.drop_terminal and done):
            prior, trial = (after-baseline)**2, (after-shadow)**2
            gain = prior-trial
            errors.append((float(prior.mean()), float(trial.mean()), float(gain.mean())))
            uses.update(selected_frames=int(bool(keys)), selected=len(keys),
                        changed=int(np.count_nonzero(baseline != shadow)))
            for i, key in keys.items():
                by_rule.setdefault(key, []).append(gain[i])
        return step(obs, after, signal, done, **kwargs)

    with (patch.object(system, "_feedback_prediction", estimate),
          patch.object(system.stage_bridge, "observe_step", record)):
        result = system.evaluate(24, seed_base=9_300_000+seed, details=True)
    result.pop("stage_events", None)
    assert not pending and clocks == [m.clock for m in bank.learners] and before == counts(bank)
    return dict(trajectory=digest.hexdigest(), metrics=result, scores=pair_scores(errors), uses=uses,
                by_rule={key: dict(count=len(g), gain=fsum(g)) for key, g in by_rule.items()},
                allowed=bank.control.allowed(), active=[m.active() for m in bank.learners])


def run(job):
    arm, task, seed = job
    options = dict(world_rule_quick_screen=True) if arm == "on" else {}
    system = build_transfer_system(task, seed, "review", stage_value_mode="validated",
                                   stage_event_horizons=(6, 16, 32, 64), **options)
    bank, cfg = system.world.rule_bank, system.config
    assert all((getattr(m, "quick_screen", None) is not None) == (arm == "on")
               for m in bank.learners)
    dim = len(bank.learners)
    all_rows, digest, rounds = [], sha256(), []
    rules, training, totals = {}, [], Counter()
    remember = ResidualRuleSearch._remember
    issue = ResidualRuleSearch._issue_screened
    settle = ResidualRuleSearch._commit_settlement
    tickets = {}
    owners = set(map(id, bank.learners))
    before, _ = counts(bank)

    def watch_issue(learner, ticket, reason):
        previous = learner.serial
        result = issue(learner, ticket, reason)
        if id(learner) in owners and learner.serial > previous:
            rule = learner.library.get_rule(f"learned_{learner.serial}")
            key = f"{learner.target}/{rule.rule_id}/{rule.version}"
            assert key not in tickets and rule.status == "candidate"
            tickets[key] = dict(target=learner.target, source=reason,
                                expression=rule.metadata["expression"], step=learner.clock,
                                revision=learner.quick_screen.revision, n=0, changed=0,
                                wins=0, losses=0, gain=0., status=rule.status, crossed_refit=False)
        return result

    def watch_settle(learner, fact, scores):
        if id(learner) not in owners:
            return settle(learner, fact, scores)
        trials = []
        for score, (rule, _, prediction, _) in zip(scores, learner.pending[-1], strict=True):
            if rule.status != "candidate" or "screen_revision" not in rule.metadata:
                continue
            entry = tickets[f"{learner.target}/{rule.rule_id}/{rule.version}"]
            assert score.rule is rule and learner.clock >= entry["step"]
            entry["n"] += 1
            entry["changed"] += int(prediction is not None and prediction != fact.baseline)
            entry["wins"] += int(score.gain > 0)
            entry["losses"] += int(score.gain < 0)
            entry["gain"] += score.gain
            entry["crossed_refit"] |= learner.quick_screen.revision != entry["revision"]
            trials.append((rule, entry))
        result = settle(learner, fact, scores)
        for rule, entry in trials:
            entry["status"] = rule.status
            if rule.status != "candidate":
                entry["closed"] = learner.clock
        return result

    def promotion(learner, rule, fact):
        remember(learner, rule, fact)
        if any(learner is m for m in bank.learners):
            key = f"{learner.target}/{rule.rule_id}/{rule.version}"
            assert key not in rules
            rules[key] = dict(expression=rule.metadata["expression"], step=learner.clock,
                              revision=learner.archive.revision, uses=[], source=next(
                                  (k for k in ("property", "recall", "specialization")
                                   if k in rule.metadata), "local"))

    for i in range(6):
        markers = len(rules)
        system.begin_training_round()
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        revision = bank.learners[0].archive.revision
        clock = bank.learners[0].clock
        start, cpu = perf_counter(), process_time()
        with ExitStack() as stack:
            stack.enter_context(patch.object(ResidualRuleSearch, "_remember", promotion))
            if arm == "on":
                stack.enter_context(patch.object(ResidualRuleSearch, "_issue_screened", watch_issue))
                stack.enter_context(patch.object(ResidualRuleSearch, "_commit_settlement", watch_settle))
            rows = system.collect_round()
        training.extend(rows)
        system.fit(training)
        seconds, cpu_seconds = perf_counter()-start, process_time()-cpu
        after, screen = counts(bank)
        tally = after-before
        before = after
        tally.update(promotions=len(rules)-markers, frames=len(rows))
        errors = []
        for r in rows:
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
            feedback = r.info.get("rule_feedback")
            if not feedback:
                continue
            selected = feedback["selected"]
            tally.update(selected_frames=int(bool(selected)), selected=len(selected))
            gain = fsum(x["gain"] for x in selected.values())/dim
            errors.append((feedback["baseline_mse"], feedback["mse"], gain))
            for coord, use in selected.items():
                record = rules[f'{coord}/{use["rule_id"]}/{use["version"]}']
                assert record["expression"] == use["expression"] and use["issued_step"] > record["step"]
                record["uses"].append((revision, r.episode, use["gain"]))
                tally.update(applied=int(use["applied"]), changed=int(use["baseline"] != use["prediction"]),
                             reused_revision=int(revision != record["revision"]))
        all_rows.extend(errors)
        totals.update(tally)
        events = {m.target: [row for row in m.quick_screen.events if row[0] > clock]
                  for m in bank.learners if getattr(m, "quick_screen", None) is not None}
        rounds.append(dict(round=i+1, digest=digest.hexdigest(), counts=tally, screen_total=screen,
                           screen_events=events, scores=pair_scores(errors), seconds=seconds, cpu_seconds=cpu_seconds,
                           allowed=bank.control.allowed(), reviewed=bank.control.reviewed_version))
    locked = Counter()
    for item in rules.values():
        uses = item.pop("uses")
        if not uses:
            continue
        repeated = [g for v, _, g in uses if v != item["revision"]]
        half = len(uses)//2
        a, b = (fsum(g for _, _, g in block) for block in (uses[:half], uses[half:]))
        item.update(n=len(uses), episodes=len({e for _, e, _ in uses}), total_gain=a+b,
                    halves=[a, b], reused=len(repeated), reused_gain=fsum(repeated))
        locked.update(used=1, improved=int(a+b > 0), hurt=int(a+b < 0),
                      both_halves_positive=int(min(a, b) > 0), reused=int(bool(repeated)),
                      reused_positive=int(fsum(repeated) > 0))
    reference = ROOT/f"rule_screen_{task}_{seed}.json.gz"
    matches = None
    if reference.exists():
        with gzip.open(reference, "rt", encoding="utf8") as stream:
            blocks = json.load(stream)["blocks"]
        matches = [b["digest"] == r["digest"] for b, r in zip(blocks, rounds, strict=True)]
        if arm == "off":
            assert all(matches)
    start, cpu = perf_counter(), process_time()
    held = frozen(system, seed)
    held.update(seconds=perf_counter()-start, cpu_seconds=process_time()-cpu)
    # Dedicated disjoint worlds exercise the normal permission check.
    # Any successful review also gets a held-out rollout under that permission.
    clocks = [m.clock for m in bank.learners]
    review = system.review_world_rule_control(seed_base=19_000_000+seed, pairs_per_window=8)
    assert bank.control.allowed() == review["approved"]
    deployment = held["metrics"]
    if review["approved"]:
        deployment = system.evaluate(24, seed_base=9_300_000+seed, details=True)
        deployment.pop("stage_events", None)
    assert clocks == [m.clock for m in bank.learners]
    assert all((key in rules) == (ticket["status"] == "active") for key, ticket in tickets.items())
    result = dict(task=task, seed=seed, arm=arm, rounds=rounds, reference_matches=matches,
                  tickets=tickets, trials=trial_summary(tickets.values()),
                  counts=totals, screen=screen, scores=pair_scores(all_rows), rules=rules, locked=locked,
                  seconds=fsum(r["seconds"] for r in rounds), cpu_seconds=fsum(r["cpu_seconds"] for r in rounds),
                  frozen=held, review=review, deployment=deployment)
    print(arm, task, seed, digest.hexdigest()[:10], totals["promotions"], held["metrics"]["mean_net_return"],
          flush=True)
    return result


def aggregate(rows):
    def combined(samples):
        n = sum(s["n"] for s in samples)
        return dict(n=n, **{k: fsum(s[k]*s["n"] for s in samples)/max(n, 1)
                            for k in ("baseline", "shadow", "gain")})
    tests = [r["deployment"] for r in rows]
    windows = [w for r in rows for w in r["review"]["windows"]]
    return dict(counts=sum((Counter(r["counts"]) for r in rows), Counter()),
                trials=trial_summary(t for r in rows for t in r.get("tickets", {}).values()),
                screened_uses=screened_uses(rows),
                windows=review_summary(rows),
                screen=sum((Counter(r["screen"]) for r in rows), Counter()),
                locked=sum((Counter(r["locked"]) for r in rows), Counter()),
                scores=combined([r["scores"] for r in rows]),
                frozen=combined([r["frozen"]["scores"] for r in rows]),
                reviewed=len(windows)//2, approved=sum(r["review"]["approved"] for r in rows),
                interventions=sum(w["intervention_steps"] for w in windows),
                changed_actions=sum(w["controlled_steps"] for w in windows),
                mean_steps=np.mean([m["mean_steps"] for m in tests]),
                mean_net=np.mean([m["mean_net_return"] for m in tests]),
                seconds=fsum(r["seconds"] for r in rows), cpu_seconds=fsum(r["cpu_seconds"] for r in rows))


def save(name, result):
    (ROOT/f"rule_quick_screen_ab{name}.json").write_text(
        json.dumps(result, allow_nan=False, default=lambda x: x.item()), encoding="utf8")


def merge():
    off, on = [json.loads((ROOT/f"rule_quick_screen_ab_{arm}.json").read_text("utf8"))
               for arm in ("off", "on")]
    pairs = []
    for a, b in zip(off, on, strict=True):
        assert (a["task"], a["seed"]) == (b["task"], b["seed"])
        same = all(x["digest"] == y["digest"] for x, y in zip(a["rounds"], b["rounds"], strict=True))
        held = a["frozen"]["trajectory"] == b["frozen"]["trajectory"]
        delta = np.subtract(b["deployment"]["world_net_returns"], a["deployment"]["world_net_returns"])
        pairs.append(dict(task=a["task"], seed=a["seed"], same_training=same, same_frozen=held,
                          review_off=review_summary([a]), review_on=review_summary([b]),
                          training_gain=b["scores"]["gain"]-a["scores"]["gain"] if same else None,
                          frozen_gain=b["frozen"]["scores"]["gain"]-a["frozen"]["scores"]["gain"] if held else None,
                          net_change=delta.mean(), improved=(delta>0).sum(), hurt=(delta<0).sum()))
    tasks = sorted({r["task"] for r in off})
    result = dict(pairs=pairs, tasks={task: {arm: aggregate([r for r in runs if r["task"] == task])
                                              for arm, runs in (("off", off), ("on", on))}
                                      for task in tasks}, off=aggregate(off), on=aggregate(on))
    save("", result)
    for p in pairs:
        print(p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("off", "on", "both", "merge"), default="both")
    parser.add_argument("--jobs", type=int, default=len(JOBS))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.arm != "merge":
        arms = ("off", "on") if args.arm == "both" else (args.arm,)
        for arm in arms:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                result = list(pool.map(run, [(arm, t, s) for t, s in JOBS]))
            save("_"+arm, result)
    if args.arm in ("both", "merge"):
        merge()
