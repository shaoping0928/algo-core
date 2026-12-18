"""Compare two online banks on the same issued predictions and factual labels.

Only the specialization bank belongs to the collection system. Control review
is enabled but never invoked, so neither bank can steer the trajectory.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from math import fsum, isclose
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from core.arch.world_rules import WorldRuleBank
from probes.rule_retention_audit import FACTORIES, make_system, validation


class Trials:
    """Read candidate evidence just before the library recycles the trial."""
    def __init__(self, bank):
        self.bank = bank
        self.counts = Counter()
        self.failures = Counter()
        self.mse = []
        self.seconds = 0.
        self.specialized = []
        self.uses = Counter()

    def observe(self, settle, observed, apply_seconds):
        finishing = []
        for learner in self.bank.learners:
            for rule, *_ in learner.pending[5]:
                series = learner.increment.get(rule.rule_id)
                if series is not None and len(series) == 2*learner.window-1:
                    finishing.append((learner, rule, series, learner.branch_gains.get(rule.rule_id, ())))
        start = perf_counter()
        feedback = settle(observed)
        self.seconds += apply_seconds + (perf_counter() - start)
        self.mse.append(feedback["mse"])
        for args in finishing:
            result = validation(*args)
            self.counts["completed"] += 1
            promoted = result["result"] == "active"
            self.counts["promoted"] += int(promoted)
            if result["specialization"] is not None:
                self.specialized.append(result)
                self.counts["specialized_completed"] += 1
                self.counts["specialized_promoted"] += int(promoted)
                if not promoted:
                    self.failures.update(result["failed"] or ["cohort"])
                self.counts["specialized_both_windows"] += int("windows" not in result["failed"])
        chosen = feedback["selected"]
        self.counts["selected_steps"] += bool(chosen)
        self.counts["selected_coords"] += len(chosen)
        for i, record in chosen.items():
            assert not record["applied"]
            self.uses[i, record["rule_id"], record["version"]] += 1
        return feedback

    def report(self):
        pending = [r for learner in self.bank.learners for r in learner.library.macro_rules()
                   if r.status == "candidate"]
        proposed = sum(l.serial for l in self.bank.learners)
        assert proposed == self.counts["completed"] + len(pending)
        self.counts.update(proposed=proposed, used_versions=len(self.uses),
                           scored=sum(l.feedback_count for l in self.bank.learners),
                           specialized_proposed=self.counts["specialized_completed"]
                           + sum("specialization" in r.metadata for r in pending))
        for t in self.specialized:
            t["uses"] = self.uses[t["coord"], t["rule"], t["version"]]
            self.counts["specialized_used_versions"] += bool(t["uses"])
        return dict(counts=self.counts, failed=self.failures, seconds=self.seconds,
                    mse=fsum(self.mse)/len(self.mse), trials=self.specialized)


def run(job):
    task, seed, extra_trial, ordinary_limit = job
    system = make_system(task, seed, 4, 384, review=True, affine=True, specialize=True)
    bank = system.world.rule_bank
    if not extra_trial:
        for learner in bank.learners:
            learner.trials = 3
            learner.specialization.reserve_trial = False
    dim = len(bank.learners)
    shadow = WorldRuleBank(dim, review=True, fit_baseline=True)
    for learner in shadow.learners:
        learner.trials = ordinary_limit
    new, old = Trials(bank), Trials(shadow)
    apply, settle = bank.apply, bank.settle
    training, baseline, positions = [], [], []
    changes, examples = Counter(), {}
    apply_seconds = 0.

    def issue(*args, **kwargs):
        nonlocal apply_seconds
        start = perf_counter()
        result = apply(*args, **kwargs)
        if kwargs.get("learn"):
            apply_seconds = perf_counter() - start
        return result

    def compare(observed):
        # Reconstruct the old bank's issue from the pre-action snapshot only.
        # Terminal cancellations never advance either bank's factual clock.
        x = tuple(bank.learners[0].pending[0].values())
        inputs, actions = np.asarray([x[:-1]]), (x[-1],)
        b = bank.baseline.copy()
        old_prediction = b[None].copy()
        start = perf_counter()
        shadow.apply(inputs, actions, old_prediction, learn=True)
        old_issue = perf_counter() - start
        assert tuple(shadow.learners[0].pending[0].values()) == x
        prior = old.observe(shadow.settle, observed, old_issue)
        current = new.observe(settle, observed, apply_seconds)
        assert prior["baseline_mse"] == current["baseline_mse"]
        baseline.append(current["baseline_mse"])
        tick = len(baseline)
        for i in sorted(prior["selected"].keys() | current["selected"].keys()):
            a, z = prior["selected"].get(i, {}), current["selected"].get(i, {})
            y = float(observed[i])
            before, after = a.get("prediction", b[i]), z.get("prediction", b[i])
            delta = float((before-y)**2 - (after-y)**2)
            special = "specialization" in z
            role = "direct" if special else "other"
            if special:
                changes["specialized_selected"] += 1
                changes["specialized_changed_base"] += int(after != b[i])
                changes["specialized_vs_base"] += z["gain"]
                changes["specialized_base_wins"] += int(z["gain"] > 0.)
                changes["specialized_base_losses"] += int(z["gain"] < 0.)
            if delta == 0.:
                continue
            kind = role + ("_wins" if delta > 0. else "_losses")
            changes[kind] += 1
            changes[kind+"_sum"] += delta
            if kind not in examples:
                examples[kind] = dict(tick=tick, coord=i, inputs=x, base=float(b[i]), observed=y,
                                      old=a, new=z, gain=delta, fit_version=bank.control.version)
        return current

    for _ in range(4):
        system.begin_training_round()
        with patch.object(bank, "apply", issue), patch.object(bank, "settle", compare):
            rows = system.collect_round()
        training.extend(rows)
        positions.extend((int(r.episode), int(r.step)) for r in rows if "rule_feedback" in r.info)
        assert all(l.clock == len(positions) for l in (*bank.learners, *shadow.learners))
        system.fit(training)
        shadow.refit()
    for entry in examples.values():
        entry["episode"], entry["step"] = positions[entry["tick"]-1]
    before, after = old.report(), new.report()
    delta = fsum(a-z for a, z in zip(old.mse, new.mse, strict=True))/len(positions)
    check = fsum(v for k, v in changes.items() if k.endswith("_sum"))/(dim*len(positions))
    assert isclose(delta, check, rel_tol=1e-7, abs_tol=1e-15)
    return dict(task=task, seed=seed, dim=dim, settled=len(positions), old=before, new=after,
                background_mse=fsum(baseline)/len(baseline), delta=delta,
                changes=changes, examples=examples)


def summarize(group):
    def total(key, arm=None):
        counter = Counter()
        for row in group:
            counter.update((row if arm is None else row[arm])[key])
        return dict(counter)

    size = sum(r["settled"] for r in group)
    cells = sum(r["settled"]*r["dim"] for r in group)
    changes = total("changes")
    result = dict(settled=size, cells=cells, changes=changes, failures=total("failed", "new"),
                  background_mse=fsum(r["background_mse"]*r["settled"] for r in group)/size,
                  delta=fsum(r["delta"]*r["settled"] for r in group)/size,
                  by_seed={r["seed"]: r["delta"] for r in group})
    for role in ("direct", "other"):
        result[role+"_delta"] = fsum(changes.get(role+"_"+k+"_sum", 0.)
                                    for k in ("wins", "losses"))/cells
    for arm in ("old", "new"):
        result[arm] = dict(counts=total("counts", arm),
                           mse=fsum(r[arm]["mse"]*r["settled"] for r in group)/size,
                           seconds=fsum(r[arm]["seconds"] for r in group))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=FACTORIES, default=list(FACTORIES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[7101, 7301, 7501, 7701, 7901])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--extra-trial", action="store_true")
    parser.add_argument("--ordinary-limit", type=int, choices=(3, 4), default=3,
                        help="Trial limit for the ordinary-only comparison bank")
    parser.add_argument("--out", type=Path, default=Path("results/feedback_integrity/rule_context/specialized.json"))
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(run, product(args.tasks, args.seeds, [args.extra_trial],
                                          [args.ordinary_limit])))
    summary = {task: summarize([r for r in runs if r["task"] == task]) for task in args.tasks}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, rows=runs, extra_trial=args.extra_trial,
                                        ordinary_limit=args.ordinary_limit),
                                   allow_nan=False, indent=2),
                        encoding="utf-8")
    print(json.dumps(summary, indent=2))
