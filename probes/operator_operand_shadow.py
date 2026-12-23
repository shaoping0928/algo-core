"""Can recently unissued operators supply useful subexpressions?

Pair a copy of the original discovery process with the actual trial cohort.
Never install a new rule in the trained world or read a holdout to select it.
"""
import argparse
from copy import deepcopy
from itertools import islice, zip_longest
import json
from math import isfinite
from pathlib import Path
from unittest.mock import patch

from core.arch import residual_search as search
from core.arch.rule_budget import fits_rule_budget, rule_steps
from probes.operator_rejection_audit import RejectionAudit, ShadowTrial
from probes.rule_trajectory_audit import run


def _extensions(learner, parent):
    """One affine residual or primitive composition with a same-window input."""
    rows = learner.history
    related = learner._related()
    numeric = sorted(rows[0].inputs, key=lambda key: (
        -related.get(key, 0.), sum(learner.loss(row.inputs[key], row.actual) for row in rows)
    ))[:learner.width]
    values = [learner._evaluate(parent, row) for row in rows]
    if any(v is None or not isfinite(v) for v in values):
        return
    residual = [r.actual - v for r, v in zip(rows, values)]
    avg = sum(residual) / len(rows)
    # This is the ordinary search's local affine correction. No new
    # coefficients get fitted after opening the trial.
    for key in numeric:
        xs = [r.inputs[key] for r in rows]
        center = sum(xs) / len(rows)
        variance = sum((x - center)**2 for x in xs)
        if variance <= 1e-15:
            continue
        slope = sum((x-center)*(y-avg) for x, y in zip(xs, residual)) / variance
        intercept = avg - slope * center
        if isfinite(slope) and isfinite(intercept):
            yield ("add", parent, ("add", float(intercept), ("mul", float(slope), key)))
    for key in ("baseline", *numeric):
        for op in ("add", "sub", "mul"):
            yield (op, parent, key)


def _reservoir(learner, missed):
    """A miss remains available for two windows, only on the issuing fit."""
    return tuple(dict.fromkeys(
        trial.term for trial in missed
        if trial.target == learner.target and trial.revision == learner.archive.revision
        and 0 < learner.clock - trial.born <= 2 * learner.window
        and trial.term not in learner.expressions.values()))


def _pool(learner, parents, stats):
    streams = [_extensions(learner, parent) for parent in parents]
    pairs = ((term, parent) for wave in zip_longest(*streams)
             for parent, term in zip(parents, wave) if term is not None)
    result = {}
    for term, parent in islice(pairs, learner.operator_bank.config.proposals):
        stats["attempts"] += 1
        if fits_rule_budget(term, learner.memory_hops):
            result[term] = parent
        else:
            stats["over_budget"] += 1
    return result


def _cohort(learner):
    terms = tuple(learner.expressions[rule.rule_id] for rule in learner.proposer.proposals
                  if rule.status == "candidate" and rule.metadata["born"] == learner.clock)
    gains = tuple(e["discovery_gain"] for e in learner.events
                  if e["step"] == learner.clock and e["action"] == "propose")
    if len(terms) != len(gains):
        raise AssertionError("formal trial history is not aligned")
    return terms, gains


def _fork(learner, parents, stock_search, **kwargs):
    """Run ordinary search, offering additional terms at the arithmetic meeting."""
    replica = deepcopy(learner)
    replica.binding = learner.binding  # external association evidence is read-only
    stock_meet = search.arithmetic_meetings
    stats = dict(target=replica.target, step=replica.clock, parents=parents,
                 attempts=0, over_budget=0, additions=0)
    pool = {}

    def meetings(*args, **kwargs):
        yield from stock_meet(*args, **kwargs)
        pool.update(_pool(replica, parents, stats))
        yield from pool

    with patch.object(search, "arithmetic_meetings", meetings):
        stock_search(replica, **kwargs)
    stats["additions"] = len(pool)
    return _cohort(replica), pool, stats


class OperandAudit:
    def __init__(self):
        self.sites = []
        self.misses = []
        self.reports = []

    def collect_round(self, system, round_number):
        bank = system.world.rule_bank
        live, missed, derived = [], [], []
        stock = search.ResidualRuleSearch._search
        with RejectionAudit(worlds=0).observe(bank, round_number, live):
            observed = search.ResidualRuleSearch._search

            def paired(learner, shared=None, **kwargs):
                if learner not in bank.learners:
                    return observed(learner, shared, **kwargs)
                if shared is not None:
                    raise ValueError("this probe expects independent world coordinates")
                parents = _reservoir(learner, missed)
                if parents:
                    (alternate, alt_gains), pool, stats = _fork(learner, parents, stock, **kwargs)
                start = len(live)
                observed(learner, shared, **kwargs)
                for trial in live[start:]:
                    missed.append(trial)
                    self.misses.append(dict(round=round_number, step=trial.born,
                                            target=trial.target, term=trial.term))
                if not parents:
                    return
                original, gains = _cohort(learner)
                stats.update(round=round_number, original=original, original_gains=gains,
                             alternate=alternate, alternate_gains=alt_gains)
                self.sites.append(stats)
                for rank, (term, gain) in enumerate(zip(alternate, alt_gains), start=1):
                    if term in original or term not in pool:
                        continue
                    # The discovered score is from the previous window. Only
                    # later, real predictions count toward the ordinary gates.
                    rec = dict(term=term, rank=rank, gain=gain, active_gain=None,
                               selected=original, selected_gains=gains, operators=())
                    trial = ShadowTrial(learner, rec, round_number)
                    trial.info.update(operand=pool[term], steps=rule_steps(term))
                    live.append(trial)
                    derived.append(trial)

            with patch.object(search.ResidualRuleSearch, "_search", paired):
                batch = system.collect_round()
        self.reports.extend(t.report() for t in derived)
        return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=22103)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    audit = OperandAudit()
    actual = run("MountainCar", args.seed, transition_operators=True, shadow_audit=audit)
    if args.control:
        ref = next(r for r in json.loads(args.control.read_text(encoding="utf8"))
                   if r["task"] == "MountainCar" and r["seed"] == args.seed)
        if ref != actual:
            raise AssertionError("control run changed")
    summary = dict(missed=len(audit.misses), sites=len(audit.sites),
                   attempts=sum(s["attempts"] for s in audit.sites),
                   over_budget=sum(s["over_budget"] for s in audit.sites),
                   additions=sum(s["additions"] for s in audit.sites),
                   new_trials=len(audit.reports),
                   complete=sum(r["passed"] is not None for r in audit.reports),
                   passed=sum(r["passed"] is True for r in audit.reports))
    print(summary)
    report = dict(seed=args.seed, matched_control=args.control is not None,
                  summary=summary, missed=audit.misses, sites=audit.sites, trials=audit.reports)
    path = args.output or Path(f"results/transition_operators/operand{args.seed}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
