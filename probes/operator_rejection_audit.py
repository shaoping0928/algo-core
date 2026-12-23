"""Shadow-validate learned operators that lost local trial slots in MountainCar.

Use the same commands, issued forecasts and future factual targets as the
ordinary run. No rejected proposal is ever installed in the real learner.
"""
import argparse
from contextlib import contextmanager
from math import fsum, hypot, sqrt
import json
from pathlib import Path
from unittest.mock import patch

from core.arch.residual_search import ResidualRuleSearch, _show, _supported_gain
from core.arch.world_rules import WorldRuleBank
from probes.rule_trajectory_audit import run


def _mean(values):
    return fsum(values) / len(values)


def _remaining_support_bound(increments, total):
    """Upper bound on final mean / SE when the observed sum is nonpositive.

    For a positive final sum S, the m missing terms must sum to at least
    S. Their squared sum is at least S²/m. Centering all n terms subtracts
    S²/n, so S / ||increments - mean|| cannot exceed sqrt(m*n/(n-m)).
    This is the SE convention in residual_search._supported_gain.
    """
    n = len(increments)
    if not 0 < n < total or fsum(increments) > 0:
        return None
    return sqrt((total - n) * total / n)


def _metrics(rows):
    if not rows:
        return dict(samples=0)
    return dict(
        samples=len(rows), episodes=sorted({r["episode"] for r in rows}),
        baseline_mse=_mean([r["baseline"] for r in rows]),
        active_mse=_mean([r["active"] for r in rows]),
        candidate_mse=_mean([r["candidate"] for r in rows]),
        selected_mse=[_mean(col) for col in zip(*(r["selected"] for r in rows))],
        gain=_mean([r["gain"] for r in rows]),
        increment=_mean([r["increment"] for r in rows]),
        vs_tail=_mean([r["selected"][-1] - r["candidate"] for r in rows]),
        improved=sum(r["increment"] > 0 for r in rows),
        harmed=sum(r["increment"] < 0 for r in rows),
        unresolved=sum(not r["resolved"] for r in rows))


class ShadowTrial:
    """A fresh single-candidate learner, scored against the real issued winner."""

    def __init__(self, learner, miss, round_number):
        if (learner.quick_screen or learner.specialization or learner.property_slots
                or learner.opportunity_windows):
            raise ValueError("this audit expects ordinary two-block trials")
        self.target, self.born = learner.target, learner.clock
        self.revision = learner.archive.revision
        self.window = learner.window
        self.rows = []
        self.selected = tuple(miss["selected"])
        self.term = miss["term"]
        actual = {learner.expressions[r.rule_id]: r for r in learner.library.macro_rules()
                  if r.status == "candidate" and r.metadata["born"] == learner.clock}
        if not self.selected or set(self.selected) != set(actual) or self.term in actual:
            raise AssertionError("local shortlist does not match actual formal trials")
        self.cohort = tuple(actual[t] for t in self.selected)
        # Expanded syntax contains the original full-precision coefficients.
        # No copied source evidence, global proposals or future fit parameters.
        self.model = ResidualRuleSearch(
            target=self.target, window=self.window, capacity=1,
            context_selection=learner.context_selection, loss=learner.loss,
            confirmations=learner.library.min_confirmations)
        self.rule = self.model._compile(self.term)
        self.model.expressions[self.rule.rule_id] = self.term
        self.info = dict(
            round=round_number, step=self.born, revision=self.revision, target=self.target,
            term=self.term, expression=_show(self.term), rank=miss["rank"],
            issuance_terms=tuple(learner.ranked_expressions()),
            discovery_gain=miss["gain"], discovery_active_gain=miss["active_gain"],
            selected=self.selected, selected_gains=miss["selected_gains"],
            operators=[dict(source=op.source, source_term=op.term, revision=op.revision,
                            since=op.since, uses=op.uses, mean_gain=op.mean_gain,
                            binding=tuple(zip((k for k, _ in op.slots), args)))
                       for _, (op, args) in miss["operators"]])

    @property
    def complete(self):
        return len(self.rows) == 2 * self.window

    def issue(self, learner):
        if (self.complete or learner.clock != self.born + len(self.rows)
                or learner.archive.revision != self.revision):
            raise AssertionError("shadow trial crossed a factual or model boundary")
        inputs, baseline, links, incumbent, _, trials = learner.pending
        if links:
            raise ValueError("this audit expects world coordinates without memory links")
        issued = {r.rule_id: v for r, _, v, _ in trials}
        self.selected_predictions = [issued[r.rule_id] for r in self.cohort]
        # A terminal or cancelled issue has no outcome and no clock tick.
        self.model.pending = None
        self.model.predict(tuple(inputs.values()), baseline, learn=True)
        x, b, context, _, _, predictions = self.model.pending
        self.model.pending = x, b, context, incumbent, None, predictions

    def settle(self, learner):
        if learner.clock != self.born + len(self.rows) + 1 or learner.archive.revision != self.revision:
            raise AssertionError("missing or cross-revision factual settlement")
        fact = learner.history[-1]
        prepared, scores = self.model._prepare_settlement(fact.actual, env_episode=fact.episode)
        if (prepared.inputs != fact.inputs or prepared.baseline != fact.baseline
                or prepared.error != fact.error):
            raise AssertionError("shadow and issued prediction do not share the same fact")
        score, = scores
        prediction = self.model.pending[-1][0][2]

        def loss(value):
            return self.model.loss(fact.baseline if value is None else value, fact.actual)

        self.rows.append(dict(step=learner.clock, episode=fact.episode,
                              baseline=loss(fact.baseline), active=fact.error,
                              candidate=loss(prediction), selected=list(map(loss, self.selected_predictions)),
                              gain=score.gain, increment=score.increment, resolved=score.resolved))
        # The normal promotion code runs in isolation. No discovery takes place.
        self.model._commit_settlement(prepared, scores)
        if self.complete:
            self.selected_status = [r.status for r in self.cohort]
            if "candidate" in self.selected_status:
                raise AssertionError("the comparable formal trials did not finish")

    def report(self):
        rows = self.rows
        blocks = [_metrics(rows[:self.window]), _metrics(rows[self.window:])]
        result = dict(**self.info, window=self.window, blocks=blocks, online=_metrics(rows),
                      trace=rows, passed=None, selected_status=None, competition=None)
        inc = [r["increment"] for r in rows]
        if not self.complete:
            result["stop"] = "round_end_before_refit"
            result["max_mean_over_se"] = _remaining_support_bound(inc, 2 * self.window)
            return result
        avg = _mean(inc)
        result.update(
            stop="complete", passed=self.rule.status == "active", selected_status=self.selected_status,
            net_hits=sum((r["gain"] > 0) - (r["gain"] < 0) for r in rows),
            min_confirmations=self.model.library.min_confirmations,
            three_se=3 * hypot(*(d - avg for d in inc)) / len(inc),
            supported_gain=_supported_gain(inc))
        # Under an extra slot this one challenger competes against the actual
        # winner. Other rejected proposals never compete against one another.
        if not result["passed"]:
            result["competition"] = "failed_validation"
        elif "active" not in self.selected_status:
            result["competition"] = "wins"
        else:
            i = self.selected_status.index("active")
            winner = _mean([r["active"] - r["selected"][i] for r in rows])
            result["competition"] = "wins" if avg > winner else "tie" if avg == winner else "loses"
        return result


class RejectionAudit:
    def __init__(self, worlds=16):
        self.worlds = worlds
        self.records = []

    @contextmanager
    def observe(self, bank, round_number, trials):
        """Instrument training only. Frozen evaluation cannot open any trial."""
        search = ResidualRuleSearch._search
        apply, settle = WorldRuleBank.apply, WorldRuleBank.settle

        def discover(learner, shared=None, **kwargs):
            if learner not in bank.learners:
                return search(learner, shared, **kwargs)
            misses = []
            search(learner, shared, on_budget_miss=lambda **miss: misses.append(miss), **kwargs)
            for miss in sorted(misses, key=lambda m: m["rank"]):
                trials.append(ShadowTrial(learner, miss, round_number))

        def issue(owner, inputs, actions, result, *, learn=False):
            apply(owner, inputs, actions, result, learn=learn)
            if owner is bank and learn:
                for trial in trials:
                    if not trial.complete:
                        trial.issue(bank.learners[trial.target])

        def commit(owner, observed, **kwargs):
            pending = [t for t in trials if not t.complete] if owner is bank else []
            result = settle(owner, observed, **kwargs)
            for trial in pending:  # exclude proposals born on this settlement
                trial.settle(bank.learners[trial.target])
            return result

        with (patch.object(ResidualRuleSearch, "_search", discover),
              patch.object(WorldRuleBank, "apply", issue),
              patch.object(WorldRuleBank, "settle", commit)):
            yield

    def collect_round(self, system, round_number):
        trials = []
        with self.observe(system.world.rule_bank, round_number, trials):
            batch = system.collect_round()
        reports = [trial.report() for trial in trials]
        if reports and self.worlds:
            from probes.operator_shadow_holdout import evaluate_holdout
            base = 30_000_000 + system.config.seed * 1000 + round_number * 100
            results = evaluate_holdout(system, reports, worlds=self.worlds, base=base)
            for report, held in zip(reports, results, strict=True):
                report["holdout"] = held
        self.records.extend(reports)
        return batch


def audit_seed(seed, worlds=16, reference=None):
    audit = RejectionAudit(worlds)
    original = run("MountainCar", seed, transition_operators=True, shadow_audit=audit)
    if reference is not None:
        controls = json.loads(reference.read_text(encoding="utf8"))
        expected = next(r for r in controls if r["task"] == "MountainCar" and r["seed"] == seed)
        if original != expected:
            raise AssertionError("changed checkpoints or mismatched control file")
    count = sum(c["transition_operators"]["stats"].get("local_budget", 0)
                for c in original["checkpoints"])
    if count != len(audit.records):
        raise AssertionError("unaccounted budget misses")
    return dict(seed=seed, matched_control=reference is not None,
                checkpoint_digests=[c["digest"] for c in original["checkpoints"]],
                unique_terms=len({(r["target"], r["revision"], r["term"]) for r in audit.records}),
                trials=audit.records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[22101, 22102, 22103])
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--controls", type=Path, help="directory with control<seed>.json reports")
    parser.add_argument("--output", type=Path, default=Path("results/transition_operators/rejections.json"))
    args = parser.parse_args()
    if not 0 <= args.worlds <= 100:
        parser.error("choose 0 to skip holdout, or 1 to 100 independent worlds")
    reports = []
    for seed in args.seeds:
        ref = args.controls / f"control{seed}.json" if args.controls else None
        result = audit_seed(seed, args.worlds, ref)
        reports.append(result)
        print(seed, "misses", len(result["trials"]), "unique", result["unique_terms"], flush=True)
        for r in result["trials"]:
            print(r["step"], r["target"], r["rank"], r["online"]["samples"],
                  r["passed"], r["online"].get("increment"), r["online"].get("vs_tail"), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
