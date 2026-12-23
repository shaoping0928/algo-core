"""Trace retirement, reuse and factual shadow forecasts of verified world rules.

The probe observes the ordinary MountainCar run. No score or action computed
here feeds the control policy, proposal queue or the live credit window.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
from math import fsum, hypot
from pathlib import Path
from unittest.mock import patch

from core.arch.residual_search import ResidualRuleSearch, _Fact, _show, _supported_gain
from probes.rule_trajectory_audit import run


def _metrics(rows):
    if not rows:
        return {"n": 0}
    n = len(rows)
    return dict(n=n, start=rows[0]["step"], end=rows[-1]["step"],
                episodes=sorted({r["episode"] for r in rows}),
                wins=sum(r["gain"] > 0 for r in rows),
                selected=sum(r["selected"] for r in rows),
                baseline_mse=fsum(r["baseline_loss"] for r in rows) / n,
                live_mse=fsum(r["live_loss"] for r in rows) / n,
                rule_mse=fsum(r["loss"] for r in rows) / n,
                position_range=[min(r["inputs"][0] for r in rows), max(r["inputs"][0] for r in rows)],
                velocity_range=[min(r["inputs"][1] for r in rows), max(r["inputs"][1] for r in rows)])


def _qualifies(rows, window, confirmations):
    """Ordinary unconditional arithmetic trial, within a single background."""
    if len(rows) != 2 * window or rows[0]["revision"] != rows[-1]["revision"]:
        return False
    gains = [r["gain"] for r in rows]
    increments = [r["increment"] for r in rows]
    return (all(fsum(a[:window]) > 0 and fsum(a[window:]) > 0 for a in (increments, gains))
            and sum((g > 0) - (g < 0) for g in gains) >= confirmations
            and _supported_gain(increments))


def _replay(rows, window, confirmations):
    """One-step substitutions decided from prior observations only.

    Each comparison starts cold at retirement or refit. The strict arm waits
    for two passing windows. Both gated arms pause when either recent margin
    is nonpositive. No live ranking or next input can change in these replays.
    """
    if len({r["revision"] for r in rows}) != 1:
        raise ValueError("one nonempty background required")
    strict = False
    history = []
    arms = {k: [] for k in ("always", "recent", "revalidate")}
    for row in rows:
        recent = history[-window:]
        ready = len(recent) == window and all(
            fsum(r[key] for r in recent) > 0 for key in ("gain", "increment"))
        strict = ready and (strict or _qualifies(history[-2*window:], window, confirmations))
        for name, use in (("always", True), ("recent", ready), ("revalidate", strict)):
            if use:
                arms[name].append(row)
        history.append(row)
    result = {}
    for name, chosen in arms.items():
        starts, ends = [], []
        for row in chosen:
            step = row["step"]
            if not ends or step != ends[-1] + 1:
                starts.append(step)
                ends.append(step)
            else:
                ends[-1] = step
        gain = fsum(r["increment"] for r in chosen)
        result[name] = dict(calls=len(chosen), ranges=list(zip(starts, ends)),
                            wins=sum(r["increment"] > 0 for r in chosen),
                            mse=(fsum(r["live_loss"] for r in rows) - gain) / len(rows))
    return result


class RuleTrace:
    def __init__(self, learner, rule):
        self.learner = learner
        self.rule = rule
        self.key = rule.rule_id, rule.version
        self.term = learner.expressions[rule.rule_id]
        self.born = learner.clock
        self.revision = learner.archive.revision
        self.window = learner.window
        self.rows = []
        self.searches = []
        self.children = []
        self.retired = None
        self.evidence = learner.library.evidence_for(rule.rule_id)
        self.pending = None

    def issue(self):
        m = self.learner
        inputs, baseline, links, _, winner, trials = m.pending
        value = m._evaluate(self.term, _Fact(inputs, baseline, links, None, 0.))
        # While it is live, the unrolled shadow must equal actual macro execution.
        for rule, _, actual_value, _ in trials:
            if rule is self.rule and value != actual_value:
                raise AssertionError("macro and expanded expression disagree")
        self.pending = (m.clock, m.archive.revision, self.rule.status, winner, value)

    def shortlist(self, ordered, planned, best_active):
        m = self.learner
        if self.retired is None:
            return
        rank = next((i for i, item in enumerate(ordered, 1) if item[0] == self.term), None)
        scores = {term: gain for term, gain, _ in ordered}
        self.searches.append(dict(
            step=m.clock, revision=m.archive.revision, rank=rank, active_gain=best_active,
            gain=scores.get(self.term), dormant=self.key in m._dormant,
            recalled=bool(rank and ordered[rank-1][2]),
            other_recall=any(recall and t in planned and t != self.term for t, _, recall in ordered),
            selected=self.term in planned, selected_gains=[scores[t] for t in planned]))

    def _new_children(self):
        m = self.learner
        for rule in m.proposer.proposals:
            if rule.metadata["born"] != m.clock or rule is self.rule:
                continue
            recall = rule.metadata.get("recall", {})
            pinned = any((step.rule_id, step.version) == self.key for step in rule.steps)
            source = recall.get("source") == self.key and "source_target" not in recall
            if not (pinned or source or m.expressions[rule.rule_id] == self.term):
                continue
            record = dict(step=m.clock, revision=m.archive.revision,
                          rule_id=rule.rule_id, term=m.expressions[rule.rule_id],
                          pinned=pinned, recall=recall, trials_by_revision=Counter(),
                          history=[(m.clock, rule.status)])
            self.children.append((rule, record))

    def commit(self):
        m = self.learner
        step, revision, before, winner, value = self.pending
        self.pending = None
        if step + 1 != m.clock or step != self.born + len(self.rows) or revision != m.archive.revision:
            raise AssertionError("missed or mismatched settlement")
        fact = m.history[-1]
        base = m.loss(fact.baseline, fact.actual)
        loss = base if value is None else m.loss(value, fact.actual)
        op = any(o.source == self.key for o in m.operator_bank.operators())
        row = dict(step=m.clock, episode=fact.episode, revision=revision,
                   inputs=tuple(fact.inputs.values()), baseline=fact.baseline, actual=fact.actual,
                   prediction=value, winner=winner, selected=winner == self.rule.rule_id,
                   baseline_loss=base, live_loss=fact.error, loss=loss,
                   gain=base-loss, increment=fact.error-loss, before=before, status=self.rule.status,
                   recent_sum=sum(m.recent.get(self.rule.rule_id, ())),
                   lifetime_mean=self.evidence.mean_gain, in_library=self.rule.rule_id in m.expressions,
                   dormant=self.key in m._dormant, archived=self.term in m.archive.entries,
                   operator=op)
        self.rows.append(row)
        if before == "active" and self.rule.status == "retired":
            self.retired = m.clock
        for child, record in self.children:
            if record["history"][-1][1] == "candidate":
                record["trials_by_revision"][revision] += 1
            if record["history"][-1][1] != child.status:
                record["history"].append((m.clock, child.status))
        self._new_children()

    def report(self):
        w = self.window
        confirmations = self.learner.library.min_confirmations
        if self.retired is None or "verified_step" not in self.rule.metadata:
            raise ValueError("expected a promoted and retired rule")
        exit_row = next(r for r in self.rows if r["step"] == self.retired)
        stages = {name: _metrics([r for r in self.rows if predicate(r)]) for name, predicate in (
            ("candidate", lambda r: r["before"] == "candidate"),
            ("active", lambda r: r["before"] == "active"),
            ("selected", lambda r: r["selected"]),
            ("exit_window", lambda r: self.retired-w < r["step"] <= self.retired))}
        after = {}
        for rev in sorted({r["revision"] for r in self.rows if r["step"] > self.retired}):
            rows = [r for r in self.rows if r["step"] > self.retired and r["revision"] == rev]
            blocks = [_metrics(rows[i:i+w]) for i in range(0, len(rows), w)]
            after[rev] = dict(**_metrics(rows), blocks=blocks,
                              replay=_replay(rows, w, confirmations))
            if len(rows) >= 2*w:
                pair = rows[:2*w]
                inc = [r["increment"] for r in pair]
                delta = fsum(inc) / len(pair)
                after[rev]["first_trial"] = dict(
                    **_metrics(pair), passes=_qualifies(pair, w, confirmations),
                    mean_increment=delta, three_se=3*hypot(*(v-delta for v in inc))/len(pair))
        return dict(
            target=self.learner.target, key=self.key, term=self.term, expression=_show(self.term),
            born=self.born, revision=self.revision, verified=self.rule.metadata["verified_step"],
            retired=self.retired, exit_recent_sum=exit_row["recent_sum"],
            exit_lifetime_mean=exit_row["lifetime_mean"],
            last_dormant=max((r["step"] for r in self.rows if r["dormant"]), default=None),
            last_in_library=max((r["step"] for r in self.rows if r["in_library"]), default=None),
            archived_at_end=self.rows[-1]["archived"], became_operator=any(r["operator"] for r in self.rows),
            stages=stages, after=after, searches=self.searches,
            children=[rec for _, rec in self.children], trace=self.rows)


class RetirementAudit:
    """Follow one actual issue rank per coordinate, without using future results."""
    def __init__(self, birth_round=2, birth_step=192, issue_rank=2, targets=(0, 1)):
        self.birth_round, self.birth_step = birth_round, birth_step
        self.rank, self.targets = issue_rank, targets
        self.traces = {}

    @contextmanager
    def observe(self, bank, round_number):
        apply, settle, search = bank.apply, bank.settle, ResidualRuleSearch._search

        def predict(*args, **kwargs):
            apply(*args, **kwargs)
            if kwargs.get("learn"):
                for trace in self.traces.values():
                    trace.issue()

        def commit(*args, **kwargs):
            result = settle(*args, **kwargs)
            for trace in self.traces.values():
                trace.commit()
            if round_number == self.birth_round and bank.learners[0].clock == self.birth_step:
                for target in self.targets:
                    m = bank.learners[target]
                    cohort = [r for r in m.proposer.proposals if r.metadata["born"] == m.clock]
                    self.traces[target] = RuleTrace(m, cohort[self.rank-1])
            return result

        def discover(learner, shared=None, **kwargs):
            trace = self.traces.get(learner.target)
            if trace and trace.learner is learner:
                return search(learner, shared, on_shortlist=trace.shortlist, **kwargs)
            return search(learner, shared, **kwargs)

        with (patch.object(bank, "apply", predict), patch.object(bank, "settle", commit),
              patch.object(ResidualRuleSearch, "_search", discover)):
            yield

    def collect_round(self, system, round_number):
        with self.observe(system.world.rule_bank, round_number):
            return system.collect_round()


def audit(reference=None):
    monitor = RetirementAudit()
    original = run("MountainCar", 22103, transition_operators=True, shadow_audit=monitor)
    if reference is not None:
        control = json.loads((reference / "control22103.json").read_text(encoding="utf8"))
        if original != next(r for r in control if r["task"] == "MountainCar"):
            raise AssertionError("control checkpoints changed")
        rejected = json.loads((reference / "rejections.json").read_text(encoding="utf8"))
        trials = next(s for s in rejected if s["seed"] == 22103)["trials"]
        actual = {k: json.loads(json.dumps(t.term)) for k, t in monitor.traces.items()}
        if set(actual) != {t["target"] for t in trials} or any(
                actual[r["target"]] != r["selected"][1] for r in trials):
            raise AssertionError("tracked the wrong candidate")
    return dict(seed=22103, matched_reference=reference is not None,
                traces=[t.report() for t in monitor.traces.values()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="directory with control22103.json and rejections.json")
    parser.add_argument("--output", type=Path, default=Path("results/transition_operators/retirement22103.json"))
    args = parser.parse_args()
    result = audit(args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    for trace in result["traces"]:
        print(trace["target"], trace["key"], "active", trace["verified"], "retired", trace["retired"])
        for rev, row in trace["after"].items():
            print("revision", rev, row["n"], row["replay"])


if __name__ == "__main__":
    main()
