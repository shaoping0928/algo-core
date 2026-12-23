"""Optional observational audits for relative pointer rules, independent of the task."""
from collections import Counter
from dataclasses import asdict

from core.arch.derived_pointer import child_paths, nested_operands as dependencies
from core.arch.rule_demand import same_symbol
from probes.pointer_rejection_audit import PointerRejectionAudit


class PointerVoteAudit:
    """Measure direct and indirect effects on an already authorized ballot.

    Removing a child's consumers does not remove the child's own vote. Each
    intervention is evaluated separately. Overlapping effects are not additive.
    Authority and weights are held fixed, including for duplicated predictions.
    """

    def __init__(self):
        self.positions = 0
        self.effects = {"direct": {}, "indirect": {}}
        self.by_operand_source = {}

    def observe(self, rules, votes, baseline, issued, actual, *, operand_sources=None):
        """Call before settlement, while arbitration weights are still frozen."""
        self.positions += 1
        users, groups = {}, {}
        for vote in votes:
            for child in dependencies(vote.path):
                users.setdefault(child, set()).add(vote.path)
            if operand_sources and vote.path in operand_sources:
                groups.setdefault(operand_sources[vote.path], set()).add(vote.path)

        def compare(table, key, excluded):
            remaining = [v for v in votes if v.path not in excluded]
            other = rules._resolve_votes(remaining, baseline).value
            counts = table.setdefault(key, Counter())
            counts["ballots"] += 1
            if not same_symbol(issued, other):
                counts["changes"] += 1
                gain = int(same_symbol(issued, actual)) - int(same_symbol(other, actual))
                counts["corrections"] += int(gain > 0)
                counts["harms"] += int(gain < 0)
                counts["net_gain"] += gain

        for vote in votes:
            compare(self.effects["direct"], vote.path, {vote.path})
        for child, parents in users.items():
            compare(self.effects["indirect"], child, parents)
        # Remove all voters built from the same operand source at once.
        # Interchangeable voters would hide the effect of removing just one.
        for source, parents in groups.items():
            compare(self.by_operand_source, source, parents)

    def report(self):
        def rows(data):
            return [dict(path=asdict(path), ballots=c["ballots"], changes=c["changes"],
                         corrections=c["corrections"], harms=c["harms"], net_gain=c["net_gain"])
                    for path, c in data.items()]

        by_source = {key: {k: c[k] for k in ("ballots", "changes", "corrections", "harms", "net_gain")}
                     for key, c in self.by_operand_source.items()}
        return dict(positions=self.positions, by_operand_source=by_source,
                    **{k: rows(v) for k, v in self.effects.items()})


class PointerLifecycle:
    """Keep diagnostics outside the learner. Use one instance per training stream."""

    def __init__(self):
        self.rejected = PointerRejectionAudit()
        self.displaced = PointerRejectionAudit()
        self.votes = PointerVoteAudit()
        self.counts = Counter()
        self.examples = {}
        self.parents = set()
        self.verified_parents = set()
        self.children = set()
        self.operand_sources = {}

    def learn(self, ctrl, ctx, baseline, actual):
        trace = {}
        result = ctrl.forecast(ctx, baseline=baseline, learn=True, trace=trace)
        rules = ctrl.rules
        view, _, _, trials = rules.pending
        before = tuple(rules.evidence)
        verified = {p for p in before if rules.verified(p)}
        voters = {v.path for v in trace["votes"]}
        known = {t.path for t in view.known}
        self.rejected.forecast(view, result.value)
        self.displaced.forecast(view, result.value)
        self.votes.observe(rules, trace["votes"], baseline, result.value, actual,
                           operand_sources=self.operand_sources)
        ctrl.observe_result(ctx, actual, prediction=result.value, rule=result.path)
        resident = rules.evidence
        lost = [p for p in view.proposals if p not in resident]
        evicted = [p for p in before if p not in resident]
        self.rejected.settle(actual, (*lost, *evicted), resident)
        self.displaced.settle(actual, view.screen_displaced, resident)
        step = self.votes.positions

        def record(event, path):
            self.counts[event] += 1
            if event not in self.examples:
                self.examples[event] = dict(step=step, path=asdict(path))

        for path in view.proposals:
            record("proposed", path)
            if path not in resident:
                record("pruned_on_arrival", path)
            children = tuple(child_paths(path.formula))
            if not children:
                continue
            self.parents.add(path)
            record("composed", path)
            sources = set()
            for child in children:
                self.children.add(child)
                # Follow the search order even when a recently retained
                # definition was also read inside a verified parent.
                if child in view.fresh_branches.get(path, ()) or (
                        path in view.fresh_operands and path not in view.fresh_branches):
                    source = "subgoal"
                    record("from_subgoal", path)
                elif child in known:
                    source = "independent"
                    record("from_voter" if child in voters else "from_nonvoting_knowledge", path)
                elif child in view.operand_parents:
                    source = "embedded"
                    record("from_embedded_operand", path)
                else:
                    source = "retained"
                    record("from_retained_definition", path)
                sources.add(source)
            self.operand_sources.setdefault(path, next(iter(sources)) if len(sources) == 1 else "mixed")
        # Keep the original birth across reserve trials and archive recalls.
        # A fully forgotten formula can acquire a new source on rediscovery.
        if self.operand_sources:
            live = resident.keys() | rules.evidence_archive.keys() | set(rules.discovery_state.waiting)
            self.operand_sources = {p: s for p, s in self.operand_sources.items() if p in live}
        for path in view.screen_displaced:
            record("displaced_by_history", path)
        for path in evicted:
            record("evicted", path)
            if path in verified:
                record("evicted_while_verified_before_feedback", path)
        for path in before:
            if path in verified:
                if path in trials and path not in voters:
                    record("resolved_without_vote", path)
                if path in resident and not rules.verified(path):
                    record("lost_verification", path)
        for path in resident:
            if path not in verified and rules.verified(path):
                record("became_verified", path)
                if path in self.parents:
                    self.verified_parents.add(path)
        return result, view, trials

    def report(self):
        return dict(events=dict(self.counts), first_examples=self.examples,
                    distinct_children=len(self.children), distinct_parents=len(self.parents),
                    parents_ever_verified=len(self.verified_parents),
                    ballot_effects=self.votes.report(), rejected=self.rejected.report(),
                    displaced_by_history=self.displaced.report())
