"""Optional rule readout for observed coordinates of a continuous world."""
from __future__ import annotations

from math import isfinite

import numpy as np

from .residual_search import ResidualRuleSearch
from .discovery_budget import AdaptiveProposalConfig, spare_trials
from .rule_numeric import numeric_values as _numeric
from .rule_sharing import SharedExpressions, encode_term
from .transition_operators import TransitionOperatorConfig


class WorldRuleBank:
    """Share verified expressions with planning, never its imagined outcomes.

    Every coordinate owns a bounded search. Only the one factual action
    opens a trial. Refit, replay and frozen evaluation never call settle.
    """

    def __init__(self, dimensions, *, review=False, fit_baseline=False, specialize=False,
                 share=False, properties=False, quick_screen=False, opportunity_windows=False,
                 operator_config: TransitionOperatorConfig | None = None,
                 proposal_config: AdaptiveProposalConfig | None = None,
                 weighted_predictions: bool = False):
        if operator_config is not None and not isinstance(operator_config, TransitionOperatorConfig):
            raise ValueError("operator_config must be a TransitionOperatorConfig")
        self.control = None
        self.share = share
        self.properties = None
        if properties:
            from .property_memory import PropertyMemory
            self.properties = PropertyMemory(dimensions)
        # Changes to trial allocation can alter the rest of the rule population.
        # Review the resulting bank as a whole before granting it control.
        if (review or specialize or share or properties or quick_screen or opportunity_windows
                or operator_config is not None or proposal_config is not None or weighted_predictions):
            from .world_rule_review import WorldRuleReview
            self.control = WorldRuleReview()
        self.learners = tuple(
            ResidualRuleSearch(target=i, width=6, trials=4 if specialize else 3,
                               interval=32, capacity=12,
                               context_selection=True, fit_baseline=fit_baseline,
                               quick_screen=quick_screen,
                               opportunity_windows=opportunity_windows,
                               operator_config=operator_config,
                               proposal_config=proposal_config,
                               weighted_predictions=weighted_predictions,
                               specialize=specialize, property_slots=3 if properties else 0)
            for i in range(dimensions))
        self.baseline = None
        self._issued = None
        self._votes = None

    def bind_associations(self, bank, input_nodes):
        """Bind exactly the state columns used by apply, in predictor order.

        Each scalar keeps its slot even when several belong to a vector
        node. The final action is an edge label and has no state node ID.
        """
        ids = tuple(map(int, input_nodes))
        if len(ids) < len(self.learners) or any(node < 0 for node in ids):
            raise ValueError("expected a physical node for each rule coordinate")
        for learner, target in zip(self.learners, ids):
            learner.bind_associations(bank, ids, target, action_column=True)

    @property
    def association_graph(self):
        binding = self.learners[0].binding if self.learners else None
        return binding[0] if binding and binding[1][-1] is None else None

    def restore_associations(self, bank):
        """Reattach the world's existing graph without changing any schema."""
        for learner in self.learners:
            _, columns, target = learner.binding
            learner.binding = bank, columns, target

    def import_properties(self, library):
        """Merge verified templates only. No source trials or authority transfer."""
        if getattr(self, "properties", None) is None:
            raise ValueError("property memory is disabled")
        if self.baseline is not None:
            raise RuntimeError("settle the pending forecast before importing")
        self.properties.library.merge(library)

    def check_refit(self):
        """Pending trials and votes must settle on their issuing background."""
        if self.baseline is not None and any(
                getattr(m, "quick_screen", None) is not None
                or getattr(m, "proposal_config", None) is not None
                or getattr(m, "weighted_predictions", False)
                or getattr(m, "operator_bank", None) is not None for m in self.learners):
            raise RuntimeError("settle or cancel the pending forecast before refitting")

    def refit(self):
        """Do not combine evidence for a split across background versions."""
        self.check_refit()
        for learner in self.learners:
            # Only reviewed banks maintain a background version. Plain
            # memory replay must leave the entire unreviewed bank frozen.
            if getattr(self, "control", None) is not None:
                learner.archive.revision += 1
            # Do not reuse the old model's gain estimates for fresh proposals.
            operators = getattr(learner, "operator_bank", None)
            if operators is not None:
                operators.clear()
            if learner.specialization is not None:
                learner.specialization.refit()
            screen = getattr(learner, "quick_screen", None)
            opp_map = getattr(learner, "_opp_windows", None)
            carry_terms = []
            if getattr(learner, "opportunity_windows", False):
                from .rule_quick_screen import guarded as _is_guarded
                if opp_map:
                    # Retire stale-revision opportunity candidates immediately
                    # so they cannot occupy trial slots with same_fit=False,
                    # carrying only their pure syntax (zero votes/credit).
                    for rule_id in list(opp_map):
                        expr = learner.expressions.get(rule_id)
                        if expr is not None and _is_guarded(expr):
                            carry_terms.append((expr, 0.0))
                        rule = next((r for r in learner.library.macro_rules()
                                     if r.rule_id == rule_id and r.status == "candidate"), None)
                        if rule is not None:
                            rule.metadata["screen_returned"] = True
                            learner.library.retire(rule_id)
                        learner.increment.pop(rule_id, None)
                        learner.branch_gains.pop(rule_id, None)
                    opp_map.clear()
                    learner._collect()
                if screen is not None:
                    for t in screen.waiting.values():
                        carry_terms.append((t.term, t.gain))
            elif opp_map:
                opp_map.clear()
            if screen is not None:
                if carry_terms:
                    screen.refit(carry_terms=carry_terms, clock=learner.clock)
                else:
                    screen.refit()

    def apply(self, inputs, actions, result, *, learn=False):
        width = len(self.learners)
        control = getattr(self, "control", None)
        if learn:
            if self.baseline is not None:
                raise RuntimeError("settle the previous world forecast first")
            if len(result) != 1:
                raise ValueError("only a single executed action can open a trial")
            if control is not None:
                control.approved_version = None
            x = (*map(float, inputs[0]), float(actions[0]))
            self.baseline = result[0, :width].copy()
            self._issued = []
            self._votes = {}
            try:
                for i, learner in enumerate(self.learners):
                    trace = {}
                    value = learner.predict(x, float(self.baseline[i]), learn=True, trace=trace)
                    # Shadow forecasts still get factual evidence, but the
                    # surrounding memory and circuit see the deployed model.
                    if control is None:
                        result[0, i] = value
                    self._issued.append((value, trace["expression"], trace["winner"]))
                    votes = trace.get("votes", ())
                    if len(votes) > 1:
                        self._votes[i] = votes
            except Exception:
                self.cancel()
                raise
            return

        if control is not None and not control.allowed():
            return
        measuring = control is not None and control.trial_version is not None
        # Beam search can request many thousands of hypothetical steps.
        # Rank once per batch, and evaluate only the active numeric rules.
        columns = (*inputs.T, np.asarray(actions, dtype=float))
        with np.errstate(over="ignore", invalid="ignore"):
            for i, learner in enumerate(self.learners):
                original = result[:, i]
                if (getattr(learner, "weighted_predictions", False)
                        and sum(r.status == "active" for r in learner.library.macro_rules()) > 1):
                    # Which operands resolve, and hence the normalized weights,
                    # can differ by row. Use the same arbiter as factual issues.
                    values = np.asarray([
                        learner.predict((*map(float, row), float(action)), float(base))
                        for row, action, base in zip(inputs, actions, original, strict=True)
                    ], dtype=float)
                else:
                    expr = next(learner.ranked_expressions(), None)
                    if expr is None:
                        continue
                    values = _numeric(expr, columns, original)
                    valid = np.isfinite(values)
                    if not valid.all():
                        # Only unresolved rows need scalar arbitration.
                        values = np.broadcast_to(values, original.shape).copy()
                        for j in np.flatnonzero(~np.broadcast_to(valid, original.shape)):
                            x = (*map(float, inputs[j]), float(actions[j]))
                            values[j] = learner.predict(x, float(original[j]))
                if measuring and np.any(original != values):
                    control.intervened = True
                original[:] = values

    def settle(self, observed, *, tree=None, episode=None):
        if self.baseline is None:
            raise RuntimeError("no factual prediction to settle")
        try:
            y = np.asarray(observed, dtype=float)
            if y.shape != self.baseline.shape or not np.isfinite(y).all():
                raise ValueError("expected one finite value per observed coordinate")
            # No coordinate may earn credit before the last one has passed
            # validation, including all unselected arms of candidate rules.
            prepared = [learner._prepare_settlement(float(target), env_episode=episode)
                        for learner, target in zip(self.learners, y, strict=True)]
            with np.errstate(over="ignore", invalid="ignore"):
                errors = (y - self.baseline)**2
                base_mse = float(errors.mean())
            mse = sum(fact.error for fact, _ in prepared) / len(y)
            if not isfinite(base_mse) or not isfinite(mse):
                raise ValueError("non-finite world loss")
            share = getattr(self, "share", False)
            properties = getattr(self, "properties", None)
            selected = {}
            ensembles = {}
            votes = getattr(self, "_votes", None) or {}
            for i, (value, expression, winner) in enumerate(self._issued):
                if i in votes:
                    # A combined prediction is not attributable to any single
                    # rule. Score each recorded vote against its own forecast.
                    gains = {(s.rule.rule_id, s.rule.version): s.gain for s in prepared[i][1]}
                    ensembles[i] = dict(
                        applied=getattr(self, "control", None) is None,
                        baseline=float(self.baseline[i]), prediction=value,
                        gain=float(errors[i]) - prepared[i][0].error,
                        votes=tuple(dict(v, gain=gains[v["rule_id"], v["version"]]) for v in votes[i]))
                elif expression is not None:
                    rule = self.learners[i].library.get_rule(winner)
                    selected[i] = dict(rule_id=winner, version=rule.version,
                                       applied=getattr(self, "control", None) is None,
                                       expression=expression, baseline=float(self.baseline[i]),
                                       prediction=value, gain=float(errors[i]) - prepared[i][0].error)
                    if share or properties is not None:
                        selected[i].update(term=encode_term(self.learners[i].expressions[winner]),
                                           input_width=len(prepared[i][0].inputs),
                                           issued_step=self.learners[i].clock + 1,
                                           verified_step=rule.metadata.get("verified_step"),
                                           verified_revision=rule.metadata.get("verified_revision"))
                    if "property" in rule.metadata:
                        origin = rule.metadata["property"]
                        selected[i]["property"] = dict(origin, source=list(origin["source"]))
                    if "specialization" in rule.metadata:
                        origin = rule.metadata["specialization"]
                        selected[i]["specialization"] = dict(origin, source=list(origin["source"]))
                    if "recall" in rule.metadata:
                        origin = rule.metadata["recall"]
                        binding = origin["binding"]
                        selected[i]["recall"] = dict(origin, source=list(origin["source"]),
                                                     binding=list(binding) if binding else None)
            if properties is not None:
                for learner, target in zip(self.learners, y, strict=True):
                    properties.observe(learner, float(target))
            promotions = [m._commit_settlement(*settlement)
                          for m, settlement in zip(self.learners, prepared)]
        finally:
            self.cancel()
        # Proposal generation is independent of assigning factual credit.
        shared = None
        if share and any(m.discovery_due() for m in self.learners):
            shared = SharedExpressions(self.learners, tree)
        bonuses = spare_trials(self.learners)
        for learner in self.learners:
            if learner in bonuses:
                learner._discover(shared, bonus=1)
            else:
                learner._discover(shared)
        if properties is not None:
            # Publish after the entire discovery round. A rule verified at
            # this step cannot leak into an adjacent target on the same step.
            for learner in self.learners:
                properties.discover(learner)
            for learner, items in zip(self.learners, promotions):
                properties.publish(learner, items)
        feedback = dict(selected=selected, baseline_mse=base_mse, mse=mse)
        if ensembles:
            feedback["ensembles"] = ensembles
        return feedback

    def cancel(self):
        """A cutoff without a usable observation supplies no credit."""
        for learner in self.learners:
            learner.pending = None
            screen = getattr(learner, "quick_screen", None)
            if screen is not None:
                screen.pending = ()
        self.baseline = self._issued = self._votes = None
