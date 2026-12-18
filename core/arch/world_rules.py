"""Optional rule readout for observed coordinates of a continuous world."""
from __future__ import annotations

from math import isfinite

import numpy as np

from .residual_search import ResidualRuleSearch
from .rule_numeric import numeric_values as _numeric
from .rule_sharing import SharedExpressions, encode_term


class WorldRuleBank:
    """Share verified expressions with planning, never its imagined outcomes.

    Every coordinate owns a bounded search. Only the one factual action
    opens a trial. Refit, replay and frozen evaluation never call settle.
    """

    def __init__(self, dimensions, *, review=False, fit_baseline=False, specialize=False,
                 share=False):
        self.control = None
        self.share = share
        # Conditional retries can alter the rest of the rule population.
        # Review the resulting bank as a whole before granting it control.
        if review or specialize or share:
            from .world_rule_review import WorldRuleReview
            self.control = WorldRuleReview()
        self.learners = tuple(
            ResidualRuleSearch(target=i, width=6, trials=4 if specialize else 3,
                               interval=32, capacity=12,
                               context_selection=True, fit_baseline=fit_baseline,
                               specialize=specialize)
            for i in range(dimensions))
        self.baseline = None
        self._issued = None

    def refit(self):
        """Do not combine evidence for a split across background versions."""
        for learner in self.learners:
            # Only reviewed banks maintain a background version. Plain
            # memory replay must leave the entire unreviewed bank frozen.
            if getattr(self, "control", None) is not None:
                learner.archive.revision += 1
            if learner.specialization is not None:
                learner.specialization.refit()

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
            try:
                for i, learner in enumerate(self.learners):
                    trace = {}
                    value = learner.predict(x, float(self.baseline[i]), learn=True, trace=trace)
                    # Shadow forecasts still get factual evidence, but the
                    # surrounding memory and circuit see the deployed model.
                    if control is None:
                        result[0, i] = value
                    self._issued.append((value, trace["expression"], trace["winner"]))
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
                for expr in learner.ranked_expressions():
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
                    break

    def settle(self, observed, *, tree=None):
        if self.baseline is None:
            raise RuntimeError("no factual prediction to settle")
        try:
            y = np.asarray(observed, dtype=float)
            if y.shape != self.baseline.shape or not np.isfinite(y).all():
                raise ValueError("expected one finite value per observed coordinate")
            # No coordinate may earn credit before the last one has passed
            # validation, including all unselected arms of candidate rules.
            prepared = [learner._prepare_settlement(float(target))
                        for learner, target in zip(self.learners, y, strict=True)]
            with np.errstate(over="ignore", invalid="ignore"):
                errors = (y - self.baseline)**2
                base_mse = float(errors.mean())
            mse = sum(fact.error for fact, _ in prepared) / len(y)
            if not isfinite(base_mse) or not isfinite(mse):
                raise ValueError("non-finite world loss")
            share = getattr(self, "share", False)
            selected = {}
            for i, (value, expression, winner) in enumerate(self._issued):
                if expression is not None:
                    rule = self.learners[i].library.get_rule(winner)
                    selected[i] = dict(rule_id=winner, version=rule.version,
                                       applied=getattr(self, "control", None) is None,
                                       expression=expression, baseline=float(self.baseline[i]),
                                       prediction=value, gain=float(errors[i]) - prepared[i][0].error)
                    if share:
                        selected[i].update(term=encode_term(self.learners[i].expressions[winner]),
                                           input_width=len(prepared[i][0].inputs),
                                           issued_step=self.learners[i].clock + 1,
                                           verified_step=rule.metadata.get("verified_step"),
                                           verified_revision=rule.metadata.get("verified_revision"))
                    if "specialization" in rule.metadata:
                        origin = rule.metadata["specialization"]
                        selected[i]["specialization"] = dict(origin, source=list(origin["source"]))
                    if "recall" in rule.metadata:
                        origin = rule.metadata["recall"]
                        binding = origin["binding"]
                        selected[i]["recall"] = dict(origin, source=list(origin["source"]),
                                                     binding=list(binding) if binding else None)
            for learner, settlement in zip(self.learners, prepared):
                learner._commit_settlement(*settlement)
        finally:
            self.cancel()
        # Proposal generation is independent of assigning factual credit.
        shared = None
        if share and any(m.discovery_due() for m in self.learners):
            shared = SharedExpressions(self.learners, tree)
        for learner in self.learners:
            learner._discover(shared)
        return dict(selected=selected, baseline_mse=base_mse, mse=mse)

    def cancel(self):
        """A cutoff without a usable observation supplies no credit."""
        for learner in self.learners:
            learner.pending = None
        self.baseline = self._issued = None
