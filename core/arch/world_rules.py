"""Optional rule readout for observed coordinates of a continuous world."""
from __future__ import annotations

import json
from math import isfinite

import numpy as np

from .residual_search import ResidualRuleSearch


def _numeric(term, columns, baseline):
    """Vectorized execution of the numeric subset of the macro language."""
    if isinstance(term, float):
        return term
    if isinstance(term, str):
        if term.startswith("$"):
            return json.loads(term[1:])
        return baseline if term == "baseline" else columns[int(term[1:])]
    op, *children = term
    args = [_numeric(child, columns, baseline) for child in children]
    if op == "copy":
        return args[0]
    if op == "select":
        return np.where(*args)
    if op == "eq":
        return np.equal(*args)
    return {"le": np.less_equal, "add": np.add, "sub": np.subtract, "mul": np.multiply}[op](*args)


class WorldRuleBank:
    """Share verified expressions with planning, never its imagined outcomes.

    Every coordinate owns a bounded search. Only the one factual action
    opens a trial. Refit, replay and frozen evaluation never call settle.
    """

    def __init__(self, dimensions):
        self.learners = tuple(
            ResidualRuleSearch(target=i, width=6, trials=3, interval=32, capacity=12,
                               context_selection=True)
            for i in range(dimensions))
        self.baseline = None
        self._issued = None

    def apply(self, inputs, actions, result, *, learn=False):
        width = len(self.learners)
        if learn:
            if self.baseline is not None:
                raise RuntimeError("settle the previous world forecast first")
            if len(result) != 1:
                raise ValueError("only a single executed action can open a trial")
            x = (*map(float, inputs[0]), float(actions[0]))
            self.baseline = result[0, :width].copy()
            self._issued = []
            try:
                for i, learner in enumerate(self.learners):
                    trace = {}
                    value = learner.predict(x, float(self.baseline[i]), learn=True, trace=trace)
                    result[0, i] = value
                    self._issued.append((value, trace["expression"]))
            except Exception:
                self.cancel()
                raise
            return

        # Beam search can request many thousands of hypothetical steps.
        # Rank once per batch, and evaluate only the active numeric rules.
        columns = (*inputs.T, np.asarray(actions, dtype=float))
        with np.errstate(over="ignore", invalid="ignore"):
            for i, learner in enumerate(self.learners):
                original = result[:, i]
                for expr in learner.ranked_expressions():
                    values = _numeric(expr, columns, original)
                    if np.isfinite(values).all():
                        original[:] = values
                        break
                    # A branch outside the numeric domain must not change
                    # the winner for other rows of the same beam.
                    for j in range(len(original)):
                        x = (*map(float, inputs[j]), float(actions[j]))
                        original[j] = learner.predict(x, float(original[j]))
                    break

    def settle(self, observed):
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
            selected = {}
            for i, (value, expression) in enumerate(self._issued):
                if expression is not None:
                    selected[i] = dict(expression=expression, baseline=float(self.baseline[i]),
                                       prediction=value, gain=float(errors[i]) - prepared[i][0].error)
            for learner, settlement in zip(self.learners, prepared):
                learner._commit_settlement(*settlement)
        finally:
            self.cancel()
        # Proposal generation is independent of assigning factual credit.
        for learner in self.learners:
            learner._discover()
        return dict(selected=selected, baseline_mse=base_mse, mse=mse)

    def cancel(self):
        """A cutoff without a usable observation supplies no credit."""
        for learner in self.learners:
            learner.pending = None
        self.baseline = self._issued = None
