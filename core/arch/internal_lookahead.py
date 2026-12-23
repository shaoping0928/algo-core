"""One-step internal planning with paired, delayed feedback.

Learn the part of a paired return missed by the direct action model. The
correction is a difference of the same value function on two *predicted*
successors. There is no action ID, object identity or post-decision fact in
the value input. Identical predictions always give exactly zero correction.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from .node_features import NodeFeatureMap
from .nodes import Node, NodeBank
from .types import Signal, State, StateTransition


@dataclass(frozen=True)
class ForecastPair:
    """The two forecasts and direct estimate issued for one measured comparison."""

    revision: int
    value_revision: int
    kind: str
    prior: float
    reference: tuple[float, ...]
    alternative: tuple[float, ...]

    def state(self):
        return State(self.reference + self.alternative)


class _DifferenceMap:
    """Fit a shared basis on both successors, then subtract including the bias."""

    def __init__(self, bank, centers, seed):
        # Raw counts can extrapolate far beyond a different pool's observations.
        # With only the local basis, two distant states revert to zero contrast.
        self.features = NodeFeatureMap(bank, include_values=False, include_edges=False, include_regions=False,
                                       rbf_centers=centers, rbf_seed=seed, normalize=False)

    def fit(self, rows):
        pairs = []
        for row in rows:
            left, right = row.state.as_array().reshape(2, -1)
            pairs.append(replace(row, state=State(left), next_state=State(right)))
        self.features.fit(pairs)

    def transform(self, state):
        left, right = self.features.transform_batch(state.as_array().reshape(2, -1))
        return right - left


@dataclass(frozen=True)
class _ActionValues:
    values: tuple

    def q_values(self, state):
        return self.values


class SuccessorValue:
    """Bounded value readout for one comparison horizon, shared across actions."""

    def __init__(self, fields, *, capacity, seed):
        self.fields = tuple(fields)
        self.bank = NodeBank([Node(i, k, "observed", i, i + 1, True)
                              for i, k in enumerate(self.fields)], input_nodes=())
        self.capacity, self.seed = capacity, seed
        self.history = ()
        self.count = 0
        self.model = None

    def plan(self, frame, before, policy, choice, *, reference, mode, min_pairs):
        """Rerank only the timings already considered for the same object pair."""
        from .reference import QPlanner

        original = choice.action.kind
        # Keep wins ties at zero. Preserve the direct policy's tie order otherwise.
        kinds = (reference, original, *(k for k in policy.kinds if k != original))
        predictions = frame.imagine(before, kinds)
        support = {k: frame.owner.action_counts[k] for k in kinds}
        priors = {reference: 0., original: choice.expected}
        scores = {reference: 0.}
        pairs = {}
        vectors = {k: tuple(predictions[k][f] for f in self.fields) for k in kinds}
        for k in kinds[1:]:
            if k != original:
                priors[k] = policy.advantage(replace(choice.action, kind=k))
            scores[k] = priors[k]
            # An unseen operation's identity prediction is not evidence.
            if not support[k] or not support[reference] or vectors[k] == vectors[reference]:
                continue
            pair = ForecastPair(choice.revision, self.count, k, priors[k], vectors[reference], vectors[k])
            pairs[k] = pair
            if self.count >= min_pairs:
                scores[k] += float(self.model.q_values(pair.state())[0])

        plan = QPlanner().plan(State([before[f] for f in self.fields]), None,
                               _ActionValues(tuple(scores[k] for k in kinds)), None, range(len(kinds)),
                               np.empty(0))
        planned = kinds[plan.first_action]
        direct = original if choice.preferred else reference
        frame.lookahead = dict(mode=mode, direct=direct, planned=planned, count=self.count,
                               priors=priors, scores=scores, support=support, predictions=predictions)
        if mode == "live":
            # When keeping, measure the direct proposal in the isolated branch.
            kind = original if planned == reference else planned
            choice = replace(choice, action=replace(choice.action, kind=kind),
                             expected=scores[kind], preferred=planned != reference)
        return choice, pairs.get(choice.action.kind)

    def updated(self, pair, outcome):
        """Stage only the measured proposal's residual, using the original forecasts."""
        from .reference import FittedQ

        if pair is None:
            return self
        if (pair.value_revision != self.count or pair.revision != outcome.choice.revision
                or pair.kind != outcome.choice.action.kind
                or not isfinite(outcome.gain - pair.prior)):
            raise ValueError("invalid feedback for successor comparison")
        updated = copy(self)
        updated.count += 1
        updated.history = (*self.history, (pair, outcome.gain - pair.prior))[-self.capacity:]
        features = _DifferenceMap(self.bank, min(16, len(updated.history) * 2), self.seed)
        model = FittedQ(2 * self.bank.dim, (0,), gamma=0., inner_iters=1, ridge=1., state_map=features)
        rows = []
        for issued, residual in updated.history:
            state = issued.state()
            rows.append(StateTransition(state, 0, state, Signal(dopamine=residual, done=True)))
        model.fit(rows)
        updated.model = model
        return updated
