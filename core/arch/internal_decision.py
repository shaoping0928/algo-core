"""Object-bound internal actions with a learned value relative to doing nothing.

An action's objects are execution handles, never coordinates. The host supplies
named, pre-decision readings and measures both outcomes on a common future.
Only the selected comparison trains the node model. No simulated observation
is inserted into the external experience stream.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from itertools import islice
from math import isfinite
from random import Random

import numpy as np

from .node_features import NodeFeatureMap
from .nodes import Node, NodeBank
from .types import Signal, State, StateTransition


@dataclass(frozen=True)
class InternalAction:
    kind: str
    objects: tuple
    readings: tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.kind, str) or not self.kind or not isinstance(self.objects, tuple):
            raise ValueError("expected an action kind and a tuple of object references")
        values = tuple(float(x) for x in self.readings)
        if not all(map(isfinite, values)):
            raise ValueError("nonfinite internal observation")
        object.__setattr__(self, "readings", values)


@dataclass(frozen=True)
class InternalChoice:
    action: InternalAction
    revision: int
    evaluated: int
    expected: float
    preferred: bool
    exploring: bool
    layout: tuple[tuple[str, ...], tuple[str, ...]]


@dataclass(frozen=True)
class PairedOutcome:
    choice: InternalChoice
    baseline: float
    alternative: float

    @property
    def gain(self):
        return self.alternative - self.baseline


@dataclass(frozen=True)
class _BoundAction:
    """Expose only keep and the operation available for this object to QPlanner."""

    model: object
    index: int

    def q_values(self, state):
        values = self.model.q_values(state)
        return values[0], values[self.index]


class NodeDecisionPolicy:
    """One completed comparison is one terminal internal decision.

    A dedicated node layout keeps internal observations out of the task's
    fitted columns. FittedQ compares the reference to a proposed operation in
    that layout. Each operation learns its own response to the same readings,
    sharing its weights across all objects and slots.
    """

    # Older checkpoints and existing decision sites allow extrapolation.
    limit_to_support = False
    _bounds = None

    def __init__(self, names, kinds, *, capacity=128, seed=0, limit_to_support=False):
        self.names, self.kinds = tuple(names), tuple(kinds)
        if (not self.names or not self.kinds or type(limit_to_support) is not bool
                or type(capacity) is not int or capacity < 1
                or type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("invalid internal decision configuration")
        if any(not isinstance(k, str) or not k for k in self.names + self.kinds):
            raise ValueError("expected nonempty node and action names")
        columns = self.names + tuple("action." + k for k in self.kinds)
        if len(set(columns)) != len(columns):
            raise ValueError("duplicate decision columns")
        self.bank = NodeBank([Node(i, name, "observed", i, i + 1, True)
                              for i, name in enumerate(columns)])
        self.capacity, self.seed = capacity, seed
        self.limit_to_support = limit_to_support
        self.count = 0
        self.history = ()
        self._model = None

    def _state(self, action):
        if action.kind not in self.kinds or len(action.readings) != len(self.names):
            raise ValueError("action does not match internal node layout")
        readings = action.readings
        if self._bounds is not None:
            # Evaluate within the fitted sample range. Raw readings remain on
            # the choice and enter the next fit, expanding the range with evidence.
            readings = tuple(min(hi, max(lo, x)) for x, (lo, hi) in zip(readings, self._bounds, strict=True))
        values = readings + tuple(float(action.kind == k) for k in self.kinds)
        return self.bank.annotate(State(values))

    def advantage(self, action):
        """Read the direct value of another operation on a shortlisted object."""
        state = self._state(action)
        if self._model is None:
            return 0.
        values = self._model.q_values(state)
        return float(values[1 + self.kinds.index(action.kind)] - values[0])

    def choose(self, actions, *, limit=64, exploration=0.):
        """Read-only comparison. A cold or exploratory choice is a shadow trial."""
        from .reference import QPlanner

        if (type(limit) is not int or limit < 1 or type(exploration) not in (int, float)
                or not 0 <= exploration <= 1):
            raise ValueError("invalid decision budget or exploration probability")
        pairs = [(a, self._state(a)) for a in islice(actions, limit)]
        if not pairs:
            return None
        rng = Random(self.seed + self.count)
        rng.shuffle(pairs)
        layout = (self.names, self.kinds)
        exploring = self._model is None or rng.random() < exploration
        if self._model is None:
            return InternalChoice(pairs[0][0], self.count, len(pairs), 0., False, True, layout)

        def bound(action):
            return _BoundAction(self._model, 1 + self.kinds.index(action.kind))

        def advantage(pair):
            keep, act = bound(pair[0]).q_values(pair[1])
            return float(act - keep)

        pair = pairs[0] if exploring else max(pairs, key=advantage)
        plan = QPlanner().plan(pair[1], None, bound(pair[0]), None, (0, 1), np.empty(0))
        return InternalChoice(pair[0], self.count, len(pairs), advantage(pair),
                              bool(plan.first_action), exploring, layout)

    def updated(self, outcome):
        """Stage a new version without mutating the old model or its features."""
        from .reference import FittedQ

        if outcome.choice.layout != (self.names, self.kinds):
            raise ValueError("feedback belongs to a different internal node layout")
        if outcome.choice.revision != self.count:
            raise ValueError("stale decision or repeated settlement")
        if not all(map(isfinite, (outcome.baseline, outcome.alternative, outcome.gain))):
            raise ValueError("expected finite paired feedback")
        updated = copy(self)
        updated.count += 1
        updated.history = (*self.history, outcome)[-self.capacity:]
        if self.limit_to_support:
            columns = zip(*(s.choice.action.readings for s in updated.history), strict=True)
            updated._bounds = tuple((min(c), max(c)) for c in columns)
        features = NodeFeatureMap(self.bank, include_edges=False, include_regions=False,
                                  rbf_centers=min(16, len(updated.history)), rbf_seed=self.seed)
        model = FittedQ(self.bank.dim, range(len(self.kinds) + 1), state_map=features, inner_iters=1,
                        gamma=0., ridge=1.)
        rows = []
        for sample in updated.history:
            state = updated._state(sample.choice.action)
            operation = 1 + self.kinds.index(sample.choice.action.kind)
            for action, gain in ((0, 0.), (operation, sample.gain)):
                rows.append(StateTransition(state, action, state, Signal(dopamine=gain, done=True)))
        model.fit(rows)
        updated._model = model
        return updated
