"""Component contracts for the architecture layer.

Every protocol here is deliberately narrow.  The point is not to prescribe an
algorithm but to make the wiring explicit:

  Environment -> Encoder + Memory -> State
  State + action -> WorldModel -> next State
  State -> ValueModel -> (pain, value)
  State + WorldModel + ValueModel + Objective -> Planner -> Plan

A component that cannot express its output in these terms is outside the
decision loop, which is exactly the distinction the old stack was missing.
"""
from __future__ import annotations

from typing import Protocol, Sequence, Tuple

import numpy as np

from .types import Plan, Signal, State, StateTransition, Transition


class Environment(Protocol):
    """The task adapter: observations in, actions out, feedback back."""

    action_space: Sequence[int]
    obs_dim: int

    def reset(self) -> np.ndarray:
        ...

    def step(self, action: int) -> Tuple[np.ndarray, Signal, bool]:
        ...


class Encoder(Protocol):
    """Observation -> abstract state coordinates (the state abstraction)."""

    @property
    def dim(self) -> int:
        ...

    def reset(self) -> None:
        ...

    def encode(self, obs: np.ndarray, history: np.ndarray) -> State:
        ...

    def observe(self, transition: Transition) -> None:
        """Optional online update; a no-op encoder is valid."""

    def fit(self, transitions: Sequence[Transition]) -> None:
        """Optional batch update; a no-op encoder is valid."""


class Memory(Protocol):
    """The belief/working-memory channel appended to the state."""

    @property
    def dim(self) -> int:
        ...

    def reset(self) -> None:
        ...

    def update(self, obs: np.ndarray, signal: Signal | None = None) -> None:
        ...

    def vector(self) -> np.ndarray:
        ...


class WorldModel(Protocol):
    """Predicts the next shared state; must consume and produce the same φ."""

    @property
    def state_dim(self) -> int:
        ...

    def fit(self, transitions: Sequence[StateTransition]) -> None:
        ...

    def predict(
        self, state: State, action: int, history: np.ndarray,
    ) -> State:
        ...


class ValueModel(Protocol):
    """A pain/value *field* over φ, defined for imagined states as well."""

    def fit(
        self,
        transitions: Sequence[StateTransition],
        imagined: Sequence[StateTransition] = (),
    ) -> None:
        ...

    def intensities(self, state: State) -> Tuple[float, float]:
        """Return ``(pain, value)`` for the state."""


class Objective(Protocol):
    """The scalar the planner minimises and the learner can recalibrate."""

    def step_cost(self, pain: float, value: float, step: int) -> float:
        ...

    def score(self, plan: Plan) -> float:
        ...


class Planner(Protocol):
    """Scores imagined plans and returns the chosen one."""

    def plan(
        self,
        state: State,
        world: WorldModel,
        value: ValueModel,
        objective: Objective,
        action_space: Sequence[int],
        history: np.ndarray,
    ) -> Plan:
        ...


class BehaviorPolicy(Protocol):
    """The exploration policy used to collect real transitions."""

    def act(self, state: State, history: np.ndarray | None = None) -> int:
        ...
