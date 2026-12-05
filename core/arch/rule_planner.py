"""Goal-conditioned planning over the discrete rule bank.

The rule layer becomes a system-facing planner here, without changing the
default stack:

    goal + state -> TransitionRequest -> RuleSelector -> RuleExecutor -> Plan

A composite rule turns its effect into a lower-level request; the lower level
selects primitive rules that move the imagined state toward that request.  The
planner runs the executor with ``learn=False``, so planning never writes rules.
If no rule matches or the goal is not reached, it delegates to the existing
planner (Q / world lookahead) as the fallback.

The root goal is an explicit object.  This is deliberate: a rule selector
needs a desired outcome, and the current ``System`` planner interface does not
carry one.  Keeping the goal outside the default loop prevents the rule layer
from silently degrading into "pick the average next effect".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol, Sequence

import numpy as np

from .rules import (
    RuleBank,
    RuleExecutor,
    RuleSelector,
    TransitionRequest,
    state_distance,
)
from .types import Plan, State


class TransitionGoal(Protocol):
    """A desired transition outcome that can be requested at a rule level."""

    level: int

    def request(self, state: State) -> TransitionRequest:
        ...

    def distance(self, state: State) -> float:
        ...

    def satisfied(self, state: State) -> bool:
        ...


@dataclass
class FixedGoal:
    """A fixed target state (or a masked subset of it)."""

    target: np.ndarray
    level: int = 0
    mask: Optional[np.ndarray] = None
    tolerance: float = 1e-6
    terminal: Optional[bool] = None
    goal: Optional[bool] = None
    context: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.target = np.asarray(self.target, dtype=float).reshape(-1)
        if self.mask is not None:
            self.mask = np.asarray(self.mask, dtype=bool).reshape(-1)
            if self.mask.size != self.target.size:
                raise ValueError("goal mask must match the target shape")
        self.level = max(int(self.level), 0)
        self.tolerance = max(float(self.tolerance), 0.0)

    def request(self, state: State) -> TransitionRequest:
        return TransitionRequest(
            level=self.level,
            desired=self.target,
            desired_mask=self.mask,
            terminal=self.terminal,
            goal=self.goal,
            context=dict(self.context),
        )

    def distance(self, state: State) -> float:
        return state_distance(state, self.target, mask=self.mask)

    def satisfied(self, state: State) -> bool:
        return self.distance(state) <= self.tolerance


class RulePlanner:
    """Plan by selecting and expanding discrete rules toward a goal.

    ``fallback`` is the existing planner (Q, one-step lookahead, rollout).  The
    rule path is used when the selected rule's effect is reached; this is a
    receding-horizon hierarchy, so a stage plan need not satisfy the final goal
    in one call.  The environment executes the first action and the next call
    replans from the new state.  If no rule matches or the selected effect is
    not reached, the fallback is called unchanged.
    """

    def __init__(
        self,
        goal: TransitionGoal,
        bank: RuleBank,
        selector: Optional[RuleSelector] = None,
        fallback=None,
        tolerance: float = 1e-6,
        max_depth: int = 8,
    ):
        self.goal = goal
        self.bank = bank
        self.selector = selector or RuleSelector()
        self.fallback = fallback
        self.tolerance = max(float(tolerance), 0.0)
        self.max_depth = max(int(max_depth), 1)

    def plan(
        self,
        state: State,
        world,
        value,
        objective,
        action_space: Sequence[int],
        history: np.ndarray,
    ) -> Plan:
        request = self.goal.request(state)
        executor = RuleExecutor(
            self.bank,
            self.selector,
            learn=False,
            tolerance=self.tolerance,
            max_depth=self.max_depth,
        )
        outcome = executor.execute(state, request)
        if (
            outcome.success
            and outcome.actions
            and outcome.states
        ):
            return Plan(
                list(outcome.actions),
                list(outcome.states),
                float(self.goal.distance(outcome.state)),
            )
        if self.fallback is not None:
            return self.fallback.plan(
                state, world, value, objective, action_space, history,
            )
        actions = tuple(int(item) for item in action_space)
        return Plan([actions[0]], [state], 0.0)
