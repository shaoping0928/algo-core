"""Core data contracts for the architecture layer.

The layer is intentionally small: one flat state vector, one transition record
and one plan record.  Every component reads and writes these types, so the
planner, the world model and the value field cannot drift into different state
spaces without the mismatch being visible at the type boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np


@dataclass(frozen=True)
class Signal:
    """The environment's feedback for one transition."""

    dopamine: float = 0.0
    pain: float = 0.0
    done: bool = False


@dataclass
class Transition:
    """One real interaction, before state abstraction."""

    obs: np.ndarray
    action: int
    next_obs: np.ndarray
    signal: Signal
    episode: int = 0
    step: int = 0
    prediction_error: float = 0.0
    history: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=float)
    )
    prediction_error: float = 0.0
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class State:
    """The single state representation every component shares."""

    vector: np.ndarray
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(np.asarray(self.vector).size)

    def as_array(self) -> np.ndarray:
        return np.asarray(self.vector, dtype=float).reshape(-1)


@dataclass
class StateTransition:
    """One real interaction after state abstraction."""

    state: State
    action: int
    next_state: State
    signal: Signal
    episode: int = 0
    step: int = 0
    prediction_error: float = 0.0


@dataclass
class Plan:
    """A candidate action sequence and the states the model predicts for it."""

    actions: List[int]
    states: List[State]
    cost: float = 0.0
    components: Dict[str, float] = field(default_factory=dict)

    @property
    def first_action(self) -> int:
        return int(self.actions[0])
