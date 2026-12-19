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

from .search_monitor import SearchObservation


def advance_action_history(
    history: np.ndarray, action: int, max_history: int | None = None,
) -> np.ndarray:
    """Return a new history with the action just taken in the first slot."""
    updated = np.concatenate(([float(action)], history))
    if max_history is None:
        return updated
    return updated[:max(int(max_history), 0)]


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
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class State:
    """The single state representation every component shares.

    ``node_ids`` and ``observed_mask`` are optional metadata over the same flat
    vector.  A component that does not use nodes can keep both arrays empty;
    a node-aware component can then map every coordinate to its owning node and
    decide whether that coordinate is observed or latent.

    ``node_values`` holds runtime values for built-in input nodes that do not
    occupy a coordinate in ``vector`` (for example pain/value/risk).  Keys are
    stable node ids owned by the ``NodeBank``.
    """

    vector: np.ndarray
    info: Dict[str, Any] = field(default_factory=dict)
    node_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    observed_mask: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=bool)
    )
    node_values: Dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vector = np.asarray(self.vector, dtype=float).reshape(-1)
        self.node_ids = np.asarray(self.node_ids, dtype=int).reshape(-1)
        self.observed_mask = np.asarray(
            self.observed_mask, dtype=bool
        ).reshape(-1)
        self.node_values = {
            int(key): float(value)
            for key, value in dict(self.node_values or {}).items()
        }
        if self.node_ids.size == 0 and self.observed_mask.size == 0:
            return
        if self.node_ids.size != self.vector.size:
            raise ValueError("node_ids must have one entry per state coordinate")
        if self.observed_mask.size != self.vector.size:
            raise ValueError(
                "observed_mask must have one entry per state coordinate"
            )

    def __setstate__(self, state) -> None:
        # Checkpoints written before ``node_values`` existed must stay readable.
        self.__dict__.update(state)
        if "node_values" not in self.__dict__:
            self.node_values = {}
        else:
            self.node_values = {
                int(key): float(value)
                for key, value in dict(self.node_values or {}).items()
            }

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
    node_error: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=float)
    )
    history: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=float)
    )


@dataclass
class Plan:
    """A candidate action sequence and the states the model predicts for it."""

    actions: List[int]
    states: List[State]
    cost: float = 0.0
    components: Dict[str, float] = field(default_factory=dict)
    search_observation: SearchObservation | None = None
    # Full winning branch only when shadow diagnostics are requested.
    # Never expose its uncommitted suffix through the executable action list.
    shadow_path: tuple[tuple[int, float], ...] = field(default=(), repr=False, compare=False)
    # One surviving path per first action, actual winner first. Each frame
    # stores the action, a read-only prediction of the full state, and risk.
    shadow_branches: tuple[tuple[tuple[int, np.ndarray, float], ...], ...] = field(
        default=(), repr=False, compare=False,
    )

    @property
    def first_action(self) -> int:
        return int(self.actions[0])
